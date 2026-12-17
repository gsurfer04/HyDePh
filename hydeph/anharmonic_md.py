"""Anharmonic MD sampling backends (GPUMD sum-mode GPU and parallel ASE/CPUNEP) and cumulant spectroscopy."""

from __future__ import annotations

import os
import sys
import time
import shutil
import logging
import tempfile
import subprocess
import multiprocessing
from concurrent.futures import ProcessPoolExecutor
from typing import Any, Dict, List, Optional, Tuple
import numpy as np
from ase import Atoms
from scipy.signal import correlate, fftconvolve
from tqdm import tqdm

from .calculator import HybridDefectCalculator
from .defect_builder import mic_displacement
from .quantum_lineshape import (
    HBAR_EV_FS,
    KB_MEV_K,
    compute_lineshape_fwhm,
    compute_quantum_lineshape,
)

logger = logging.getLogger(__name__)

_ANHARM_WORKER_STATE: Dict[str, Any] = {}
_GPUMD_SUM_CAPABILITY_CACHE: Dict[str, bool] = {}


def _lineshape_override(name: str, default: Any) -> Any:
    """Allows tests patching symbols on `hydeph.lineshape` to intercept submodule calls."""
    mod = sys.modules.get("hydeph.lineshape")
    if mod is not None and hasattr(mod, name):
        return getattr(mod, name)
    return default


def _build_worker_calculator(spec: Dict[str, Any], shared_base: Optional[Any] = None) -> Any:
    """Reconstructs a file-backed HybridDefectCalculator inside a worker process."""
    return HybridDefectCalculator(
        foundation_pot_path=spec["foundation_pot_path"],
        delta_pot_paths=spec["delta_pot_paths"],
        calc_base=shared_base,
        energy_offset_per_atom=spec["energy_offset_per_atom"],
    )


def _init_anharmonic_worker(worker_spec: Dict[str, Any]) -> None:
    """Initializes single-threaded NEP calculators and shared trajectory inputs once per worker process."""
    for env_var in (
        "OMP_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "MKL_NUM_THREADS",
        "NUMEXPR_NUM_THREADS",
        "VECLIB_MAXIMUM_THREADS",
    ):
        os.environ[env_var] = "1"

    from .calculator import PairedDefectCalculator

    gs_spec = worker_spec["gs"]
    es_spec = worker_spec.get("es")
    calc_gs = _build_worker_calculator(gs_spec)
    calc_es = None
    paired_calc = None
    if es_spec is not None:
        same_base = (
            gs_spec["foundation_pot_path"] is not None
            and es_spec["foundation_pot_path"] is not None
            and os.path.abspath(gs_spec["foundation_pot_path"])
            == os.path.abspath(es_spec["foundation_pot_path"])
        )
        calc_es = _build_worker_calculator(
            es_spec, shared_base=calc_gs.calc_base if same_base else None
        )
        paired_calc = PairedDefectCalculator(calc_gs, calc_es)

    _ANHARM_WORKER_STATE.clear()
    _ANHARM_WORKER_STATE.update(
        {
            "calc_gs": calc_gs,
            "calc_es": calc_es,
            "paired_calc": paired_calc,
            "static": worker_spec.get("static"),
        }
    )


def _is_real_cpunep(calc_obj: Any) -> bool:
    """Returns True only for an actual calorine CPUNEP instance (never test mocks)."""
    return (
        calc_obj is not None
        and type(calc_obj).__name__ == "CPUNEP"
        and type(calc_obj).__module__.startswith("calorine")
    )


def _extract_hybrid_calc_spec(calc: Any) -> Optional[Dict[str, Any]]:
    """Returns a serializable file-backed spec for HybridDefectCalculator, or None."""
    if not isinstance(calc, HybridDefectCalculator):
        return None
    calc_deltas = list(getattr(calc, "calc_deltas", []) or [])
    if not calc_deltas or not all(_is_real_cpunep(d) for d in calc_deltas):
        return None
    delta_paths = list(getattr(calc, "delta_pot_paths", []) or [])
    if len(delta_paths) != len(calc_deltas) or not all(
        isinstance(p, str) and os.path.isfile(p) for p in delta_paths
    ):
        return None
    f_path = getattr(calc, "foundation_pot_path", None)
    calc_base = getattr(calc, "calc_base", None)
    if calc_base is not None:
        if not _is_real_cpunep(calc_base) or not (isinstance(f_path, str) and os.path.isfile(f_path)):
            return None
    return {
        "foundation_pot_path": f_path,
        "delta_pot_paths": delta_paths,
        "energy_offset_per_atom": float(getattr(calc, "energy_offset_per_atom", 0.0)),
    }


def _gpumd_supports_sum_mode(executable: str) -> bool:
    """Returns True if the gpumd binary supports additive multi-NEP sum mode via dump_observer sum."""
    cached = _GPUMD_SUM_CAPABILITY_CACHE.get(executable)
    if cached is not None:
        return cached
    try:
        with open(executable, "rb") as fh:
            data = fh.read()
        supported = (b"use the sum of potentials" in data) or (b"multiple_potentials_mode" in data)
    except OSError:
        supported = False
    _GPUMD_SUM_CAPABILITY_CACHE[executable] = supported
    return supported


def resolve_gpumd_sum_executable(config: Optional[Any] = None) -> Optional[str]:
    """Resolves a gpumd executable that supports additive Delta-NEP ('dump_observer sum')."""
    candidates: List[str] = []
    cfg_exec = getattr(config, "gpumd_executable", None) if config is not None else None
    if cfg_exec:
        candidates.append(str(cfg_exec))
    for env_key in ("HYDEPH_GPUMD_EXECUTABLE", "GPUMD_EXECUTABLE"):
        env_val = os.environ.get(env_key)
        if env_val:
            candidates.append(env_val)
    home_gpumd = os.path.expanduser("~/GPUMD/src/gpumd")
    if home_gpumd:
        candidates.append(home_gpumd)
    which_gpumd = shutil.which("gpumd")
    if which_gpumd:
        candidates.append(which_gpumd)

    seen: set[str] = set()
    for cand in candidates:
        resolved = os.path.abspath(os.path.expanduser(cand))
        if resolved in seen:
            continue
        seen.add(resolved)
        if os.path.isfile(resolved) and os.access(resolved, os.X_OK) and _gpumd_supports_sum_mode(resolved):
            return resolved
    return None


def _write_gpumd_model_xyz(
    path: str,
    atoms: Atoms,
    tracked_mask: np.ndarray,
    layer_ids: Optional[np.ndarray] = None,
) -> None:
    """Writes a GPUMD model.xyz with group=1 on tracked atoms and optional layer IDs in group method 1."""
    cell = np.asarray(atoms.get_cell(), dtype=float)
    lattice_str = " ".join(f"{v:.12g}" for v in cell.reshape(-1))
    pbc_str = " ".join("T" if flag else "F" for flag in atoms.get_pbc())
    symbols = atoms.get_chemical_symbols()
    pos = np.asarray(atoms.get_positions(), dtype=float)
    groups = np.asarray(tracked_mask, dtype=int)
    has_layers = layer_ids is not None and len(layer_ids) == len(atoms)
    n_grp_cols = 2 if has_layers else 1
    with open(path, "w", encoding="utf-8", newline="\n") as fh:
        fh.write(f"{len(atoms)}\n")
        fh.write(
            f'pbc="{pbc_str}" Lattice="{lattice_str}" '
            f"Properties=species:S:1:pos:R:3:group:I:{n_grp_cols}\n"
        )
        if has_layers:
            lines_out = [
                f"{sym} {x:.12f} {y:.12f} {z:.12f} {int(grp)} {int(lid)}\n"
                for sym, (x, y, z), grp, lid in zip(symbols, pos, groups, np.asarray(layer_ids, dtype=int))
            ]
        else:
            lines_out = [
                f"{sym} {x:.12f} {y:.12f} {z:.12f} {int(grp)}\n"
                for sym, (x, y, z), grp in zip(symbols, pos, groups)
            ]
        fh.writelines(lines_out)


def _parse_gpumd_tracked_xyz(xyz_path: str, n_tracked: int) -> Tuple[np.ndarray, np.ndarray]:
    """Parses positions (A) and velocities (A/fs) for tracked atoms from GPUMD dump_xyz output."""
    flat_vals: List[str] = []
    n_frames = 0
    with open(xyz_path, "r", encoding="utf-8") as fh:
        while True:
            n_line = fh.readline()
            if not n_line:
                break
            n_str = n_line.strip()
            if not n_str:
                continue
            n_atoms = int(n_str)
            if n_atoms != n_tracked:
                raise RuntimeError(
                    f"GPUMD tracked.xyz atom count mismatch: expected {n_tracked}, got {n_atoms}."
                )
            fh.readline()  # Header comment line
            for _ in range(n_tracked):
                parts = fh.readline().split()
                if len(parts) < 7:
                    raise RuntimeError(f"Malformed tracked.xyz row in {xyz_path}.")
                flat_vals.extend(parts[1:7])
            n_frames += 1
    if n_frames == 0:
        raise RuntimeError(f"No trajectory frames parsed from {xyz_path}.")
    arr = np.asarray(flat_vals, dtype=np.float64).reshape(n_frames, n_tracked, 6)
    return arr[:, :, :3].copy(), arr[:, :, 3:6].copy()


def _run_gpumd_anharmonic_trajectory(
    gpumd_bin: str,
    pot_base_path: str,
    pot_delta_path: str,
    at_start: Atoms,
    T: float,
    dt_fs: float,
    n_therm: int,
    n_steps: int,
    u_opt: np.ndarray,
    f_core: np.ndarray,
    r_ref: np.ndarray,
    seed: int,
    sample_interval: int = 2,
    layer_groups: Optional[List[np.ndarray]] = None,
    layer_com_axes: Optional[Tuple[int, ...]] = None,
    model_xyz_source: Optional[str] = None,
) -> Tuple[np.ndarray, np.ndarray, float]:
    """Runs one NVT->production MD trajectory natively on GPU using patched GPUMD sum mode."""
    from ase import units

    sub_mod = _lineshape_override("subprocess", subprocess)
    core_mask = np.linalg.norm(f_core, axis=1) > 1e-12
    uopt_mask = np.linalg.norm(u_opt, axis=1) > 1e-12
    tracked_mask = core_mask | uopt_mask
    tracked_idx = np.flatnonzero(tracked_mask)
    if len(tracked_idx) == 0:
        raise RuntimeError("No tracked core or optical-mode atoms for GPUMD trajectory.")

    core_local_mask = core_mask[tracked_idx]
    f_core_nz = np.asarray(f_core[tracked_idx][core_local_mask], dtype=float)
    r_ref_nz = np.asarray(r_ref[tracked_idx][core_local_mask], dtype=float)
    u_opt_tracked = np.asarray(u_opt[tracked_idx], dtype=float)

    t_safe = max(0.1, float(T))
    seed_pos = max(1, int(abs(seed)) % 2147483647)
    tau_therm = max(10.0, 100.0 / max(1e-6, float(dt_fs)))
    tau_prod = max(100.0, 2000.0 / max(1e-6, float(dt_fs)))

    layer_ids: Optional[np.ndarray] = None
    spring_run1: List[str] = []
    spring_run2: List[str] = []
    if layer_groups and layer_com_axes:
        layer_ids = np.zeros(len(at_start), dtype=int)
        masses = np.asarray(at_start.get_masses(), dtype=float)
        omega_com_fs = min(0.35 / max(1.0, float(dt_fs)), 0.220 / HBAR_EV_FS)
        ev_per_amu_a2_to_fs2 = 9.648533212331001e-3
        ax_set = set(int(a) for a in layer_com_axes)
        for lid, idx_arr in enumerate(layer_groups):
            idx_np = np.asarray(idx_arr, dtype=int)
            layer_ids[idx_np] = lid
            m_sheet = float(np.sum(masses[idx_np]))
            k_sheet = m_sheet * (omega_com_fs ** 2) / ev_per_amu_a2_to_fs2
            kx = k_sheet if 0 in ax_set else 0.0
            ky = k_sheet if 1 in ax_set else 0.0
            kz = k_sheet if 2 in ax_set else 0.0
            base_cmd = f"add_spring ghost_com 1 {lid} 0 0 0 decouple {kx:.6g} {ky:.6g} {kz:.6g} 0 0 0"
            spring_run1.append(base_cmd)
            spring_run2.append(f"{base_cmd} continue 0")

    run_lines = [
        f"potential {os.path.abspath(pot_base_path)}",
        f"potential {os.path.abspath(pot_delta_path)}",
        f"velocity {t_safe:.6g} seed {seed_pos}",
        f"time_step {float(dt_fs):.6g}",
    ]
    if n_therm > 0:
        n_therm_int = int(n_therm)
        run_lines.extend([
            f"ensemble nvt_lan {t_safe:.6g} {t_safe:.6g} {tau_therm:.6g}",
            "correct_velocity 100",
            f"dump_observer sum {n_therm_int} {n_therm_int} 0 0",
            *spring_run1,
            f"run {n_therm_int}",
            f"ensemble nvt_lan {t_safe:.6g} {t_safe:.6g} {tau_prod:.6g}",
            "correct_velocity 100",
        ])
        active_spring_run2 = spring_run2
    else:
        run_lines.append("ensemble nve")
        active_spring_run2 = spring_run1

    n_steps_int = int(n_steps)
    run_lines.extend([
        f"dump_observer sum {n_steps_int} {n_steps_int} 0 0",
        f"dump_thermo {int(sample_interval)}",
        f"dump_xyz {int(sample_interval)} tracked.xyz group 0 1 velocity",
        *active_spring_run2,
        f"run {n_steps_int}",
    ])

    traj_timeout_s = max(180.0, 0.2 * float(max(1, n_therm + n_steps)))
    last_err: Optional[str] = None
    for attempt in range(2):
        with tempfile.TemporaryDirectory(prefix="hydeph_gpumd_md_") as tmp_dir:
            dst_model = os.path.join(tmp_dir, "model.xyz")
            if model_xyz_source and os.path.isfile(model_xyz_source):
                shutil.copy2(model_xyz_source, dst_model)
            else:
                _write_gpumd_model_xyz(dst_model, at_start, tracked_mask, layer_ids=layer_ids)
            with open(os.path.join(tmp_dir, "run.in"), "w", encoding="utf-8", newline="\n") as fh:
                fh.write("\n".join(run_lines) + "\n")

            try:
                proc = sub_mod.run(
                    [gpumd_bin],
                    cwd=tmp_dir,
                    capture_output=True,
                    text=True,
                    timeout=traj_timeout_s,
                    check=False,
                )
            except subprocess.TimeoutExpired:
                last_err = f"GPUMD timed out after {traj_timeout_s:.0f} s (attempt {attempt + 1}/2)"
                logger.warning(f"    [!] {last_err}; retrying trajectory on GPU...")
                continue

            if proc.returncode != 0:
                err_tail = (proc.stderr or proc.stdout or "")[-600:]
                raise RuntimeError(
                    f"GPUMD exited with code {proc.returncode}: {err_tail.strip()}"
                )

            pos_frames, vel_frames = _parse_gpumd_tracked_xyz(
                os.path.join(tmp_dir, "tracked.xyz"), len(tracked_idx)
            )
            thermo_path = os.path.join(tmp_dir, "thermo.out")
            t_equil = float(T)
            if os.path.isfile(thermo_path):
                thermo = np.loadtxt(thermo_path)
                if thermo.size > 0:
                    t_equil = float(np.mean(thermo[:, 0] if thermo.ndim == 2 else thermo[0]))
            break
    else:
        raise RuntimeError(last_err or "GPUMD trajectory failed after retries.")

    vel_ase = vel_frames / float(units.fs)
    v_opt_series = np.einsum("fij,ij->f", vel_ase, u_opt_tracked)

    cell = np.asarray(at_start.get_cell(), dtype=float)
    pbc = np.asarray(at_start.get_pbc(), dtype=bool)
    diff = pos_frames[:, core_local_mask, :] - r_ref_nz[None, :, :]
    if np.any(pbc):
        inv_cell = np.linalg.inv(cell)
        frac = np.einsum("fni,ij->fnj", diff, inv_cell)
        for ax in range(3):
            if pbc[ax]:
                frac[:, :, ax] -= np.round(frac[:, :, ax])
        disp = np.einsum("fnj,jk->fnk", frac, cell)
    else:
        disp = diff
    du_series = -np.einsum("ni,fni->f", f_core_nz, disp) * 1000.0
    return np.asarray(du_series, dtype=float), np.asarray(v_opt_series, dtype=float), t_equil


class _PlanarOutOfPlaneConstraint:
    """Vectorized ASE constraint clamping atomic out-of-plane coordinates along `axis`."""

    def __init__(self, z_ref: np.ndarray, axis: int = 2):
        self.z_ref = np.asarray(z_ref, dtype=float).copy()
        self.axis = int(axis)

    def get_removed_dof(self, atoms: Atoms) -> int:
        return len(atoms)

    def adjust_positions(self, atoms: Atoms, newpositions: np.ndarray) -> None:
        newpositions[:, self.axis] = self.z_ref

    def adjust_forces(self, atoms: Atoms, forces: np.ndarray) -> None:
        forces[:, self.axis] = 0.0

    def adjust_momenta(self, atoms: Atoms, momenta: np.ndarray) -> None:
        momenta[:, self.axis] = 0.0

    def copy(self) -> "_PlanarOutOfPlaneConstraint":
        return _PlanarOutOfPlaneConstraint(self.z_ref, axis=self.axis)

    def todict(self) -> Dict[str, Any]:
        return {
            "name": "_PlanarOutOfPlaneConstraint",
            "kwargs": {"z_ref": self.z_ref.tolist(), "axis": self.axis},
        }


def _detect_stacked_layers(
    atoms: Atoms,
    min_gap_A: float = 2.2,
    max_thickness_A: float = 1.0,
    min_atoms_per_layer: int = 4,
) -> Tuple[List[np.ndarray], Optional[int]]:
    """Detects stacked 2D atomic sheets separated by van der Waals gaps along a periodic axis."""
    nat = len(atoms)
    if nat < 2 * min_atoms_per_layer or not np.all(atoms.pbc):
        return [], None

    cell = np.asarray(atoms.cell, dtype=float)
    if abs(np.linalg.det(cell)) < 1e-8:
        return [], None
    inv_cell = np.linalg.inv(cell)
    pos = np.asarray(atoms.positions, dtype=float)
    frac = (pos @ inv_cell) % 1.0

    for ax in (2, 0, 1):
        ax1, ax2 = (i for i in (0, 1, 2) if i != ax)
        normal = np.cross(cell[ax1], cell[ax2])
        n_norm = float(np.linalg.norm(normal))
        if n_norm < 1e-8:
            continue
        normal = normal / n_norm
        d_perp = abs(float(np.dot(cell[ax], normal)))
        if d_perp < 2.0 * min_gap_A:
            continue

        proj = frac[:, ax] * d_perp
        order = np.argsort(proj)
        sorted_p = proj[order]
        gaps = np.empty(nat, dtype=float)
        gaps[:-1] = np.diff(sorted_p)
        gaps[-1] = d_perp - sorted_p[-1] + sorted_p[0]

        split_idx = np.flatnonzero(gaps >= float(min_gap_A))
        if len(split_idx) < 2:
            continue

        layers: List[np.ndarray] = []
        ok = True
        for k in range(len(split_idx)):
            s0 = (int(split_idx[k]) + 1) % nat
            s1 = int(split_idx[(k + 1) % len(split_idx)])
            if s0 <= s1:
                cl_order = order[s0 : s1 + 1]
                cl_p = sorted_p[s0 : s1 + 1]
            else:
                cl_order = np.concatenate([order[s0:], order[: s1 + 1]])
                cl_p = np.concatenate([sorted_p[s0:], sorted_p[: s1 + 1] + d_perp])
            if len(cl_order) < min_atoms_per_layer or float(np.ptp(cl_p)) > float(max_thickness_A):
                ok = False
                break
            layers.append(np.asarray(cl_order, dtype=int))

        if ok and len(layers) >= 2 and sum(len(cl) for cl in layers) == nat:
            l0 = layers[0]
            l1 = layers[1]
            sub0 = l0[: min(64, len(l0))]
            d_intra_diff = pos[None, l0, :] - pos[sub0, None, :]
            d_intra_frac = d_intra_diff @ inv_cell
            d_intra_frac -= np.round(d_intra_frac)
            d_intra_mat = np.linalg.norm(d_intra_frac @ cell, axis=2)
            d_intra_pos = d_intra_mat[d_intra_mat > 1e-6]
            d_intra_min = float(np.min(d_intra_pos)) if len(d_intra_pos) > 0 else 0.0

            d_inter_diff = pos[None, l1, :] - pos[sub0, None, :]
            d_inter_frac = d_inter_diff @ inv_cell
            d_inter_frac -= np.round(d_inter_frac)
            d_inter_min = float(np.min(np.linalg.norm(d_inter_frac @ cell, axis=2)))
            if d_inter_min >= 2.8 and d_intra_min > 1e-6 and (d_inter_min / d_intra_min) >= 1.35:
                return layers, ax

    return [], None


class _LayerCOMConstraint:
    """Mass-weighted per-layer center-of-mass constraint preventing rigid sheet-on-sheet sliding."""

    def __init__(self, layers: List[np.ndarray], ref_coms: List[np.ndarray], axes: Tuple[int, ...] = (0, 1)):
        self.layers = [np.asarray(idx, dtype=int) for idx in layers]
        self.axes = tuple(int(a) for a in axes)
        self.ax_arr = np.asarray(self.axes, dtype=int)
        parsed_refs: List[np.ndarray] = []
        for c in ref_coms:
            arr = np.asarray(c, dtype=float)
            if len(arr) == 3 and len(self.ax_arr) < 3:
                parsed_refs.append(arr[self.ax_arr].copy())
            else:
                parsed_refs.append(arr[: len(self.ax_arr)].copy())
        self.ref_coms = parsed_refs

    def get_removed_dof(self, atoms: Atoms) -> int:
        return len(self.axes) * len(self.layers)

    def adjust_positions(self, atoms: Atoms, newpositions: np.ndarray) -> None:
        m = atoms.get_masses()
        for idx, c0 in zip(self.layers, self.ref_coms):
            w = m[idx][:, None]
            m_tot = float(np.sum(w))
            if m_tot <= 0.0:
                continue
            com = np.sum(newpositions[idx[:, None], self.ax_arr] * w, axis=0) / m_tot
            newpositions[idx[:, None], self.ax_arr] += c0 - com

    def adjust_forces(self, atoms: Atoms, forces: np.ndarray) -> None:
        m = atoms.get_masses()
        for idx in self.layers:
            w = m[idx][:, None]
            m_tot = float(np.sum(w))
            if m_tot <= 0.0:
                continue
            f_tot = np.sum(forces[idx[:, None], self.ax_arr], axis=0)
            forces[idx[:, None], self.ax_arr] -= (w / m_tot) * f_tot

    def adjust_momenta(self, atoms: Atoms, momenta: np.ndarray) -> None:
        m = atoms.get_masses()
        for idx in self.layers:
            m_tot = float(np.sum(m[idx]))
            if m_tot <= 0.0:
                continue
            v_cm = np.sum(momenta[idx[:, None], self.ax_arr], axis=0) / m_tot
            momenta[idx[:, None], self.ax_arr] -= m[idx][:, None] * v_cm

    def copy(self) -> "_LayerCOMConstraint":
        return _LayerCOMConstraint(self.layers, self.ref_coms, axes=self.axes)

    def todict(self) -> Dict[str, Any]:
        ref_full = []
        for rc in self.ref_coms:
            arr = np.zeros(3, dtype=float)
            arr[self.ax_arr] = rc
            ref_full.append(arr.tolist())
        return {
            "name": "_LayerCOMConstraint",
            "kwargs": {
                "layers": [cl.tolist() for cl in self.layers],
                "ref_coms": ref_full,
                "axes": list(self.axes),
            },
        }


def attach_layer_com_constraint(
    atoms: Atoms,
    axes: Optional[Tuple[int, ...]] = None,
    min_layers: int = 2,
) -> Optional[_LayerCOMConstraint]:
    """Attaches a per-layer mass-weighted COM constraint if ``atoms`` is a stacked 2D crystal."""
    if len(atoms) == 0:
        return None
    layers, stack_ax = _detect_stacked_layers(atoms)
    if len(layers) < min_layers or stack_ax is None:
        return None
    eff_axes = tuple(int(a) for a in axes) if axes is not None else tuple(i for i in (0, 1, 2) if i != stack_ax)
    masses_c = atoms.get_masses()
    ref_coms = [
        np.sum(atoms.positions[idx] * masses_c[idx][:, None], axis=0) / max(1e-12, float(np.sum(masses_c[idx])))
        for idx in layers
    ]
    constraint = _LayerCOMConstraint(layers, ref_coms, axes=eff_axes)
    existing = list(getattr(atoms, "constraints", []) or [])
    existing.append(constraint)
    atoms.set_constraint(existing[0] if len(existing) == 1 else existing)
    return constraint


def _run_single_anharmonic_trajectory(
    at_start: Atoms,
    T: float,
    dt_fs: float,
    n_therm: int,
    n_steps: int,
    u_opt: np.ndarray,
    dr_fc: np.ndarray,
    calc_gs: Any,
    calc_es: Optional[Any],
    paired_calc: Optional[Any],
    seed: Optional[int] = None,
    show_progress: bool = True,
    desc_str: str = "Anharmonic MD",
    f_core: Optional[np.ndarray] = None,
    r_ref: Optional[np.ndarray] = None,
    planar_2d: bool = False,
    layer_com_axes: Optional[Tuple[int, ...]] = None,
) -> Tuple[np.ndarray, np.ndarray, float]:
    """Runs NVT Langevin thermalization followed by NVE VelocityVerlet or gentle NVT production."""
    from ase import units
    from ase.md.langevin import Langevin
    from ase.md.verlet import VelocityVerlet
    from ase.md.velocitydistribution import Stationary, ZeroRotation

    has_paired = calc_es is not None
    use_core_force_gap = f_core is not None and r_ref is not None and len(f_core) == len(at_start)
    core_idx = np.flatnonzero(np.linalg.norm(f_core, axis=1) > 1e-12) if use_core_force_gap else np.array([], dtype=int)
    use_core_force_gap = use_core_force_gap and len(core_idx) > 0
    f_core_nz = np.asarray(f_core[core_idx], dtype=float) if use_core_force_gap else None
    r_ref_nz = np.asarray(r_ref[core_idx], dtype=float) if use_core_force_gap else None

    at = at_start.copy()
    if planar_2d and len(at) > 0:
        from .system_profile import _detect_vacuum_axes

        vac = _detect_vacuum_axes(at)
        vac_axes = [ax for ax, flag in enumerate(vac) if flag]
        plane_ax = vac_axes[0] if len(vac_axes) == 1 else 2
        at.set_constraint(_PlanarOutOfPlaneConstraint(at.positions[:, plane_ax], axis=plane_ax))
    if layer_com_axes and len(at) > 0:
        attach_layer_com_constraint(at, axes=tuple(layer_com_axes))
    at.calc = calc_es if has_paired else calc_gs
    at_disp = None
    if not has_paired and not use_core_force_gap:
        at_disp = at_start.copy()
        at_disp.calc = calc_gs

    rng = np.random.default_rng(seed) if seed is not None else np.random.default_rng()

    def _zero_com_and_rotation() -> None:
        if len(at) > 1:
            try:
                Stationary(at, preserve_temperature=True)
            except RuntimeError:
                Stationary(at, preserve_temperature=False)
        elif len(at) == 1:
            at.set_momenta(np.zeros_like(at.get_momenta()))
        if len(at) > 2 and not np.any(at.pbc):
            try:
                ZeroRotation(at, preserve_temperature=True)
            except RuntimeError:
                ZeroRotation(at, preserve_temperature=False)

    t_equil_nvt = float(T)
    if n_therm > 0:
        try:
            from ase.md.velocitydistribution import thermalize_momenta

            thermalize_momenta(at, temperature_K=T, rng=rng)
        except (ImportError, TypeError):
            from ase.md.velocitydistribution import MaxwellBoltzmannDistribution

            MaxwellBoltzmannDistribution(at, temperature_K=T, rng=rng)
        _zero_com_and_rotation()
        dyn_therm = Langevin(
            at,
            dt_fs * units.fs,
            temperature_K=T,
            friction=0.01 / units.fs,
            fixcm=False,
            rng=rng,
            logfile=None,
        )
        t_therm_samples: List[float] = []
        dyn_therm.attach(
            lambda: t_therm_samples.append(float(at.get_temperature())),
            interval=max(1, n_therm // 10),
        )
        dyn_therm.run(n_therm)
        if t_therm_samples:
            t_equil_nvt = float(np.mean(t_therm_samples[-5:]))

    _zero_com_and_rotation()
    if n_therm > 0 and use_core_force_gap:
        dyn = Langevin(
            at,
            dt_fs * units.fs,
            temperature_K=T,
            friction=0.0005 / units.fs,
            fixcm=False,
            rng=rng,
            logfile=None,
        )
    else:
        dyn = VelocityVerlet(at, dt_fs * units.fs, logfile=None)

    du_list: List[float] = []
    v_opt_list: List[float] = []
    t_nve_list: List[float] = []

    def step_observer() -> None:
        v = at.get_velocities()
        v_opt_list.append(float(np.sum(v * u_opt)))
        t_nve_list.append(float(at.get_temperature()))

        if use_core_force_gap:
            disp = mic_displacement(at.positions[core_idx], r_ref_nz, at.cell)
            du = float(-np.sum(f_core_nz * disp) * 1000.0)
        elif has_paired:
            if paired_calc is not None:
                du = float(paired_calc.get_energy_gap(at) * 1000.0)
            else:
                ue = at.get_potential_energy()
                at_gs_eval = at.copy()
                at_gs_eval.calc = calc_gs
                ug = at_gs_eval.get_potential_energy()
                du = float((ue - ug) * 1000.0)
        else:
            ug = at.get_potential_energy()
            at_disp.positions = at.positions + dr_fc
            at_disp.cell = at.cell
            ue = at_disp.get_potential_energy()
            du = float((ue - ug) * 1000.0)
        du_list.append(du)

    dyn.attach(step_observer, interval=2)
    if show_progress:
        pbar = tqdm(total=n_steps, desc=desc_str, unit="step", leave=False)
        step_chunk = 50
        steps_done = 0
        while steps_done < n_steps:
            this_chunk = min(step_chunk, n_steps - steps_done)
            dyn.run(this_chunk)
            steps_done += this_chunk
            pbar.update(this_chunk)
        pbar.close()
    else:
        dyn.run(n_steps)

    t_equil = float(np.mean(t_nve_list)) if t_nve_list else t_equil_nvt
    return np.array(du_list, dtype=float), np.array(v_opt_list, dtype=float), t_equil


def _run_anharmonic_window_worker(
    task_args: Tuple[Any, ...]
) -> Tuple[np.ndarray, np.ndarray, float]:
    """Worker entry point executing one trajectory using cached worker calculators and shared static inputs."""
    run_traj_fn = _lineshape_override("_run_single_anharmonic_trajectory", _run_single_anharmonic_trajectory)
    if len(task_args) == 2:
        T, seed = task_args
        static = _ANHARM_WORKER_STATE["static"]
        at_start = static["at_start"]
        dt_fs = static["dt_fs"]
        n_therm = static["n_therm"]
        n_steps = static["n_steps"]
        u_opt = static["u_opt"]
        dr_fc = static["dr_fc"]
        f_core = static["f_core"]
        r_ref = static["r_ref"]
        planar_2d = static["planar_2d"]
        layer_com_axes = static["layer_com_axes"]
    else:
        layer_com_axes = None
        if len(task_args) == 12:
            at_start, T, dt_fs, n_therm, n_steps, u_opt, dr_fc, seed, f_core, r_ref, planar_2d, layer_com_axes = task_args
        elif len(task_args) == 11:
            at_start, T, dt_fs, n_therm, n_steps, u_opt, dr_fc, seed, f_core, r_ref, planar_2d = task_args
        elif len(task_args) == 10:
            at_start, T, dt_fs, n_therm, n_steps, u_opt, dr_fc, seed, f_core, r_ref = task_args
            planar_2d = False
        else:
            at_start, T, dt_fs, n_therm, n_steps, u_opt, dr_fc, seed = task_args
            f_core, r_ref, planar_2d = None, None, False
    return run_traj_fn(
        at_start=at_start,
        T=T,
        dt_fs=dt_fs,
        n_therm=n_therm,
        n_steps=n_steps,
        u_opt=u_opt,
        dr_fc=dr_fc,
        calc_gs=_ANHARM_WORKER_STATE["calc_gs"],
        calc_es=_ANHARM_WORKER_STATE.get("calc_es"),
        paired_calc=_ANHARM_WORKER_STATE.get("paired_calc"),
        seed=seed,
        show_progress=False,
        f_core=f_core,
        r_ref=r_ref,
        planar_2d=bool(planar_2d),
        layer_com_axes=layer_com_axes,
    )


def run_anharmonic_sampling(
    engine: Any,
    at_gs: Atoms,
    at_es: Atoms,
    hw_grid: np.ndarray,
    s_cont: np.ndarray,
    total_S: Optional[float] = None,
    e_min: Optional[float] = None,
    e_max: Optional[float] = None,
    n_pts: int = 1500,
    f_es_mode: Optional[np.ndarray] = None,
    hw_min_phonon: Optional[float] = None,
    hw_max_phonon: Optional[float] = None,
) -> Dict[float, Dict[str, Any]]:
    """Runs finite-temperature MD across configured temperatures to compute anharmonic lineshapes."""
    config = engine.config
    logger.info("\n[-] Running Finite-Temperature Anharmonic Molecular Dynamics Sampling...")
    dr_fc = mic_displacement(at_es.positions, at_gs.positions, at_gs.cell)
    m = at_gs.get_masses()
    dt_fs = config.anharmonic_dt_fs
    n_steps = config.anharmonic_md_steps
    trapz_fn = np.trapezoid if hasattr(np, "trapezoid") else np.trapz
    q_lineshape_fn = _lineshape_override("compute_quantum_lineshape", compute_quantum_lineshape)
    run_traj_fn = _lineshape_override("_run_single_anharmonic_trajectory", _run_single_anharmonic_trajectory)
    run_gpumd_fn = _lineshape_override("_run_gpumd_anharmonic_trajectory", _run_gpumd_anharmonic_trajectory)

    if total_S is None:
        dhw = hw_grid[1] - hw_grid[0] if len(hw_grid) > 1 else 1.0
        total_S = float(np.sum(s_cont * dhw) / 1000.0)

    regime_opt = config.anharmonic_coupling_regime.lower()
    is_cumulant = regime_opt in ("cumulant", "auto")
    is_quantum = regime_opt in ("quantum", "legacy_quantum")
    is_semiclassical = regime_opt in ("semiclassical", "legacy_semiclassical", "marcus")

    if is_quantum or is_semiclassical:
        logger.warning(
            f"[!] Anharmonic coupling regime '{regime_opt}' is a legacy method. "
            f"The energy-gap cumulant ('cumulant' or 'auto') is the standard physical method."
        )

    norm_dr = np.sqrt(np.sum(m[:, None] * (dr_fc ** 2)))
    if norm_dr > 1e-8:
        u_opt = (m[:, None] * dr_fc) / norm_dr
    else:
        u_opt = np.ones_like(dr_fc) / np.sqrt(len(dr_fc) * 3)

    active_mask = (s_cont > 0.01 * np.max(s_cont)) if (len(s_cont) > 0 and np.max(s_cont) > 0) else np.ones(len(hw_grid), dtype=bool)
    if np.any(active_mask) and trapz_fn(s_cont[active_mask], hw_grid[active_mask]) > 1e-8:
        omega_0 = float(
            trapz_fn(hw_grid[active_mask] * s_cont[active_mask], hw_grid[active_mask])
            / trapz_fn(s_cont[active_mask], hw_grid[active_mask])
        )
    else:
        omega_0 = 35.0

    eg_base, a_quant_0K = q_lineshape_fn(
        hw_grid,
        s_cont,
        temp_k=0.01,
        dephasing_gamma_meV=1.0,
        e_min_meV=e_min,
        e_max_meV=e_max,
        n_e=n_pts,
    )
    dE = eg_base[1] - eg_base[0] if len(eg_base) > 1 else 1.0
    w_rad_fs = (hw_grid / 1000.0) / HBAR_EV_FS

    calc_es_opt = getattr(engine, "calc_es", None)
    paired_calc = getattr(engine, "paired_calc", None)
    md_surface = str(getattr(config, "anharmonic_md_surface", "auto")).lower()
    is_embedded_cell = bool(at_gs.info.get("is_embedded", False))
    if md_surface == "auto":
        md_surface = "gs" if is_embedded_cell else "es"
    has_paired = (calc_es_opt is not None) and (md_surface != "gs")
    use_embedded_core_force = (
        is_embedded_cell
        and f_es_mode is not None
        and len(f_es_mode) == len(at_gs)
        and bool(np.any(np.abs(f_es_mode) > 1e-12))
    )
    f_core_pass = np.asarray(f_es_mode, dtype=float) if use_embedded_core_force else None
    r_ref_pass = np.asarray(at_gs.positions, dtype=float).copy() if use_embedded_core_force else None

    if use_embedded_core_force:
        n_active_core = int(np.count_nonzero(np.linalg.norm(f_core_pass, axis=1) > 1e-12))
        pot_label = "V_ES(R)" if has_paired else "V_GS(R)"
        logger.info(
            f"    [+] Embedded anharmonic Delta U(t) localized to {n_active_core} core atoms via F_core ({pot_label}), "
            f"suppressing bulk Delta-NEP quadratic noise."
        )
    elif has_paired:
        if paired_calc is None:
            from .calculator import PairedDefectCalculator

            paired_calc = PairedDefectCalculator(engine.calc, calc_es_opt)
        logger.info("    [+] Anharmonic emission Delta U(t) driven by physical paired model: trajectories run on V_ES(R), Delta U = V_ES(R) - V_GS(R)")
    else:
        logger.info("    [i] Ground-state MD sampling: Delta U(t) driven on V_GS(R) trajectory")

    anharmonic_dict: Dict[float, Dict[str, Any]] = {}
    n_trajectories = max(1, int(getattr(config, "anharmonic_n_trajectories", 16)))

    at_es_eq = at_es.copy()
    at_gs_eq = at_gs.copy()
    if has_paired and len(at_es_eq) > 0:
        at_es_eq.calc = calc_es_opt
        try:
            f_es_init = float(np.abs(at_es_eq.get_forces()).max())
            if f_es_init > 0.02:
                from ase.optimize import BFGS, LBFGS

                logger.info(f"    [-] Relaxing excited-state MD starting geometry (initial max |F| = {f_es_init:.4f} eV/A)...")
                opt_es = LBFGS(at_es_eq, logfile=None) if len(at_es_eq) > 400 else BFGS(at_es_eq, logfile=None)
                opt_es.run(fmax=0.01, steps=40)
                f_es_after = float(np.abs(at_es_eq.get_forces()).max())
                logger.info(f"    [+] Pre-MD ES geometry relaxed: max |F| = {f_es_after:.4f} eV/A")
        except Exception as exc:
            logger.warning(f"    [!] Pre-MD ES relaxation skipped ({exc}).")
    elif not has_paired and len(at_gs_eq) > 0:
        at_gs_eq.calc = engine.calc
        try:
            f_gs_init = float(np.abs(at_gs_eq.get_forces()).max())
            if f_gs_init > 0.02:
                from ase.optimize import BFGS, LBFGS

                opt_gs = LBFGS(at_gs_eq, logfile=None) if len(at_gs_eq) > 400 else BFGS(at_gs_eq, logfile=None)
                opt_gs.run(fmax=0.01, steps=40)
        except Exception:
            pass

    n_therm = getattr(config, "anharmonic_thermalization_steps", 400)
    planar_2d = bool(getattr(config, "anharmonic_planar_md", False))
    if planar_2d:
        logger.info(
            "    [+] Planar 2D MD constraint enabled (anharmonic_planar_md=True): "
            "clamping out-of-plane z-motion to suppress unsupported ZA thermal rippling."
        )
    at_start_bare = (at_es_eq if has_paired else at_gs_eq).copy()
    at_start_bare.calc = None

    stacked_layers: List[np.ndarray] = []
    layer_com_axes: Optional[Tuple[int, ...]] = None
    lcom_cfg = getattr(config, "anharmonic_layer_com_constraint", "auto")
    lcom_str = "xy" if lcom_cfg is True else ("none" if lcom_cfg is False else str(lcom_cfg).strip().lower())
    if lcom_str in ("auto", "xy", "xyz"):
        stacked_layers, stack_ax = _detect_stacked_layers(at_start_bare)
        if len(stacked_layers) >= 2 and stack_ax is not None:
            layer_com_axes = (0, 1, 2) if lcom_str == "xyz" else tuple(i for i in (0, 1, 2) if i != stack_ax)
            logger.info(
                f"    [+] Layered crystal per-layer COM constraint active ({len(stacked_layers)} sheets, "
                f"axes={layer_com_axes}): preventing interlayer sliding while keeping internal vibrations free."
            )

    use_parallel = bool(getattr(config, "parallel_hessian", True)) and n_trajectories > 1
    gs_spec = _extract_hybrid_calc_spec(engine.calc)
    es_spec = _extract_hybrid_calc_spec(calc_es_opt) if has_paired else None
    active_spec = es_spec if has_paired else gs_spec
    can_parallel = use_parallel and gs_spec is not None and (not has_paired or es_spec is not None)

    md_backend = str(getattr(config, "anharmonic_md_backend", "auto")).strip().lower()
    gpumd_bin = resolve_gpumd_sum_executable(config) if md_backend in ("auto", "gpumd") else None
    can_gpumd = (
        gpumd_bin is not None
        and f_core_pass is not None
        and r_ref_pass is not None
        and not planar_2d
        and active_spec is not None
        and bool(active_spec.get("foundation_pot_path"))
        and len(active_spec.get("delta_pot_paths") or []) == 1
    )
    if md_backend == "gpumd" and not can_gpumd:
        raise RuntimeError(
            "anharmonic_md_backend='gpumd' requested, but requirements are not met "
            "(requires patched gpumd with dump_observer sum, single-delta HybridDefectCalculator "
            "with NEP foundation, core-force gap mode, and no planar 2D ASE constraint)."
        )

    md_results_by_T: Dict[float, Tuple[List[np.ndarray], List[np.ndarray], float, float]] = {}
    gpumd_succeeded = False
    if can_gpumd:
        pot_base_path = str(active_spec["foundation_pot_path"])
        pot_delta_path = str(active_spec["delta_pot_paths"][0])
        layer_desc = (
            f" + {len(stacked_layers)}-layer COM ghost_com springs (axes={layer_com_axes})"
            if (stacked_layers and layer_com_axes)
            else ""
        )
        logger.info(
            f"    [+] Using GPU GPUMD additive Delta-NEP backend ({gpumd_bin}{layer_desc}) for "
            f"{len(config.temperatures) * n_trajectories} trajectories "
            f"({len(config.temperatures)} temperatures x {n_trajectories})."
        )
        core_mask_gpumd = (np.linalg.norm(f_core_pass, axis=1) > 1e-12) | (np.linalg.norm(u_opt, axis=1) > 1e-12)
        layer_ids_gpumd: Optional[np.ndarray] = None
        if stacked_layers and layer_com_axes:
            layer_ids_gpumd = np.zeros(len(at_start_bare), dtype=int)
            for lid, idx_arr in enumerate(stacked_layers):
                layer_ids_gpumd[np.asarray(idx_arr, dtype=int)] = lid
        try:
            with tempfile.TemporaryDirectory(prefix="hydeph_gpumd_tpl_") as tpl_dir:
                tpl_model_xyz = os.path.join(tpl_dir, "model.xyz")
                _write_gpumd_model_xyz(
                    tpl_model_xyz,
                    at_start_bare,
                    core_mask_gpumd,
                    layer_ids=layer_ids_gpumd,
                )
                for T in config.temperatures:
                    t_md0 = time.time()
                    du_series_list: List[np.ndarray] = []
                    v_opt_series_list: List[np.ndarray] = []
                    t_eq_list: List[float] = []
                    for traj_idx in range(n_trajectories):
                        extra_gpumd = {"model_xyz_source": tpl_model_xyz} if run_gpumd_fn is _run_gpumd_anharmonic_trajectory else {}
                        du_arr, v_opt_arr, t_eq = run_gpumd_fn(
                            gpumd_bin=gpumd_bin,
                            pot_base_path=pot_base_path,
                            pot_delta_path=pot_delta_path,
                            at_start=at_start_bare,
                            T=float(T),
                            dt_fs=dt_fs,
                            n_therm=n_therm,
                            n_steps=n_steps,
                            u_opt=u_opt,
                            f_core=f_core_pass,
                            r_ref=r_ref_pass,
                            seed=int(round(T * 100.0)) * 1000 + traj_idx + 1,
                            layer_groups=stacked_layers if layer_com_axes else None,
                            layer_com_axes=layer_com_axes,
                            **extra_gpumd,
                        )
                        du_series_list.append(du_arr)
                        v_opt_series_list.append(v_opt_arr)
                        t_eq_list.append(t_eq)
                    t_elapsed = time.time() - t_md0
                    t_equil_val = float(np.mean(t_eq_list)) if t_eq_list else float(T)
                    md_results_by_T[T] = (du_series_list, v_opt_series_list, t_equil_val, t_elapsed)
                    logger.info(
                        f"    [MD T = {T:g} K] GPU GPUMD completed {n_trajectories} trajectories "
                        f"in {t_elapsed:.1f} s (T_equil = {t_equil_val:.1f} K)"
                    )
            gpumd_succeeded = True
        except Exception as exc:
            if md_backend == "gpumd":
                raise
            logger.warning(
                f"    [!] GPU GPUMD anharmonic MD failed ({exc}); falling back to CPU CPUNEP backend."
            )
            md_results_by_T.clear()

    executor = None
    total_md_tasks = len(config.temperatures) * n_trajectories
    if not gpumd_succeeded and can_parallel:
        max_cfg = getattr(config, "parallel_hessian_workers", None) or os.cpu_count() or 4
        n_workers = max(1, min(int(max_cfg), total_md_tasks, os.cpu_count() or 1))
        if n_workers > 1:
            worker_spec = {
                "gs": gs_spec,
                "es": es_spec,
                "static": {
                    "at_start": at_start_bare,
                    "dt_fs": dt_fs,
                    "n_therm": n_therm,
                    "n_steps": n_steps,
                    "u_opt": u_opt,
                    "dr_fc": dr_fc,
                    "f_core": f_core_pass,
                    "r_ref": r_ref_pass,
                    "planar_2d": planar_2d,
                    "layer_com_axes": layer_com_axes,
                },
            }
            executor = ProcessPoolExecutor(
                max_workers=n_workers,
                mp_context=multiprocessing.get_context("spawn"),
                initializer=_init_anharmonic_worker,
                initargs=(worker_spec,),
            )
            logger.info(
                f"    [+] Using {n_workers} parallel single-threaded MD workers across "
                f"{total_md_tasks} total trajectories ({len(config.temperatures)} temperatures x {n_trajectories})."
            )

    try:
        if gpumd_succeeded:
            pass
        elif executor is not None:
            t_md_all0 = time.time()
            for T in config.temperatures:
                logger.info(
                    f"    [MD T = {T:g} K] Queuing NVT ({n_therm} steps) -> NVE ({n_steps} steps, {n_trajectories} trajectories)..."
                )
            all_tasks = [
                (float(T), int(round(T * 100.0)) * 1000 + traj_idx)
                for T in config.temperatures
                for traj_idx in range(n_trajectories)
            ]
            all_traj_results = list(executor.map(_run_anharmonic_window_worker, all_tasks))
            per_t_elapsed = (time.time() - t_md_all0) / max(1, len(config.temperatures))
            for t_idx, T in enumerate(config.temperatures):
                sl = all_traj_results[t_idx * n_trajectories : (t_idx + 1) * n_trajectories]
                t_equil_val = float(np.mean([r[2] for r in sl])) if sl else float(T)
                md_results_by_T[T] = (
                    [r[0] for r in sl],
                    [r[1] for r in sl],
                    t_equil_val,
                    per_t_elapsed,
                )
        else:
            for T in config.temperatures:
                t_md0 = time.time()
                logger.info(
                    f"    [MD T = {T:g} K] Running NVT ({n_therm} steps) -> NVE ({n_steps} steps, {n_trajectories} trajectories)..."
                )
                traj_results = [
                    run_traj_fn(
                        at_start=at_start_bare,
                        T=float(T),
                        dt_fs=dt_fs,
                        n_therm=n_therm,
                        n_steps=n_steps,
                        u_opt=u_opt,
                        dr_fc=dr_fc,
                        calc_gs=engine.calc,
                        calc_es=calc_es_opt if has_paired else None,
                        paired_calc=paired_calc if has_paired else None,
                        seed=int(round(T * 100.0)) * 1000 + traj_idx,
                        show_progress=True,
                        desc_str=(
                            f"Anharmonic MD ({T:g} K)"
                            if n_trajectories == 1
                            else f"Anharmonic MD ({T:g} K traj {traj_idx+1}/{n_trajectories})"
                        ),
                        f_core=f_core_pass,
                        r_ref=r_ref_pass,
                        planar_2d=planar_2d,
                        layer_com_axes=layer_com_axes,
                    )
                    for traj_idx in range(n_trajectories)
                ]
                t_equil_val = float(np.mean([r[2] for r in traj_results])) if traj_results else float(T)
                md_elapsed_s = time.time() - t_md0
                md_results_by_T[T] = (
                    [r[0] for r in traj_results],
                    [r[1] for r in traj_results],
                    t_equil_val,
                    md_elapsed_s,
                )
    finally:
        if executor is not None:
            executor.shutdown(wait=True)

    uses_gentle_nvt = bool(n_therm > 0 and f_core_pass is not None and not gpumd_succeeded)
    strategy_name = "NVT_thermalization_to_gentle_NVT_production" if uses_gentle_nvt else "NVT_thermalization_to_NVE_production"
    prod_label = "NVT->NVT" if uses_gentle_nvt else "NVT->NVE"

    for T in config.temperatures:
        t_post0 = time.time()
        all_du_series, all_v_opt_series, t_equil, md_elapsed_s = md_results_by_T[T]

        all_du_fluc = []
        for du_arr in all_du_series:
            if len(du_arr) > 10:
                from scipy.signal import detrend

                du_fl = detrend(du_arr)
                mad = np.median(np.abs(du_fl - np.median(du_fl)))
                valid = np.abs(du_fl) < 4.0 * max(mad, 10.0)
                all_du_fluc.append(du_fl[valid] if np.sum(valid) > 10 else du_fl)
            elif len(du_arr) > 1:
                all_du_fluc.append(du_arr - np.mean(du_arr))
            else:
                all_du_fluc.append(du_arr)
        sigma_du = float(np.std(np.concatenate(all_du_fluc))) if all_du_fluc else 0.0
        dt_vacf = 2.0 * dt_fs

        acf_v_list = []
        for v_opt_arr in all_v_opt_series:
            n_v = len(v_opt_arr)
            n_half = max(1, n_v // 2)
            acf_full = correlate(v_opt_arr, v_opt_arr, mode="full")[n_v - 1 : n_v - 1 + n_half]
            vacf_sub = acf_full / np.arange(n_v, n_v - n_half, -1, dtype=float)
            vacf_sub /= (vacf_sub[0] + 1e-12)
            acf_v_list.append(vacf_sub)

        vacf = np.mean(acf_v_list, axis=0) if acf_v_list else np.zeros(1)
        t_vacf = np.arange(len(vacf), dtype=float) * dt_vacf
        gamma_acf = float(getattr(config, "anharmonic_acf_damping_meV", 2.0))
        gamma_acf_fs = (gamma_acf / 1000.0) / HBAR_EV_FS
        acf_window_v = np.exp(-0.5 * (gamma_acf_fs * t_vacf) ** 2)
        denom = t_vacf[-1] if len(t_vacf) > 1 and t_vacf[-1] > 0 else 1.0
        hann = (
            0.5 * (1.0 + np.cos(np.pi * t_vacf / denom))
            if len(acf_window_v) > 0 and float(acf_window_v[-1]) >= 0.05
            else 1.0
        )

        weights_t = vacf * acf_window_v * hann * dt_vacf
        if len(weights_t) > 1:
            weights_t[0] *= 0.5
            weights_t[-1] *= 0.5
        vdos = np.maximum(0.0, weights_t @ np.cos(np.outer(t_vacf, w_rad_fs)))
        if np.max(vdos) > 0:
            vdos /= np.max(vdos)

        if is_cumulant:
            acf_du_list = []
            for du_arr in all_du_series:
                if len(du_arr) > 10:
                    from scipy.signal import detrend

                    du_demean = detrend(du_arr)
                else:
                    du_demean = du_arr - np.mean(du_arr)
                n_du = len(du_demean)
                n_half_du = max(1, n_du // 2)
                acf_full = correlate(du_demean, du_demean, mode="full")[n_du - 1 : n_du - 1 + n_half_du]
                acf_norm = acf_full / np.arange(n_du, n_du - n_half_du, -1, dtype=float)
                acf_du_list.append(acf_norm)

            acf_du = np.mean(acf_du_list, axis=0) if acf_du_list else np.zeros(1)
            t_du = np.arange(len(acf_du), dtype=float) * dt_vacf

            use_var_acf = (
                is_embedded_cell
                and getattr(config, "phonon_smearing_meV", None) is None
                and abs(gamma_acf - 2.0) < 1e-6
                and len(hw_grid) > 1
            )
            denom_du = t_du[-1] if len(t_du) > 1 and t_du[-1] > 0 else 1.0
            if use_var_acf:
                bw_ref = (
                    float(hw_max_phonon)
                    if (hw_max_phonon is not None and float(hw_max_phonon) > 10.0)
                    else float(hw_grid[-1])
                )
                bw_scale = bw_ref / 120.0
                gamma_lo = float(np.clip(4.2 * bw_scale, 2.0, 6.5))
                gamma_hi = float(np.clip(2.0 * bw_scale, 1.0, 3.2))
                gamma_hw = gamma_lo - (gamma_lo - gamma_hi) * np.minimum(1.0, hw_grid / max(1e-6, bw_ref))
            else:
                gamma_hw = np.full_like(hw_grid, gamma_acf, dtype=float)
            gamma_fs_mat = (np.asarray(gamma_hw, dtype=float)[None, :] / 1000.0) / HBAR_EV_FS
            acf_window_mat = np.exp(-0.5 * (gamma_fs_mat * t_du[:, None]) ** 2)
            hann_du = (
                0.5 * (1.0 + np.cos(np.pi * t_du / denom_du))[:, None]
                if len(acf_window_mat) > 0 and float(np.max(acf_window_mat[-1, :])) >= 0.05
                else 1.0
            )
            weights_mat = acf_du[:, None] * acf_window_mat * hann_du * dt_vacf
            if len(weights_mat) > 1:
                weights_mat[0, :] *= 0.5
                weights_mat[-1, :] *= 0.5
            j_cl = np.maximum(0.0, np.sum(weights_mat * np.cos(np.outer(t_du, w_rad_fs)), axis=0))

            HBAR_MEV_FS = HBAR_EV_FS * 1000.0
            kbt_eff = max(1e-4, KB_MEV_K * t_equil)

            if hw_min_phonon is not None and float(hw_min_phonon) > 1.0:
                hw_cutoff = max(3.0, min(0.58 * float(hw_min_phonon), 0.22 * omega_0))
            else:
                hw_cutoff = max(3.0, min(5.2, 0.11 * omega_0))
            filter_acoustic = 1.0 - np.exp(-((hw_grid / hw_cutoff) ** 4))

            s_md_meV = (2.0 / (np.pi * HBAR_MEV_FS)) * (j_cl / (2.0 * kbt_eff * hw_grid)) * filter_acoustic
            s_md = s_md_meV * 1000.0

            s_anh = s_md
            int_s_anh = float(trapz_fn(s_anh / 1000.0, hw_grid))

            if T < 5.0 or int_s_anh < 1e-4:
                logger.info(f"    [i] T = {T:g} K: classical thermal fluctuations frozen; using harmonic spectral density.")
                s_anh = s_cont
                int_s_anh = float(trapz_fn(s_anh / 1000.0, hw_grid))

            user_gamma = config.dephasing_gamma_meV
            base_gamma = 1.0 if user_gamma is None else float(user_gamma)
            coeff = getattr(config, "dephasing_temperature_coefficient", 0.0)
            gamma = base_gamma + coeff * (T ** 2)

            eg_out, a_anh = q_lineshape_fn(
                hw_grid,
                s_anh,
                temp_k=T,
                dephasing_gamma_meV=gamma,
                time_window_tau_fs=config.time_window_tau_fs,
                e_min_meV=e_min,
                e_max_meV=e_max,
                n_e=n_pts,
            )
            regime_tag = f"Energy-Gap Cumulant ({prod_label}, T_equil={t_equil:.1f} K, sigma_DeltaU={sigma_du:.1f} meV, S_anh={int_s_anh:.3f})"
            alpha_soft = 1.0
            omega_T = omega_0
        elif is_quantum:
            mask_active = (hw_grid >= max(10.0, 0.4 * omega_0)) & (hw_grid <= min(float(hw_grid[-1]), 1.8 * omega_0))
            if np.sum(vdos[mask_active]) > 1e-4:
                omega_T = float(trapz_fn(hw_grid[mask_active] * vdos[mask_active], hw_grid[mask_active]) / trapz_fn(vdos[mask_active], hw_grid[mask_active]))
                alpha_soft = float(np.clip(omega_T / omega_0, 0.80, 1.20))
            else:
                omega_T = omega_0
                alpha_soft = 1.0

            hw_shifted = hw_grid / alpha_soft
            s_anh = np.interp(hw_shifted, hw_grid, s_cont, left=0.0, right=0.0) / alpha_soft

            user_gamma = config.dephasing_gamma_meV
            gamma_base = 1.0 if user_gamma is None else float(user_gamma)
            delta_gamma_anh = 0.3 * np.sqrt(max(1.0, T) / 10.0)
            gamma_total = gamma_base + delta_gamma_anh

            eg_out, a_anh = q_lineshape_fn(
                hw_grid,
                s_anh,
                temp_k=T,
                dephasing_gamma_meV=gamma_total,
                e_min_meV=e_min,
                e_max_meV=e_max,
                n_e=n_pts,
            )
            regime_tag = f"Quantum GenFn (alpha_soft={alpha_soft:.3f}, gamma={gamma_total:.2f} meV)"
        else:
            erel_est = abs(eg_base[np.argmax(a_quant_0K)])
            sig_scale = np.sqrt(2.0 * max(1.0, KB_MEV_K * T) * max(50.0, erel_est))
            sigma_du = min(max(sigma_du, 1.0), 2.0 * sig_scale)

            kw = max(5.0 * sigma_du, 50.0)
            n_pts_k = int(np.ceil(kw / dE))
            tau_grid = np.arange(-n_pts_k, n_pts_k + 1) * dE
            kernel = np.exp(-0.5 * (tau_grid / max(1.0, sigma_du)) ** 2)
            kernel /= np.sum(kernel)

            a_anh = fftconvolve(a_quant_0K, kernel, mode="same")
            total_area = trapz_fn(a_anh, eg_base)
            if total_area > 0:
                a_anh /= total_area
            eg_out = eg_base
            alpha_soft = 1.0
            omega_T = omega_0
            regime_tag = f"Semiclassical Marcus (sigma={sigma_du:.1f} meV)"

        fwhm_meV = compute_lineshape_fwhm(eg_out, a_anh)
        anharmonic_dict[T] = {
            "energies": eg_out,
            "lineshape": a_anh,
            "sigma_du": sigma_du,
            "fwhm_meV": fwhm_meV,
            "vdos": vdos,
            "s_anh": s_anh if is_cumulant else None,
            "total_S_anh": float(int_s_anh) if is_cumulant else None,
            "total_S_harm": float(total_S) if total_S is not None else None,
            "omega_T": omega_T,
            "alpha_soft": alpha_soft,
            "regime": "cumulant" if is_cumulant else ("quantum" if is_quantum else "semiclassical"),
            "method": "cumulant_energy_gap" if is_cumulant else "legacy_vdos",
            "is_physical_paired": calc_es_opt is not None,
            "md_strategy": strategy_name,
            "n_nvt_steps": n_therm,
            "n_nve_steps": n_steps,
            "n_trajectories": n_trajectories,
            "target_T_K": float(T),
            "equilibrated_T_K": float(t_equil),
            "walltime_s": md_elapsed_s + (time.time() - t_post0),
        }
        logger.info(
            f"    [+] Anharmonic MD T = {T:5.1f} K | {regime_tag} | Lineshape FWHM = {fwhm_meV:5.1f} meV "
            f"({anharmonic_dict[T]['walltime_s']:.1f} s)"
        )

    return anharmonic_dict
