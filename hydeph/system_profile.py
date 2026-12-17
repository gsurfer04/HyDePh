"""Property-driven host classification, Alkauskas Hessian splicing, and Franck-Condon force routing."""

from __future__ import annotations

import copy
import hashlib
import logging
import math
import multiprocessing as mp
import os
import tempfile
import threading
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from typing import Any, Dict, List, Optional, Sequence, Tuple

import ase.io
import numpy as np
from ase import Atoms

logger = logging.getLogger(__name__)

_BULK_PROBE_CACHE: Dict[str, Tuple[float, float]] = {}
_BULK_PROBE_LOCK = threading.Lock()
_CPUNEP_LOCK = threading.Lock()
_CORE_HESSIAN_WORKER_STATE: Dict[str, Any] = {}


def _is_real_cpunep_obj(calc_obj: Any) -> bool:
    """Returns True only for an actual calorine.calculators.CPUNEP instance (never test mocks)."""
    return (
        calc_obj is not None
        and type(calc_obj).__name__ == "CPUNEP"
        and str(getattr(type(calc_obj), "__module__", "")).startswith("calorine")
    )


def _contains_real_cpunep(calc_obj: Any) -> bool:
    """Returns True if `calc_obj` or any wrapped sub-calculator is a real calorine CPUNEP instance."""
    if _is_real_cpunep_obj(calc_obj):
        return True
    if type(calc_obj).__name__ == "HybridDefectCalculator":
        base = getattr(calc_obj, "calc_base", None)
        deltas = list(getattr(calc_obj, "calc_deltas", []) or [])
        if _is_real_cpunep_obj(base) or any(_is_real_cpunep_obj(d) for d in deltas):
            return True
    return False


def _extract_file_backed_calc_spec(calc_obj: Any) -> Optional[Tuple[Any, ...]]:
    """Extracts a spawn-safe file-backed specification for CPUNEP/HybridDefectCalculator, or None."""
    if _is_real_cpunep_obj(calc_obj):
        model_fn = getattr(calc_obj, "model_filename", None)
        if model_fn is None and isinstance(getattr(calc_obj, "parameters", None), dict):
            model_fn = calc_obj.parameters.get("model_filename")
        if isinstance(model_fn, str) and os.path.isfile(model_fn):
            return ("cpunep", os.path.abspath(model_fn))
        return None

    if type(calc_obj).__name__ == "HybridDefectCalculator":
        base = getattr(calc_obj, "calc_base", None)
        deltas = list(getattr(calc_obj, "calc_deltas", []) or [])
        if not deltas or not all(_is_real_cpunep_obj(d) for d in deltas):
            return None
        d_paths = [str(p) for p in (getattr(calc_obj, "delta_pot_paths", []) or [])]
        if len(d_paths) != len(deltas) or not all(os.path.isfile(p) for p in d_paths):
            return None
        f_path = getattr(calc_obj, "foundation_pot_path", None)
        if base is not None:
            if not _is_real_cpunep_obj(base) or not (isinstance(f_path, str) and os.path.isfile(f_path)):
                return None
            f_path = os.path.abspath(f_path)
        else:
            f_path = None
        return (
            "hybrid",
            f_path,
            tuple(os.path.abspath(p) for p in d_paths),
            float(getattr(calc_obj, "energy_offset_per_atom", 0.0)),
        )
    return None


def _build_calc_from_spec(calc_spec: Tuple[Any, ...]) -> Any:
    """Reconstructs a CPUNEP or HybridDefectCalculator inside a spawned worker process."""
    kind = calc_spec[0]
    if kind == "cpunep":
        from calorine.calculators import CPUNEP

        return CPUNEP(model_filename=calc_spec[1])
    if kind == "hybrid":
        from .calculator import HybridDefectCalculator

        _, f_path, d_paths, offset = calc_spec
        return HybridDefectCalculator(
            foundation_pot_path=f_path,
            delta_pot_paths=list(d_paths),
            energy_offset_per_atom=float(offset),
        )
    raise ValueError(f"Unsupported calculator spec kind: {kind}")


def _init_core_hessian_worker(
    symbols: List[str],
    positions: np.ndarray,
    cell: np.ndarray,
    pbc: np.ndarray,
    masses: np.ndarray,
    calc_spec: Tuple[Any, ...],
) -> None:
    """Initializes a persistent Atoms buffer + calculator once per spawned Hessian worker."""
    _CORE_HESSIAN_WORKER_STATE.clear()
    at_buf = Atoms(symbols=symbols, positions=positions, cell=cell, pbc=pbc, masses=masses)
    calc = _build_calc_from_spec(calc_spec)
    at_buf.calc = calc
    at_buf.get_forces()
    _CORE_HESSIAN_WORKER_STATE["atoms"] = at_buf
    _CORE_HESSIAN_WORKER_STATE["orig_pos"] = np.asarray(positions, dtype=float).copy()


def _eval_core_hessian_task(item: Tuple[int, int, int, float]) -> Tuple[int, int, np.ndarray]:
    """Evaluates central difference forces using the persistent worker Atoms buffer (no NEPY rebuild)."""
    loc, atom_idx, ax, delta = item
    at_buf = _CORE_HESSIAN_WORKER_STATE["atoms"]
    orig_pos = _CORE_HESSIAN_WORKER_STATE["orig_pos"]
    orig_val = float(orig_pos[atom_idx, ax])
    try:
        at_buf.positions[atom_idx, ax] = orig_val + float(delta)
        f_plus = np.asarray(at_buf.get_forces(), dtype=float).copy()
        at_buf.positions[atom_idx, ax] = orig_val - float(delta)
        f_minus = np.asarray(at_buf.get_forces(), dtype=float).copy()
    finally:
        at_buf.positions[atom_idx, ax] = orig_val
    col = (f_minus - f_plus) / (2.0 * float(delta))
    return loc, ax, col


def _clone_calc_for_worker(calc_obj: Any) -> Tuple[Any, bool]:
    """Builds an isolated per-thread calculator clone (serialized around non-thread-safe CPUNEP init)."""
    with _CPUNEP_LOCK:
        if type(calc_obj).__name__ == "HybridDefectCalculator":
            try:
                f_path = getattr(calc_obj, "foundation_pot_path", None)
                d_paths = list(getattr(calc_obj, "delta_pot_paths", []) or [])
                if (f_path is None or os.path.isfile(str(f_path))) and d_paths and all(os.path.isfile(p) for p in d_paths):
                    cloned = type(calc_obj)(
                        foundation_pot_path=f_path,
                        delta_pot_paths=d_paths,
                        energy_offset_per_atom=float(getattr(calc_obj, "energy_offset_per_atom", 0.0)),
                    )
                    return cloned, False
            except Exception:
                pass

        if type(calc_obj).__name__ == "CPUNEP":
            model_fn = getattr(calc_obj, "model_filename", None)
            if model_fn is None and isinstance(getattr(calc_obj, "parameters", None), dict):
                model_fn = calc_obj.parameters.get("model_filename")
            if model_fn:
                try:
                    return type(calc_obj)(model_filename=model_fn), False
                except Exception:
                    pass

        try:
            return copy.deepcopy(calc_obj), False
        except Exception:
            return calc_obj, True


def _bulk_phonon_cache_key(
    pristine_uc: Atoms,
    calc_bulk: Any,
    bulk_rep: Tuple[int, int, int],
    delta: float,
) -> str:
    """Computes a collision-safe SHA256 digest over structure, repeat, delta, and calculator response."""
    h = hashlib.sha256()
    h.update(f"rep={bulk_rep};delta={float(delta):.8f}".encode("utf-8"))
    h.update(",".join(pristine_uc.get_chemical_symbols()).encode("utf-8"))
    h.update((np.round(pristine_uc.positions, 6) + 0.0).tobytes())
    h.update((np.round(pristine_uc.cell.array, 6) + 0.0).tobytes())
    for attr in ("foundation_pot_path", "model_filename"):
        val = getattr(calc_bulk, attr, None)
        if val:
            h.update(str(val).encode("utf-8"))
    d_paths = getattr(calc_bulk, "delta_pot_paths", None)
    if d_paths:
        h.update("|".join(str(p) for p in d_paths).encode("utf-8"))
    try:
        at_probe = pristine_uc.copy()
        if len(at_probe) > 0:
            at_probe.positions[0, 0] += float(delta)
        at_probe.calc = calc_bulk
        h.update(np.float64(at_probe.get_potential_energy()).tobytes())
        h.update(np.asarray(at_probe.get_forces(), dtype=np.float64).tobytes())
    except Exception:
        h.update(str(type(calc_bulk)).encode("utf-8"))
    return h.hexdigest()[:16]


def _probe_bulk_phonons_minmax(
    pristine_uc: Atoms,
    calc_bulk: Any,
    bulk_rep: Tuple[int, int, int],
    delta: float = 0.01,
) -> Tuple[float, float]:
    """Evaluates and caches (hw_min_meV, hw_max_meV) for a pristine bulk phonon probe."""
    key = _bulk_phonon_cache_key(pristine_uc, calc_bulk, bulk_rep, delta)
    with _BULK_PROBE_LOCK:
        cached = _BULK_PROBE_CACHE.get(key)
    if cached is not None:
        return cached

    from ase.phonons import Phonons

    kpts = np.array(
        [
            [0.0, 0.0, 0.0],
            [0.5, 0.0, 0.0],
            [0.0, 0.5, 0.0],
            [0.0, 0.0, 0.5],
            [0.5, 0.5, 0.5],
        ],
        dtype=float,
    )
    with tempfile.TemporaryDirectory(prefix="hydeph_probe_") as tmpdir:
        ph = Phonons(
            pristine_uc,
            calc_bulk,
            supercell=bulk_rep,
            delta=float(delta),
            name=os.path.join(tmpdir, "ph"),
        )
        ph.run()
        ph.read(acoustic=True)
        energies_eV = np.asarray(ph.band_structure(kpts), dtype=float)
        real_meV = np.real(energies_eV) * 1000.0
        result = (float(np.min(real_meV)), float(np.max(real_meV)))

    with _BULK_PROBE_LOCK:
        _BULK_PROBE_CACHE[key] = result
    return result


def _unwrap_bulk_calculator(calc: Any) -> Any:
    """Return the pristine bulk foundation calculator when a HybridDefectCalculator is provided."""
    return getattr(calc, "calc_base", calc)


def _detect_vacuum_axes(pristine_uc: Atoms, min_gap_A: float = 12.0) -> Tuple[bool, bool, bool]:
    """Identify lattice axes with a periodic vacuum gap >= min_gap_A (2D slabs/monolayers)."""
    n_at = len(pristine_uc)
    if n_at == 0:
        return (False, False, False)
    lengths = np.asarray(pristine_uc.cell.lengths(), dtype=float)
    frac = np.asarray(pristine_uc.get_scaled_positions(wrap=True), dtype=float)
    is_vac = []
    for ax in range(3):
        L = float(lengths[ax])
        if L < float(min_gap_A):
            is_vac.append(False)
            continue
        vals = np.sort(frac[:, ax] % 1.0)
        gaps = np.empty(n_at, dtype=float)
        if n_at > 1:
            gaps[:-1] = vals[1:] - vals[:-1]
        gaps[-1] = (vals[0] + 1.0) - vals[-1]
        max_gap_A = float(np.max(gaps)) * L
        is_vac.append(max_gap_A >= float(min_gap_A))
    return (is_vac[0], is_vac[1], is_vac[2])


def is_bulk_phonon_stable(
    pristine_uc: Atoms,
    calc_bulk: Any,
    delta: float = 0.01,
    imag_tol_meV: float = -1.0,
) -> bool:
    """Check whether calc_bulk has no significant imaginary modes on the pristine lattice."""
    lengths = np.asarray(pristine_uc.cell.lengths(), dtype=float)
    vac = _detect_vacuum_axes(pristine_uc)
    bulk_rep = tuple(
        1 if vac[i] else max(2, min(3, int(math.ceil(9.0 / max(1e-6, float(lengths[i]))))))
        for i in range(3)
    )
    while int(len(pristine_uc) * np.prod(bulk_rep)) > 64 and max(bulk_rep) > 1:
        idx = int(np.argmax(bulk_rep))
        lst = list(bulk_rep)
        lst[idx] -= 1
        bulk_rep = tuple(lst)

    hw_min_meV, _ = _probe_bulk_phonons_minmax(pristine_uc, calc_bulk, bulk_rep, delta=delta)
    return hw_min_meV >= float(imag_tol_meV)


def estimate_host_phonon_bandwidth(
    pristine_uc: Atoms,
    calc_bulk: Any,
    delta: float = 0.01,
) -> float:
    """Estimate maximum host optical phonon energy (meV) using ASE Phonons on the pristine unit cell."""
    lengths = np.asarray(pristine_uc.cell.lengths(), dtype=float)
    vac = _detect_vacuum_axes(pristine_uc)
    bulk_rep = tuple(
        1 if vac[i] else max(2 if not vac[i] else 1, min(3, int(math.ceil(9.0 / max(1e-6, float(lengths[i]))))))
        for i in range(3)
    )
    # Keep quick bandwidth probe tiny (<= 64 atoms)
    while int(len(pristine_uc) * np.prod(bulk_rep)) > 64 and max(bulk_rep) > 1:
        idx = int(np.argmax(bulk_rep))
        lst = list(bulk_rep)
        lst[idx] -= 1
        bulk_rep = tuple(lst)

    _, hw_max_meV = _probe_bulk_phonons_minmax(pristine_uc, calc_bulk, bulk_rep, delta=delta)
    return hw_max_meV


def resolve_phonon_supercell_repeat(
    pristine_uc: Atoms,
    calc_bulk: Any = None,
    min_repeat: Sequence[int] = (1, 1, 1),
    hw_max_meV: Optional[float] = None,
    max_atoms: int = 5000,
) -> Tuple[int, int, int]:
    """Select an embedded phonon supercell repeat automatically from host stiffness and unit-cell lengths.

    Stiff covalent hosts (hw_max >= 140 meV, e.g., diamond) require L >= 27 A (~8x8x8) to suppress
    Brillouin-zone boundary peak splitting; intermediate polar-covalent hosts (75-140 meV, e.g., 4H-SiC)
    require L >= 24 A (~8x8x3); soft ionic hosts (< 75 meV, e.g., NaCl) converge cleanly at L >= 20 A (~4x4x4).
    """
    if hw_max_meV is None and calc_bulk is not None:
        try:
            hw_max_meV = estimate_host_phonon_bandwidth(pristine_uc, _unwrap_bulk_calculator(calc_bulk))
        except Exception as exc:
            logger.warning(f"    [!] Host bandwidth probe failed ({exc}); falling back to intermediate length target 24 A.")
            hw_max_meV = 100.0
    elif hw_max_meV is None:
        hw_max_meV = 100.0

    if hw_max_meV >= 140.0:
        l_target = 27.0
        host_class = "stiff covalent"
    elif hw_max_meV >= 75.0:
        l_target = 24.0
        host_class = "polar covalent"
    else:
        l_target = 20.0
        host_class = "soft ionic"

    lengths = np.asarray(pristine_uc.cell.lengths(), dtype=float)
    vac = _detect_vacuum_axes(pristine_uc)
    min_rep = tuple(max(1, int(x)) for x in min_repeat)
    rep = [
        min_rep[i] if vac[i] else max(min_rep[i], int(math.ceil(l_target / max(1e-6, float(lengths[i])))))
        for i in range(3)
    ]

    n_uc = max(1, len(pristine_uc))
    while int(n_uc * rep[0] * rep[1] * rep[2]) > int(max_atoms):
        # Trim the non-vacuum axis with the largest supercell edge first while respecting min_repeat
        edge_lens = [
            rep[i] * float(lengths[i]) if (not vac[i] and rep[i] > min_rep[i]) else -1.0
            for i in range(3)
        ]
        if max(edge_lens) < 0.0:
            edge_lens = [rep[i] * float(lengths[i]) if rep[i] > min_rep[i] else -1.0 for i in range(3)]
        best_ax = int(np.argmax(edge_lens))
        if edge_lens[best_ax] < 0.0:
            break
        rep[best_ax] -= 1

    rep_tup = (int(rep[0]), int(rep[1]), int(rep[2]))
    logger.info(
        f"    [+] Auto-selected phonon_supercell_repeat={rep_tup} "
        f"({host_class}: hw_max={hw_max_meV:.1f} meV, L_min_target={l_target:.1f} A, "
        f"box={tuple(round(rep_tup[i] * float(lengths[i]), 2) for i in range(3))} A)"
    )
    return rep_tup


def _map_supercell_sites(
    pristine_uc: Atoms,
    at_large: Atoms,
    rep_large: Tuple[int, int, int],
) -> Tuple[np.ndarray, np.ndarray]:
    """Map each atom in an embedded supercell to its pristine (ix, iy, iz, basis_idx) slot."""
    nx, ny, nz = (int(rep_large[0]), int(rep_large[1]), int(rep_large[2]))
    n_uc = len(pristine_uc)
    pristine_large = pristine_uc.repeat((nx, ny, nz))
    n_L = len(at_large)

    site_to_atom = np.full((nx, ny, nz, n_uc), -1, dtype=int)
    atom_to_site = np.full((n_L, 4), -1, dtype=int)

    cell = np.asarray(at_large.cell, dtype=float)
    inv_cell = np.linalg.inv(cell)
    pos_L = np.asarray(at_large.positions, dtype=float)
    pos_pr = np.asarray(pristine_large.positions, dtype=float)

    # Chunked MIC distance matching keeps memory < ~30 MB even at 5000+ atoms
    chunk = 256
    used_pr = set()
    for start in range(0, n_L, chunk):
        end = min(n_L, start + chunk)
        diff = pos_pr[None, :, :] - pos_L[start:end, None, :]
        frac = diff @ inv_cell
        frac -= np.round(frac)
        cart = frac @ cell
        dists = np.linalg.norm(cart, axis=2)
        nearest = np.argmin(dists, axis=1)
        for loc, p_idx in enumerate(nearest):
            j = start + loc
            if dists[loc, p_idx] < 1.2 and int(p_idx) not in used_pr:
                used_pr.add(int(p_idx))
                ib = int(p_idx % n_uc)
                cell_idx = int(p_idx // n_uc)
                iz = int(cell_idx % nz)
                iy = int((cell_idx // nz) % ny)
                ix = int(cell_idx // (ny * nz))
                site_to_atom[ix, iy, iz, ib] = j
                atom_to_site[j] = (ix, iy, iz, ib)

    return site_to_atom, atom_to_site


def tile_bulk_hessian(
    pristine_uc: Atoms,
    at_large: Atoms,
    rep_large: Tuple[int, int, int],
    calc_bulk: Any,
    delta: float = 0.01,
    cache_dir: Optional[str] = None,
) -> np.ndarray:
    """Compute pristine crystal force constants with ASE Phonons and tile onto at_large."""
    from ase.phonons import Phonons

    nx, ny, nz = (int(rep_large[0]), int(rep_large[1]), int(rep_large[2]))
    lengths = np.asarray(pristine_uc.cell.lengths(), dtype=float)
    bulk_rep = (
        min(nx, max(2 if nx >= 2 else 1, int(math.ceil(10.0 / max(1e-6, float(lengths[0])))))),
        min(ny, max(2 if ny >= 2 else 1, int(math.ceil(10.0 / max(1e-6, float(lengths[1])))))),
        min(nz, max(2 if nz >= 2 else 1, int(math.ceil(10.0 / max(1e-6, float(lengths[2])))))),
    )

    def _run_ph(ph_name: str) -> Tuple[np.ndarray, np.ndarray]:
        ph = Phonons(pristine_uc, calc_bulk, supercell=bulk_rep, delta=float(delta), name=ph_name)
        ph.run()
        ph.read(acoustic=True)
        if hasattr(ph, "get_force_constants"):
            fc_raw = np.asarray(ph.get_force_constants(), dtype=float)
            n_uc_ph = len(pristine_uc)
            n_cells = int(fc_raw.shape[2])
            fc = np.transpose(fc_raw, (2, 0, 1, 3, 4)).reshape(n_cells, 3 * n_uc_ph, 3 * n_uc_ph)
        else:
            fc = np.asarray(ph.get_force_constant(), dtype=float)
        if hasattr(ph, "get_lattice_vectors"):
            R_vecs = np.asarray(ph.get_lattice_vectors(), dtype=int)
        else:
            raw_r = getattr(ph, "lattice_vectors_array", getattr(ph, "_lattice_vectors_array", None))
            R_vecs = np.asarray(raw_r, dtype=int)
        if R_vecs.ndim == 2 and R_vecs.shape[0] == 3 and R_vecs.shape[1] != 3:
            R_vecs = R_vecs.T
        return fc, R_vecs

    if cache_dir is not None:
        os.makedirs(cache_dir, exist_ok=True)
        bulk_key = _bulk_phonon_cache_key(pristine_uc, calc_bulk, bulk_rep, delta)
        ph_name = os.path.join(cache_dir, f"bulk_ph_{bulk_rep[0]}x{bulk_rep[1]}x{bulk_rep[2]}_{bulk_key}")
        fc, R_vecs = _run_ph(ph_name)
    else:
        with tempfile.TemporaryDirectory(prefix="hydeph_ph_") as tmpdir:
            fc, R_vecs = _run_ph(os.path.join(tmpdir, "bulk_ph"))

    n_uc = len(pristine_uc)
    n_L = len(at_large)
    site_to_atom, atom_to_site = _map_supercell_sites(pristine_uc, at_large, rep_large)
    H_4d = np.zeros((n_L, 3, n_L, 3), dtype=float)

    mapped_atoms = np.flatnonzero(atom_to_site[:, 0] >= 0)
    if len(mapped_atoms) == 0:
        return H_4d

    sites_m = atom_to_site[mapped_atoms]
    for bi in range(n_uc):
        mask_bi = sites_m[:, 3] == bi
        if not np.any(mask_bi):
            continue
        atoms_i = mapped_atoms[mask_bi]
        ix_i = sites_m[mask_bi, 0]
        iy_i = sites_m[mask_bi, 1]
        iz_i = sites_m[mask_bi, 2]
        for k, dR in enumerate(R_vecs):
            dx, dy, dz = int(dR[0]), int(dR[1]), int(dR[2])
            ix_j = (ix_i + dx) % nx
            iy_j = (iy_i + dy) % ny
            iz_j = (iz_i + dz) % nz
            for bj in range(n_uc):
                blk = fc[k, 3 * bi : 3 * bi + 3, 3 * bj : 3 * bj + 3]
                if np.max(np.abs(blk)) < 1e-10:
                    continue
                atoms_j = site_to_atom[ix_j, iy_j, iz_j, bj]
                valid = atoms_j >= 0
                if np.any(valid):
                    H_4d[atoms_i[valid], :, atoms_j[valid], :] += blk[None, :, :]

    return H_4d


def compute_core_hessian_columns(
    at_large: Atoms,
    calc_gs: Any,
    core_indices: np.ndarray,
    delta: float = 0.01,
    n_workers: int = 8,
) -> np.ndarray:
    """Compute central finite-difference Hessian columns ONLY for core_indices on at_large."""
    n_L = len(at_large)
    n_core = len(core_indices)
    H_core_cols = np.zeros((n_core, 3, n_L, 3), dtype=float)
    if n_core == 0:
        return H_core_cols

    tasks: List[Tuple[int, int, int]] = [
        (loc, int(atom_idx), ax)
        for loc, atom_idx in enumerate(core_indices)
        for ax in range(3)
    ]

    # Prefer isolated spawned worker processes for file-backed calorine CPUNEP / HybridDefectCalculator:
    # calorine._nepy holds the GIL during evaluation and is unsafe during concurrent _setup_nepy calls in threads.
    calc_spec = _extract_file_backed_calc_spec(calc_gs)
    if int(n_workers) > 1 and calc_spec is not None and len(tasks) >= 16:
        eff_procs = min(int(n_workers), len(tasks))
        try:
            mp_ctx = mp.get_context("spawn")
            init_args = (
                at_large.get_chemical_symbols(),
                np.asarray(at_large.positions, dtype=float).copy(),
                np.asarray(at_large.cell.array, dtype=float).copy(),
                np.asarray(at_large.pbc, dtype=bool).copy(),
                np.asarray(at_large.get_masses(), dtype=float).copy(),
                calc_spec,
            )
            proc_tasks = [(loc, atom_idx, ax, float(delta)) for loc, atom_idx, ax in tasks]
            chunk = max(1, len(proc_tasks) // (eff_procs * 4))
            with ProcessPoolExecutor(
                max_workers=eff_procs,
                mp_context=mp_ctx,
                initializer=_init_core_hessian_worker,
                initargs=init_args,
            ) as pex:
                for loc, ax, col in pex.map(_eval_core_hessian_task, proc_tasks, chunksize=chunk):
                    H_core_cols[loc, ax] = col
            return H_core_cols
        except Exception as exc:
            logger.warning(f"    [!] Spawned Hessian pool unavailable ({exc}); falling back to in-process evaluation.")

    _local = threading.local()
    _serial_lock = threading.Lock()
    # Real calorine CPUNEP instances are serialized safely in-process to avoid _setup_nepy thread races.
    has_cpunep = _contains_real_cpunep(calc_gs)
    use_threads = (not has_cpunep) and int(n_workers) > 1 and len(tasks) > 1

    def _get_worker_buf():
        if not use_threads:
            if not hasattr(_local, "at_buf") or _local.at_buf is None:
                at_buf = at_large.copy()
                at_buf.calc = calc_gs
                _local.at_buf = at_buf
                _local.shared = False
            return _local.at_buf, False
        if not hasattr(_local, "at_buf") or _local.at_buf is None:
            wcalc, is_shared = _clone_calc_for_worker(calc_gs)
            if is_shared:
                at_buf = at_large.copy()
                at_buf.calc = calc_gs
                _local.at_buf = at_buf
                _local.shared = True
            else:
                at_buf = at_large.copy()
                at_buf.calc = wcalc
                with _CPUNEP_LOCK:
                    at_buf.get_forces()
                _local.at_buf = at_buf
                _local.shared = False
        return _local.at_buf, _local.shared

    def _eval_pair(item: Tuple[int, int, int]) -> Tuple[int, int, np.ndarray]:
        loc, atom_idx, ax = item
        at_buf, is_shared = _get_worker_buf()
        orig_val = float(at_buf.positions[atom_idx, ax])

        def _compute_both() -> Tuple[np.ndarray, np.ndarray]:
            try:
                at_buf.positions[atom_idx, ax] = orig_val + float(delta)
                fp = np.asarray(at_buf.get_forces(), dtype=float).copy()
                at_buf.positions[atom_idx, ax] = orig_val - float(delta)
                fm = np.asarray(at_buf.get_forces(), dtype=float).copy()
            finally:
                at_buf.positions[atom_idx, ax] = orig_val
            return fp, fm

        if is_shared:
            with _serial_lock:
                f_plus, f_minus = _compute_both()
        else:
            f_plus, f_minus = _compute_both()

        col = (f_minus - f_plus) / (2.0 * float(delta))
        return loc, ax, col

    if use_threads:
        with ThreadPoolExecutor(max_workers=int(n_workers)) as ex:
            for loc, ax, col in ex.map(_eval_pair, tasks):
                H_core_cols[loc, ax] = col
    else:
        for item in tasks:
            loc, ax, col = _eval_pair(item)
            H_core_cols[loc, ax] = col

    return H_core_cols


def build_spliced_hessian(
    pristine_uc: Atoms,
    at_large: Atoms,
    rep_large: Tuple[int, int, int],
    calc_gs: Any,
    calc_bulk: Any = None,
    core_radius_A: Optional[float] = None,
    delta: float = 0.01,
    n_workers: int = 8,
    cache_dir: Optional[str] = None,
    fingerprint: Optional[str] = None,
) -> np.ndarray:
    """Build an Alkauskas-spliced 2D Hessian (pristine bulk FC + exact defect-core columns + ASR)."""
    from .defect_builder import mic_distances
    from .lineshape import apply_acoustic_sum_rule_and_projection

    n_L = len(at_large)
    lengths = np.asarray(at_large.cell.lengths(), dtype=float)
    max_safe_r = 0.42 * float(np.min(lengths))
    if core_radius_A is None:
        r_ws_dft = float(at_large.info.get("dft_wigner_seitz_radius_A", 0.0))
        core_radius_A = min(max_safe_r, max(5.5, r_ws_dft))
    else:
        core_radius_A = min(max_safe_r, float(core_radius_A))

    c_center = np.asarray(at_large.info.get("defect_center", at_large.cell.sum(axis=0) / 2.0), dtype=float)
    dists = mic_distances(at_large.positions, c_center, at_large.cell)
    core_indices = np.flatnonzero(dists <= core_radius_A)
    if len(core_indices) < min(12, n_L):
        core_indices = np.argsort(dists)[: min(12, n_L)]

    fp_str = fingerprint or ""
    cache_npz = None
    if cache_dir is not None:
        os.makedirs(cache_dir, exist_ok=True)
        key = hashlib.sha256(f"{fp_str}|{len(at_large)}|{core_radius_A:.4f}".encode("utf-8")).hexdigest()[:16]
        cache_npz = os.path.join(cache_dir, f"spliced_hessian_{key}.npz")
        if os.path.isfile(cache_npz):
            try:
                dat = np.load(cache_npz)
                H_cached = dat["H_2d"]
                if H_cached.shape == (3 * n_L, 3 * n_L):
                    logger.info(f"    [+] Loaded cached Alkauskas-spliced Hessian: {cache_npz}")
                    return H_cached
            except Exception:
                pass

    eff_bulk = _unwrap_bulk_calculator(calc_gs) if calc_bulk is None else calc_bulk
    logger.info(
        f"    [-] Building Alkauskas bulk+core spliced Hessian for {n_L} atoms "
        f"({len(core_indices)} core atoms within r <= {core_radius_A:.2f} A; {6 * len(core_indices)} core disps vs {6 * n_L} full)..."
    )
    H_4d = tile_bulk_hessian(pristine_uc, at_large, rep_large, eff_bulk, delta=delta, cache_dir=cache_dir)
    H_core_cols = compute_core_hessian_columns(at_large, calc_gs, core_indices, delta=delta, n_workers=n_workers)

    H_spliced = H_4d.copy()
    for loc, i_c in enumerate(core_indices):
        H_spliced[:, :, i_c, :] = np.transpose(H_core_cols[loc], (1, 2, 0))
    H_spliced[core_indices, :, :, :] = H_core_cols

    H_2d = H_spliced.reshape(3 * n_L, 3 * n_L)
    H_2d = 0.5 * (H_2d + H_2d.T)
    H_clean = apply_acoustic_sum_rule_and_projection(H_2d, at_large)

    if cache_npz is not None:
        try:
            np.savez_compressed(cache_npz, H_2d=H_clean)
        except Exception:
            pass

    return H_clean


def assess_relaxation_asymmetry(
    at_gs: Atoms,
    at_es: Atoms,
    calc_gs: Any,
    calc_es: Any,
) -> Tuple[float, float, float]:
    """Return (Delta_E_rel_ES, Delta_E_rel_GS, asymmetry_ratio) across GS and ES minima."""
    a_gs = at_gs.copy()
    a_gs.calc = calc_gs
    e_gs_gs = float(a_gs.get_potential_energy())
    a_gs.calc = calc_es
    e_es_gs = float(a_gs.get_potential_energy())

    a_es = at_es.copy()
    a_es.calc = calc_es
    e_es_es = float(a_es.get_potential_energy())
    a_es.calc = calc_gs
    e_gs_es = float(a_es.get_potential_energy())

    drel_es = max(0.0, e_es_gs - e_es_es)
    drel_gs = max(0.0, e_gs_es - e_gs_gs)
    if drel_es > 1e-5 and drel_gs > 1e-5:
        ratio = max(drel_es / drel_gs, drel_gs / drel_es)
    else:
        ratio = 1.0
    return drel_es, drel_gs, ratio


def _pbc_rmsd(pos_a: np.ndarray, pos_b: np.ndarray, cell: np.ndarray) -> float:
    diff = pos_a - pos_b
    inv = np.linalg.inv(cell)
    frac = diff @ inv
    frac -= np.round(frac)
    cart = frac @ cell
    return float(np.sqrt(np.mean(np.sum(cart ** 2, axis=1))))


def load_dft_optical_forces(
    at_gs: Atoms,
    at_es: Atoms,
    workspace_dir: str,
    force_state: str = "absorption",
) -> Optional[np.ndarray]:
    """Load exact DFT optical force differences for GS->ES ('absorption') or ES->GS ('emission') if available."""
    state = str(force_state).lower()
    info_key = "dft_optical_forces_em" if state == "emission" else "dft_optical_forces_abs"
    ref_at = at_es if state == "emission" else at_gs
    if info_key in ref_at.arrays:
        arr = np.asarray(ref_at.arrays[info_key], dtype=float)
        if arr.shape == (len(ref_at), 3):
            return arr
    if info_key in ref_at.info:
        arr = np.asarray(ref_at.info[info_key], dtype=float)
        if arr.shape == (len(ref_at), 3):
            return arr

    if not workspace_dir or not os.path.isdir(workspace_dir):
        return None

    nat = len(ref_at)
    syms = ref_at.get_chemical_symbols()
    cell = np.asarray(ref_at.cell, dtype=float)

    def _pbc_max_disp(pos_a: np.ndarray, pos_b: np.ndarray) -> float:
        diff = pos_a - pos_b
        frac = diff @ np.linalg.inv(cell)
        frac -= np.round(frac)
        return float(np.max(np.linalg.norm(frac @ cell, axis=1)))

    # 1. Prefer exact relaxation endpoints + conjugate single-point SCF at R_ES / R_GS
    qe_es_p = os.path.join(workspace_dir, "qe_es_relax", "pw.out")
    qe_gs_p = os.path.join(workspace_dir, "qe_gs_relax", "pw.out")
    if state == "emission":
        qe_gs_es_p = os.path.join(workspace_dir, "qe_gs_on_es", "pw.out")
        if os.path.isfile(qe_gs_es_p) and os.path.isfile(qe_es_p):
            try:
                gs_es = ase.io.read(qe_gs_es_p, index=-1)
                es_last = ase.io.read(qe_es_p, index=-1)
                if (
                    len(gs_es) == nat
                    and len(es_last) == nat
                    and gs_es.get_chemical_symbols() == syms
                    and es_last.get_chemical_symbols() == syms
                    and _pbc_rmsd(gs_es.positions, es_last.positions, cell) < 0.02
                    and _pbc_max_disp(gs_es.positions, es_last.positions) < 0.015
                    and _pbc_rmsd(gs_es.positions, at_es.positions, cell) < 0.08
                    and _pbc_max_disp(gs_es.positions, at_es.positions) < 0.08
                ):
                    return np.asarray(gs_es.get_forces() - es_last.get_forces(), dtype=float)
            except Exception:
                pass
    elif state == "absorption":
        if os.path.isfile(qe_es_p) and os.path.isfile(qe_gs_p):
            try:
                es0 = ase.io.read(qe_es_p, index=0)
                gs_last = ase.io.read(qe_gs_p, index=-1)
                if (
                    len(es0) == nat
                    and len(gs_last) == nat
                    and es0.get_chemical_symbols() == syms
                    and gs_last.get_chemical_symbols() == syms
                    and _pbc_rmsd(es0.positions, gs_last.positions, cell) < 0.02
                    and _pbc_max_disp(es0.positions, gs_last.positions) < 0.015
                    and _pbc_rmsd(es0.positions, at_gs.positions, cell) < 0.08
                    and _pbc_max_disp(es0.positions, at_gs.positions) < 0.08
                ):
                    return np.asarray(es0.get_forces() - gs_last.get_forces(), dtype=float)
            except Exception:
                pass

    # 2. Fallback to exact paired labeled DFT frames (smallest RMSD within strict max atom displacement < 0.035 A)
    f_gs_xyz = os.path.join(workspace_dir, "labeled_dft_frames.xyz")
    f_es_xyz = os.path.join(workspace_dir, "labeled_frames_es.xyz")
    if os.path.isfile(f_gs_xyz) and os.path.isfile(f_es_xyz):
        try:
            frames_g = ase.io.read(f_gs_xyz, index=":")
            frames_e = ase.io.read(f_es_xyz, index=":")
            best_rmsd = float("inf")
            best_diff = None
            for fg, fe in zip(frames_g, frames_e):
                if len(fg) != nat or len(fe) != nat or fg.get_chemical_symbols() != syms:
                    continue
                if _pbc_rmsd(fg.positions, fe.positions, cell) > 0.01:
                    continue
                rmsd_ref = _pbc_rmsd(fg.positions, ref_at.positions, cell)
                max_ref = _pbc_max_disp(fg.positions, ref_at.positions)
                if rmsd_ref < 0.025 and max_ref < 0.035 and rmsd_ref < best_rmsd:
                    best_rmsd = rmsd_ref
                    diff = fe.get_forces() - fg.get_forces()
                    best_diff = np.asarray(-diff if state == "emission" else diff, dtype=float)
            if best_diff is not None:
                return best_diff
        except Exception:
            pass

    return None
