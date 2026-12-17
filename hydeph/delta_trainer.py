"""Extracts Delta E and Delta F relative to the foundation potential and trains Delta-NEP in GPUMD."""

from __future__ import annotations

import os
import sys
import time
import json
import shutil
import hashlib
import warnings
import threading
import subprocess
import logging
from typing import List, Tuple, Optional, Dict, Any
import numpy as np
import ase.io
from ase import Atoms
from calorine.calculators import CPUNEP  # noqa: F401

from .config import ToolkitConfig
from .calculator import load_foundation_calculator, HybridDefectCalculator

from tqdm import tqdm

logger = logging.getLogger(__name__)


def resolve_nep_executable(nep_exe: Optional[str] = None) -> str:
    """Resolves the GPUMD `nep` executable path."""
    if nep_exe:
        if os.path.isfile(nep_exe):
            return os.path.abspath(nep_exe)
        found = shutil.which(nep_exe)
        if found:
            return found
        return nep_exe

    env_nep = os.environ.get("NEP_EXE") or os.environ.get("GPUMD_NEP")
    if env_nep:
        if os.path.isfile(env_nep):
            return os.path.abspath(env_nep)
        found = shutil.which(env_nep)
        if found:
            return found
        return env_nep

    if sys.platform.startswith("win"):
        for name in ["nep.exe", "nep"]:
            found = shutil.which(name)
            if found:
                return found
        for p in [r"C:\GPUMD\bin\nep.exe", r"C:\Program Files\GPUMD\bin\nep.exe"]:
            if os.path.isfile(p):
                return os.path.abspath(p)
        return "nep.exe"
    else:
        found = shutil.which("nep") or shutil.which("nep.exe")
        if found:
            return found
        user_home = os.path.expanduser("~")
        work_dir = os.environ.get("WORK", "")
        conda_dir = os.environ.get("CONDA_PREFIX", "")
        candidates = [
            os.path.join(user_home, "bin", "nep"),
            os.path.join(user_home, ".local", "bin", "nep"),
            os.path.join(user_home, "GPUMD", "src", "nep"),
            os.path.join(user_home, "gpumd", "src", "nep"),
            os.path.join(work_dir, "GPUMD", "src", "nep") if work_dir else "",
            os.path.join(work_dir, "gpumd", "src", "nep") if work_dir else "",
            os.path.join(work_dir, "bin", "nep") if work_dir else "",
            os.path.join(conda_dir, "bin", "nep") if conda_dir else "",
            "/usr/local/bin/nep",
            "/usr/bin/nep",
            os.path.abspath("nep"),
        ]
        for p in candidates:
            if p and os.path.isfile(p):
                return os.path.abspath(p)
        return "nep"


def write_delta_nep_in(
    out_path: str,
    unique_elements: List[str],
    neurons: int = 30,
    batch: int = 2000,
    steps: int = 30000,
    cutoff_radial: float = 4.5,
    cutoff_angular: float = 3.5,
    n_max_radial: int = 6,
    n_max_angular: int = 4,
    basis_size: int = 8,
    l_max: int = 2,
    lambda_e: Optional[float] = None,
    lambda_f: Optional[float] = None,
    lambda_1: Optional[float] = None,
    lambda_2: Optional[float] = None,
    population: int = 50,
):
    """Writes `nep.in` for Delta-NEP training with exposed architectural and loss hyperparameters."""
    elem_str = " ".join(unique_elements)
    l_max_4body = 2 if int(l_max) >= 4 else 1
    lines = [
        f"type {len(unique_elements)} {elem_str}",
        "version 4",
        f"cutoff {cutoff_radial} {cutoff_angular}",
        f"n_max {n_max_radial} {n_max_angular}",
        f"basis_size {basis_size} {basis_size}",
        f"l_max {l_max} {l_max_4body}",
        f"neuron {neurons}",
        f"batch {batch}",
        f"population {int(population)}",
        f"generation {steps}",
    ]
    if lambda_1 is not None:
        lines.append(f"lambda_1 {float(lambda_1)}")
    if lambda_2 is not None:
        lines.append(f"lambda_2 {float(lambda_2)}")
    if lambda_e is not None:
        lines.append(f"lambda_e {float(lambda_e)}")
    if lambda_f is not None:
        lines.append(f"lambda_f {float(lambda_f)}")
    content = "\n".join(lines) + "\n"
    with open(out_path, "w") as f:
        f.write(content)


def deduce_nep_hyperparameters(delta_frames: List[Atoms], config: ToolkitConfig) -> Dict[str, Any]:
    """Resolves explicit or data-driven ('auto') NEP architecture, loss, and regularization parameters.

    Uses the dimensionless force-to-energy residual scale `R_{F/E} = rms(Delta F) / std(Delta E / N_atoms)`
    and minimum supercell box length so small-signal covalent centers automatically receive balanced
    energy weighting (`lambda_e`), scaled regularization (`lambda_1`, `lambda_2`), and safe cutoffs.
    """
    e_pa_list = []
    f_chunks = []
    min_cell_l = None
    for fr in delta_frames:
        nat = max(1, len(fr))
        try:
            e_pa_list.append(get_frame_energy(fr) / nat)
        except KeyError:
            pass
        try:
            f_chunks.append(np.asarray(get_frame_forces(fr), dtype=float).ravel())
        except KeyError:
            pass
        try:
            pbc_arr = np.asarray(fr.pbc, dtype=bool)
            cell_arr = np.asarray(fr.cell, dtype=float)
            # Use shortest nonzero Bravais lattice translation along periodic axes:
            # catches skewed/acute cells (a_i +/- a_j) without penalizing 60/120 deg hexagonal cells.
            grid = [(-2, -1, 0, 1, 2) if (pbc_arr[ax] if len(pbc_arr) == 3 else True) else (0,) for ax in range(3)]
            coeffs = np.array(
                [(n0, n1, n2) for n0 in grid[0] for n1 in grid[1] for n2 in grid[2] if (n0 or n1 or n2)],
                dtype=float,
            )
            if len(coeffs) > 0:
                norms = np.linalg.norm(coeffs @ cell_arr, axis=1)
                valid_norms = norms[norms > 1.0]
                if len(valid_norms) > 0:
                    cur_min = float(np.min(valid_norms))
                    min_cell_l = cur_min if min_cell_l is None else min(min_cell_l, cur_min)
        except Exception:
            pass

    std_e_pa = float(np.std(e_pa_list)) if len(e_pa_list) > 1 else 0.0
    f_all = np.concatenate(f_chunks) if f_chunks else np.empty(0, dtype=float)
    rms_f = float(np.sqrt(np.mean(f_all ** 2))) if len(f_all) > 0 else 0.0
    r_fe = (rms_f / max(std_e_pa, 1e-5)) if (len(e_pa_list) > 1 and std_e_pa > 1e-6 and rms_f > 0.0) else 0.0
    eff_min_l = float(min_cell_l) if min_cell_l is not None else 12.0

    raw_rcut = getattr(config, "nep_cutoff_radial", 4.5)
    if isinstance(raw_rcut, str) and raw_rcut.strip().lower() == "auto":
        cutoff_radial = round(max(3.5, min(6.0, 0.48 * eff_min_l)), 2)
    else:
        cutoff_radial = float(raw_rcut)

    raw_acut = getattr(config, "nep_cutoff_angular", 3.5)
    if isinstance(raw_acut, str) and raw_acut.strip().lower() == "auto":
        cutoff_angular = round(max(3.0, min(4.5, 0.38 * eff_min_l, cutoff_radial)), 2)
    else:
        cutoff_angular = float(raw_acut)

    def _resolve_reg(val: Any) -> Optional[float]:
        if val is None:
            return None
        if isinstance(val, str) and val.strip().lower() == "auto":
            return round(float(np.clip(0.05 * (rms_f / 0.50), 0.01, 0.035)), 4) if rms_f > 0.0 else 0.035
        return float(val)

    raw_le = getattr(config, "nep_lambda_e", "auto")
    if raw_le is None:
        lambda_e = None
    elif isinstance(raw_le, str) and raw_le.strip().lower() == "auto":
        # Cap effective force scale at 0.32 eV/A so large-force / large-dE datasets do not starve force gradients
        r_fe_bal = (min(rms_f, 0.32) / max(std_e_pa, 1e-5)) if (len(e_pa_list) > 1 and std_e_pa > 1e-6 and rms_f > 0.0) else 0.0
        lambda_e = round(float(np.clip(0.25 * r_fe_bal, 1.0, 20.0)), 3) if r_fe_bal > 0.0 else 1.0
    else:
        lambda_e = float(raw_le)

    raw_lf = getattr(config, "nep_lambda_f", 1.0)
    lambda_f = None if raw_lf is None else float(raw_lf)
    lambda_1 = _resolve_reg(getattr(config, "nep_lambda_1", "auto"))
    lambda_2 = _resolve_reg(getattr(config, "nep_lambda_2", "auto"))

    raw_epw = getattr(config, "nep_fc_endpoint_weight", "auto")
    if isinstance(raw_epw, str) and raw_epw.strip().lower() == "auto":
        fc_endpoint_weight = 8.0 if (r_fe > 35.0 and std_e_pa < 0.010) else 4.0
    else:
        fc_endpoint_weight = float(raw_epw)

    population = int(getattr(config, "nep_population", 50))
    return {
        "cutoff_radial": cutoff_radial,
        "cutoff_angular": cutoff_angular,
        "lambda_e": lambda_e,
        "lambda_f": lambda_f,
        "lambda_1": lambda_1,
        "lambda_2": lambda_2,
        "population": population,
        "fc_endpoint_weight": fc_endpoint_weight,
        "std_e_per_atom_eV": std_e_pa,
        "rms_f_eV_A": rms_f,
        "r_fe": r_fe,
        "min_cell_L_A": eff_min_l,
    }


def stratified_train_test_split(
    delta_frames: List[Atoms], test_fraction: float = 0.20, seed: int = 42
) -> Tuple[List[Atoms], List[Atoms]]:
    """Splits `delta_frames` into `(train_frames, test_frames)`, keeping lambda=0/1 endpoints in train."""
    n_total = len(delta_frames)
    if n_total == 0:
        raise RuntimeError("No labeled DFT frames available for Delta-NEP training.")
    if n_total == 1:
        warnings.warn(
            "stratified_train_test_split called with only 1 frame. Training and testing datasets will share identical data.",
            UserWarning,
            stacklevel=2,
        )
        return list(delta_frames), list(delta_frames)

    n_test = max(1, int(n_total * test_fraction))
    n_test = min(n_test, n_total - 1)
    rng = np.random.RandomState(seed)

    anchor_indices = set()
    by_type = {}
    for idx, fr in enumerate(delta_frames):
        stype = fr.info.get("sample_type", "unknown")
        lam = fr.info.get("lambda")
        fid = str(fr.info.get("frame_id", ""))
        if stype == "franck_condon" and (
            (lam is not None and (abs(float(lam) - 0.0) < 1e-4 or abs(float(lam) - 1.0) < 1e-4))
            or fid in ("fc_00", "fc_01")
        ):
            anchor_indices.add(idx)
        by_type.setdefault(stype, []).append(idx)

    non_anchor_pool = [i for i in range(n_total) if i not in anchor_indices]
    if len(non_anchor_pool) < n_test:
        all_idx = list(rng.permutation(n_total))
        test_set = set(all_idx[-n_test:])
    else:
        test_set = set()
        for stype in sorted(by_type.keys()):
            type_pool = [i for i in by_type[stype] if i not in anchor_indices]
            if not type_pool:
                continue
            shuffled = list(rng.permutation(type_pool))
            k_take = max(0, int(round(len(by_type[stype]) * test_fraction)))
            for idx in shuffled[:k_take]:
                if len(test_set) < n_test:
                    test_set.add(idx)
        if len(test_set) < n_test:
            remaining = [i for i in rng.permutation(non_anchor_pool) if i not in test_set]
            for idx in remaining[: (n_test - len(test_set))]:
                test_set.add(idx)

    train_frames = [delta_frames[i] for i in range(n_total) if i not in test_set]
    test_frames = [delta_frames[i] for i in range(n_total) if i in test_set]
    return train_frames, test_frames


def _compute_training_digest(
    delta_frames: List[Atoms],
    neurons: int,
    batch: int,
    steps: int,
    config: Optional[ToolkitConfig] = None,
    resolved_params: Optional[Dict[str, Any]] = None,
) -> str:
    """Computes a SHA256 digest of the delta training dataset, architectural parameters, and foundation potential."""
    h = hashlib.sha256()
    rp = resolved_params or {}
    r_cut = rp.get("cutoff_radial", getattr(config, "nep_cutoff_radial", 4.5) if config else 4.5)
    a_cut = rp.get("cutoff_angular", getattr(config, "nep_cutoff_angular", 3.5) if config else 3.5)
    n_rad = getattr(config, "nep_n_max_radial", 6) if config else 6
    n_ang = getattr(config, "nep_n_max_angular", 4) if config else 4
    b_size = getattr(config, "nep_basis_size", 8) if config else 8
    l_max = getattr(config, "nep_l_max", 2) if config else 2
    le = rp.get("lambda_e", getattr(config, "nep_lambda_e", "auto") if config else None)
    lf = rp.get("lambda_f", getattr(config, "nep_lambda_f", 1.0) if config else None)
    l1 = rp.get("lambda_1", getattr(config, "nep_lambda_1", "auto") if config else None)
    l2 = rp.get("lambda_2", getattr(config, "nep_lambda_2", "auto") if config else None)
    pop = rp.get("population", getattr(config, "nep_population", 50) if config else 50)
    epw = rp.get("fc_endpoint_weight", getattr(config, "nep_fc_endpoint_weight", "auto") if config else 4.0)
    csize = int(getattr(config, "nep_committee_size", 1)) if config else 1
    rseed = getattr(config, "random_seed", 42) if config else 42

    found_hash = "none"
    if config and getattr(config, "foundation_potential_path", None):
        p = config.foundation_potential_path
        if os.path.isfile(p):
            from .provenance import compute_file_sha256
            found_hash = compute_file_sha256(p) or "empty"

    meta_str = (
        f"neurons={neurons};batch={batch};steps={steps};n={len(delta_frames)};"
        f"rcut={r_cut};acut={a_cut};nrad={n_rad};nang={n_ang};bsize={b_size};lmax={l_max};"
        f"le={le};lf={lf};l1={l1};l2={l2};pop={pop};epw={epw};"
        f"committee={csize};seed={rseed};foundation_sha256={found_hash}"
    )
    h.update(meta_str.encode("utf-8"))
    for fr in delta_frames:
        h.update(np.asarray(fr.positions, dtype=np.float64).tobytes())
        h.update(np.asarray(fr.cell, dtype=np.float64).tobytes())
        h.update(np.asarray(fr.pbc, dtype=bool).tobytes())
        h.update(",".join(fr.get_chemical_symbols()).encode("utf-8"))
        h.update(np.float64(fr.info.get("energy", 0.0)).tobytes())
        h.update(np.float64(fr.info.get("weight", 1.0)).tobytes())
        if "forces" in fr.arrays:
            h.update(np.asarray(fr.arrays["forces"], dtype=np.float64).tobytes())
    return h.hexdigest()


def _is_fc_endpoint(fr: Atoms) -> bool:
    """Returns True for Franck-Condon minimum-energy endpoint frames (lambda=0 or lambda=1)."""
    if fr.info.get("sample_type") != "franck_condon":
        return False
    lam = fr.info.get("lambda")
    fid = str(fr.info.get("frame_id", ""))
    return bool(
        (lam is not None and (abs(float(lam) - 0.0) < 1e-4 or abs(float(lam) - 1.0) < 1e-4))
        or fid in ("fc_00", "fc_01")
    )


def apply_training_frame_weights(
    frames: List[Atoms],
    endpoint_weight: float = 4.0,
    fc_hessian_weight: float = 2.5,
    default_weight: float = 1.0,
) -> List[Atoms]:
    """Assigns GPUMD per-configuration weights prioritizing FC anchors and Hessian frames.

    Preserves any explicit `weight` already attached to `fr.info`.
    """
    weighted = []
    for fr in frames:
        copy_fr = fr.copy()
        if copy_fr.info.get("weight") is None:
            if _is_fc_endpoint(copy_fr):
                copy_fr.info["weight"] = float(endpoint_weight)
            elif copy_fr.info.get("sample_type") == "franck_condon" or bool(copy_fr.info.get("is_hessian", False)):
                copy_fr.info["weight"] = float(fc_hessian_weight)
            else:
                copy_fr.info["weight"] = float(default_weight)
        weighted.append(copy_fr)
    return weighted


def filter_es_state_crossing_outliers(
    labeled_frames_gs: List[Atoms],
    labeled_frames_es: List[Atoms],
    min_pairs: int = 8,
    z_thresh: float = 3.5,
    min_dev_eV: float = 0.65,
    rel_dev_frac: float = 0.35,
    min_gap_floor_eV: float = 0.45,
    min_gap_ratio: float = 0.45,
) -> Tuple[List[Atoms], List[str]]:
    """Filters ES Delta-SCF orbital-crossing outliers using robust Delta E_vert MAD and KS gap collapse."""
    if not labeled_frames_es:
        return [], []
    if not labeled_frames_gs:
        logger.debug("filter_es_state_crossing_outliers: no GS frames supplied; skipping Delta E_vert MAD check.")
    gs_energy_by_id: Dict[str, float] = {}
    for fr in labeled_frames_gs:
        fid = fr.info.get("frame_id")
        if fid is None:
            continue
        try:
            gs_energy_by_id[str(fid)] = get_frame_energy(fr)
        except KeyError:
            continue

    matched_evert: List[Tuple[int, str, float]] = []
    for idx, fr in enumerate(labeled_frames_es):
        fid = fr.info.get("frame_id")
        if fid is None or str(fid) not in gs_energy_by_id:
            continue
        try:
            e_es = get_frame_energy(fr)
        except KeyError:
            continue
        matched_evert.append((idx, str(fid), e_es - gs_energy_by_id[str(fid)]))

    gap_by_idx: Dict[int, float] = {}
    for idx, fr in enumerate(labeled_frames_es):
        raw_gap = fr.info.get("hole_electron_gap_eV")
        if raw_gap is None:
            continue
        try:
            gval = float(raw_gap)
            if np.isfinite(gval):
                gap_by_idx[idx] = gval
        except (TypeError, ValueError):
            continue

    has_enough_evert = len(matched_evert) >= min_pairs
    has_enough_gaps = len(gap_by_idx) >= min_pairs
    if not has_enough_evert and not has_enough_gaps:
        return list(labeled_frames_es), []

    drop_indices = set()
    dropped_ids: List[str] = []
    reasons_by_idx: Dict[int, str] = {}

    if has_enough_evert:
        vals = np.array([item[2] for item in matched_evert], dtype=float)
        median_ev = float(np.median(vals))
        mad = float(np.median(np.abs(vals - median_ev)))
        robust_std = max(1.4826 * mad, 0.05)
        dev_limit = max(min_dev_eV, rel_dev_frac * abs(median_ev), z_thresh * robust_std)
        ev_collapse_floor = max(0.15, 0.25 * median_ev) if median_ev > 0.5 else -np.inf

        for idx, fid, ev in matched_evert:
            fr = labeled_frames_es[idx]
            if fr.info.get("sample_type") in ("franck_condon", "pristine_rattle") or fr.info.get("is_pristine"):
                continue
            collapsed = ev <= ev_collapse_floor
            if collapsed or abs(ev - median_ev) > dev_limit:
                drop_indices.add(idx)
                reasons_by_idx[idx] = (
                    f"Delta E_vert = {ev:.4f} eV (median = {median_ev:.4f} eV, "
                    f"floor = {ev_collapse_floor:.3f} eV, threshold = +/-{dev_limit:.3f} eV)"
                )

    if has_enough_gaps:
        median_gap = float(np.median(list(gap_by_idx.values())))
        if median_gap > 0.5:
            gap_floor = max(min_gap_floor_eV, min_gap_ratio * median_gap)
            for idx, gval in gap_by_idx.items():
                fr = labeled_frames_es[idx]
                if fr.info.get("sample_type") in ("franck_condon", "pristine_rattle") or fr.info.get("is_pristine"):
                    continue
                if gval <= gap_floor:
                    drop_indices.add(idx)
                    gap_msg = f"hole_electron_gap = {gval:.4f} eV <= {gap_floor:.3f} eV (median = {median_gap:.4f} eV)"
                    if idx in reasons_by_idx:
                        reasons_by_idx[idx] = f"{reasons_by_idx[idx]}; {gap_msg}"
                    else:
                        reasons_by_idx[idx] = gap_msg

    if not drop_indices or (len(labeled_frames_es) - len(drop_indices)) < 6:
        if drop_indices:
            logger.warning(
                f"    [!] Skipped filtering {len(drop_indices)} ES outlier(s) because fewer than 6 frames would remain."
            )
        return list(labeled_frames_es), []

    for idx in sorted(drop_indices):
        fid = str(labeled_frames_es[idx].info.get("frame_id", f"frame_{idx}"))
        dropped_ids.append(fid)
        logger.warning(
            f"    [!] Filtering ES Delta-SCF state-crossing outlier '{fid}': {reasons_by_idx[idx]}"
        )

    filtered = [fr for i, fr in enumerate(labeled_frames_es) if i not in drop_indices]
    return filtered, dropped_ids


def filter_gs_collision_outliers(
    labeled_frames_gs: List[Atoms],
    config: Optional[ToolkitConfig] = None,
    min_frames: int = 8,
    max_excess_eV_atom: float = 0.50,
    min_collision_force_eV_A: float = 20.0,
) -> Tuple[List[Atoms], List[str]]:
    """Filters legacy extreme bond-collision rattle frames from GS training/QC (> 0.50 eV/at above min)."""
    if len(labeled_frames_gs) < min_frames:
        return list(labeled_frames_gs), []

    cfg_max_e = getattr(config, "max_sample_energy_above_min_eV_atom", None) if config is not None else None
    eff_max_excess = max(float(max_excess_eV_atom), 4.0 * float(cfg_max_e)) if cfg_max_e else float(max_excess_eV_atom)

    e_pa_by_idx: Dict[int, float] = {}
    for idx, fr in enumerate(labeled_frames_gs):
        try:
            e_val = get_frame_energy(fr)
            nat = max(1, len(fr))
            e_pa = float(e_val) / nat
            if np.isfinite(e_pa):
                e_pa_by_idx[idx] = e_pa
        except KeyError:
            continue

    if len(e_pa_by_idx) < min_frames:
        return list(labeled_frames_gs), []

    min_e_pa = min(e_pa_by_idx.values())
    drop_indices = set()
    reasons_by_idx: Dict[int, str] = {}

    for idx, e_pa in e_pa_by_idx.items():
        fr = labeled_frames_gs[idx]
        if fr.info.get("sample_type") in ("franck_condon", "pristine_rattle") or fr.info.get("is_pristine"):
            continue
        excess = e_pa - min_e_pa
        if excess <= eff_max_excess:
            continue
        try:
            max_f = float(np.max(np.abs(get_frame_forces(fr))))
        except KeyError:
            max_f = 0.0
        if max_f >= float(min_collision_force_eV_A) or excess > 0.75:
            drop_indices.add(idx)
            reasons_by_idx[idx] = f"excess={excess * 1000.0:.1f} meV/atom, max|F|={max_f:.2f} eV/A"

    if not drop_indices or (len(labeled_frames_gs) - len(drop_indices)) < 6:
        if drop_indices:
            logger.warning(
                f"    [!] Skipped filtering {len(drop_indices)} GS collision outlier(s) because fewer than 6 frames would remain."
            )
        return list(labeled_frames_gs), []

    dropped_ids: List[str] = []
    for idx in sorted(drop_indices):
        fid = str(labeled_frames_gs[idx].info.get("frame_id", f"frame_{idx}"))
        dropped_ids.append(fid)
        logger.warning(f"    [!] Filtering GS bond-collision outlier '{fid}': {reasons_by_idx[idx]}")

    filtered = [fr for i, fr in enumerate(labeled_frames_gs) if i not in drop_indices]
    return filtered, dropped_ids


def get_frame_energy(fr: Atoms) -> float:
    """Robustly extracts potential energy from an Atoms object, checking info, calc, and results."""
    e = fr.info.get("energy")
    if e is not None:
        return float(e)
    if fr.calc is not None:
        if hasattr(fr.calc, "results") and "energy" in fr.calc.results:
            return float(fr.calc.results["energy"])
        try:
            return float(fr.get_potential_energy())
        except Exception:
            pass
    raise KeyError(f"Frame {fr.info.get('frame_id', 'unknown')} has no energy in info or calculator.")


def get_frame_forces(fr: Atoms) -> np.ndarray:
    """Robustly extracts forces from an Atoms object, checking arrays, info, calc, and results."""
    if "forces" in fr.arrays:
        return np.asarray(fr.arrays["forces"], dtype=float)
    if "forces" in fr.info and fr.info["forces"] is not None:
        return np.asarray(fr.info["forces"], dtype=float)
    if fr.calc is not None:
        if hasattr(fr.calc, "results") and "forces" in fr.calc.results:
            return np.asarray(fr.calc.results["forces"], dtype=float)
        try:
            return np.asarray(fr.get_forces(), dtype=float)
        except Exception:
            pass
    raise KeyError(f"Frame {fr.info.get('frame_id', 'unknown')} has no forces in arrays or calculator.")


def _prepare_nep_xyz_frames(frames: List[Atoms]) -> List[Atoms]:
    """Builds minimal GPUMD-compatible Atoms objects with only energy, forces, and cell/pbc.

    Strips arbitrary extxyz ``info`` keys (e.g. multiline strings, JSON lists) and extra
    per-atom ``arrays`` (e.g. ``f_base``, ``f_dft``) that mismatch GPUMD's ``Properties``
    header or exceed its single-line comment reader.
    """
    clean_frames: List[Atoms] = []
    for fr in frames:
        clean = Atoms(
            symbols=fr.get_chemical_symbols(),
            positions=np.asarray(fr.positions, dtype=float).copy(),
            cell=np.asarray(fr.cell, dtype=float).copy(),
            pbc=np.asarray(fr.pbc, dtype=bool).copy(),
        )
        clean.info["energy"] = get_frame_energy(fr)
        for opt_key in ("weight", "energy_weight", "virial"):
            if opt_key in fr.info and fr.info[opt_key] is not None:
                clean.info[opt_key] = fr.info[opt_key]
        clean.arrays["forces"] = get_frame_forces(fr)
        clean_frames.append(clean)
    return clean_frames


class DeltaTrainer:
    """Computes delta energies and forces, writes GPUMD training cards, and trains Delta-NEP."""

    def __init__(self, config: ToolkitConfig, calc_foundation=None):
        self.config = config
        if calc_foundation is not None:
            self.calc_foundation = calc_foundation
        elif config.foundation_potential_path and os.path.isfile(config.foundation_potential_path):
            self.calc_foundation = load_foundation_calculator(
                potential_path=config.foundation_potential_path,
                existing_calc=None,
                allow_missing=False,
            )
        else:
            self.calc_foundation = None

    def compute_delta_dataset(
        self,
        labeled_frames: List[Atoms],
        shared_offset_per_atom: Optional[float] = None,
    ) -> List[Atoms]:
        """Computes Delta E and Delta F for each DFT-labeled frame relative to the foundation potential."""
        if not labeled_frames:
            raise RuntimeError("No labeled DFT frames supplied for Delta-NEP baseline extraction.")

        delta_frames = []
        logger.info("\n[-] Evaluating foundation potential to extract Delta E and Delta F...")

        at_eval = None
        for fr in tqdm(labeled_frames, desc="Extracting delta baselines", unit="frame", leave=False):
            e_dft = get_frame_energy(fr)
            f_dft = get_frame_forces(fr)
            fr.info["energy"] = e_dft
            fr.arrays["forces"] = f_dft

            if "e_base" in fr.info and "f_base" in fr.arrays:
                e_base = float(fr.info["e_base"])
                f_base = np.asarray(fr.arrays["f_base"], dtype=float)
            else:
                if self.calc_foundation is None:
                    raise RuntimeError(
                        "Foundation potential calculator (`calc_foundation`) is required to compute Delta baselines."
                    )
                if (
                    at_eval is None
                    or len(at_eval) != len(fr)
                    or at_eval.get_chemical_symbols() != fr.get_chemical_symbols()
                ):
                    at_eval = fr.copy()
                    at_eval.set_constraint()
                    at_eval.calc = self.calc_foundation
                else:
                    at_eval.set_cell(fr.cell)
                    at_eval.set_pbc(fr.pbc)
                    at_eval.set_positions(fr.positions)

                e_base = float(at_eval.get_potential_energy())
                f_base = np.asarray(at_eval.get_forces(), dtype=float)

            delta_e = float(e_dft - e_base)
            delta_f = np.asarray(f_dft - f_base, dtype=float)

            fr_delta = fr.copy()
            fr_delta.calc = None
            fr_delta.info["energy"] = delta_e
            fr_delta.info["e_base"] = e_base
            fr_delta.info["e_dft"] = e_dft
            fr_delta.arrays["forces"] = delta_f
            fr_delta.arrays["f_base"] = f_base
            fr_delta.arrays["f_dft"] = f_dft
            delta_frames.append(fr_delta)

        # Baseline mean energy offset subtraction
        subtract_offset = getattr(self.config, "subtract_mean_energy_offset", True)
        offset_per_atom = 0.0
        if subtract_offset and delta_frames:
            if shared_offset_per_atom is not None:
                offset_per_atom = float(shared_offset_per_atom)
                logger.info(
                    f"[+] Using shared baseline mean energy offset: {offset_per_atom:.4f} eV/atom "
                    f"({offset_per_atom * 1000.0:.1f} meV/atom)"
                )
            else:
                offset_per_atom = float(np.mean([fr.info["energy"] / max(1, len(fr)) for fr in delta_frames]))
                logger.info(
                    f"[+] Subtracted baseline mean energy offset: {offset_per_atom:.4f} eV/atom "
                    f"({offset_per_atom * 1000.0:.1f} meV/atom)"
                )
            for fr in delta_frames:
                fr.info["raw_delta_energy"] = float(fr.info["energy"])
                fr.info["delta_energy_offset_per_atom"] = offset_per_atom
                fr.info["energy"] = float(fr.info["energy"] - len(fr) * offset_per_atom)
        self.energy_offset_per_atom = offset_per_atom

        max_d_f = max(np.abs(f.arrays["forces"]).max() for f in delta_frames)
        mean_d_e = np.mean([abs(f.info["energy"]) for f in delta_frames])
        logger.info(f"[+] Extracted Delta dataset ({len(delta_frames)} frames): Mean |Delta E| = {mean_d_e:.3f} eV, Max |Delta F| = {max_d_f:.3f} eV/A")
        return delta_frames

    def train_delta_nep(
        self,
        delta_frames: List[Atoms],
        force_retrain: bool = False,
        pot_filename: str = "nep_delta.txt",
        subdir: str = "delta_nep_training",
    ) -> str:
        """Writes train.xyz/test.xyz/nep.in, invokes `nep` to train Delta-NEP, and caches the potential."""
        train_dir = os.path.join(self.config.workspace_dir, subdir)
        os.makedirs(train_dir, exist_ok=True)

        seed = self.config.random_seed
        nep_hp = deduce_nep_hyperparameters(delta_frames, self.config)
        logger.info(
            f"[+] Delta-NEP training profile: cutoff=({nep_hp['cutoff_radial']}, {nep_hp['cutoff_angular']}) A, "
            f"lambda_e={nep_hp['lambda_e']}, lambda_f={nep_hp['lambda_f']}, "
            f"reg=({nep_hp['lambda_1']}, {nep_hp['lambda_2']}), pop={nep_hp['population']}, "
            f"fc_endpoint_weight={nep_hp['fc_endpoint_weight']} "
            f"[R_F/E={nep_hp['r_fe']:.1f}, std(dE/N)={nep_hp['std_e_per_atom_eV']*1000:.2f} meV/at, "
            f"rms(dF)={nep_hp['rms_f_eV_A']:.3f} eV/A]"
        )
        weighted_delta = apply_training_frame_weights(
            delta_frames,
            endpoint_weight=nep_hp["fc_endpoint_weight"],
        )
        train_frames, test_frames = stratified_train_test_split(
            weighted_delta, test_fraction=0.20, seed=seed
        )

        pot_dest = os.path.join(self.config.workspace_dir, pot_filename)
        manifest_path = os.path.join(train_dir, "training_manifest.json")
        force = force_retrain or self.config.force_retrain
        effective_batch = min(self.config.nep_batch, len(train_frames))

        # Check cache before overwriting train.xyz / test.xyz / nep.in on disk
        committee_size = int(getattr(self.config, "nep_committee_size", 1))
        pot_base, pot_ext = os.path.splitext(pot_filename)
        committee_ok = all(
            os.path.isfile(os.path.join(self.config.workspace_dir, f"{pot_base}_{m}{pot_ext}"))
            for m in range(committee_size)
        ) if committee_size > 1 else True

        digest = None
        if not force and os.path.isfile(pot_dest) and os.path.isfile(manifest_path) and committee_ok:
            digest = _compute_training_digest(
                weighted_delta,
                self.config.nep_neurons,
                effective_batch,
                self.config.nep_steps,
                config=self.config,
                resolved_params=nep_hp,
            )
            try:
                with open(manifest_path, "r", encoding="utf-8") as f:
                    cached_meta = json.load(f)
                if cached_meta.get("digest") == digest:
                    logger.info(f"\n[i] Reusing cached Delta-NEP potential (dataset & hyperparameters unchanged): {pot_dest}")
                    return pot_dest
            except Exception:
                pass

        ase.io.write(
            os.path.join(train_dir, "train.xyz"),
            _prepare_nep_xyz_frames(train_frames),
            format="extxyz",
        )
        ase.io.write(
            os.path.join(train_dir, "test.xyz"),
            _prepare_nep_xyz_frames(test_frames),
            format="extxyz",
        )

        # Union of chemical symbols across ALL frames to handle vacancies/substitutions safely
        unique_elems = sorted(set().union(*(set(f.get_chemical_symbols()) for f in delta_frames)))
        nep_in = os.path.join(train_dir, "nep.in")
        write_delta_nep_in(
            nep_in,
            unique_elems,
            neurons=self.config.nep_neurons,
            batch=effective_batch,
            steps=self.config.nep_steps,
            cutoff_radial=nep_hp["cutoff_radial"],
            cutoff_angular=nep_hp["cutoff_angular"],
            n_max_radial=self.config.nep_n_max_radial,
            n_max_angular=self.config.nep_n_max_angular,
            basis_size=self.config.nep_basis_size,
            l_max=self.config.nep_l_max,
            lambda_e=nep_hp["lambda_e"],
            lambda_f=nep_hp["lambda_f"],
            lambda_1=nep_hp["lambda_1"],
            lambda_2=nep_hp["lambda_2"],
            population=nep_hp["population"],
        )

        logger.info(f"\n[-] Training Delta-NEP on GPU (train={len(train_frames)}, test={len(test_frames)}, steps={self.config.nep_steps})...")
        t0 = time.time()
        nep_cmd = resolve_nep_executable(self.config.nep_exe)
        nep_args = [sys.executable, nep_cmd] if nep_cmd.endswith(".py") else [nep_cmd]

        def _clean_nep_artifacts(target_dir: str) -> None:
            for fname in (
                "loss.out",
                "nep.restart",
                "nep.txt",
                "energy_train.out",
                "energy_test.out",
                "force_train.out",
                "force_test.out",
                "stress_train.out",
                "stress_test.out",
                "virial_train.out",
                "virial_test.out",
            ):
                fpath = os.path.join(target_dir, fname)
                if os.path.isfile(fpath):
                    try:
                        os.remove(fpath)
                    except OSError:
                        pass

        _clean_nep_artifacts(train_dir)
        loss_out = os.path.join(train_dir, "loss.out")

        total_steps = self.config.nep_steps
        pbar = tqdm(total=total_steps, desc="Training Delta-NEP", unit="gen", leave=False)
        stop_event = threading.Event()

        def _monitor_loss():
            last_gen = 0
            while not stop_event.is_set():
                if os.path.isfile(loss_out):
                    try:
                        with open(loss_out, "r", encoding="utf-8", errors="replace") as lf:
                            lines = lf.readlines()
                        for line in reversed(lines[-5:]):
                            parts = line.strip().split()
                            if parts and parts[0].isdigit():
                                cur_gen = int(parts[0])
                                if cur_gen > last_gen:
                                    advance = min(cur_gen - last_gen, max(0, total_steps - last_gen))
                                    pbar.update(advance)
                                    last_gen = cur_gen
                                break
                    except Exception:
                        pass
                stop_event.wait(0.25)

        monitor_thread = threading.Thread(target=_monitor_loss, daemon=True)
        monitor_thread.start()

        try:
            res = subprocess.run(nep_args, cwd=train_dir, capture_output=True, text=True)
        finally:
            stop_event.set()
            monitor_thread.join(timeout=2.0)
            pbar.close()

        if res.returncode != 0:
            raise RuntimeError(f"NEP training failed using '{nep_cmd}':\n{res.stderr}\n{res.stdout}")

        logger.info(f"[+] Delta-NEP training completed in {time.time()-t0:.2f} s")

        pot_src = os.path.join(train_dir, "nep.txt")
        if os.path.isfile(pot_src):
            shutil.copy2(pot_src, pot_dest)
        else:
            raise FileNotFoundError(f"Trained NEP potential '{pot_src}' was not found after training.")
        logger.info(f"[+] Trained Delta-NEP saved: {pot_dest}")

        # Save baseline energy offset sidecar
        inferred_offset = delta_frames[0].info.get("delta_energy_offset_per_atom") if delta_frames else None
        offset_val = float(inferred_offset) if inferred_offset is not None else getattr(self, "energy_offset_per_atom", 0.0)
        offset_data = {
            "energy_offset_per_atom_eV": offset_val,
            "n_frames": len(delta_frames),
        }
        with open(pot_dest + ".offset.json", "w", encoding="utf-8") as f:
            json.dump(offset_data, f, indent=2)
        with open(os.path.join(train_dir, "delta_offset.json"), "w", encoding="utf-8") as f:
            json.dump(offset_data, f, indent=2)

        # Committee ensemble training if committee_size > 1
        committee_pots: List[str] = [pot_dest]

        if committee_size > 1:
            logger.info(f"\n[-] Training Delta-NEP committee ensemble of size {committee_size}...")
            # model 0 is the primary potential already trained
            shutil.copy2(pot_dest, os.path.join(self.config.workspace_dir, f"{pot_base}_0{pot_ext}"))
            with open(os.path.join(self.config.workspace_dir, f"{pot_base}_0{pot_ext}.offset.json"), "w", encoding="utf-8") as f:
                json.dump(offset_data, f, indent=2)

            # Pin anchor frames (lambda=0, lambda=1) in all bootstrap members
            anchor_train = [fr for fr in train_frames if _is_fc_endpoint(fr)]
            non_anchor_train = [fr for fr in train_frames if not _is_fc_endpoint(fr)]

            for m in range(1, committee_size):
                m_dir = os.path.join(train_dir, f"model_{m}")
                os.makedirs(m_dir, exist_ok=True)
                rng_m = np.random.RandomState(seed + m * 37 + 101)
                if non_anchor_train:
                    boot_idx = rng_m.choice(len(non_anchor_train), size=len(non_anchor_train), replace=True)
                    m_train_frames = anchor_train + [non_anchor_train[i] for i in boot_idx]
                else:
                    m_train_frames = list(train_frames)
                ase.io.write(
                    os.path.join(m_dir, "train.xyz"),
                    _prepare_nep_xyz_frames(m_train_frames),
                    format="extxyz",
                )
                ase.io.write(
                    os.path.join(m_dir, "test.xyz"),
                    _prepare_nep_xyz_frames(test_frames),
                    format="extxyz",
                )
                m_nep_in = os.path.join(m_dir, "nep.in")
                write_delta_nep_in(
                    m_nep_in,
                    unique_elems,
                    neurons=self.config.nep_neurons,
                    batch=effective_batch,
                    steps=self.config.nep_steps,
                    cutoff_radial=nep_hp["cutoff_radial"],
                    cutoff_angular=nep_hp["cutoff_angular"],
                    n_max_radial=self.config.nep_n_max_radial,
                    n_max_angular=self.config.nep_n_max_angular,
                    basis_size=self.config.nep_basis_size,
                    l_max=self.config.nep_l_max,
                    lambda_e=nep_hp["lambda_e"],
                    lambda_f=nep_hp["lambda_f"],
                    lambda_1=nep_hp["lambda_1"],
                    lambda_2=nep_hp["lambda_2"],
                    population=nep_hp["population"],
                )
                _clean_nep_artifacts(m_dir)
                m_res = subprocess.run(nep_args, cwd=m_dir, capture_output=True, text=True)
                if m_res.returncode != 0:
                    raise RuntimeError(f"Committee member {m} training failed:\n{m_res.stderr}\n{m_res.stdout}")
                m_src = os.path.join(m_dir, "nep.txt")
                m_dest = os.path.join(self.config.workspace_dir, f"{pot_base}_{m}{pot_ext}")
                if os.path.isfile(m_src):
                    shutil.copy2(m_src, m_dest)
                    with open(m_dest + ".offset.json", "w", encoding="utf-8") as f:
                        json.dump(offset_data, f, indent=2)
                    committee_pots.append(m_dest)
                else:
                    raise FileNotFoundError(f"Committee member {m} potential '{m_src}' not found.")
            logger.info(f"[+] Committee ensemble trained: {len(committee_pots)} potentials")

        if digest is None:
            digest = _compute_training_digest(
                weighted_delta,
                self.config.nep_neurons,
                effective_batch,
                self.config.nep_steps,
                config=self.config,
                resolved_params=nep_hp,
            )
        manifest_data = {
            "digest": digest,
            "n_frames": len(delta_frames),
            "n_train": len(train_frames),
            "n_test": len(test_frames),
            "neurons": self.config.nep_neurons,
            "batch": effective_batch,
            "steps": self.config.nep_steps,
            "committee_size": committee_size,
            "hyperparameters": nep_hp,
            "timestamp": time.time(),
        }
        with open(manifest_path, "w", encoding="utf-8") as f:
            json.dump(manifest_data, f, indent=2)

        return pot_dest


def plot_delta_nep_parity(
    qc_gs: Dict[str, Any],
    qc_es: Optional[Dict[str, Any]] = None,
    save_path: Optional[str] = None,
) -> str:
    """Exports a publication-ready dual-panel parity plot for Delta-NEP potentials.

    Columns:
      - Left column: Ground State (GS)
      - Right column (if available): Optical Excited State (ES)
    Rows:
      - Top row: Energy parity (DFT vs Hybrid Delta-NEP)
      - Bottom row: Force component parity (DFT vs Hybrid Delta-NEP)
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    n_cols = 2 if qc_es is not None else 1
    fig, axes = plt.subplots(2, n_cols, figsize=(5.5 * n_cols, 10.0), squeeze=False)

    states = [("Ground State (GS)", qc_gs)]
    if qc_es is not None:
        states.append(("Excited State (ES)", qc_es))

    for col, (state_name, qc_data) in enumerate(states):
        parity = qc_data.get("parity_data", {})
        train_p = parity.get("train", {})
        test_p = parity.get("test", {})

        # 1. Energy Parity (Top Row)
        ax_e = axes[0, col]
        e_tr_true = np.array(train_p.get("e_true", []))
        e_tr_pred = np.array(train_p.get("e_pred", []))
        e_te_true = np.array(test_p.get("e_true", []))
        e_te_pred = np.array(test_p.get("e_pred", []))

        all_e_parts = [arr for arr in (e_tr_true, e_tr_pred, e_te_true, e_te_pred) if len(arr) > 0]
        all_e = np.concatenate(all_e_parts) if all_e_parts else np.array([0.0])
        e_min = float(np.min(all_e)) - 0.05
        e_max = float(np.max(all_e)) + 0.05

        ax_e.plot([e_min, e_max], [e_min, e_max], "k--", alpha=0.6, label="Ideal (y = x)")
        if len(e_tr_true) > 0:
            ax_e.scatter(
                e_tr_true,
                e_tr_pred,
                color="#1f77b4",
                alpha=0.6,
                s=25,
                label=f"Train (RMSE: {qc_data.get('train_energy_rmse_meV_atom', 0.0):.1f} meV/at)",
            )
        if len(e_te_true) > 0:
            ax_e.scatter(
                e_te_true,
                e_te_pred,
                color="#ff7f0e",
                marker="s",
                alpha=0.8,
                s=35,
                label=f"Test (RMSE: {qc_data.get('test_energy_rmse_meV_atom', 0.0):.1f} meV/at)",
            )

        ax_e.set_xlim(e_min, e_max)
        ax_e.set_ylim(e_min, e_max)
        ax_e.set_xlabel(r"DFT Potential Energy $E_{\mathrm{DFT}}$ (eV)")
        ax_e.set_ylabel(r"Hybrid Potential Energy $E_{\mathrm{Hyb}}$ (eV)")
        ax_e.set_title(f"{state_name} - Energy Parity")
        ax_e.grid(True, linestyle=":", alpha=0.5)
        ax_e.legend(loc="upper left", framealpha=0.9, fontsize=9)

        # 2. Force Parity (Bottom Row)
        ax_f = axes[1, col]
        f_tr_true = np.array(train_p.get("f_true", [])).flatten()
        f_tr_pred = np.array(train_p.get("f_pred", [])).flatten()
        f_te_true = np.array(test_p.get("f_true", [])).flatten()
        f_te_pred = np.array(test_p.get("f_pred", [])).flatten()

        all_f_parts = [arr for arr in (f_tr_true, f_tr_pred, f_te_true, f_te_pred) if len(arr) > 0]
        all_f = np.concatenate(all_f_parts) if all_f_parts else np.array([-1.0, 1.0])
        f_lim = max(0.5, float(np.max(np.abs(all_f))) * 1.1)

        ax_f.plot([-f_lim, f_lim], [-f_lim, f_lim], "k--", alpha=0.6, label="Ideal (y = x)")
        if len(f_tr_true) > 0:
            idx_sub = np.linspace(0, len(f_tr_true) - 1, min(2000, len(f_tr_true)), dtype=int)
            ax_f.scatter(
                f_tr_true[idx_sub],
                f_tr_pred[idx_sub],
                color="#1f77b4",
                alpha=0.3,
                s=15,
                label=f"Train (RMSE: {qc_data.get('train_force_rmse_eV_A', 0.0):.3f} eV/Å)",
            )
        if len(f_te_true) > 0:
            idx_sub_te = np.linspace(0, len(f_te_true) - 1, min(1000, len(f_te_true)), dtype=int)
            ax_f.scatter(
                f_te_true[idx_sub_te],
                f_te_pred[idx_sub_te],
                color="#ff7f0e",
                marker="s",
                alpha=0.5,
                s=20,
                label=f"Test (RMSE: {qc_data.get('test_force_rmse_eV_A', 0.0):.3f} eV/Å)",
            )

        ax_f.set_xlim(-f_lim, f_lim)
        ax_f.set_ylim(-f_lim, f_lim)
        ax_f.set_xlabel(r"DFT Force Component $F_{i,\alpha}$ (eV/Å)")
        ax_f.set_ylabel(r"Hybrid Force Component $F_{i,\alpha}$ (eV/Å)")
        ax_f.set_title(f"{state_name} - Force Parity")
        ax_f.grid(True, linestyle=":", alpha=0.5)
        ax_f.legend(loc="upper left", framealpha=0.9, fontsize=9)

    plt.tight_layout()
    if save_path:
        os.makedirs(os.path.dirname(os.path.abspath(save_path)), exist_ok=True)
        plt.savefig(save_path, dpi=200)
    plt.close(fig)
    return save_path or ""


def evaluate_delta_nep_quality_control(
    calc_hybrid: HybridDefectCalculator,
    labeled_frames: List[Atoms],
    at_gs: Atoms,
    workspace_dir: str,
    config: ToolkitConfig,
    test_fraction: float = 0.20,
    state_label: str = "ground_state",
    at_ref: Optional[Atoms] = None,
    pre_refinement_force: Optional[float] = None,
    refinement_displacement: Optional[float] = None,
    write_files: bool = True,
) -> Dict[str, Any]:
    """Computes comprehensive Quality Control metrics for the trained Delta-NEP potential.

    Evaluates:
      1. Train and held-out test energy RMSE (meV/atom) and force RMSE (eV/A).
      2. Residual forces on the DFT minimum geometry (pre- and post-refinement).
      3. Relative displacement introduced by any hybrid equilibrium refinement.
      4. Force RMSE on small-amplitude displacement frames (<= 0.05 A).
      5. Energy agreement along the Franck-Condon path (referenced to lambda=0.0) and Delta E_rel.
      6. Quality threshold gates:
         - max_test_force_rmse_eV_A
         - max_gs_residual_force_eV_A
         - max_refinement_displacement_A
         - max_fc_path_error_meV
         - max_erel_error_pct
         - max_small_displacement_force_rmse_eV_A

    Writes `delta_nep_qc_report.json` and `delta_nep_parity.json` to `workspace_dir`.

    Returns
    -------
    Dict[str, Any]
        Quality Control evaluation dictionary.
    """
    logger.info(f"\n[-] Evaluating Delta-NEP Quality Control for {state_label} (train/test parity & gates)...")

    seed = config.random_seed
    train_frames, test_frames = stratified_train_test_split(
        labeled_frames, test_fraction=test_fraction, seed=seed
    )
    if not test_frames:
        test_frames = list(train_frames)

    target_ref = at_ref if at_ref is not None else at_gs

    _eval_cache: Dict[int, Tuple[float, np.ndarray]] = {}

    def _eval_single_frame(fr: Atoms) -> Tuple[float, np.ndarray]:
        key = id(fr)
        if key not in _eval_cache:
            at = fr.copy()
            at.set_constraint()
            at.calc = calc_hybrid
            ep = float(at.get_potential_energy())
            fp = np.asarray(at.get_forces(), dtype=float)
            _eval_cache[key] = (ep, fp)
        return _eval_cache[key]

    def _eval_frames(frames: List[Atoms]):
        e_true = []
        e_pred = []
        f_true_list = []
        f_pred_list = []
        for fr in frames:
            ep, fp = _eval_single_frame(fr)
            try:
                et = get_frame_energy(fr)
            except KeyError:
                et = ep
            try:
                ft = get_frame_forces(fr)
            except KeyError:
                ft = fp.copy()
            e_true.append(et)
            e_pred.append(ep)
            f_true_list.append(ft)
            f_pred_list.append(fp)
        e_true_arr = np.array(e_true)
        e_pred_arr = np.array(e_pred)
        n_atoms_arr = np.array([max(1, len(f)) for f in frames], dtype=float)
        e_err_per_atom_meV = ((e_pred_arr - e_true_arr) / n_atoms_arr) * 1000.0 if len(frames) > 0 else np.empty(0)
        e_rmse_meV = float(np.sqrt(np.mean(e_err_per_atom_meV ** 2))) if len(e_err_per_atom_meV) > 0 else 0.0

        f_true_all = np.concatenate(f_true_list, axis=0) if f_true_list else np.empty((0, 3))
        f_pred_all = np.concatenate(f_pred_list, axis=0) if f_pred_list else np.empty((0, 3))
        f_rmse = float(np.sqrt(np.mean((f_pred_all - f_true_all) ** 2))) if len(f_true_all) > 0 else 0.0

        return {
            "energy_rmse_meV_atom": e_rmse_meV,
            "force_rmse_eV_A": f_rmse,
            "e_true": e_true_arr.tolist(),
            "e_pred": e_pred_arr.tolist(),
            "f_true": f_true_all.tolist(),
            "f_pred": f_pred_all.tolist(),
        }

    train_res = _eval_frames(train_frames)
    test_res = _eval_frames(test_frames)

    # Small displacement frames force evaluation (with COM-drift removal)
    small_disp_frames = []
    if target_ref is not None:
        from .defect_builder import mic_displacement
        ref_syms = target_ref.get_chemical_symbols()
        for fr in labeled_frames:
            if len(fr) == len(target_ref) and fr.get_chemical_symbols() == ref_syms:
                try:
                    dr = mic_displacement(fr.positions, target_ref.positions, target_ref.cell, pbc=target_ref.pbc)
                    dr = dr - np.mean(dr, axis=0)
                    rms_dr = float(np.sqrt(np.mean(np.sum(dr ** 2, axis=1))))
                    if rms_dr <= 0.05:
                        small_disp_frames.append(fr)
                except Exception:
                    pass

    if small_disp_frames:
        small_disp_res = _eval_frames(small_disp_frames)
        small_disp_force_rmse = small_disp_res["force_rmse_eV_A"]
        gate_small_disp_force = small_disp_force_rmse <= config.max_small_displacement_force_rmse_eV_A
    else:
        small_disp_force_rmse = None
        gate_small_disp_force = True

    # Franck-Condon path verification (referenced to lambda = 0.0)
    fc_frames = [f for f in labeled_frames if f.info.get("sample_type") == "franck_condon"]
    fc_max_err_meV = 0.0
    fc_max_err_meV_atom = 0.0
    erel_err_meV = 0.0
    erel_err_pct = 0.0
    erel_dft = 0.0
    erel_hyb = 0.0
    f0 = None
    f1 = None

    if fc_frames:
        fc_frames.sort(key=lambda f: float(f.info.get("lambda", 0.0)))
        # Locate lambda = 0.0 frame as physical ground state reference
        f0 = next(
            (f for f in fc_frames if abs(float(f.info.get("lambda", 999.0)) - 0.0) < 1e-4),
            min(fc_frames, key=lambda f: abs(float(f.info.get("lambda", 0.0)) - 0.0)),
        )
        e0_hyb, _ = _eval_single_frame(f0)
        e0_dft = get_frame_energy(f0)

        fc_errs = []
        for fr in fc_frames:
            eh_abs, _ = _eval_single_frame(fr)
            eh = eh_abs - e0_hyb
            ed = get_frame_energy(fr) - e0_dft
            fc_errs.append(abs(eh - ed) * 1000.0)
        fc_max_err_meV = float(np.max(fc_errs))
        fc_max_err_meV_atom = float(fc_max_err_meV / max(1, len(f0)))

        # Check lambda=1 frame
        f1 = next((f for f in fc_frames if abs(float(f.info.get("lambda", 999.0)) - 1.0) < 1e-4), None)
        if f1 is not None:
            e1_hyb, _ = _eval_single_frame(f1)
            erel_hyb = float(e1_hyb - e0_hyb)
            erel_dft = float(get_frame_energy(f1) - e0_dft)
            erel_err_meV = float(abs(erel_hyb - erel_dft) * 1000.0)
            if abs(erel_dft) > 1e-5:
                erel_err_pct = float(erel_err_meV / (abs(erel_dft) * 1000.0) * 100.0)
            else:
                erel_err_pct = 0.0 if erel_err_meV <= 1e-6 else float("inf")

    # Residual force magnitude at post-refinement equilibrium
    at_eval = at_gs.copy()
    at_eval.set_constraint()
    at_eval.calc = calc_hybrid
    res_f = np.asarray(at_eval.get_forces(), dtype=float)
    calc_res_force = float(np.abs(res_f).max()) if len(res_f) > 0 else 0.0

    eff_pre_ref_force = float(pre_refinement_force) if pre_refinement_force is not None else calc_res_force
    gate_residual_force = calc_res_force <= config.max_gs_residual_force_eV_A

    gate_refinement_disp = (
        (float(refinement_displacement) <= config.max_refinement_displacement_A)
        if refinement_displacement is not None
        else True
    )

    gate_test_force = test_res["force_rmse_eV_A"] <= config.max_test_force_rmse_eV_A
    n_ref_atoms = len(f0) if f0 is not None else max(1, len(at_gs))
    explicit_fc_gate = getattr(config, "max_fc_path_error_meV", None)
    per_atom_fc_gate = float(getattr(config, "max_fc_path_error_meV_per_atom", 0.5))
    eff_fc_gate_meV = (
        float(explicit_fc_gate)
        if explicit_fc_gate is not None
        else float(max(35.0, per_atom_fc_gate * n_ref_atoms))
    )
    gate_fc_path = (fc_max_err_meV <= eff_fc_gate_meV) if fc_frames else True
    max_erel_meV = getattr(config, "max_erel_error_meV", None)
    gate_erel = (
        (erel_err_pct <= config.max_erel_error_pct)
        or (max_erel_meV is not None and erel_err_meV <= float(max_erel_meV))
    ) if (fc_frames and f1 is not None) else True

    qc_passed = bool(
        gate_test_force
        and gate_residual_force
        and gate_refinement_disp
        and gate_fc_path
        and gate_erel
        and gate_small_disp_force
    )

    logger.info("-" * 78)
    logger.info(f"[+] DELTA-NEP QUALITY CONTROL REPORT ({state_label.upper()}):")
    logger.info(
        f"    • Train Energy RMSE: {train_res['energy_rmse_meV_atom']:.2f} meV/atom | "
        f"Force RMSE: {train_res['force_rmse_eV_A']:.4f} eV/A"
    )
    logger.info(
        f"    • Test Energy RMSE:  {test_res['energy_rmse_meV_atom']:.2f} meV/atom | "
        f"Force RMSE: {test_res['force_rmse_eV_A']:.4f} eV/A "
        f"(Gate <= {config.max_test_force_rmse_eV_A:.3f} eV/A: {'PASSED' if gate_test_force else 'FAILED'})"
    )
    if small_disp_force_rmse is not None:
        logger.info(
            f"    • Small-Disp Force RMSE: {small_disp_force_rmse:.4f} eV/A "
            f"(Gate <= {config.max_small_displacement_force_rmse_eV_A:.3f} eV/A: {'PASSED' if gate_small_disp_force else 'FAILED'})"
        )
    pre_info = (
        f" | Pre-refinement: {eff_pre_ref_force:.4f} eV/A"
        if pre_refinement_force is not None
        else ""
    )
    logger.info(
        f"    • Post-Refinement Residual Force: {calc_res_force:.4f} eV/A "
        f"(Gate <= {config.max_gs_residual_force_eV_A:.3f} eV/A: {'PASSED' if gate_residual_force else 'FAILED'})"
        + pre_info
    )
    if refinement_displacement is not None:
        logger.info(
            f"    • Refinement Displacement: {refinement_displacement:.4f} A "
            f"(Gate <= {config.max_refinement_displacement_A:.3f} A: {'PASSED' if gate_refinement_disp else 'FAILED'})"
        )
    if fc_frames:
        erel_gate_str = f"<= {config.max_erel_error_pct:.1f}%"
        if max_erel_meV is not None:
            erel_gate_str += f" or <= {float(max_erel_meV):.1f} meV"
        logger.info(
            f"    • FC Path Max Error: {fc_max_err_meV:.2f} meV ({fc_max_err_meV_atom:.2f} meV/atom, "
            f"Gate <= {eff_fc_gate_meV:.1f} meV: {'PASSED' if gate_fc_path else 'FAILED'}) | "
            f"Delta E_rel Error: {erel_err_meV:.2f} meV / {erel_err_pct:.1f}% (Gate {erel_gate_str}: {'PASSED' if gate_erel else 'FAILED'})"
        )
    logger.info(f"    • QC Gate Overall Status: {'PASSED' if qc_passed else 'FAILED'}")
    logger.info("-" * 78)

    parity_data = {
        "train": {
            "e_true": train_res["e_true"],
            "e_pred": train_res["e_pred"],
            "f_true": train_res["f_true"],
            "f_pred": train_res["f_pred"],
        },
        "test": {
            "e_true": test_res["e_true"],
            "e_pred": test_res["e_pred"],
            "f_true": test_res["f_true"],
            "f_pred": test_res["f_pred"],
        },
    }

    qc_report = {
        "state_label": state_label,
        "qc_passed": qc_passed,
        "train_energy_rmse_meV_atom": train_res["energy_rmse_meV_atom"],
        "train_force_rmse_eV_A": train_res["force_rmse_eV_A"],
        "test_energy_rmse_meV_atom": test_res["energy_rmse_meV_atom"],
        "test_force_rmse_eV_A": test_res["force_rmse_eV_A"],
        "small_disp_force_rmse_eV_A": small_disp_force_rmse,
        "gs_residual_force_max_eV_A": calc_res_force,
        "pre_refinement_force_eV_A": eff_pre_ref_force,
        "refinement_displacement_A": refinement_displacement,
        "fc_path_energy_max_err_meV": fc_max_err_meV,
        "fc_path_energy_max_err_meV_atom": fc_max_err_meV_atom,
        "delta_erel_dft_eV": erel_dft,
        "delta_erel_hybrid_eV": erel_hyb,
        "delta_erel_error_meV": erel_err_meV,
        "delta_erel_error_pct": erel_err_pct,
        "thresholds": {
            "max_test_force_rmse_eV_A": config.max_test_force_rmse_eV_A,
            "max_gs_residual_force_eV_A": config.max_gs_residual_force_eV_A,
            "max_refinement_displacement_A": config.max_refinement_displacement_A,
            "max_fc_path_error_meV": eff_fc_gate_meV,
            "max_fc_path_error_meV_per_atom": per_atom_fc_gate,
            "max_erel_error_pct": config.max_erel_error_pct,
            "max_erel_error_meV": float(max_erel_meV) if max_erel_meV is not None else None,
            "max_small_displacement_force_rmse_eV_A": config.max_small_displacement_force_rmse_eV_A,
        },
        "gates": {
            "test_force_rmse_gate": gate_test_force,
            "gs_residual_force_gate": gate_residual_force,
            "refinement_displacement_gate": gate_refinement_disp,
            "fc_path_energy_gate": gate_fc_path,
            "erel_error_gate": gate_erel,
            "small_disp_force_gate": gate_small_disp_force,
        },
        "is_committee": getattr(calc_hybrid, "is_committee", False),
        "committee_size": (
            len(getattr(calc_hybrid, "calc_deltas", []))
            if getattr(calc_hybrid, "is_committee", False)
            else 1
        ),
        "parity_data": parity_data,
    }

    if write_files:
        suffix = f"_{state_label}" if state_label != "ground_state" else ""
        report_path = os.path.join(workspace_dir, f"delta_nep_qc_report{suffix}.json")
        with open(report_path, "w", encoding="utf-8") as f:
            json.dump(qc_report, f, indent=2)

        parity_path = os.path.join(workspace_dir, f"delta_nep_parity{suffix}.json")
        with open(parity_path, "w", encoding="utf-8") as f:
            json.dump(parity_data, f, indent=2)

    if not qc_passed and not getattr(config, "allow_fallbacks", False):
        failed_gates = [k for k, v in qc_report["gates"].items() if not v]
        raise ValueError(
            f"Delta-NEP Quality Gate Failed for {state_label}: {', '.join(failed_gates)}. "
            f"(Test force RMSE: {test_res['force_rmse_eV_A']:.4f} eV/A [gate <= {config.max_test_force_rmse_eV_A}], "
            f"Residual force: {calc_res_force:.4f} eV/A [gate <= {config.max_gs_residual_force_eV_A}]). "
            "Set allow_fallbacks=True to continue despite quality gate violation."
        )

    return qc_report
