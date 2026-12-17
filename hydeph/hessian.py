"""Harmonic supercell embedding, ASR translation projection, and Hessian utilities."""

from __future__ import annotations

import os
import sys
import copy
import hashlib
import logging
from typing import Any, Optional, Tuple
import numpy as np
import ase.io
from ase import Atoms

from .config import ToolkitConfig
from .defect_builder import DefectBuilder, detect_defect_sites, mic_displacement
from .quantum_lineshape import _wigner_seitz_radius

logger = logging.getLogger(__name__)


def _apply_defect_sites_to_supercell(
    pristine_small: Atoms,
    at_gs: Atoms,
    at_large: Atoms,
    c_small: np.ndarray,
    c_large: np.ndarray,
) -> None:
    """Applies vacancies, substitutions, and interstitials detected on `at_gs` into `at_large`."""
    res = detect_defect_sites(pristine_small, at_gs)
    del_indices: set[int] = set()
    rel_pos_large = mic_displacement(at_large.positions, c_large, at_large.cell)

    for vac in res["vacancies"]:
        r_rel = vac["position"] - c_small
        dists = np.linalg.norm(rel_pos_large - r_rel, axis=1)
        idx = int(np.argmin(dists))
        if dists[idx] < 0.8 and at_large[idx].symbol == vac["symbol"]:
            del_indices.add(idx)

    for sub in res["substitutions"]:
        r_rel = sub["position"] - c_small
        dists = np.linalg.norm(rel_pos_large - r_rel, axis=1)
        idx = int(np.argmin(dists))
        if dists[idx] < 0.8 and at_large[idx].symbol == sub["from_symbol"]:
            at_large[idx].symbol = sub["to_symbol"]

    for idx in sorted(del_indices, reverse=True):
        del at_large[idx]

    cell_large = np.asarray(at_large.cell, dtype=float)
    pbc_large = np.asarray(at_large.pbc, dtype=bool)
    for inter in res.get("interstitials", []):
        r_rel = mic_displacement([inter["position"]], c_small, at_gs.cell)[0]
        new_pos = np.asarray(c_large, dtype=float) + r_rel
        # Check for duplicates before inserting interstitial
        if len(at_large) > 0:
            d_exist = np.linalg.norm(mic_displacement(at_large.positions, new_pos, cell_large, pbc=pbc_large), axis=1)
            if float(np.min(d_exist)) < 0.35:
                continue
        at_large.append(inter["symbol"])
        at_large.positions[-1] = new_pos


def _compute_hessian_fingerprint(atoms: Atoms, calc: Any, delta: float = 0.01) -> str:
    """Computes a SHA256 fingerprint of geometry and calculator forces to detect stale Vibrations caches."""
    h = hashlib.sha256()
    h.update(f"delta={delta};nat={len(atoms)}".encode("utf-8"))
    h.update(np.asarray(atoms.positions, dtype=np.float64).tobytes())
    h.update(np.asarray(atoms.cell, dtype=np.float64).tobytes())
    h.update(",".join(atoms.get_chemical_symbols()).encode("utf-8"))

    try:
        at_probe = atoms.copy()
        if len(at_probe) > 0:
            at_probe.positions[0, 0] += float(delta)
        at_probe.calc = calc
        e_val = float(at_probe.get_potential_energy())
        f_val = np.asarray(at_probe.get_forces(), dtype=np.float64)
        h.update(np.float64(e_val).tobytes())
        h.update(f_val.tobytes())
    except Exception:
        pass
    return h.hexdigest()


def apply_acoustic_sum_rule_and_projection(H_2d: np.ndarray, atoms: Atoms) -> np.ndarray:
    """Enforces Acoustic Sum Rule (ASR) translational invariance and projects zero modes in O((3N)^2)."""
    natoms = len(atoms)
    masses = atoms.get_masses()
    if natoms == 0 or not np.all(masses > 0):
        return H_2d

    H_4d = H_2d.reshape(natoms, 3, natoms, 3).copy()

    # Hermitian symmetrization in 4D: Phi_ij^{a,b} = Phi_ji^{b,a}
    H_4d = 0.5 * (H_4d + H_4d.transpose(2, 3, 0, 1))

    # Tensorial Acoustic Sum Rule (ASR): sum_j Phi_ij^{a,b} = 0
    row_sums = np.sum(H_4d, axis=2)
    diag_idx = np.arange(natoms)
    H_4d[diag_idx, :, diag_idx, :] -= row_sums
    H_4d = 0.5 * (H_4d + H_4d.transpose(2, 3, 0, 1))
    H_clean = H_4d.reshape(3 * natoms, 3 * natoms)

    # Rank-3 rigid translation projection on mass-weighted dynamical matrix D:
    # (I - T T^T) D (I - T T^T) = D - D T T^T - T (D T)^T + T (T^T D T) T^T
    m_rep = np.repeat(masses, 3)
    m_sqrt = np.sqrt(m_rep)
    m_inv_sqrt = 1.0 / m_sqrt
    m_tot = float(np.sum(masses))

    D = (H_clean * m_inv_sqrt[:, None]) * m_inv_sqrt[None, :]
    T_cols = np.zeros((3 * natoms, 3), dtype=float)
    sqrt_w = np.sqrt(masses / m_tot)
    for ax in range(3):
        T_cols[ax::3, ax] = sqrt_w

    DT = D @ T_cols
    TDT = T_cols.T @ DT
    D_proj = D - DT @ T_cols.T - T_cols @ DT.T + T_cols @ TDT @ T_cols.T
    D_proj = 0.5 * (D_proj + D_proj.T)

    return (D_proj * m_sqrt[:, None]) * m_sqrt[None, :]


def embed_phonon_supercell(
    at_gs: Atoms,
    at_es: Atoms,
    config: ToolkitConfig,
    calc_gs: Any,
    calc_es: Optional[Any] = None,
) -> Tuple[Atoms, np.ndarray, Optional[np.ndarray]]:
    """Embeds a relaxed defect from the DFT supercell into a larger pristine supercell for phonon calculations."""
    from ase.optimize import BFGS, LBFGS

    ls_mod = sys.modules.get("hydeph.lineshape")
    attach_lcom_fn = getattr(ls_mod, "attach_layer_com_constraint", None)
    if attach_lcom_fn is None:
        from .anharmonic_md import attach_layer_com_constraint as attach_lcom_fn

    pristine_uc = ase.io.read(config.pristine_cell_path)
    rep_cfg = config.phonon_supercell_repeat
    if isinstance(rep_cfg, str) and rep_cfg.strip().lower() == "auto":
        from .system_profile import resolve_phonon_supercell_repeat

        rep_large = resolve_phonon_supercell_repeat(
            pristine_uc,
            calc_bulk=calc_gs,
            min_repeat=getattr(config, "supercell_repeat", (1, 1, 1)),
        )
    else:
        rep_large = tuple(int(x) for x in rep_cfg)
    logger.info(f"\n[-] Embedding defect into large phonon supercell (repeat={rep_large})...")
    pristine_large = pristine_uc.repeat(rep_large)

    pristine_small = pristine_uc.repeat(config.supercell_repeat)
    defect_info = detect_defect_sites(pristine_small, at_gs)
    c_small = defect_info["centroid"]

    if config.defect_cell_path and os.path.isfile(config.defect_cell_path):
        defect_input = ase.io.read(config.defect_cell_path)
        v_input = defect_input.get_volume()
        v_uc = pristine_uc.get_volume()
        if abs(v_input - v_uc) / v_uc < 0.25:
            temp_builder = DefectBuilder(config, calc_foundation=calc_gs)
            at_gs_large, detected_pos = temp_builder.embed_defect_unitcell(pristine_uc, defect_input, rep_large)
            c_large = np.asarray(detected_pos, dtype=float)
        else:
            at_gs_large = pristine_large.copy()
            c_large = at_gs_large.get_cell().sum(axis=0) / 2.0
            _apply_defect_sites_to_supercell(pristine_small, at_gs, at_gs_large, c_small, c_large)
    else:
        temp_cfg = copy.copy(config)
        temp_cfg.supercell_repeat = rep_large
        temp_builder = DefectBuilder(temp_cfg, calc_foundation=calc_gs)
        _, at_gs_large = temp_builder.build_supercell_and_defect()
        c_large = np.asarray(
            at_gs_large.info.get("defect_center", at_gs_large.get_cell().sum(axis=0) / 2.0),
            dtype=float,
        )

    logger.info(f"    [-] Relaxing large phonon supercell ({len(at_gs_large)} atoms) on hybrid potential...")
    lcom_emb_cfg = getattr(config, "anharmonic_layer_com_constraint", "auto")
    lcom_emb_str = (
        "auto"
        if lcom_emb_cfg is True
        else ("none" if lcom_emb_cfg is False else str(lcom_emb_cfg).strip().lower())
    )
    emb_layer_lock = (
        attach_lcom_fn(at_gs_large, axes=(0, 1, 2))
        if lcom_emb_str in ("auto", "xy", "xyz")
        else None
    )
    if emb_layer_lock is not None:
        logger.info(
            f"    [+] Layered crystal per-layer COM lock active during supercell relaxation "
            f"({len(emb_layer_lock.layers)} sheets, axes=(0, 1, 2))."
        )
    at_gs_large.calc = calc_gs
    opt = LBFGS(at_gs_large, logfile=None) if len(at_gs_large) > 400 else BFGS(at_gs_large, logfile=None)
    raw_fthr = float(getattr(config, "relax_forc_conv_thr", 1.0e-3))
    fmax_thr = float(np.clip(raw_fthr * 25.711043, 0.01, 0.03))
    opt_steps = 200 if len(at_gs_large) > 400 else 100
    opt.run(fmax=fmax_thr, steps=opt_steps)
    if emb_layer_lock is not None:
        at_gs_large.set_constraint()
    e_large = at_gs_large.get_potential_energy()
    f_large_max = float(np.abs(at_gs_large.get_forces()).max())
    logger.info(f"    [+] Large phonon supercell relaxed: E = {e_large:.4f} eV, max |F| = {f_large_max:.4f} eV/A")

    dr_small = mic_displacement(at_es.positions, at_gs.positions, at_gs.cell)
    dr_large = np.zeros_like(at_gs_large.positions)
    core_mask = np.zeros(len(at_gs_large), dtype=bool)
    ri_rels = mic_displacement(at_gs.positions, c_small, at_gs.cell)
    rj_rels = mic_displacement(at_gs_large.positions, c_large, at_gs_large.cell)
    r_from_center = np.linalg.norm(rj_rels, axis=1)

    large_to_small = np.full(len(at_gs_large), -1, dtype=int)
    syms_small = np.asarray(at_gs.get_chemical_symbols())
    syms_large = np.asarray(at_gs_large.get_chemical_symbols())

    # Chunked matching avoids N_large * N_small memory spikes on 5000+ atom supercells
    chunk = 256
    for j0 in range(0, len(at_gs_large), chunk):
        j1 = min(len(at_gs_large), j0 + chunk)
        diff = ri_rels[None, :, :] - rj_rels[j0:j1, None, :]
        dists = np.linalg.norm(diff, axis=2)
        min_i = np.argmin(dists, axis=1)
        min_d = dists[np.arange(j1 - j0), min_i]
        sym_ok = syms_small[min_i] == syms_large[j0:j1]
        matched = (min_d < 0.25) & sym_ok
        j_idx = np.flatnonzero(matched) + j0
        i_idx = min_i[matched]
        dr_large[j_idx] = dr_small[i_idx]
        core_mask[j_idx] = True
        large_to_small[j_idx] = i_idx

    dq_fc_large = float(np.sqrt(np.sum(at_gs_large.get_masses()[:, None] * (dr_large ** 2))))
    logger.info(
        f"    [+] Embedded optical displacement field: Delta Q = {dq_fc_large:.4f} amu^(1/2)*A "
        f"({np.count_nonzero(np.linalg.norm(dr_large, axis=1) > 1e-4)} active atoms)"
    )

    r_ws = _wigner_seitz_radius(at_gs.cell) if len(at_gs) > 8 else float("inf")
    is_larger_sc = (
        len(at_gs_large) > len(at_gs)
        or abs(float(at_gs_large.get_volume()) - float(at_gs.get_volume())) > 1.0
    )
    f_es_large = None
    if calc_es is not None and getattr(config, "phonon_embedding_method", "force").lower() == "force":
        from .system_profile import assess_relaxation_asymmetry, load_dft_optical_forces

        force_state = str(getattr(config, "phonon_force_state", "auto")).lower()
        dft_pref = getattr(config, "use_dft_core_forces", "auto")
        allow_dft = (dft_pref is True) or (str(dft_pref).lower() in ("auto", "true", "always"))

        if force_state == "auto":
            if getattr(config, "calculate_pl_intensity", True):
                try:
                    drel_es, drel_gs, asym_ratio = assess_relaxation_asymmetry(at_gs, at_es, calc_gs, calc_es)
                except Exception:
                    drel_es, drel_gs, asym_ratio = 0.0, 0.0, 1.0
                if asym_ratio >= 1.8:
                    force_state = "emission"
                    logger.info(
                        f"    [+] Strong PES curvature asymmetry detected "
                        f"(Delta E_rel,ES={drel_es:.3f} vs GS={drel_gs:.3f} eV, ratio={asym_ratio:.2f} >= 1.8); "
                        f"selecting conjugate emission force F_GS(R_ES) - F_ES(R_ES)."
                    )
                elif allow_dft and load_dft_optical_forces(at_gs, at_es, getattr(config, "workspace_dir", ""), "emission") is not None:
                    force_state = "emission"
                else:
                    force_state = "absorption"
            else:
                force_state = "absorption"

        df_dft_small = (
            load_dft_optical_forces(at_gs, at_es, getattr(config, "workspace_dir", ""), force_state)
            if allow_dft
            else None
        )

        if df_dft_small is not None and len(at_gs_large) >= len(at_gs):
            f_es_large = np.zeros_like(at_gs_large.positions)
            valid_map = large_to_small >= 0
            f_es_large[valid_map] = df_dft_small[large_to_small[valid_map]]
            logger.info(
                f"    [+] Using exact DFT core optical force difference ({force_state}, "
                f"||dF||={np.linalg.norm(df_dft_small):.3f} eV/A) mapped onto embedded cell."
            )
        elif force_state == "emission":
            logger.info("    [-] Evaluating conjugate emission forces F_GS(R_ES) - F_ES(R_ES) on relaxed ES DFT core...")
            at_probe = at_es.copy()
            at_probe.calc = calc_gs
            f_gs_es = at_probe.get_forces().copy()
            at_probe.calc = calc_es
            df_em_small = f_gs_es - at_probe.get_forces().copy()
            if is_larger_sc:
                f_es_large = np.zeros_like(at_gs_large.positions)
                valid_map = large_to_small >= 0
                f_es_large[valid_map] = df_em_small[large_to_small[valid_map]]
            else:
                f_es_large = df_em_small
        else:
            logger.info("    [-] Evaluating excited-state forces on relaxed ground-state large supercell (Alkauskas/Razinkovas)...")
            at_gs_large.calc = calc_gs
            f_gs_large = at_gs_large.get_forces().copy()
            at_gs_large.calc = calc_es
            f_es_large = at_gs_large.get_forces().copy() - f_gs_large
            at_gs_large.calc = calc_gs

        if is_larger_sc:
            force_mask = core_mask
            if np.isfinite(r_ws):
                ws_mask = core_mask & (r_from_center <= r_ws)
                if int(np.count_nonzero(ws_mask)) >= 4:
                    force_mask = ws_mask
            f_es_large[~force_mask] = 0.0
            n_core = int(np.count_nonzero(force_mask))
            if n_core > 1 and float(np.max(np.ptp(f_es_large[force_mask], axis=0))) > 1e-6:
                f_es_large[force_mask] -= np.mean(f_es_large[force_mask], axis=0)
            ws_note = f" within R_WS = {r_ws:.2f} A" if np.isfinite(r_ws) else ""
            logger.info(
                f"    [+] Masked {force_state} force difference to {n_core} DFT core atoms{ws_note} "
                f"(zeroed {int(np.count_nonzero(~force_mask))} outer/bulk atoms)."
            )

    for k in (
        "e_zpl_exact_eV",
        "zpl_source",
        "energy",
        "defect_positions",
        "spin_multiplicity",
        "delta_scf_spec",
    ):
        if k in at_gs.info and k not in at_gs_large.info:
            at_gs_large.info[k] = at_gs.info[k]
    at_gs_large.info["defect_center"] = c_large
    at_gs_large.info["is_embedded"] = True
    at_gs_large.info["dft_supercell_natoms"] = len(at_gs)
    at_gs_large.info["phonon_supercell_repeat"] = tuple(rep_large)
    if np.isfinite(r_ws):
        at_gs_large.info["dft_wigner_seitz_radius_A"] = float(r_ws)

    return at_gs_large, dr_large, f_es_large
