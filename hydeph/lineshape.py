"""Normal modes, electron-phonon spectral density S(hbar omega), Huang-Rhys factor S, and optical lineshapes A(E, T)."""

from __future__ import annotations

import os
import csv
import json
import logging
import subprocess  # noqa: F401  # Kept at module scope for test monkeypatching
from typing import Optional, Dict, Any, List
import numpy as np
import ase.io
from ase import Atoms
from ase.vibrations import Vibrations as _AseVibrations
from tqdm import tqdm

from .config import ToolkitConfig
from .defect_builder import mic_displacement, mic_distances
from .calculator import HybridDefectCalculator
from .quantum_lineshape import (
    HBAR_EV_FS,
    KB_EV_K,
    KB_MEV_K,
    MODE_COUPLING_PREFACTOR,
    DEFAULT_THERMALIZATION_STEPS,
    FFT_TIME_POINTS,
    FFT_N,
    _COLOR_CYCLE,
    compute_lineshape_fwhm,
    compute_quantum_lineshape,
    compute_photoluminescence_spectrum,
    _wigner_seitz_radius,
    _smear_harmonic_spectral_density,
)
from .hessian import (
    _apply_defect_sites_to_supercell,
    _compute_hessian_fingerprint,
    apply_acoustic_sum_rule_and_projection,
    embed_phonon_supercell,
)
from .anharmonic_md import (
    _ANHARM_WORKER_STATE,
    _GPUMD_SUM_CAPABILITY_CACHE,
    _build_worker_calculator,
    _init_anharmonic_worker,
    _is_real_cpunep,
    _extract_hybrid_calc_spec,
    _gpumd_supports_sum_mode,
    resolve_gpumd_sum_executable,
    _write_gpumd_model_xyz,
    _parse_gpumd_tracked_xyz,
    _run_gpumd_anharmonic_trajectory,
    _PlanarOutOfPlaneConstraint,
    _detect_stacked_layers,
    _LayerCOMConstraint,
    attach_layer_com_constraint,
    _run_single_anharmonic_trajectory,
    _run_anharmonic_window_worker,
    run_anharmonic_sampling as _run_anharmonic_sampling_impl,
)
from . import lineshape_plotting as _lp

Vibrations = _AseVibrations

logger = logging.getLogger(__name__)

__all__ = [
    "HBAR_EV_FS",
    "KB_EV_K",
    "KB_MEV_K",
    "MODE_COUPLING_PREFACTOR",
    "DEFAULT_THERMALIZATION_STEPS",
    "FFT_TIME_POINTS",
    "FFT_N",
    "_COLOR_CYCLE",
    "Vibrations",
    "compute_lineshape_fwhm",
    "compute_quantum_lineshape",
    "compute_photoluminescence_spectrum",
    "_wigner_seitz_radius",
    "_smear_harmonic_spectral_density",
    "_apply_defect_sites_to_supercell",
    "_compute_hessian_fingerprint",
    "apply_acoustic_sum_rule_and_projection",
    "embed_phonon_supercell",
    "_ANHARM_WORKER_STATE",
    "_GPUMD_SUM_CAPABILITY_CACHE",
    "_build_worker_calculator",
    "_init_anharmonic_worker",
    "_is_real_cpunep",
    "_extract_hybrid_calc_spec",
    "_gpumd_supports_sum_mode",
    "resolve_gpumd_sum_executable",
    "_write_gpumd_model_xyz",
    "_parse_gpumd_tracked_xyz",
    "_run_gpumd_anharmonic_trajectory",
    "_PlanarOutOfPlaneConstraint",
    "_detect_stacked_layers",
    "_LayerCOMConstraint",
    "attach_layer_com_constraint",
    "_run_single_anharmonic_trajectory",
    "_run_anharmonic_window_worker",
    "LineshapeEngine",
]


def _project_modes_to_huang_rhys(
    energies_ev: np.ndarray,
    mode_fn: Any,
    masses: np.ndarray,
    mass_dr: Optional[np.ndarray],
    f_es_mode: Optional[np.ndarray],
    use_force: bool,
    defect_indices: Optional[List[int]] = None,
    outside_mask: Optional[np.ndarray] = None,
) -> Dict[str, Any]:
    """Projects valid optical normal modes onto electron-phonon coupling S_k in a single pass."""
    natoms = len(masses)
    valid_indices = [
        i
        for i, e in enumerate(energies_ev)
        if float(np.real(e) * 1000.0) > 1.0 and float(np.abs(np.imag(e)) * 1000.0) <= 1.0
    ]

    hw_modes: List[float] = []
    sk_list: List[float] = []
    dqk_list: List[float] = []
    ipr_list: List[float] = []
    pr_list: List[float] = []
    def_wt_list: List[float] = []
    outside_s_modes: List[float] = []
    has_outside = outside_mask is not None and bool(np.any(outside_mask))

    for idx in valid_indices:
        hw_k = float(np.real(energies_ev[idx]) * 1000.0)
        mode_disp = mode_fn(idx)

        if use_force and f_es_mode is not None:
            fq_k = float(np.sum(f_es_mode * mode_disp))
            dq_k = fq_k / (2.0 * MODE_COUPLING_PREFACTOR * 1.0e-3 * (hw_k ** 2))
        else:
            dq_k = float(np.sum(mass_dr * mode_disp))
        s_k = float(MODE_COUPLING_PREFACTOR * hw_k * (dq_k ** 2))

        weights = masses * np.sum(mode_disp ** 2, axis=1)
        tot_w = float(np.sum(weights))
        p_i = weights / tot_w if tot_w > 0 else np.ones(natoms) / max(1, natoms)
        ipr_k = float(np.sum(p_i ** 2))
        pr_k = float(1.0 / (natoms * ipr_k)) if (natoms > 0 and ipr_k > 0) else 1.0
        def_wt = float(np.sum(p_i[defect_indices])) if defect_indices else 0.0

        hw_modes.append(hw_k)
        sk_list.append(s_k)
        dqk_list.append(dq_k)
        ipr_list.append(ipr_k)
        pr_list.append(pr_k)
        def_wt_list.append(def_wt)
        if has_outside:
            outside_s_modes.append(s_k * float(np.sum(p_i[outside_mask])))

    return {
        "valid_indices": valid_indices,
        "hw_modes": np.asarray(hw_modes, dtype=float),
        "sk_modes": np.asarray(sk_list, dtype=float),
        "dqk": dqk_list,
        "ipr": ipr_list,
        "pr": pr_list,
        "def_wt": def_wt_list,
        "outside_s_total": float(np.sum(outside_s_modes)) if outside_s_modes else 0.0,
    }


class LineshapeEngine:
    """Calculates phonon normal modes, spectral densities S(hw), Huang-Rhys factor, and lineshapes."""

    def __init__(self, config: ToolkitConfig, hybrid_calc, calc_es: Optional[Any] = None, vibrations_cls: Optional[Any] = None):
        self.config = config
        self.calc = hybrid_calc
        self.calc_es = calc_es
        self.paired_calc = None
        self.vibrations_cls = vibrations_cls

    def _run_vibrations_for_calculator(
        self,
        at_gs: Atoms,
        calc: Any,
        vib_subname: str = "vib",
    ):
        """Runs finite-difference Vibrations and optional ASR projection for a given calculator."""
        vib_dir = os.path.join(self.config.workspace_dir, "vib")
        os.makedirs(vib_dir, exist_ok=True)
        vib_path = os.path.join(vib_dir, vib_subname)
        state_file = f"{vib_path}_state.json"

        at = at_gs.copy()
        at.calc = calc

        use_parallel = getattr(self.config, "parallel_hessian", True)
        n_workers_vib = getattr(self.config, "parallel_hessian_workers", None) or 4
        delta_vib = getattr(self.config, "displacement_delta", 0.01)
        vib_cls = self.vibrations_cls if self.vibrations_cls is not None else Vibrations
        current_fp = _compute_hessian_fingerprint(at_gs, calc, delta=delta_vib)

        hess_mode = str(getattr(self.config, "hessian_embedding_mode", "auto")).lower()
        splice_thr = int(getattr(self.config, "hessian_splice_threshold_atoms", 600))
        pristine_p = getattr(self.config, "pristine_cell_path", None)
        should_splice = (
            bool(at_gs.info.get("is_embedded", False))
            and self.vibrations_cls is None
            and vib_cls is _AseVibrations
            and Vibrations is _AseVibrations
            and pristine_p
            and os.path.isfile(pristine_p)
            and (hess_mode == "spliced" or (hess_mode == "auto" and len(at_gs) >= splice_thr))
        )
        if should_splice:
            from ase.vibrations.data import VibrationsData
            from .system_profile import build_spliced_hessian, is_bulk_phonon_stable

            pristine_uc = ase.io.read(pristine_p)
            rep_large = at_gs.info.get("phonon_supercell_repeat", getattr(self.config, "phonon_supercell_repeat", None))
            if not isinstance(rep_large, (tuple, list)) or len(rep_large) != 3:
                rep_large = tuple(getattr(self.config, "supercell_repeat", (2, 2, 2)))
            bulk_pref = str(getattr(self.config, "spliced_bulk_potential", "auto")).lower()
            base_candidate = getattr(calc, "calc_base", None)
            if bulk_pref == "foundation":
                calc_bulk = base_candidate if base_candidate is not None else calc
            elif bulk_pref == "hybrid":
                calc_bulk = calc
            else:
                if base_candidate is not None and is_bulk_phonon_stable(pristine_uc, base_candidate, delta=delta_vib):
                    calc_bulk = base_candidate
                    bulk_pref = "foundation"
                else:
                    calc_bulk = calc
                    bulk_pref = "hybrid"
                    if base_candidate is not None:
                        logger.info("    [i] Foundation potential showed bulk soft/imaginary modes at DFT lattice constant; using Hybrid potential for spliced bulk phonons.")
            H_clean = build_spliced_hessian(
                pristine_uc=pristine_uc,
                at_large=at_gs,
                rep_large=(int(rep_large[0]), int(rep_large[1]), int(rep_large[2])),
                calc_gs=calc,
                calc_bulk=calc_bulk,
                core_radius_A=getattr(self.config, "hessian_core_radius_A", None),
                delta=delta_vib,
                n_workers=n_workers_vib if use_parallel else 1,
                cache_dir=vib_dir,
                fingerprint=f"{current_fp}|{bulk_pref}",
            )
            vdata_clean = VibrationsData(at_gs, H_clean.reshape(len(at_gs), 3, len(at_gs), 3))
            energies_ev = vdata_clean.get_energies()
            all_modes_arr = vdata_clean.get_modes()
            return energies_ev, lambda idx: all_modes_arr[idx]

        if use_parallel and n_workers_vib > 1 and vib_cls is _AseVibrations and Vibrations is _AseVibrations:
            from .hpc.parallel_vib import ParallelVibrations
            vib = ParallelVibrations(at, name=vib_path, delta=delta_vib, n_workers=n_workers_vib)
        else:
            vib = vib_cls(at, name=vib_path, delta=delta_vib)

        cached_fp = None
        if os.path.isfile(state_file):
            try:
                with open(state_file, "r", encoding="utf-8") as f:
                    cached_fp = json.load(f).get("fingerprint")
            except Exception:
                cached_fp = None

        if cached_fp != current_fp:
            vib.clean()

        orig_calc = vib.calculate
        n_disps = 6 * len(at)
        pbar_vib = tqdm(total=n_disps, desc=f"Normal modes ({vib_subname})", unit="disp", leave=False)

        def _wrapped_calculate(atoms, disp):
            res = orig_calc(atoms, disp)
            pbar_vib.update(1)
            return res

        vib.calculate = _wrapped_calculate
        try:
            vib.run()
        finally:
            pbar_vib.close()

        try:
            with open(state_file, "w", encoding="utf-8") as f:
                json.dump({"fingerprint": current_fp}, f)
        except Exception:
            pass

        use_asr = getattr(self.config, "acoustic_sum_rule", True)
        if use_asr and hasattr(vib, "get_vibrations"):
            try:
                vdata = vib.get_vibrations()
                H_raw = getattr(vdata, "get_hessian_2d", lambda: None)()
                if isinstance(H_raw, np.ndarray):
                    H_clean = apply_acoustic_sum_rule_and_projection(H_raw, at)
                    from ase.vibrations.data import VibrationsData
                    vdata_clean = VibrationsData(at, H_clean.reshape(len(at), 3, len(at), 3))
                    energies_ev = vdata_clean.get_energies()
                    all_modes_arr = vdata_clean.get_modes()
                    return energies_ev, lambda idx: all_modes_arr[idx]
            except Exception as e_asr:
                if not getattr(self.config, "allow_fallbacks", False):
                    raise RuntimeError(
                        f"Acoustic sum rule projection failed ({e_asr}). Set allow_fallbacks=True to proceed with raw Vibrations."
                    )
                logger.warning(
                    f"[!] Warning: Acoustic sum rule application encountered error ({e_asr}); falling back to standard Vibrations."
                )
        return vib.get_energies(), vib.get_mode

    def calculate_spectral_density_and_lineshapes(self, at_gs: Atoms, at_es: Atoms) -> Dict[str, Any]:
        """Calculates normal modes, spectral density S(hw), and multi-T lineshapes."""
        logger.info("\n[-] Evaluating Vibrational Normal Modes on Hybrid Potential...")
        phonon_rep = getattr(self.config, "phonon_supercell_repeat", None)
        supercell_rep = getattr(self.config, "supercell_repeat", (2, 2, 2))
        f_es_mode = None
        at_gs_dft = at_gs.copy()
        at_es_dft = at_es.copy()
        is_embedded = (str(phonon_rep).strip().lower() == "auto") or (
            phonon_rep is not None and tuple(phonon_rep) != tuple(supercell_rep)
        )

        if is_embedded:
            calc_es_opt = getattr(self, "calc_es", None)
            at_gs, dr, f_es_mode = embed_phonon_supercell(
                at_gs, at_es, self.config, self.calc, calc_es=calc_es_opt
            )
            at_es = at_gs.copy()
            at_es.positions += dr
            m = at_gs.get_masses()
            dq_total = float(np.sqrt(np.sum(m[:, None] * (dr ** 2))))
        else:
            dr = mic_displacement(at_es.positions, at_gs.positions, at_gs.cell)
            m = at_gs.get_masses()
            dq_total = float(np.sqrt(np.sum(m[:, None] * (dr ** 2))))
            if (
                getattr(self.config, "phonon_embedding_method", "displacement").lower() == "force"
                and hasattr(self, "calc_es")
                and self.calc_es is not None
            ):
                at_probe = at_gs.copy()
                at_probe.calc = self.calc_es
                f_es_val = at_probe.get_forces().copy()
                at_probe.calc = self.calc
                f_es_mode = f_es_val - at_probe.get_forces().copy()

        energies_ev, _get_mode_func = self._run_vibrations_for_calculator(at_gs, self.calc, "vib")

        imaginary_modes = []
        acoustic_modes = []
        for i, e in enumerate(energies_ev):
            e_im = float(np.abs(np.imag(e)) * 1000.0)
            e_re = float(np.real(e) * 1000.0)
            if e_im > 1.0:
                imaginary_modes.append((i, e_im))
            elif e_re <= 1.0:
                acoustic_modes.append(i)

        max_imag = getattr(self.config, "max_imaginary_modes", 0)
        if len(imaginary_modes) > 0:
            masses = at_gs.get_masses()
            symbols = at_gs.get_chemical_symbols()
            nat = len(at_gs)
            im_details = []
            for idx, freq in imaginary_modes:
                mode_disp = _get_mode_func(idx)
                disp_norms = np.linalg.norm(mode_disp, axis=1)
                p = (disp_norms ** 2) * masses
                tot_p = float(np.sum(p))
                p = p / tot_p if tot_p > 0 else np.ones(nat) / nat
                ipr = float(np.sum(p ** 2))
                pr = float(1.0 / (nat * ipr)) if ipr > 0 else 1.0
                top_atoms = np.argsort(disp_norms)[::-1][:2]
                top_str = "/".join([f"{symbols[a]}{a}" for a in top_atoms])
                im_details.append(f"mode {idx} ({freq:.2f}i meV, PR={pr:.2f}, top:{top_str})")

            mode_desc = ", ".join(im_details[:8])
            if len(imaginary_modes) > 8:
                mode_desc += f"... (+{len(imaginary_modes) - 8} more)"

            if len(imaginary_modes) > max_imag:
                raise RuntimeError(
                    f"Hessian calculation produced {len(imaginary_modes)} imaginary mode(s) "
                    f"(threshold: max_imaginary_modes={max_imag}).\n"
                    f"Imaginary modes breakdown: {mode_desc}\n"
                    f"DIAGNOSTIC GUIDANCE:\n"
                    f"  1. If imaginary modes are localized near defect atoms (low PR, top atoms are defect neighbors),\n"
                    f"     the ground state structure is at a saddle point and needs tighter relaxation or symmetry-breaking.\n"
                    f"  2. If imaginary modes are distributed across bulk host atoms (high PR or distant bulk atoms),\n"
                    f"     the underlying foundation potential may have negative curvature/instability on the pristine host crystal\n"
                    f"     at this cell volume (e.g. tensile strain beyond the foundation model's stability limit).\n"
                    f"     Consider setting `max_imaginary_modes={len(imaginary_modes)}` to filter them out,\n"
                    f"     using whole-supercell rattling (`rattle_mode='hybrid'`), or relaxing the pristine unit cell."
                )
            logger.warning(
                f"[!] Notice: Filtered out {len(imaginary_modes)} imaginary mode(s) "
                f"(within allowed threshold max_imaginary_modes={max_imag}): {mode_desc}. "
                f"Proceeding with {len(energies_ev) - len(imaginary_modes) - len(acoustic_modes)} valid optical modes."
            )

        natoms = len(at_gs)
        defect_indices: List[int] = []
        if "defect_positions" in at_gs.info:
            d_pos = np.array(at_gs.info["defect_positions"])
            for p in d_pos:
                dists = mic_distances(at_gs.positions, p, at_gs.cell)
                min_i = int(np.argmin(dists))
                if dists[min_i] < 0.3:
                    defect_indices.append(min_i)

        is_embedded_geom = bool(at_gs.info.get("is_embedded", False)) or (
            phonon_rep is not None and tuple(phonon_rep) != tuple(supercell_rep)
        )
        outside_mask: Optional[np.ndarray] = None
        if is_embedded_geom:
            c_center = np.asarray(at_gs.info.get("defect_center", at_gs.get_cell().sum(axis=0) / 2.0), dtype=float)
            dists_to_center = mic_distances(at_gs.positions, c_center, at_gs.cell)
            dft_natoms = at_gs.info.get("dft_supercell_natoms", len(at_gs))
            sorted_indices = np.argsort(dists_to_center)
            dft_core_mask = np.zeros(len(at_gs), dtype=bool)
            dft_core_mask[sorted_indices[:dft_natoms]] = True
            outside_mask = ~dft_core_mask

        mass_dr = m[:, None] * dr
        use_force = (
            f_es_mode is not None
            and getattr(self.config, "phonon_embedding_method", "displacement").lower() == "force"
        )
        if use_force:
            logger.info("    [+] Using force-based mode coupling projection Delta Q_k = F_k / omega_k^2 (Alkauskas/Razinkovas)")
        else:
            logger.info("    [+] Using displacement mode coupling projection Delta Q_k = sum(m * Delta R * u_k)")

        proj = _project_modes_to_huang_rhys(
            energies_ev=energies_ev,
            mode_fn=_get_mode_func,
            masses=m,
            mass_dr=mass_dr,
            f_es_mode=f_es_mode,
            use_force=use_force,
            defect_indices=defect_indices,
            outside_mask=outside_mask,
        )
        valid_indices = proj["valid_indices"]
        hw_modes = proj["hw_modes"]
        sk_modes = proj["sk_modes"]
        dqk_list = proj["dqk"]
        ipr_list = proj["ipr"]
        pr_list = proj["pr"]
        def_wt_list = proj["def_wt"]

        total_S = float(np.sum(sk_modes))
        logger.info(f"[+] Total Huang-Rhys Factor S: {total_S:.3f} (Franck-Condon Delta Q = {dq_total:.4f} amu^(1/2)*A)")

        s_outside_total = float(proj["outside_s_total"])
        s_outside_fraction = (s_outside_total / total_S) if (is_embedded_geom and total_S > 0) else 0.0
        if is_embedded_geom and outside_mask is not None and len(valid_indices) > 0 and np.any(outside_mask):
            logger.info(
                f"    [+] Fraction of S originating from atoms outside DFT supercell radius: "
                f"{s_outside_fraction * 100.0:.2f}% (S_outside = {s_outside_total:.4f} of {total_S:.4f})"
            )

        if getattr(self.config, "export_normal_modes", True):
            normal_modes_csv = os.path.join(self.config.workspace_dir, "normal_modes.csv")
            with open(normal_modes_csv, "w", newline="", encoding="utf-8") as f:
                writer = csv.writer(f)
                writer.writerow([
                    "mode_index",
                    "hw_meV",
                    "S_k",
                    "dQ_k_amu12_A",
                    "IPR",
                    "participation_ratio",
                    "is_localized",
                    "defect_weight",
                ])
                for k, idx in enumerate(valid_indices):
                    is_loc = 1 if ipr_list[k] > (3.0 / max(1, natoms)) else 0
                    writer.writerow([
                        idx,
                        f"{hw_modes[k]:.4f}",
                        f"{sk_modes[k]:.6f}",
                        f"{dqk_list[k]:.6f}",
                        f"{ipr_list[k]:.6f}",
                        f"{pr_list[k]:.4f}",
                        is_loc,
                        f"{def_wt_list[k]:.4f}",
                    ])
            logger.info(f"[+] Exported per-mode normal mode analysis ({len(valid_indices)} modes) -> {normal_modes_csv}")

        max_mode = float(np.max(hw_modes)) if len(hw_modes) > 0 else 65.0
        user_hw_max = self.config.phonon_hw_max
        hw_max = user_hw_max if user_hw_max is not None else max(70.0, max_mode * 1.05)
        n_hw_pts = max(600, int(np.ceil(hw_max * 10)))
        hw_grid = np.linspace(0.5, hw_max, n_hw_pts)

        user_smear = self.config.phonon_smearing_meV
        if user_smear is not None:
            sigma_smear = float(user_smear)
        else:
            dft_natoms = at_gs.info.get("dft_supercell_natoms", len(at_gs))
            linear_scale = (len(at_gs) / max(1, dft_natoms)) ** (1.0 / 3.0) if is_embedded_geom else 1.0
            active_mask = (
                sk_modes > 0.005 * np.max(sk_modes)
                if (len(sk_modes) > 0 and np.max(sk_modes) > 0)
                else np.ones(len(sk_modes), dtype=bool)
            )
            active_modes = np.sort(hw_modes[active_mask])
            scale_smear = (0.035 * hw_max) / max(1.0, linear_scale)
            if len(active_modes) > 2:
                gaps = np.diff(active_modes)
                valid_gaps = gaps[gaps > 0.1]
                med_gap = float(np.median(valid_gaps)) if len(valid_gaps) > 0 else scale_smear
                target_smear = max(med_gap * 1.5, scale_smear)
            else:
                target_smear = scale_smear

            sigma_smear = float(np.clip(target_smear, 0.8, 3.5) if is_embedded_geom else np.clip(target_smear, 1.5, 8.5))

        use_var_smear = (user_smear is None) and is_embedded_geom
        if use_var_smear and len(hw_modes) > 0:
            s_lo = float(np.clip(1.8 * sigma_smear, 3.2, 6.0))
            s_hi = float(np.clip(0.78 * sigma_smear, 1.2, 3.0))
            logger.info(f"[+] Phonon Spectral Smearing (Dispersion-Matched): sigma = {s_lo:.2f} -> {s_hi:.2f} meV")
        else:
            logger.info(f"[+] Phonon Spectral Smearing (Finite-Size Correction): sigma = {sigma_smear:.2f} meV")
        s_cont = _smear_harmonic_spectral_density(
            hw_grid, hw_modes, sk_modes, sigma_smear, variable_dispersion=use_var_smear
        )

        trapz_fn = np.trapezoid if hasattr(np, "trapezoid") else np.trapz
        moment_before = None
        moment_after = None
        if self.config.finite_size_acoustic_cutoff:
            int_s_raw = float(trapz_fn(s_cont, hw_grid))
            moment_before = float(trapz_fn(hw_grid * s_cont, hw_grid) / int_s_raw) if int_s_raw > 0 else 0.0
            s_cont *= np.tanh((hw_grid / max(1.0, sigma_smear)) ** 2)
            int_s_cut = float(trapz_fn(s_cont, hw_grid))
            if int_s_cut > 0 and int_s_raw > 0:
                s_cont *= (int_s_raw / int_s_cut)
            moment_after = float(trapz_fn(hw_grid * s_cont, hw_grid) / int_s_raw) if int_s_raw > 0 else 0.0
            logger.info(
                f"    [i] Acoustic cutoff applied: <hbar*omega> first moment shifted from "
                f"{moment_before:.2f} meV to {moment_after:.2f} meV (delta = {moment_after - moment_before:+.2f} meV)"
            )

        s_cont *= 1000.0
        int_s_before = float(trapz_fn(s_cont / 1000.0, hw_grid))
        if int_s_before > 0 and total_S > 0:
            s_cont *= (total_S / int_s_before)
        int_s_after = float(trapz_fn(s_cont / 1000.0, hw_grid))
        logger.info(f"[+] Normalised continuous S(hw): integrated S = {int_s_after:.4f} strictly matches sum(S_k) = {total_S:.4f}")

        e_min = self.config.lineshape_e_min
        e_max = self.config.lineshape_e_max
        n_pts = self.config.lineshape_n_points
        if e_min is None or e_max is None:
            mean_hw = float(np.sum(hw_modes * sk_modes) / total_S) if total_S > 0 else 35.0
            erel = total_S * mean_hw
            sigma_fc = np.sqrt(max(1.0, total_S)) * mean_hw
            if e_min is None:
                e_min = -max(250.0, erel + 4.5 * sigma_fc)
            if e_max is None:
                e_max = max(60.0, 2.5 * mean_hw)

        dwf_dict = {}
        for T in self.config.temperatures:
            if T < 0.1:
                dwf_dict[T] = float(np.exp(-total_S))
            else:
                n_bose_k = 1.0 / (np.exp(np.clip(hw_modes / (KB_MEV_K * T), 1e-9, 500.0)) - 1.0)
                dwf_dict[T] = float(np.exp(-np.sum(sk_modes * (2.0 * n_bose_k + 1.0))))

        logger.info(
            f"\n[-] Computing Harmonic Optical Lineshapes across temperatures: {self.config.temperatures} K "
            f"(Range: [{e_min:.1f}, {e_max:.1f}] meV)..."
        )
        lineshape_dict = {}
        pl_dict = {}
        zpl_eV = self.config.zpl_energy_eV

        for T in tqdm(self.config.temperatures, desc="Harmonic lineshapes", unit="T", leave=False):
            user_gamma = self.config.dephasing_gamma_meV
            base_gamma = 1.0 if user_gamma is None else float(user_gamma)
            coeff = getattr(self.config, "dephasing_temperature_coefficient", 0.0)
            if coeff > 0.0 and T == self.config.temperatures[0]:
                logger.info(
                    f"    [i] User-specified thermal dephasing active: gamma(T) = {base_gamma:.2f} + {coeff:.2e} * T^2 meV (phenomenological model)"
                )
            gamma = base_gamma + coeff * (T ** 2)
            eg, a_norm = compute_quantum_lineshape(
                hw_grid,
                s_cont,
                temp_k=T,
                dephasing_gamma_meV=gamma,
                time_window_tau_fs=self.config.time_window_tau_fs,
                e_min_meV=e_min,
                e_max_meV=e_max,
                n_e=n_pts,
            )
            lineshape_dict[T] = (eg, a_norm)
            dwf_t = dwf_dict[T]
            logger.info(
                f"    [+] Harmonic T = {T:5.1f} K | Peak A(E) = {np.max(a_norm):.4f} | "
                f"ZPL DWF(T) = {dwf_t*100.0:.2f}% (T=0: {np.exp(-total_S)*100.0:.2f}%)"
            )
            if zpl_eV is not None and getattr(self.config, "calculate_pl_intensity", True):
                hw_phot, i_pl = compute_photoluminescence_spectrum(eg, a_norm, zpl_eV)
                pl_dict[T] = (hw_phot, i_pl)

        cc_dict = None
        if self.config.plot_configuration_coordinate:
            try:
                calc_es_opt = getattr(self, "calc_es", None)
                cc_dict = self.plot_configuration_coordinate(at_gs, at_es, zpl_energy_eV=zpl_eV, calc_es=calc_es_opt)
                if zpl_eV is None and cc_dict:
                    raw_zpl = cc_dict.get("e_zpl_eV", cc_dict.get("zpl_energy_eV"))
                    if raw_zpl is not None and float(raw_zpl) > 0:
                        zpl_eV = float(raw_zpl)
                        logger.info(f"[+] Derived ZPL energy from CC analysis: {zpl_eV:.4f} eV")
                        if getattr(self.config, "calculate_pl_intensity", True):
                            for T, (eg, a_norm) in lineshape_dict.items():
                                hw_phot, i_pl = compute_photoluminescence_spectrum(eg, a_norm, zpl_eV)
                                pl_dict[T] = (hw_phot, i_pl)
            except Exception as e:
                logger.warning(f"[!] Warning: Configuration coordinate calculation encountered an issue: {e}")

        total_S_std = None
        s_cont_std = None
        lineshape_std_dict: Dict[float, np.ndarray] = {}

        if getattr(self.calc, "is_committee", False):
            committee_size = len(getattr(self.calc, "calc_deltas", []))
            if committee_size > 1:
                logger.info(
                    f"\n[+] Propagating Delta-NEP Committee Ensemble ({committee_size} members) to evaluate uncertainties..."
                )
                member_S = []
                member_s_cont = []
                member_lineshapes: Dict[float, List[np.ndarray]] = {T: [] for T in self.config.temperatures}
                f_es_active_mask = (np.linalg.norm(f_es_mode, axis=1) > 1e-12) if f_es_mode is not None else None

                for m_idx in range(committee_size):
                    if isinstance(self.calc, HybridDefectCalculator):
                        m_calc = HybridDefectCalculator(
                            calc_base=self.calc.calc_base,
                            calc_delta=self.calc.calc_deltas[m_idx],
                            energy_offset_per_atom=self.calc.energy_offset_per_atom,
                        )
                    else:
                        m_calc = self.calc.calc_deltas[m_idx]

                    m_f_es = f_es_mode
                    if use_force and hasattr(self, "calc_es") and self.calc_es is not None:
                        if getattr(self.calc_es, "is_committee", False):
                            es_idx = min(m_idx, len(self.calc_es.calc_deltas) - 1)
                            m_es_delta = self.calc_es.calc_deltas[es_idx]
                        else:
                            m_es_delta = getattr(self.calc_es, "calc_delta", self.calc_es)

                        if isinstance(self.calc_es, HybridDefectCalculator):
                            m_calc_es = HybridDefectCalculator(
                                calc_base=self.calc_es.calc_base,
                                calc_delta=m_es_delta,
                                energy_offset_per_atom=getattr(
                                    self.calc_es, "energy_offset_per_atom", self.calc.energy_offset_per_atom
                                ),
                            )
                        else:
                            m_calc_es = m_es_delta

                        at_probe = at_gs.copy()
                        at_probe.calc = m_calc_es
                        m_f_es_raw = at_probe.get_forces().copy()
                        at_probe.calc = m_calc
                        m_f_es = m_f_es_raw - at_probe.get_forces().copy()
                        if is_embedded_geom and f_es_active_mask is not None and np.any(f_es_active_mask):
                            m_f_es[~f_es_active_mask] = 0.0
                            if int(np.count_nonzero(f_es_active_mask)) > 1:
                                m_f_es[f_es_active_mask] -= np.mean(m_f_es[f_es_active_mask], axis=0)

                    m_energies, m_mode_fn = self._run_vibrations_for_calculator(at_gs, m_calc, f"vib_member_{m_idx}")
                    m_proj = _project_modes_to_huang_rhys(
                        energies_ev=m_energies,
                        mode_fn=m_mode_fn,
                        masses=m,
                        mass_dr=mass_dr,
                        f_es_mode=m_f_es,
                        use_force=use_force,
                    )
                    m_hw_arr = m_proj["hw_modes"]
                    m_sk_arr = m_proj["sk_modes"]
                    m_tot_s = float(np.sum(m_sk_arr)) if len(m_sk_arr) > 0 else total_S
                    member_S.append(m_tot_s)

                    if len(m_hw_arr) > 0:
                        m_s_cont = _smear_harmonic_spectral_density(
                            hw_grid, m_hw_arr, m_sk_arr, sigma_smear, variable_dispersion=use_var_smear
                        )
                        if self.config.finite_size_acoustic_cutoff:
                            m_s_cont *= np.tanh((hw_grid / max(1.0, sigma_smear)) ** 2)
                        m_s_cont *= 1000.0
                        int_m = float(trapz_fn(m_s_cont / 1000.0, hw_grid))
                        if int_m > 0 and m_tot_s > 0:
                            m_s_cont *= (m_tot_s / int_m)
                    else:
                        m_s_cont = np.zeros_like(hw_grid)
                    member_s_cont.append(m_s_cont)

                    for T in self.config.temperatures:
                        user_gamma = self.config.dephasing_gamma_meV
                        base_gamma = 1.0 if user_gamma is None else float(user_gamma)
                        coeff = getattr(self.config, "dephasing_temperature_coefficient", 0.0)
                        gamma = base_gamma + coeff * (T ** 2)
                        _, m_a = compute_quantum_lineshape(
                            hw_grid,
                            m_s_cont,
                            temp_k=T,
                            dephasing_gamma_meV=gamma,
                            time_window_tau_fs=self.config.time_window_tau_fs,
                            e_min_meV=e_min,
                            e_max_meV=e_max,
                            n_e=n_pts,
                        )
                        member_lineshapes[T].append(m_a)

                total_S_std = float(np.std(member_S))
                s_cont_std = np.std(member_s_cont, axis=0)
                lineshape_std_dict = {T: np.std(member_lineshapes[T], axis=0) for T in self.config.temperatures}
                logger.info(
                    f"[+] Committee Uncertainty Summary: Total S = {total_S:.3f} +/- {total_S_std:.3f} (spread over {committee_size} models)"
                )

        anharmonic_dict = None
        if self.config.enable_anharmonic:
            md_sc_pref = str(getattr(self.config, "anharmonic_md_supercell", "auto")).strip().lower()
            use_dft_md = is_embedded and (md_sc_pref == "dft")
            if use_dft_md:
                at_md_gs, at_md_es = at_gs_dft, at_es_dft
                f_es_md = None
                if getattr(self, "calc_es", None) is not None and getattr(self.config, "phonon_embedding_method", "displacement").lower() == "force":
                    at_p = at_md_gs.copy()
                    at_p.calc = self.calc_es
                    f_p_es = at_p.get_forces().copy()
                    at_p.calc = self.calc
                    f_es_md = f_p_es - at_p.get_forces().copy()
                logger.info(
                    f"    [-] Running anharmonic MD on {len(at_md_gs)}-atom DFT supercell (anharmonic_md_supercell='dft')."
                )
            else:
                at_md_gs, at_md_es = at_gs, at_es
                f_es_md = f_es_mode
                if is_embedded:
                    logger.info(
                        f"    [-] Running anharmonic MD on embedded {len(at_gs)}-atom phonon supercell "
                        f"to resolve Brillouin-zone acoustic modes."
                    )
            hw_min_ph = float(np.min(hw_modes)) if len(hw_modes) > 0 else None
            hw_max_ph = float(np.max(hw_modes)) if len(hw_modes) > 0 else None
            anharmonic_dict = self.run_anharmonic_sampling(
                at_md_gs,
                at_md_es,
                hw_grid,
                s_cont,
                total_S=total_S,
                e_min=e_min,
                e_max=e_max,
                n_pts=n_pts,
                f_es_mode=f_es_md,
                hw_min_phonon=hw_min_ph,
                hw_max_phonon=hw_max_ph,
            )

        self.plot_all(
            lineshape_dict,
            hw_grid,
            s_cont,
            total_S,
            anharmonic_dict=anharmonic_dict,
            zpl_energy_eV=zpl_eV,
            s_cont_std=s_cont_std,
            lineshape_std_dict=lineshape_std_dict,
        )

        res = {
            "harmonic": lineshape_dict,
            "anharmonic": anharmonic_dict,
            "pl_spectrum": pl_dict,
            "total_S": total_S,
            "total_S_std": total_S_std,
            "total_S_discrete": total_S,
            "total_S_integrated": int_s_after,
            "delta_q": dq_total,
            "s_outside_dft_fraction": float(s_outside_fraction),
            "s_outside_dft_total": float(s_outside_total),
            "acoustic_cutoff_moment_before": moment_before,
            "acoustic_cutoff_moment_after": moment_after,
            "dwf_temperatures": dwf_dict,
            "n_normal_modes": len(valid_indices),
            "n_imaginary_modes": len(imaginary_modes),
            "zpl_energy_eV": zpl_eV,
            "hw_grid": hw_grid,
            "s_cont": s_cont,
            "s_cont_std": s_cont_std,
            "lineshape_std": lineshape_std_dict,
            "cc_analysis": cc_dict,
        }
        self.export_results(res)
        return res

    def export_results(self, results: Dict[str, Any], output_dir: Optional[str] = None) -> Dict[str, str]:
        """Exports numerical results (spectral densities, lineshapes, summary) to CSV and JSON."""
        out_dir = output_dir or self.config.workspace_dir
        os.makedirs(out_dir, exist_ok=True)

        summary_json = os.path.join(out_dir, "lineshape_summary.json")
        spectral_csv = os.path.join(out_dir, "spectral_density.csv")
        lineshape_csv = os.path.join(out_dir, "optical_lineshapes.csv")

        total_S = float(results.get("total_S", 0.0))
        zpl_eV = results.get("zpl_energy_eV")
        dwf_dict = results.get("dwf_temperatures", {})
        summary_data: Dict[str, Any] = {
            "total_S": total_S,
            "total_S_std": float(results["total_S_std"]) if results.get("total_S_std") is not None else None,
            "total_S_discrete": float(results.get("total_S_discrete", total_S)),
            "total_S_integrated": float(results.get("total_S_integrated", total_S)),
            "s_outside_dft_fraction": float(results["s_outside_dft_fraction"]) if "s_outside_dft_fraction" in results else None,
            "s_outside_dft_total": float(results["s_outside_dft_total"]) if "s_outside_dft_total" in results else None,
            "acoustic_cutoff_applied": bool(self.config.finite_size_acoustic_cutoff),
            "acoustic_cutoff_moment_before_meV": float(results["acoustic_cutoff_moment_before"]) if results.get("acoustic_cutoff_moment_before") is not None else None,
            "acoustic_cutoff_moment_after_meV": float(results["acoustic_cutoff_moment_after"]) if results.get("acoustic_cutoff_moment_after") is not None else None,
            "dwf_zero_temp": float(np.exp(-total_S)),
            "dwf_temperatures": {str(T): float(dwf_dict.get(T, np.exp(-total_S))) for T in self.config.temperatures},
            "n_normal_modes": int(results.get("n_normal_modes", 0)),
            "n_imaginary_modes": int(results.get("n_imaginary_modes", 0)),
            "zpl_energy_eV": float(zpl_eV) if zpl_eV is not None else None,
            "temperatures": self.config.temperatures,
        }
        anharmonic_dict = results.get("anharmonic")
        if anharmonic_dict:
            summary_data["anharmonic"] = {
                str(T): {
                    "regime": data.get("regime"),
                    "md_strategy": data.get("md_strategy", "NVT_thermalization_to_NVE_production"),
                    "n_nvt_steps": int(data.get("n_nvt_steps", 0)),
                    "n_nve_steps": int(data.get("n_nve_steps", 0)),
                    "target_T_K": float(data.get("target_T_K", float(T))),
                    "equilibrated_T_K": float(data.get("equilibrated_T_K", float(T))),
                    "fwhm_meV": float(data.get("fwhm_meV", 0.0)),
                    "sigma_du": float(data.get("sigma_du", 0.0)),
                    "alpha_soft": float(data.get("alpha_soft", 1.0)),
                    "omega_T": float(data.get("omega_T", 0.0)),
                }
                for T, data in anharmonic_dict.items()
            }

        with open(summary_json, "w", encoding="utf-8") as f:
            json.dump(summary_data, f, indent=2)

        hw_grid = results.get("hw_grid")
        s_cont = results.get("s_cont")
        s_cont_std = results.get("s_cont_std")
        if hw_grid is not None and s_cont is not None:
            with open(spectral_csv, "w", newline="", encoding="utf-8") as f:
                writer = csv.writer(f)
                headers = ["hw_meV", "S_harmonic_per_eV"]
                if s_cont_std is not None:
                    headers.append("S_harmonic_std_per_eV")
                anh_temps = [T for T in self.config.temperatures if anharmonic_dict and T in anharmonic_dict]
                for T in anh_temps:
                    headers.append(f"S_anharmonic_{T}K_per_eV")
                    headers.append(f"VDOS_{T}K")
                writer.writerow(headers)

                for idx, (hw, s) in enumerate(zip(hw_grid, s_cont)):
                    row = [f"{hw:.4f}", f"{s:.6f}"]
                    if s_cont_std is not None:
                        row.append(f"{s_cont_std[idx]:.6f}")
                    for T in anh_temps:
                        s_t = anharmonic_dict[T].get("s_anh")
                        s_val = s_t[idx] if s_t is not None else s
                        vdos = anharmonic_dict[T]["vdos"]
                        row.append(f"{s_val:.6f}")
                        row.append(f"{vdos[idx]:.6f}")
                    writer.writerow(row)

        lineshape_dict = results.get("harmonic", {})
        pl_dict = results.get("pl_spectrum", {})
        lineshape_std = results.get("lineshape_std", {})
        if lineshape_dict:
            first_T = self.config.temperatures[0]
            if first_T in lineshape_dict:
                eg = lineshape_dict[first_T][0]
                with open(lineshape_csv, "w", newline="", encoding="utf-8") as f:
                    writer = csv.writer(f)
                    headers = ["energy_rel_meV"]
                    if zpl_eV is not None:
                        headers.append("photon_energy_eV")
                    for T in self.config.temperatures:
                        if T in lineshape_dict:
                            headers.append(f"A_harmonic_{T}K")
                            if lineshape_std and T in lineshape_std:
                                headers.append(f"A_harmonic_std_{T}K")
                        if pl_dict and T in pl_dict:
                            headers.append(f"I_PL_{T}K_norm")
                        if anharmonic_dict and T in anharmonic_dict:
                            headers.append(f"A_anharmonic_{T}K")
                    writer.writerow(headers)

                    for idx, e_rel in enumerate(eg):
                        row = [f"{e_rel:.4f}"]
                        if zpl_eV is not None:
                            row.append(f"{zpl_eV + e_rel / 1000.0:.6f}")
                        for T in self.config.temperatures:
                            if T in lineshape_dict:
                                row.append(f"{lineshape_dict[T][1][idx]:.8e}")
                                if lineshape_std and T in lineshape_std:
                                    row.append(f"{lineshape_std[T][idx]:.8e}")
                            if pl_dict and T in pl_dict:
                                row.append(f"{pl_dict[T][1][idx]:.8e}")
                            if anharmonic_dict and T in anharmonic_dict:
                                row.append(f"{anharmonic_dict[T]['lineshape'][idx]:.8e}")
                        writer.writerow(row)

        logger.info(f"[+] Numerical lineshape results exported: {summary_json}, {spectral_csv}, {lineshape_csv}")
        return {"summary": summary_json, "spectral_density": spectral_csv, "lineshapes": lineshape_csv}

    def run_anharmonic_sampling(
        self, at_gs, at_es, hw_grid, s_cont, total_S=None, e_min=None, e_max=None, n_pts=1500,
        f_es_mode=None, hw_min_phonon: Optional[float] = None, hw_max_phonon: Optional[float] = None,
    ):
        """Runs paired molecular dynamics across configured temperatures to evaluate anharmonic lineshapes."""
        return _run_anharmonic_sampling_impl(
            self,
            at_gs=at_gs,
            at_es=at_es,
            hw_grid=hw_grid,
            s_cont=s_cont,
            total_S=total_S,
            e_min=e_min,
            e_max=e_max,
            n_pts=n_pts,
            f_es_mode=f_es_mode,
            hw_min_phonon=hw_min_phonon,
            hw_max_phonon=hw_max_phonon,
        )

    def get_smart_phonon_limits(self, hw_grid, s_norm, anharmonic_dict=None, s_0k_max=None):
        """Determines optimal [x_min, x_max] and [y_min, y_max] for phonon density plots."""
        return _lp.get_smart_phonon_limits(self.config, hw_grid, s_norm, anharmonic_dict=anharmonic_dict, s_0k_max=s_0k_max)

    def get_smart_lineshape_limits(self, lineshape_dict, anharmonic_dict=None, active_curve_subset=None):
        """Determines optimal [e_min, e_max] and [y_min, y_max] for lineshape plots."""
        return _lp.get_smart_lineshape_limits(
            self.config, lineshape_dict, anharmonic_dict=anharmonic_dict, active_curve_subset=active_curve_subset
        )

    def plot_all(
        self,
        lineshape_dict,
        hw_grid,
        s_cont,
        total_S,
        anharmonic_dict=None,
        zpl_energy_eV=None,
        s_cont_std=None,
        lineshape_std_dict=None,
    ):
        """Dispatches combined and/or individual temperature plots according to `temperature_plot_mode`."""
        plot_mode = self.config.temperature_plot_mode.lower()
        if plot_mode in ("combined", "both"):
            self.plot_combined(
                lineshape_dict, hw_grid, s_cont, total_S,
                anharmonic_dict=anharmonic_dict, zpl_energy_eV=zpl_energy_eV,
                s_cont_std=s_cont_std, lineshape_std_dict=lineshape_std_dict,
            )
        if plot_mode in ("individual", "both"):
            self.plot_individual(
                lineshape_dict, hw_grid, s_cont, total_S,
                anharmonic_dict=anharmonic_dict, zpl_energy_eV=zpl_energy_eV,
                s_cont_std=s_cont_std, lineshape_std_dict=lineshape_std_dict,
            )

    def plot_combined(
        self,
        lineshape_dict,
        hw_grid,
        s_cont,
        total_S,
        anharmonic_dict=None,
        zpl_energy_eV=None,
        s_cont_std=None,
        lineshape_std_dict=None,
    ):
        """Plots a combined multi-temperature figure of phonon densities and lineshapes."""
        _lp.plot_combined(
            self.config, lineshape_dict, hw_grid, s_cont,
            anharmonic_dict=anharmonic_dict, zpl_energy_eV=zpl_energy_eV,
            s_cont_std=s_cont_std, lineshape_std_dict=lineshape_std_dict,
        )

    def plot_individual(
        self,
        lineshape_dict,
        hw_grid,
        s_cont,
        total_S,
        anharmonic_dict=None,
        zpl_energy_eV=None,
        s_cont_std=None,
        lineshape_std_dict=None,
    ):
        """Plots per-temperature figures of phonon densities and lineshapes."""
        _lp.plot_individual(
            self.config, lineshape_dict, hw_grid, s_cont,
            anharmonic_dict=anharmonic_dict, zpl_energy_eV=zpl_energy_eV,
            s_cont_std=s_cont_std, lineshape_std_dict=lineshape_std_dict,
        )

    def plot_anharmonic_comparison(self, lineshape_dict, anharmonic_dict, hw_grid, s_cont, total_S):
        """Plots harmonic and anharmonic lineshape comparisons."""
        self.plot_all(lineshape_dict, hw_grid, s_cont, total_S, anharmonic_dict=anharmonic_dict)

    def plot_lineshapes(self, lineshape_dict, hw_grid, s_cont, total_S):
        """Plots harmonic lineshapes."""
        self.plot_all(lineshape_dict, hw_grid, s_cont, total_S, anharmonic_dict=None)

    def calculate_configuration_coordinate(
        self, at_gs, at_es, zpl_energy_eV=None, lambda_min=None, lambda_max=None, n_points=None
    ):
        """Calculates 1D potential energy curves and Stokes shift parameters along the configuration coordinate."""
        from .cc_diagram import ConfigurationCoordinateEngine
        engine = ConfigurationCoordinateEngine(self.config, self.calc)
        calc_es = getattr(self, "calc_es", None)
        return engine.calculate_cc_curve(
            at_gs, at_es,
            lambda_min=lambda_min,
            lambda_max=lambda_max,
            n_points=n_points,
            zpl_energy_eV=zpl_energy_eV,
            calc_es=calc_es,
        )

    def plot_configuration_coordinate(
        self, at_gs, at_es, output_path=None, zpl_energy_eV=None, system_name=None, calc_es=None
    ):
        """Calculates 1D configuration coordinate curves and renders the 2-panel diagram."""
        from .cc_diagram import ConfigurationCoordinateEngine
        engine = ConfigurationCoordinateEngine(self.config, self.calc)
        eff_calc_es = calc_es if calc_es is not None else getattr(self, "calc_es", None)
        cc_data = engine.calculate_cc_curve(at_gs, at_es, zpl_energy_eV=zpl_energy_eV, calc_es=eff_calc_es)
        fig_path = engine.plot_configuration_coordinate(cc_data, output_path=output_path, system_name=system_name)
        cc_data["figure_path"] = fig_path
        return cc_data
