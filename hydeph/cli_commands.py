"""Standalone CLI subcommands for HyDePh: status, qc, lineshape, and converge."""

from __future__ import annotations

import os
import sys
import json
import logging
from typing import Optional, Any, Tuple
import numpy as np
import ase.io

from .config import ToolkitConfig
from .provenance import write_stage_manifest, update_incremental_provenance, compute_atoms_hash

logger = logging.getLogger("hydeph.cli")


def _is_pw_out_converged(pw_out: str) -> bool:
    """Returns True if a QE pw.out file reached JOB DONE without SCF/ionic non-convergence."""
    if not os.path.isfile(pw_out):
        return False
    try:
        with open(pw_out, "r", encoding="utf-8", errors="replace") as f:
            txt = f.read()
        if not txt.strip():
            return False
        low = txt.lower()
        return ("job done." in low) and ("convergence not achieved" not in low)
    except OSError:
        return False


def _resolve_workspace_and_config(target: str) -> Tuple[str, Optional[ToolkitConfig]]:
    """Resolves workspace directory and optional ToolkitConfig from target path."""
    if os.path.isfile(target):
        try:
            cfg = ToolkitConfig.from_file(target)
            return os.path.abspath(cfg.workspace_dir), cfg
        except Exception:
            return os.path.abspath(os.path.dirname(target)), None
    elif os.path.isdir(target):
        # Look for config in directory
        for cand in ("config.yaml", "config.yml", "config.json", "config.toml"):
            p = os.path.join(target, cand)
            if os.path.isfile(p):
                try:
                    cfg = ToolkitConfig.from_file(p)
                    return os.path.abspath(target), cfg
                except Exception:
                    pass
        return os.path.abspath(target), None
    else:
        raise FileNotFoundError(f"Target path does not exist: {target}")


def cli_status(target: str) -> int:
    """Prints a structured stage manifest table, artifact counts, QC status, and next steps."""
    try:
        ws, cfg = _resolve_workspace_and_config(target)
    except Exception as e:
        print(f"[X] Error: {e}", file=sys.stderr)
        return 1

    print("=" * 80)
    print("                      HyDePh Workspace Status")
    print("=" * 80)
    print(f"Workspace: {ws}")
    if cfg is not None:
        print(f"Defect:    {getattr(cfg, 'defect_type', 'unknown')} in {os.path.basename(cfg.pristine_cell_path)}")
    print("-" * 80)

    stages_info = [
        (1, "Pristine & Defect Relaxation", "relaxed_gs.xyz", "qe_gs_relax"),
        (2, "Configuration Coordinate", "configuration_coordinate_data.json", "cc_curve"),
        (3, "Active Framing & DFT Labels", "labeled_dft_frames.xyz", "dft_calculations"),
        (4, "Delta-NEP & ES QC", "delta_nep_parity.json", "nep_delta.txt"),
        (5, "Anharmonic CC Validation", "anharmonic_lineshapes.png", "configuration_coordinate.png"),
        (6, "Spectral Density & Lineshapes", "optical_lineshapes.csv", "spectral_density.csv"),
    ]

    last_completed = 0
    stage_statuses = []

    for stage_idx, name, primary_art, alt_art in stages_info:
        manifest_file = os.path.join(ws, f"stage_{stage_idx}_manifest.json")
        if not os.path.isfile(manifest_file):
            manifest_file = os.path.join(ws, f"manifest_stage_{stage_idx}.json")
        primary_path = os.path.join(ws, primary_art)
        alt_path = os.path.join(ws, alt_art)

        status = "PENDING"
        details = ""

        if os.path.isfile(manifest_file):
            try:
                with open(manifest_file, "r", encoding="utf-8") as f:
                    mdata = json.load(f)
                status = "COMPLETED"
                last_completed = max(last_completed, stage_idx)
                outputs = mdata.get("outputs", {})
                inputs_m = mdata.get("input_hashes", {})
                if stage_idx == 1:
                    details = "Relaxed GS and ES geometries generated"
                elif stage_idx == 2:
                    zpl = outputs.get("zpl_energy_eV", inputs_m.get("zpl_energy_eV"))
                    dq = outputs.get("delta_q", inputs_m.get("delta_q"))
                    details = f"ZPL={zpl:.3f} eV, dQ={dq:.3f} amu^(1/2) A" if (zpl is not None and dq is not None) else "CC curve mapped"
                elif stage_idx == 3:
                    n_frames = outputs.get("n_labeled_frames", len(outputs.get("frames", [])))
                    details = f"{n_frames} DFT frames labeled"
                elif stage_idx == 4:
                    f_rmse = outputs.get("force_rmse_ev_a", outputs.get("test_force_rmse_eV_A"))
                    qc_ok = outputs.get("qc_gates_passed", outputs.get("qc_passed", outputs.get("all_passed", True)))
                    gate_str = "PASSED" if qc_ok else "FAILED"
                    details = f"F_RMSE={f_rmse:.3f} eV/A, QC: {gate_str}" if f_rmse is not None else f"QC: {gate_str}"
                elif stage_idx == 5:
                    details = "Anharmonic potential validated on CC path"
                elif stage_idx == 6:
                    s_tot = outputs.get("total_S_discrete", inputs_m.get("total_S_discrete"))
                    details = f"Total S={s_tot:.3f}, Lineshapes evaluated" if s_tot is not None else "Spectral density evaluated"
            except Exception:
                status = "COMPLETED"
                last_completed = max(last_completed, stage_idx)
        elif os.path.isfile(primary_path) or os.path.isdir(alt_path) or os.path.isfile(alt_path):
            status = "COMPLETED (unmanifested)"
            last_completed = max(last_completed, stage_idx)
            details = f"Found {primary_art}"

        stage_statuses.append((stage_idx, name, status, details))

    print(f"{'Stage':<6} {'Name':<32} {'Status':<16} {'Details'}")
    print("-" * 80)
    for s_idx, s_name, s_stat, s_det in stage_statuses:
        print(f"{s_idx:<6} {s_name:<32} {s_stat:<16} {s_det}")
    print("-" * 80)

    # Check for in-flight DFT calculations in Stage 3
    dft_dir = os.path.join(ws, "dft_calculations")
    has_pending_dft = False
    if os.path.isdir(dft_dir):
        subdirs = [d for d in os.listdir(dft_dir) if os.path.isdir(os.path.join(dft_dir, d)) and d.startswith("frame_")]
        if subdirs:
            converged = sum(1 for d in subdirs if _is_pw_out_converged(os.path.join(dft_dir, d, "pw.out")))
            print(f"DFT Calculations Progress (GS): {converged}/{len(subdirs)} frames converged in {dft_dir}")
            if converged < len(subdirs):
                has_pending_dft = True
    dft_es_dir = os.path.join(ws, "dft_calculations_es")
    if os.path.isdir(dft_es_dir):
        subdirs_es = [d for d in os.listdir(dft_es_dir) if os.path.isdir(os.path.join(dft_es_dir, d)) and d.startswith("frame_")]
        if subdirs_es:
            conv_es = sum(1 for d in subdirs_es if _is_pw_out_converged(os.path.join(dft_es_dir, d, "pw.out")))
            print(f"DFT Calculations Progress (ES): {conv_es}/{len(subdirs_es)} frames converged in {dft_es_dir}")
            if conv_es < len(subdirs_es):
                has_pending_dft = True

    # Print QC status summary if available
    qc_file = os.path.join(ws, "delta_nep_qc_report.json")
    if os.path.isfile(qc_file):
        try:
            with open(qc_file, "r", encoding="utf-8") as f:
                qc_data = json.load(f)
            passed_flag = qc_data.get("qc_passed", qc_data.get("all_passed", False))
            gate_stat = "PASSED" if passed_flag else "FAILED"
            f_rmse = qc_data.get("test_force_rmse_eV_A")
            e_rmse = qc_data.get("test_energy_rmse_meV_atom")
            if e_rmse is not None and f_rmse is not None:
                print(f"Ground-State Delta-NEP QC Gate: {gate_stat} (Energy RMSE: {e_rmse:.2f} meV/at, Force RMSE: {f_rmse:.4f} eV/A)")
            else:
                print(f"Ground-State Delta-NEP QC Gate: {gate_stat}")
        except Exception:
            pass

    print("-" * 80)
    print("Recommended next step:")
    cfg_cmd = target if target.endswith((".yaml", ".yml", ".json", ".toml")) else "config.yaml"
    if last_completed == 0:
        print(f"  hydeph run {cfg_cmd} --from-stage 1")
    elif has_pending_dft:
        print("  Submit/complete cluster DFT calculations (e.g. sbatch submit_dft_pure_qe.slurm), then resume:")
        print(f"  hydeph run {cfg_cmd} --from-stage 4")
    elif last_completed < 6:
        next_st = last_completed + 1
        print(f"  hydeph run {cfg_cmd} --from-stage {next_st}")
        if next_st == 6:
            print(f"  or execute lineshapes directly: hydeph lineshape {cfg_cmd}")
    else:
        print(f"  All workflow stages completed! Results saved in {ws}.")
        print("  To sweep smearing, dephasing, or temperatures without rerunning stages 1-5:")
        print(f"  hydeph lineshape {cfg_cmd} --smearing 5.0 --dephasing 1.0")
    print("=" * 80)
    return 0


def _print_qc_section(title: str, overall_label: str, qc_data: dict) -> bool:
    """Formats either legacy dict-gate or modern bool-gate QC reports and returns overall pass flag."""
    print("=" * 80)
    print(f"                  {title}")
    print("=" * 80)

    gates = qc_data.get("gates", {})
    thresholds = qc_data.get("thresholds", {})
    all_passed = bool(qc_data.get("qc_passed", qc_data.get("all_passed", False)))

    # Metric lookup for boolean-valued gates emitted by evaluate_delta_nep_quality_control
    _metric_key_map = {
        "test_force_rmse": ("test_force_rmse_eV_A", "max_test_force_rmse_eV_A"),
        "gs_residual_force": ("gs_residual_force_max_eV_A", "max_gs_residual_force_eV_A"),
        "refinement_displacement": ("refinement_displacement_A", "max_refinement_displacement_A"),
        "fc_path_error": ("fc_path_energy_max_err_meV", "max_fc_path_error_meV"),
        "delta_erel_error": ("delta_erel_error_pct", "max_erel_error_pct"),
        "small_disp_force_rmse": ("small_disp_force_rmse_eV_A", "max_small_disp_force_rmse_eV_A"),
    }

    print(f"{'Metric':<35} {'Value':<18} {'Threshold':<15} {'Status'}")
    print("-" * 80)
    for g_name, g_info in gates.items():
        if isinstance(g_info, dict):
            val = g_info.get("value")
            thresh = g_info.get("threshold")
            passed = bool(g_info.get("passed", False))
        else:
            val_k, thr_k = _metric_key_map.get(g_name, (g_name, f"max_{g_name}"))
            val = qc_data.get(val_k)
            thresh = thresholds.get(thr_k)
            passed = bool(g_info)
        stat = "PASS" if passed else "FAIL"
        val_str = f"{val:.4f}" if isinstance(val, (int, float)) else str(val)
        thresh_str = f"{thresh:.4f}" if isinstance(thresh, (int, float)) else str(thresh)
        print(f"{g_name:<35} {val_str:<18} {thresh_str:<15} {stat}")
    print("-" * 80)
    print(f"Overall {overall_label} Gate: {'PASSED' if all_passed else 'FAILED'}")
    return all_passed


def cli_qc(target: str) -> int:
    """Reads and prints the comprehensive Ground-State and Excited-State QC reports."""
    try:
        ws, _ = _resolve_workspace_and_config(target)
    except Exception as e:
        print(f"[X] Error: {e}", file=sys.stderr)
        return 1

    qc_gs_file = os.path.join(ws, "delta_nep_qc_report.json")
    qc_es_candidates = [
        os.path.join(ws, "delta_nep_qc_report_excited_state.json"),
        os.path.join(ws, "delta_nep_es_qc_report.json"),
    ]
    qc_es_file = next((p for p in qc_es_candidates if os.path.isfile(p)), None)

    if not os.path.isfile(qc_gs_file) and qc_es_file is None:
        print(f"[!] No QC reports found in workspace: {ws}")
        print("    Run Stage 4 (Delta-NEP Training) to generate QC reports.")
        return 1

    all_ok = True
    es_data_fallback = None

    if os.path.isfile(qc_gs_file):
        with open(qc_gs_file, "r", encoding="utf-8") as f:
            raw_gs = json.load(f)
        gs_qc = raw_gs.get("ground_state") if isinstance(raw_gs.get("ground_state"), dict) and "gates" in raw_gs["ground_state"] else raw_gs
        if isinstance(raw_gs.get("excited_state"), dict):
            es_data_fallback = raw_gs["excited_state"]
        if not _print_qc_section("Ground-State Delta-NEP Quality Control (QC)", "Ground-State", gs_qc):
            all_ok = False

    if qc_es_file is not None or es_data_fallback is not None:
        print()
        if qc_es_file is not None:
            with open(qc_es_file, "r", encoding="utf-8") as f:
                es_qc = json.load(f)
        else:
            es_qc = es_data_fallback
        if not _print_qc_section("Excited-State Delta-NEP Quality Control (QC)", "Excited-State", es_qc):
            all_ok = False

    print("=" * 80)
    return 0 if all_ok else 1


def cli_lineshape(config_path: str, args: Any) -> int:
    """Executes Stage 6 directly from existing relaxed structures and trained potentials."""
    cfg = ToolkitConfig.from_file(config_path)

    # Apply CLI parameter overrides
    if getattr(args, "smearing", None) is not None:
        cfg.phonon_smearing_meV = float(args.smearing)
    if getattr(args, "dephasing", None) is not None:
        cfg.dephasing_gamma_meV = float(args.dephasing)
    if getattr(args, "tau", None) is not None:
        cfg.time_window_tau_fs = float(args.tau)
    if getattr(args, "embedding", None) is not None:
        cfg.phonon_embedding_method = str(args.embedding)
    if getattr(args, "temperatures", None) is not None:
        temps = [float(t.strip()) for t in str(args.temperatures).split(",") if t.strip()]
        if not temps or any(t <= 0.0 for t in temps):
            raise ValueError(f"Invalid --temperatures value: {args.temperatures!r}. Must be positive Kelvin values.")
        cfg.temperatures = temps

    ws = os.path.abspath(cfg.workspace_dir)
    relaxed_gs_path = os.path.join(ws, "relaxed_gs.xyz")
    relaxed_es_path = os.path.join(ws, "relaxed_es.xyz")

    if not os.path.isfile(relaxed_gs_path) or not os.path.isfile(relaxed_es_path):
        print(f"[X] Error: relaxed_gs.xyz or relaxed_es.xyz missing in {ws}.", file=sys.stderr)
        print("    Run stages 1-5 first or resume with 'hydeph run config.yaml'.", file=sys.stderr)
        return 1

    at_gs = ase.io.read(relaxed_gs_path)
    at_es = ase.io.read(relaxed_es_path)

    from .calculator import HybridDefectCalculator, PairedDefectCalculator
    from .lineshape import LineshapeEngine

    logger.info(f"[-] Initializing Hybrid Calculator from workspace {ws}...")
    delta_gs_file = os.path.join(ws, "nep_delta_gs.txt")
    if not os.path.isfile(delta_gs_file):
        delta_gs_file = os.path.join(ws, "nep_delta.txt")
    hybrid_calc = HybridDefectCalculator(
        cfg.foundation_potential_path,
        delta_gs_file if os.path.isfile(delta_gs_file) else None,
    )
    calc_es = None
    paired_calc = None

    delta_es_file = os.path.join(ws, "nep_delta_es.txt")
    if os.path.isfile(delta_es_file):
        try:
            calc_es = HybridDefectCalculator(
                cfg.foundation_potential_path,
                delta_es_file,
                calc_base=hybrid_calc.calc_base,
            )
            paired_calc = PairedDefectCalculator(hybrid_calc, calc_es)
            logger.info(f"[+] Paired Excited-State Hybrid Calculator initialized ({delta_es_file}).")
        except Exception as e:
            logger.warning(f"[!] Warning: Could not initialize excited-state calculator: {e}")

    engine = LineshapeEngine(cfg, hybrid_calc, calc_es=calc_es)
    if paired_calc is not None:
        engine.paired_calc = paired_calc

    logger.info("[-] Computing spectral density and lineshapes (Stage 6)...")
    res = engine.calculate_spectral_density_and_lineshapes(at_gs, at_es)

    # Committee uncertainty if present (check both delta_nep_committee/ and workspace member files)
    pot_dir = os.path.join(ws, "delta_nep_committee")
    committee_files: list[str] = []
    if os.path.isdir(pot_dir):
        committee_files = sorted(os.path.join(pot_dir, f) for f in os.listdir(pot_dir) if f.endswith(".txt"))
    elif os.path.isdir(ws):
        committee_files = sorted(
            os.path.join(ws, f)
            for f in os.listdir(ws)
            if f.startswith("nep_delta_gs_") and f.endswith(".txt") and f != "nep_delta_gs.txt"
        )
    if len(committee_files) >= 2 and hasattr(engine, "evaluate_committee_lineshape_uncertainty"):
        try:
            engine.evaluate_committee_lineshape_uncertainty(at_gs, at_es, committee_files)
        except Exception as e:
            logger.warning(f"[!] Warning: Committee uncertainty calculation failed: {e}")

    res_meta = {k: v for k, v in res.items() if not isinstance(v, np.ndarray)}
    s6_inputs = {
        "at_gs": compute_atoms_hash(at_gs),
        "at_es": compute_atoms_hash(at_es),
        **res_meta,
    }
    write_stage_manifest(ws, 6, cfg.to_dict(), s6_inputs, output_files=["optical_lineshapes.csv", "spectral_density.csv"])
    update_incremental_provenance(ws, 6, res, cfg)
    logger.info(f"[+] Lineshape spectroscopy completed successfully -> {ws}")
    return 0


def cli_converge(config_path: str, args: Any) -> int:
    """Convenience helper scanning phonon supercell sizes and smearing parameters."""
    cfg = ToolkitConfig.from_file(config_path)
    ws = os.path.abspath(cfg.workspace_dir)

    relaxed_gs_path = os.path.join(ws, "relaxed_gs.xyz")
    relaxed_es_path = os.path.join(ws, "relaxed_es.xyz")
    if not os.path.isfile(relaxed_gs_path) or not os.path.isfile(relaxed_es_path):
        print(f"[X] Error: relaxed_gs.xyz or relaxed_es.xyz missing in {ws}.", file=sys.stderr)
        return 1

    at_gs = ase.io.read(relaxed_gs_path)
    at_es = ase.io.read(relaxed_es_path)

    from .calculator import HybridDefectCalculator
    from .lineshape import LineshapeEngine

    delta_gs_file = os.path.join(ws, "nep_delta_gs.txt")
    if not os.path.isfile(delta_gs_file):
        delta_gs_file = os.path.join(ws, "nep_delta.txt")
    hybrid_calc = HybridDefectCalculator(
        cfg.foundation_potential_path,
        delta_gs_file if os.path.isfile(delta_gs_file) else None,
    )
    engine = LineshapeEngine(cfg, hybrid_calc)

    supercell_list = [(1, 1, 1), (2, 2, 2)]
    if getattr(args, "supercells", None):
        supercell_list = []
        for s in args.supercells.split(";"):
            dims = [int(x.strip()) for x in s.split(",")]
            supercell_list.append(tuple(dims))

    smearings = [2.0, 5.0, 10.0]
    if getattr(args, "smearings", None):
        smearings = [float(x.strip()) for x in args.smearings.split(",")]

    results = []
    print(f"[-] Running convergence scan across {len(supercell_list)} supercells and {len(smearings)} smearing values...")

    orig_rep = cfg.phonon_supercell_repeat
    orig_smear = cfg.phonon_smearing_meV
    try:
        for sc in supercell_list:
            cfg.phonon_supercell_repeat = sc
            for sm in smearings:
                cfg.phonon_smearing_meV = sm
                try:
                    res = engine.calculate_spectral_density_and_lineshapes(at_gs, at_es)
                    s_tot = res.get("total_S_discrete", 0.0)
                    s_integ = res.get("total_S_integrated", 0.0)
                    results.append({
                        "supercell": f"{sc[0]}x{sc[1]}x{sc[2]}",
                        "smearing_meV": sm,
                        "total_S_discrete": s_tot,
                        "total_S_integrated": s_integ,
                    })
                except Exception as e:
                    logger.warning(f"[!] Scan failed for {sc} with smearing {sm}: {e}")
    finally:
        cfg.phonon_supercell_repeat = orig_rep
        cfg.phonon_smearing_meV = orig_smear

    csv_path = os.path.join(ws, "convergence_summary.csv")
    import csv
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["supercell", "smearing_meV", "total_S_discrete", "total_S_integrated"])
        writer.writeheader()
        writer.writerows(results)

    print(f"[+] Convergence summary written to {csv_path}")
    return 0
