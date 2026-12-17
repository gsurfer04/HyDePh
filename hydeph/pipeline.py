"""End-to-end Delta-NEP training and optical lineshape pipeline."""

from __future__ import annotations

import os
import sys
import time
import json
import shutil
import argparse
import logging
from typing import Optional, Dict, Any, List, Set, Union, Tuple
import numpy as np
import ase.io
from ase import Atoms

from .config import ToolkitConfig
from .defect_builder import DefectBuilder, mic_displacement
from .frame_sampler import FrameSampler
from .qe_runner import QERunner
from .delta_trainer import DeltaTrainer, evaluate_delta_nep_quality_control
from .calculator import HybridDefectCalculator, PairedDefectCalculator
from .lineshape import LineshapeEngine
from .provenance import (
    write_stage_manifest,
    verify_stage_manifest,
    update_incremental_provenance,
    calculate_file_sha256,
    compute_atoms_hash,
    generate_provenance_manifest,
    write_provenance,
)

logger = logging.getLogger(__name__)


def setup_logging(
    log_file: Optional[str] = None,
    level: int = logging.INFO,
    console: bool = True,
) -> logging.Logger:
    """Configures centralized logging for HyDePh to console and an automatic log file.

    Parameters
    ----------
    log_file : str, optional
        Path to output log file (e.g. hydeph.log in workspace).
    level : int
        Logging level (default: logging.INFO).
    console : bool
        Whether to attach a stdout console handler.

    Returns
    -------
    logging.Logger
        The root 'hydeph' package logger.
    """
    pkg_logger = logging.getLogger("hydeph")
    pkg_logger.setLevel(level)

    # Console stream handler
    if console and not any(
        isinstance(h, logging.StreamHandler) and not isinstance(h, logging.FileHandler)
        for h in pkg_logger.handlers
    ):
        ch = logging.StreamHandler(sys.stdout)
        ch.setLevel(level)
        ch.setFormatter(logging.Formatter("%(message)s"))
        pkg_logger.addHandler(ch)

    # File handler
    if log_file:
        os.makedirs(os.path.dirname(os.path.abspath(log_file)), exist_ok=True)
        norm_target = os.path.normcase(os.path.abspath(log_file))
        already_attached = False
        for h in pkg_logger.handlers:
            if isinstance(h, logging.FileHandler):
                if os.path.normcase(os.path.abspath(h.baseFilename)) == norm_target:
                    already_attached = True
                    break
        if not already_attached:
            fh = logging.FileHandler(log_file, mode="a", encoding="utf-8")
            fh.setLevel(level)
            fh.setFormatter(
                logging.Formatter(
                    "%(asctime)s [%(levelname)s] %(message)s",
                    datefmt="%Y-%m-%d %H:%M:%S",
                )
            )
            pkg_logger.addHandler(fh)

    return pkg_logger


def parse_stage_arg(val: Optional[Union[int, str, List[Any], Set[Any]]]) -> Set[int]:
    """Parses stage arguments (int, string name, comma-separated list) into a set of stage integers (1..6)."""
    if val is None:
        return set()
    if isinstance(val, (int, float)):
        return {int(val)}
    if isinstance(val, (list, tuple, set)):
        res: Set[int] = set()
        for item in val:
            res.update(parse_stage_arg(item))
        return res

    stage_map = {
        "defect_construction": 1,
        "supercell": 1,
        "relaxation": 1,
        "frame_sampling": 2,
        "sampling": 2,
        "dft_labeling": 3,
        "dft": 3,
        "labeling": 3,
        "delta_training": 4,
        "training": 4,
        "delta_nep": 4,
        "hybrid_assembly": 5,
        "assembly": 5,
        "optical_lineshapes": 6,
        "lineshapes": 6,
    }
    res = set()
    for token in str(val).split(","):
        t = token.strip().lower()
        if t.isdigit():
            res.add(int(t))
        elif t in stage_map:
            res.add(stage_map[t])
    return res


def check_foundation_bulk_stability(
    pristine_atoms: Atoms,
    calc_foundation,
    delta: float = 0.01,
    supercell_repeat: Optional[Tuple[int, int, int]] = None,
) -> Tuple[int, float]:
    """Evaluates whether the foundation potential is dynamically stable on the pristine bulk cell.

    Computes a finite-difference numerical Hessian on the pristine bulk cell (or supercell if
    supercell_repeat is provided) using the foundation calculator and diagonalizes the
    mass-weighted dynamical matrix. If imaginary modes are present, it indicates that the
    foundation model possesses unphysical negative curvatures or zone-boundary soft phonon
    branches at this lattice volume.

    Parameters
    ----------
    pristine_atoms : Atoms
        Pristine bulk unit cell.
    calc_foundation : Calculator
        Initialized foundation potential calculator (e.g. CPUNEP).
    delta : float
        Displacement magnitude in Angstroms.
    supercell_repeat : tuple of int, optional
        Supercell expansion multipliers (nx, ny, nz) to diagnose zone-boundary phonon instabilities.
        Default is (2, 2, 2).

    Returns
    -------
    Tuple[int, float]
        (number_of_imaginary_modes, worst_imaginary_frequency_in_meV)
    """
    if len(pristine_atoms) == 0 or calc_foundation is None:
        return 0, 0.0

    if supercell_repeat is not None and any(int(r) > 1 for r in supercell_repeat):
        eval_atoms = pristine_atoms.repeat(supercell_repeat)
    else:
        eval_atoms = pristine_atoms.copy()

    natoms = len(eval_atoms)
    at = eval_atoms.copy()
    at.calc = calc_foundation
    H = np.zeros((3 * natoms, 3 * natoms))
    r = 0
    for a in range(natoms):
        for c in range(3):
            p_p = at.positions.copy()
            p_p[a, c] += delta
            at.set_positions(p_p)
            f_p = at.get_forces().copy()

            p_m = at.positions.copy()
            p_m[a, c] -= delta
            at.set_positions(p_m)
            f_m = at.get_forces().copy()

            H[r] = (-(f_p - f_m) / (2.0 * delta)).ravel()
            r += 1

    H_sym = 0.5 * (H + H.T)
    from ase.vibrations.data import VibrationsData
    vib = VibrationsData(eval_atoms, H_sym.reshape(natoms, 3, natoms, 3))
    energies = vib.get_energies()
    im_modes = [e for e in energies if abs(e.imag) * 1000.0 > 1.0]
    worst = float(max([abs(e.imag) * 1000.0 for e in im_modes], default=0.0))
    return len(im_modes), worst


def run_pipeline(
    config: ToolkitConfig,
    max_dft_frames: Optional[int] = None,
    n_procs_qe: Optional[int] = None,
    n_workers_qe: Optional[int] = None,
    from_stage: int = 1,
    to_stage: Optional[int] = None,
    force_stage: Optional[Union[int, str, List[Any]]] = None,
    prepare_dft_inputs: bool = False,
    prepare_relaxation_inputs: bool = False,
) -> Dict[str, Any]:
    """Runs the complete Delta-NEP defect workflow and returns a summary dictionary.

    Parameters
    ----------
    config : ToolkitConfig
        Active workflow configuration.
    max_dft_frames : int, optional
        Override maximum DFT frames to label.
    n_procs_qe : int, optional
        Override MPI processes per QE calculation.
    n_workers_qe : int, optional
        Override concurrent QE worker pools.
    from_stage : int
        Stage to resume execution from (1..6, default 1).
    to_stage : int, optional
        Stage to stop execution at (1..6, default 6).
    force_stage : int or str or list, optional
        Stages to force re-execution even if cached artifacts exist.
    prepare_dft_inputs : bool
        Whether to pre-generate all Quantum ESPRESSO pw.in input files and standalone
        SLURM scripts in Stage 2.
    prepare_relaxation_inputs : bool
        Whether to pre-generate Quantum ESPRESSO relaxation and SCF input decks and
        standalone SLURM scripts in Stage 1 for decoupled HPC execution.

    Returns
    -------
    Dict[str, Any]
        Summary dictionary containing paths, energies, provenance, and lineshapes.
    """
    t_start = time.time()
    eff_max_dft = max_dft_frames if max_dft_frames is not None else config.max_dft_frames
    eff_n_procs = n_procs_qe if n_procs_qe is not None else config.n_procs_qe
    eff_n_workers = n_workers_qe if n_workers_qe is not None else config.n_workers_qe
    from_stage = int(from_stage) if from_stage is not None else 1
    eff_to_stage = int(to_stage) if to_stage is not None else 6
    force_stages = parse_stage_arg(force_stage)

    # Configure centralized logging to file and console; detach newly-added FileHandler on exit
    log_path = os.path.join(config.workspace_dir, "hydeph.log")
    pkg_logger = logging.getLogger("hydeph")
    norm_log = os.path.normcase(os.path.abspath(log_path))
    had_log_handler = any(
        isinstance(h, logging.FileHandler) and os.path.normcase(os.path.abspath(h.baseFilename)) == norm_log
        for h in pkg_logger.handlers
    )
    setup_logging(log_file=log_path)

    def _record_or_verify_stage_manifest(
        stage_idx: int,
        inputs_dict: Dict[str, Any],
        output_files: List[str],
        prov_payload: Dict[str, Any],
        was_executed: bool,
    ) -> None:
        manifest_path = os.path.join(config.workspace_dir, f"stage_{stage_idx}_manifest.json")
        cfg_dict = config.to_dict()
        if was_executed or not os.path.isfile(manifest_path):
            write_stage_manifest(config.workspace_dir, stage_idx, cfg_dict, inputs_dict, output_files=output_files)
            update_incremental_provenance(config.workspace_dir, stage_idx, prov_payload)
        elif not verify_stage_manifest(config.workspace_dir, stage_idx, cfg_dict, inputs_dict, required_outputs=output_files):
            logger.warning(
                f"[!] Notice: Upstream configuration or inputs changed since Stage {stage_idx} manifest was recorded. "
                f"Run with --from-stage {stage_idx} or --force-stage {stage_idx} to refresh."
            )

    try:
        return _run_pipeline_body(
            config=config,
            eff_max_dft=eff_max_dft,
            eff_n_procs=eff_n_procs,
            eff_n_workers=eff_n_workers,
            from_stage=from_stage,
            eff_to_stage=eff_to_stage,
            force_stages=force_stages,
            prepare_dft_inputs=prepare_dft_inputs,
            prepare_relaxation_inputs=prepare_relaxation_inputs,
            t_start=t_start,
            log_path=log_path,
            _record_or_verify_stage_manifest=_record_or_verify_stage_manifest,
        )
    finally:
        if not had_log_handler:
            for h in list(pkg_logger.handlers):
                if isinstance(h, logging.FileHandler) and os.path.normcase(os.path.abspath(h.baseFilename)) == norm_log:
                    pkg_logger.removeHandler(h)
                    try:
                        h.flush()
                        h.close()
                    except Exception:
                        pass


def _write_hybrid_relaxed_xyz(out_path: str, atoms_in: Atoms) -> None:
    """Atomically writes hybrid-relaxed geometry while avoiding calc/info 'energy' collisions."""
    at_out = atoms_in.copy()
    if atoms_in.calc is not None and "energy" in getattr(atoms_in.calc, "results", {}):
        at_out.info["hybrid_energy_eV"] = float(atoms_in.calc.results["energy"])
    at_out.calc = None
    tmp_path = out_path + ".tmp"
    try:
        ase.io.write(tmp_path, at_out, format="extxyz")
        os.replace(tmp_path, out_path)
    except Exception as exc:
        logger.warning(f"    [!] Failed to write {out_path}: {exc}")
        if os.path.isfile(tmp_path):
            try:
                os.remove(tmp_path)
            except OSError:
                pass


def _run_pipeline_body(
    config: ToolkitConfig,
    eff_max_dft: Optional[int],
    eff_n_procs: int,
    eff_n_workers: int,
    from_stage: int,
    eff_to_stage: int,
    force_stages: Set[int],
    prepare_dft_inputs: bool,
    prepare_relaxation_inputs: bool,
    t_start: float,
    log_path: str,
    _record_or_verify_stage_manifest: Any,
) -> Dict[str, Any]:

    config.validate()
    config.export_resolved_manifest()

    logger.info("=" * 78)
    logger.info("      AUTOMATED COLOR-CENTER DELTA-NEP WORKFLOW PIPELINE")
    logger.info("=" * 78)
    logger.info(f"Workspace: {os.path.abspath(config.workspace_dir)}")
    logger.info(f"Log file: {os.path.abspath(log_path)}")
    logger.info(f"Foundation Potential: {config.foundation_potential_path}")
    logger.info(f"Temperatures of interest: {config.temperatures} K")
    logger.info(f"Pseudopotentials: {config.pseudopotentials}")
    if from_stage > 1:
        logger.info(f"Resuming workflow from Stage {from_stage}")
    if eff_to_stage < 6:
        logger.info(f"Stopping workflow after Stage {eff_to_stage}")
    if force_stages:
        logger.info(f"Forcing re-execution of Stage(s): {sorted(list(force_stages))}")
    logger.info("=" * 78)

    qe = QERunner(
        config,
        n_procs=eff_n_procs,
        pw_exe=config.pw_exe,
        mpi_command=config.mpi_command,
        mpi_args=config.mpi_args,
        n_workers=eff_n_workers,
        timeout_s=config.qe_timeout_s,
    )
    builder = DefectBuilder(config, calc_qe=qe)
    shared_foundation = builder.calc_foundation

    # -------------------------------------------------------------------------
    # [STEP 1/6] Defect Construction & Geometry Optimization
    # -------------------------------------------------------------------------
    gs_xyz = os.path.join(config.workspace_dir, "relaxed_gs.xyz")
    es_xyz = os.path.join(config.workspace_dir, "relaxed_es.xyz")

    if prepare_relaxation_inputs or getattr(config, "prepare_relaxation_inputs", False):
        logger.info("\n[-] Pre-generating Quantum ESPRESSO relaxation decks and standalone SLURM scripts...")
        pristine_sc, defect_sc = builder.build_supercell_and_defect()
        res = builder.prepare_relaxation_inputs(defect_sc)
        logger.info("=" * 78)
        logger.info("      NEXT STEPS FOR DECOUPLED HPC RELAXATION:")
        logger.info("=" * 78)
        logger.info("1. Submit ground- and excited-state relaxations to compute nodes:")
        slurm_fname = os.path.basename(res['slurm_script']) if res.get('slurm_script') else 'submit_relaxations_pure_qe.slurm'
        logger.info(f"   sbatch {slurm_fname}")
        logger.info("   Runs standalone pw.x on compute nodes (no Python environment required).")
        logger.info("")
        logger.info("2. Once relaxations complete, resume pipeline execution:")
        logger.info(f"   hydeph {config.workspace_dir}/config.yaml --from-stage 2")
        logger.info("=" * 78)
        return res

    if from_stage <= 1 or 1 in force_stages:
        logger.info("\n[STEP 1/6] Defect Construction & Geometry Optimization...")
        pristine_sc, defect_sc = builder.build_supercell_and_defect()
        at_gs = builder.relax_ground_state(defect_sc, force_relax=(1 in force_stages))
        at_es, dq_fc = builder.generate_excited_state_geometry(at_gs, force_relax=(1 in force_stages))
    else:
        logger.info(f"\n[STEP 1/6] Skipping Defect Construction (resuming from stage {from_stage})...")
        cand_gs_out = os.path.join(config.workspace_dir, "qe_gs_relax", "pw.out")
        gs_stale = (
            os.path.isfile(gs_xyz)
            and os.path.isfile(cand_gs_out)
            and os.path.getmtime(cand_gs_out) > os.path.getmtime(gs_xyz)
        )
        if not os.path.isfile(gs_xyz) or gs_stale:
            if os.path.isfile(cand_gs_out):
                try:
                    from .qe_runner import parse_qe_relaxation_output
                    at_parsed, e_ev = parse_qe_relaxation_output(cand_gs_out, require_converged=True)
                    if at_parsed is not None:
                        os.makedirs(config.workspace_dir, exist_ok=True)
                        ase.io.write(gs_xyz, at_parsed, format="extxyz")
                        logger.info(f"[+] Discovered converged relaxation output at '{cand_gs_out}', extracted to '{gs_xyz}'")
                except Exception as e:
                    logger.warning(f"[-] Could not parse '{cand_gs_out}': {e}")
            if not os.path.isfile(gs_xyz):
                raise FileNotFoundError(
                    f"Cannot resume from stage {from_stage}: Relaxed ground state '{gs_xyz}' not found in workspace '{config.workspace_dir}'. "
                    "Run stage 1 first or set --from-stage 1."
                )
        at_gs = ase.io.read(gs_xyz)
        cand_es_out = os.path.join(config.workspace_dir, "qe_es_relax", "pw.out")
        es_stale = (
            os.path.isfile(es_xyz)
            and os.path.isfile(cand_es_out)
            and os.path.getmtime(cand_es_out) > os.path.getmtime(es_xyz)
        )
        if not os.path.isfile(es_xyz) or es_stale:
            if not os.path.isfile(es_xyz) and getattr(config, "excited_cell_path", None) and os.path.isfile(config.excited_cell_path):
                shutil.copy2(config.excited_cell_path, es_xyz)
                logger.info(f"[+] Imported excited state from '{config.excited_cell_path}' -> '{es_xyz}'")
            elif os.path.isfile(cand_es_out):
                try:
                    from .qe_runner import parse_qe_relaxation_output
                    at_parsed, e_ev = parse_qe_relaxation_output(cand_es_out, require_converged=True)
                    if at_parsed is not None:
                        os.makedirs(config.workspace_dir, exist_ok=True)
                        ase.io.write(es_xyz, at_parsed, format="extxyz")
                        logger.info(f"[+] Discovered converged excited relaxation output at '{cand_es_out}', extracted to '{es_xyz}'")
                    elif not os.path.isfile(es_xyz):
                        raise RuntimeError(
                            f"Cannot resume from stage {from_stage}: Excited-state relaxation output '{cand_es_out}' "
                            "exists but did NOT converge. Inspect qe_es_relax/pw.out, fix SCF/BFGS convergence, and re-run."
                        )
                except RuntimeError:
                    raise
                except Exception as e:
                    logger.warning(f"[-] Could not parse '{cand_es_out}': {e}")
        if os.path.isfile(es_xyz):
            at_es = ase.io.read(es_xyz)
        else:
            logger.info("    [i] relaxed_es.xyz not found; generating from relaxed_gs.xyz...")
            at_es, _ = builder.generate_excited_state_geometry(at_gs)
        dq_vec = mic_displacement(at_es.positions, at_gs.positions, at_gs.cell)
        m = at_gs.get_masses()
        dq_fc = float(np.sqrt(np.sum(m[:, None] * (dq_vec ** 2))))
        logger.info(f"[+] Loaded relaxed GS ({len(at_gs)} atoms) and ES (Delta Q = {dq_fc:.4f} amu^(1/2)*A)")

    stage_1_inputs = {}
    if config.pristine_cell_path and os.path.isfile(config.pristine_cell_path):
        stage_1_inputs["pristine_cell"] = calculate_file_sha256(config.pristine_cell_path)
    if config.foundation_potential_path and os.path.isfile(config.foundation_potential_path):
        stage_1_inputs["foundation_potential"] = calculate_file_sha256(config.foundation_potential_path)
    s1_executed = (from_stage <= 1 or 1 in force_stages)
    s1_outs = [f for f in ["relaxed_gs.xyz", "relaxed_es.xyz", "delta_scf_spec.json"] if os.path.isfile(os.path.join(config.workspace_dir, f))]
    _record_or_verify_stage_manifest(
        1,
        stage_1_inputs,
        s1_outs,
        {"at_gs_atoms": len(at_gs), "at_es_atoms": len(at_es), "dq_fc": dq_fc},
        was_executed=s1_executed,
    )

    if eff_to_stage <= 1:
        logger.info(f"\n[+] Pipeline stopped after Stage 1 as requested (--to-stage {eff_to_stage}).")
        return {
            "workspace_dir": config.workspace_dir,
            "at_gs": at_gs,
            "at_es": at_es,
            "dq_fc": dq_fc,
            "stage": 1,
        }

    # -------------------------------------------------------------------------
    # [STEP 2/6] Representative Frame Generation Protocol
    # -------------------------------------------------------------------------
    cand_xyz = os.path.join(config.workspace_dir, "candidate_frames.xyz")
    sampler = FrameSampler(config, calc_foundation=shared_foundation)

    # Proactive foundation potential bulk stability diagnostic (skip on resume beyond Stage 3)
    if (
        (from_stage <= 3 or 2 in force_stages or 3 in force_stages)
        and shared_foundation is not None
        and config.pristine_cell_path
        and os.path.isfile(config.pristine_cell_path)
    ):
        try:
            pris_cell_diag = ase.io.read(config.pristine_cell_path)
            n_im_pris, worst_im_pris = check_foundation_bulk_stability(
                pris_cell_diag, shared_foundation, supercell_repeat=(2, 2, 2)
            )
            if n_im_pris > 0:
                logger.warning(
                    f"\n[!] WARNING: Foundation potential exhibits {n_im_pris} imaginary phonon mode(s) "
                    f"on pristine bulk cell (worst: {worst_im_pris:.2f}i meV).\n"
                    f"    The foundation model is dynamically unstable for this host crystal at this cell volume.\n"
                    f"    If bulk imaginary modes persist in Step 6, consider setting `max_imaginary_modes={n_im_pris}` "
                    f"or using `rattle_mode='hybrid'` to provide whole-supercell restoring training data to Delta-NEP."
                )
        except Exception as exc:
            logger.debug(f"Pristine bulk stability check skipped: {exc}")

    if from_stage <= 2 or 2 in force_stages:
        logger.info("\n[STEP 2/6] Representative Frame Generation Protocol...")
        candidate_frames = sampler.assemble_candidate_dataset(
            at_gs, at_es, force_resample=(2 in force_stages)
        )
    else:
        logger.info(f"\n[STEP 2/6] Skipping Frame Sampling (resuming from stage {from_stage})...")
        if not os.path.isfile(cand_xyz):
            raise FileNotFoundError(
                f"Cannot resume from stage {from_stage}: Candidate frames file '{cand_xyz}' not found. "
                "Run stage 2 first or set --from-stage 2."
            )
        candidate_frames = ase.io.read(cand_xyz, index=":")
        logger.info(f"[+] Loaded {len(candidate_frames)} candidate frames from {cand_xyz}")

    stage_2_inputs = {}
    if os.path.isfile(gs_xyz):
        stage_2_inputs["relaxed_gs"] = calculate_file_sha256(gs_xyz)
    if os.path.isfile(es_xyz):
        stage_2_inputs["relaxed_es"] = calculate_file_sha256(es_xyz)
    s2_executed = (from_stage <= 2 or 2 in force_stages)
    s2_outs = [f for f in ["candidate_frames.xyz", "configuration_coordinate_curve.csv", "configuration_coordinate_data.json"] if os.path.isfile(os.path.join(config.workspace_dir, f))]
    _record_or_verify_stage_manifest(
        2,
        stage_2_inputs,
        s2_outs,
        {"n_candidates": len(candidate_frames)},
        was_executed=s2_executed,
    )

    # Pre-generate DFT input decks and standalone SLURM runner scripts if stopping at stage 2 or requested
    dft_inputs_res = None
    if eff_to_stage == 2 or prepare_dft_inputs or getattr(config, "prepare_dft_inputs", False):
        logger.info("\n[-] Pre-generating Quantum ESPRESSO pw.in input decks and standalone SLURM scripts...")
        dft_inputs_res = qe.prepare_all_dft_inputs(candidate_frames, at_gs=at_gs)

    if eff_to_stage <= 2 or prepare_dft_inputs or getattr(config, "prepare_dft_inputs", False):
        n_gs = dft_inputs_res.get("n_gs_frames", len(candidate_frames)) if dft_inputs_res else len(candidate_frames)
        n_es = dft_inputs_res.get("n_es_frames", 0) if dft_inputs_res else 0
        total_dft = n_gs + n_es
        array_max_idx = max(0, total_dft - 1)

        logger.info("\n[+] Pipeline stopped after Stage 2 as requested.")
        logger.info("=" * 78)
        logger.info("      NEXT STEPS FOR DECOUPLED HPC DFT CALCULATIONS (STAGE 2/3):")
        logger.info("=" * 78)
        logger.info(f"Generated {n_gs} GS and {n_es} ES Quantum ESPRESSO input decks.")
        logger.info("1. Submit pure Quantum ESPRESSO calculations to the compute nodes:")
        logger.info("   • High-throughput SLURM Job Array (Recommended):")
        logger.info(f"     sbatch --array=0-{array_max_idx}%16 submit_dft_array_pure_qe.slurm")
        logger.info("   • Standalone batch job (4 A100 GPUs):")
        logger.info("     sbatch submit_dft_pure_qe.slurm")
        logger.info("   • Debug queue (fast <= 30 min run):")
        logger.info("     sbatch --qos=boost_qos_dbg submit_dft_pure_qe.slurm")
        logger.info("   Runs standalone pw.x on compute nodes (no Python environment required).")
        logger.info("")
        logger.info("2. Once DFT calculations complete, resume pipeline execution on login node / WSL:")
        logger.info(f"   hydeph {config.workspace_dir}/config.yaml --from-stage 4")
        logger.info("=" * 78)
        return {
            "workspace_dir": config.workspace_dir,
            "candidate_frames": candidate_frames,
            "dq_fc": dq_fc,
            "stage": 2,
            "dft_inputs": dft_inputs_res,
        }

    # -------------------------------------------------------------------------
    # [STEP 3/6] High-Fidelity DFT Labeling (Quantum ESPRESSO)
    # -------------------------------------------------------------------------
    labeled_xyz = os.path.join(config.workspace_dir, "labeled_dft_frames.xyz")
    if not os.path.isfile(labeled_xyz) and os.path.isfile(os.path.join(config.workspace_dir, "labeled_frames.xyz")):
        labeled_xyz = os.path.join(config.workspace_dir, "labeled_frames.xyz")
    labeled_es_xyz = os.path.join(config.workspace_dir, "labeled_frames_es.xyz")

    if from_stage <= 3 or 3 in force_stages:
        logger.info("\n[STEP 3/6] High-Fidelity DFT Labeling (Quantum ESPRESSO)...")
        labeled_frames = qe.label_all_frames(
            candidate_frames,
            max_frames=eff_max_dft,
            sampler=sampler,
            at_gs=at_gs,
            n_workers=eff_n_workers,
            force_resample=(3 in force_stages),
        )

        # Attach DFT ground-state energy and Kohn-Sham optical transition properties to at_gs and at_es
        gs_cand = next(
            (f for f in labeled_frames if f.info.get("sample_type") == "franck_condon" and abs(f.info.get("lambda", 1.0)) < 1e-4),
            None,
        )
        if gs_cand is None:
            if not getattr(config, "allow_fallbacks", False):
                raise RuntimeError("Ground-state Franck-Condon anchor frame (lambda=0) missing from converged DFT labeled frames.")
            logger.warning("[!] Warning: Ground-state Franck-Condon anchor frame (lambda=0) missing from labeled frames.")
        else:
            if "energy" in gs_cand.info:
                at_gs.info["energy"] = float(gs_cand.info["energy"])
            for k in ("dft_gap_eV", "dft_homo_eV", "dft_lumo_eV", "dft_fermi_eV"):
                if k in gs_cand.info:
                    at_gs.info[k] = float(gs_cand.info[k])

        es_cand = next(
            (f for f in labeled_frames if f.info.get("sample_type") == "franck_condon" and abs(f.info.get("lambda", 0.0) - 1.0) < 1e-4),
            None,
        )
        if es_cand is not None and "energy" in es_cand.info:
            at_es.info["energy"] = float(es_cand.info["energy"])

        # High-Fidelity Optical Excited State DFT Labeling (Delta-SCF)
        labeled_frames_es: List[Atoms] = []
        if getattr(config, "paired_delta_nep", True) and getattr(config, "excited_state_method", "delta_scf") == "delta_scf":
            es_cand_mode = getattr(config, "dft_es_candidates", "all").lower()
            if es_cand_mode == "fc_path":
                es_targets = [f for f in candidate_frames if f.info.get("sample_type") == "franck_condon"]
                logger.info(f"\n[-] High-Fidelity Optical Excited State DFT Labeling (Delta-SCF, mode='fc_path', {len(es_targets)} frames)...")
            else:
                es_targets = list(labeled_frames)
                logger.info(f"\n[-] High-Fidelity Optical Excited State DFT Labeling (Delta-SCF, mode='all', {len(es_targets)} paired frames)...")

            if hasattr(qe, "label_excited_state_frames"):
                extra_es_kw = {"force_resample": (3 in force_stages)} if (3 in force_stages) else {}
                labeled_frames_es = qe.label_excited_state_frames(
                    es_targets, at_gs=at_gs, n_workers=eff_n_workers, **extra_es_kw
                )
            else:
                labeled_frames_es = qe.label_fc_excited_state(es_targets, at_gs=at_gs)
            ase.io.write(labeled_es_xyz, labeled_frames_es, format="extxyz")
            logger.info(f"[+] Labeled {len(labeled_frames_es)} optical excited state frames -> {labeled_es_xyz}")

            from .qe_runner import extract_and_attach_adiabatic_energetics
            has_gs0 = any(f.info.get("sample_type") == "franck_condon" and abs(f.info.get("lambda", 1.0)) < 1e-4 for f in labeled_frames)
            has_es1 = any(f.info.get("sample_type") == "franck_condon" and abs(f.info.get("lambda", 0.0) - 1.0) < 1e-4 for f in labeled_frames_es)
            if has_gs0 and has_es1:
                extract_and_attach_adiabatic_energetics(
                    labeled_frames, labeled_frames_es, at_gs=at_gs, at_es=at_es, allow_fallbacks=getattr(config, "allow_fallbacks", False)
                )
            else:
                logger.warning("[-] Skipping exact adiabatic energetics: lambda=0 and lambda=1 anchor frames not both present in dataset.")
    else:
        logger.info(f"\n[STEP 3/6] Skipping DFT Labeling (resuming from stage {from_stage})...")
        dft_calc_dir = os.path.join(config.workspace_dir, "dft_calculations")
        loaded_ok = False
        if os.path.isfile(labeled_xyz):
            try:
                labeled_frames = ase.io.read(labeled_xyz, index=":")
                logger.info(f"[+] Loaded {len(labeled_frames)} DFT-labeled GS frames from {labeled_xyz}")
                if os.path.isfile(labeled_es_xyz):
                    labeled_frames_es = ase.io.read(labeled_es_xyz, index=":")
                    logger.info(f"[+] Loaded {len(labeled_frames_es)} DFT-labeled ES frames from {labeled_es_xyz}")
                else:
                    labeled_frames_es = []

                if labeled_frames and labeled_frames_es:
                    from .qe_runner import extract_and_attach_adiabatic_energetics
                    extract_and_attach_adiabatic_energetics(
                        labeled_frames,
                        labeled_frames_es,
                        at_gs=at_gs,
                        at_es=at_es,
                        allow_fallbacks=getattr(config, "allow_fallbacks", False),
                    )
                loaded_ok = True
            except Exception as read_err:
                if os.path.isdir(dft_calc_dir):
                    logger.warning(
                        f"    [!] Failed to parse cached '{labeled_xyz}' ({read_err}). "
                        "Recovering cleanly from completed DFT calculation directories..."
                    )
                else:
                    raise

        if not loaded_ok:
            if os.path.isdir(dft_calc_dir):
                if not os.path.isfile(labeled_xyz):
                    logger.info(f"    [i] '{labeled_xyz}' not found, but '{dft_calc_dir}' exists.")
                    logger.info("    [i] Ingesting completed DFT calculation outputs from disk...")
                cand_frames_to_ingest = candidate_frames if 'candidate_frames' in locals() else (
                    ase.io.read(cand_xyz, index=":") if os.path.isfile(cand_xyz) else []
                )
                labeled_frames, labeled_frames_es = qe.ingest_completed_calculations(
                    cand_frames_to_ingest, at_gs=at_gs, at_es=at_es
                )
            else:
                raise FileNotFoundError(
                    f"Cannot resume from stage {from_stage}: Neither '{labeled_xyz}' nor '{dft_calc_dir}' was found. "
                    "Run stages 1-3 first or set --from-stage 3."
                )

    stage_3_inputs = {}
    if os.path.isfile(cand_xyz):
        stage_3_inputs["candidate_frames"] = calculate_file_sha256(cand_xyz)
    s3_executed = (from_stage <= 3 or 3 in force_stages)
    s3_outs = [f for f in ["labeled_dft_frames.xyz", "labeled_frames_es.xyz", "labeled_frames.xyz"] if os.path.isfile(os.path.join(config.workspace_dir, f))]
    _record_or_verify_stage_manifest(
        3,
        stage_3_inputs,
        s3_outs,
        {"n_labeled_gs": len(labeled_frames), "n_labeled_es": len(labeled_frames_es)},
        was_executed=s3_executed,
    )

    if eff_to_stage <= 3:
        logger.info(f"\n[+] Pipeline stopped after Stage 3 as requested (--to-stage {eff_to_stage}).")
        return {
            "workspace_dir": config.workspace_dir,
            "labeled_frames": labeled_frames,
            "labeled_frames_es": labeled_frames_es,
            "stage": 3,
        }

    # -------------------------------------------------------------------------
    # [STEP 4/6] Delta Baseline Extraction & GPU GPUMD Training
    # -------------------------------------------------------------------------
    delta_pot_path = os.path.join(config.workspace_dir, "nep_delta_gs.txt")
    delta_pot_es_path = os.path.join(config.workspace_dir, "nep_delta_es.txt") if labeled_frames_es else None

    if from_stage <= 4 or 4 in force_stages:
        logger.info("\n[STEP 4/6] Delta Baseline Extraction & GPU GPUMD Training...")
        from .delta_trainer import filter_es_state_crossing_outliers, filter_gs_collision_outliers

        trainer = DeltaTrainer(config, calc_foundation=shared_foundation)
        labeled_frames_gs_clean, dropped_gs_ids = filter_gs_collision_outliers(labeled_frames, config=config)
        if dropped_gs_ids:
            logger.info(
                f"[+] Excluded {len(dropped_gs_ids)} extreme GS collision frame(s) from GS training: {dropped_gs_ids}"
            )
        delta_frames = trainer.compute_delta_dataset(labeled_frames_gs_clean)
        force_retrain_4 = 4 in force_stages
        delta_pot_path = trainer.train_delta_nep(
            delta_frames,
            pot_filename="nep_delta_gs.txt",
            subdir="delta_nep_training_gs",
            force_retrain=force_retrain_4,
        )

        if labeled_frames_es:
            logger.info("\n[-] Extracting Excited-State Delta Baselines & Training ES Delta-NEP...")
            labeled_frames_es_clean, dropped_es_ids = filter_es_state_crossing_outliers(
                labeled_frames, labeled_frames_es
            )
            if dropped_es_ids:
                logger.info(
                    f"[+] Excluded {len(dropped_es_ids)} ES Delta-SCF outlier frame(s) from ES training: {dropped_es_ids}"
                )
            gs_offset = getattr(trainer, "energy_offset_per_atom", 0.0)
            delta_frames_es = trainer.compute_delta_dataset(
                labeled_frames_es_clean, shared_offset_per_atom=gs_offset
            )
            delta_pot_es_path = trainer.train_delta_nep(
                delta_frames_es,
                pot_filename="nep_delta_es.txt",
                subdir="delta_nep_training_es",
                force_retrain=force_retrain_4,
            )
    else:
        logger.info(f"\n[STEP 4/6] Skipping Delta Training (resuming from stage {from_stage})...")
        if not os.path.isfile(delta_pot_path):
            legacy_pot = os.path.join(config.workspace_dir, "nep_delta.txt")
            if os.path.isfile(legacy_pot):
                delta_pot_path = legacy_pot
            else:
                raise FileNotFoundError(
                    f"Cannot resume from stage {from_stage}: Delta potential '{delta_pot_path}' not found. "
                    "Run stage 4 first or set --from-stage 4."
                )
        logger.info(f"[+] Reusing existing trained GS Delta-NEP: {delta_pot_path}")
        if delta_pot_es_path and os.path.isfile(delta_pot_es_path):
            logger.info(f"[+] Reusing existing trained ES Delta-NEP: {delta_pot_es_path}")
        elif getattr(config, "paired_delta_nep", True) and os.path.isfile(os.path.join(config.workspace_dir, "nep_delta_es.txt")):
            delta_pot_es_path = os.path.join(config.workspace_dir, "nep_delta_es.txt")
            logger.info(f"[+] Reusing existing trained ES Delta-NEP: {delta_pot_es_path}")
        else:
            delta_pot_es_path = None

    stage_4_inputs = {}
    if os.path.isfile(labeled_xyz):
        stage_4_inputs["labeled_dft_frames"] = calculate_file_sha256(labeled_xyz)
    s4_executed = (from_stage <= 4 or 4 in force_stages)
    s4_outs = [f for f in ["nep_delta_gs.txt", "nep_delta_es.txt", "nep_delta.txt", "delta_nep_parity.json", "delta_nep_qc_report.json"] if os.path.isfile(os.path.join(config.workspace_dir, f))]
    _record_or_verify_stage_manifest(
        4,
        stage_4_inputs,
        s4_outs,
        {"delta_pot": delta_pot_path},
        was_executed=s4_executed,
    )

    if eff_to_stage <= 4:
        logger.info(f"\n[+] Pipeline stopped after Stage 4 as requested (--to-stage {eff_to_stage}).")
        return {
            "workspace_dir": config.workspace_dir,
            "delta_potential": delta_pot_path,
            "delta_potential_es": delta_pot_es_path,
            "stage": 4,
        }

    # -------------------------------------------------------------------------
    # [STEP 5/6] Assembling Hybrid Defect Potential (V_base + Delta_V)
    # -------------------------------------------------------------------------
    logger.info("\n[STEP 5/6] Assembling Hybrid Defect Potential (V_base + Delta_V)...")
    committee_size = int(getattr(config, "nep_committee_size", 1))
    pot_base_gs, pot_ext_gs = os.path.splitext(delta_pot_path)
    gs_committee_files = [
        os.path.join(config.workspace_dir, f"{os.path.basename(pot_base_gs)}_{m}{pot_ext_gs}")
        for m in range(committee_size)
    ]
    if committee_size > 1 and all(os.path.isfile(f) for f in gs_committee_files):
        hybrid_calc = HybridDefectCalculator(
            config.foundation_potential_path,
            delta_pot_paths=gs_committee_files,
            calc_base=shared_foundation,
        )
        logger.info(f"[+] Paired with GS Committee Ensemble ({committee_size} members)")
    else:
        hybrid_calc = HybridDefectCalculator(
            config.foundation_potential_path, delta_pot_path, calc_base=shared_foundation
        )

    hybrid_calc_es = None
    paired_calc = None
    if delta_pot_es_path and os.path.isfile(delta_pot_es_path):
        pot_base_es, pot_ext_es = os.path.splitext(delta_pot_es_path)
        es_committee_files = [
            os.path.join(config.workspace_dir, f"{os.path.basename(pot_base_es)}_{m}{pot_ext_es}")
            for m in range(committee_size)
        ]
        if committee_size > 1 and all(os.path.isfile(f) for f in es_committee_files):
            hybrid_calc_es = HybridDefectCalculator(
                config.foundation_potential_path,
                delta_pot_paths=es_committee_files,
                calc_base=shared_foundation,
            )
            logger.info(f"[+] Paired with ES Committee Ensemble ({committee_size} members)")
        else:
            hybrid_calc_es = HybridDefectCalculator(
                config.foundation_potential_path, delta_pot_es_path, calc_base=shared_foundation
            )
        paired_calc = PairedDefectCalculator(hybrid_calc, hybrid_calc_es)
        logger.info(f"[+] Paired Hybrid Potential assembled: GS ({delta_pot_path}) and ES ({delta_pot_es_path})")

    at_gs_orig = at_gs.copy()
    at_es_orig = at_es.copy()

    at_test = at_gs.copy()
    at_test.calc = hybrid_calc
    e_hybrid = at_test.get_potential_energy()
    f_hybrid = at_test.get_forces()
    max_f = float(np.abs(f_hybrid).max())
    logger.info(f"[+] Ground State evaluated on Hybrid Potential: E = {e_hybrid:.4f} eV, Max F = {max_f:.4f} eV/A")

    pre_refinement_gs_max_force = max_f
    refinement_max_displacement_A = 0.0

    lcom_cfg = getattr(config, "anharmonic_layer_com_constraint", "auto")
    lcom_enabled = (
        True
        if lcom_cfg is True
        else (False if lcom_cfg is False else str(lcom_cfg).strip().lower() in ("auto", "xy", "xyz"))
    )

    def _refine_with_layer_com_guard(at_in: Atoms, calc_obj: Any, state_tag: str) -> Atoms:
        from ase.optimize import BFGS
        from .lineshape import attach_layer_com_constraint

        at_opt = at_in.copy()
        layer_lock = attach_layer_com_constraint(at_opt, axes=(0, 1, 2)) if lcom_enabled else None
        if layer_lock is not None:
            logger.info(
                f"    [+] Layered crystal per-layer COM lock active during {state_tag} refinement "
                f"({len(layer_lock.layers)} sheets, axes=(0, 1, 2))."
            )
        at_opt.calc = calc_obj
        BFGS(at_opt, logfile=None).run(fmax=0.01, steps=50)
        if layer_lock is not None:
            at_opt.set_constraint()
        at_opt.info = dict(at_in.info)
        return at_opt

    if max_f > 0.015 or 5 in force_stages:
        logger.info("[-] Refining Ground State equilibrium on Hybrid Potential...")
        at_gs_hybrid = _refine_with_layer_com_guard(at_gs, hybrid_calc, "ground-state")
        dr_fc = mic_displacement(at_es.positions, at_gs.positions, at_gs.cell)
        at_es_hybrid = at_gs_hybrid.copy()
        at_es_hybrid.positions = at_gs_hybrid.positions + dr_fc
        at_es_hybrid.info = dict(at_es.info)
        e_opt = at_gs_hybrid.get_potential_energy()
        f_opt = float(np.abs(at_gs_hybrid.get_forces()).max())
        refinement_max_displacement_A = float(
            np.max(
                np.linalg.norm(
                    mic_displacement(at_gs_hybrid.positions, at_gs_orig.positions, at_gs_orig.cell),
                    axis=1,
                )
            )
        )
        logger.info(
            f"[+] Refined GS equilibrium on Hybrid Potential: E = {e_opt:.4f} eV, Max F = {f_opt:.4f} eV/A "
            f"(Max disp = {refinement_max_displacement_A:.4f} A)"
        )
        at_gs = at_gs_hybrid
        at_es = at_es_hybrid
        _write_hybrid_relaxed_xyz(os.path.join(config.workspace_dir, "relaxed_gs_hybrid.xyz"), at_gs)
        _write_hybrid_relaxed_xyz(os.path.join(config.workspace_dir, "relaxed_es_hybrid.xyz"), at_es)

    # Evaluate Delta-NEP Quality Control & Gate Verification (GS)
    from .delta_trainer import filter_gs_collision_outliers
    labeled_frames_gs_qc, _ = filter_gs_collision_outliers(labeled_frames, config=config)
    qc_gs = evaluate_delta_nep_quality_control(
        calc_hybrid=hybrid_calc,
        labeled_frames=labeled_frames_gs_qc,
        at_gs=at_gs,
        at_ref=at_gs_orig,
        workspace_dir=config.workspace_dir,
        config=config,
        state_label="ground_state",
        pre_refinement_force=pre_refinement_gs_max_force,
        refinement_displacement=refinement_max_displacement_A,
    )

    qc_es = None
    if hybrid_calc_es is not None and labeled_frames_es:
        from .delta_trainer import filter_es_state_crossing_outliers
        at_es_test = at_es.copy()
        at_es_test.calc = hybrid_calc_es
        max_f_es = float(np.abs(at_es_test.get_forces()).max())
        pre_refinement_es_max_force = max_f_es
        es_refinement_max_displacement_A = 0.0
        if max_f_es > 0.015 or 5 in force_stages:
            logger.info("[-] Refining Excited State equilibrium on Hybrid Potential...")
            at_es_refined = _refine_with_layer_com_guard(at_es, hybrid_calc_es, "excited-state")
            e_es_opt = at_es_refined.get_potential_energy()
            f_es_opt = float(np.abs(at_es_refined.get_forces()).max())
            es_refinement_max_displacement_A = float(
                np.max(
                    np.linalg.norm(
                        mic_displacement(at_es_refined.positions, at_es_orig.positions, at_es_orig.cell),
                        axis=1,
                    )
                )
            )
            logger.info(
                f"[+] Refined ES equilibrium on Hybrid Potential: E = {e_es_opt:.4f} eV, Max F = {f_es_opt:.4f} eV/A "
                f"(Max disp = {es_refinement_max_displacement_A:.4f} A)"
            )
            at_es = at_es_refined
            _write_hybrid_relaxed_xyz(os.path.join(config.workspace_dir, "relaxed_es_hybrid.xyz"), at_es)

        labeled_frames_es_qc, _ = filter_es_state_crossing_outliers(labeled_frames, labeled_frames_es)
        qc_es = evaluate_delta_nep_quality_control(
            calc_hybrid=hybrid_calc_es,
            labeled_frames=labeled_frames_es_qc,
            at_gs=at_es,
            at_ref=at_es_orig,
            workspace_dir=config.workspace_dir,
            config=config,
            state_label="excited_state",
            pre_refinement_force=pre_refinement_es_max_force,
            refinement_displacement=es_refinement_max_displacement_A,
        )

    # Combined dual-state QC report and dual-panel parity plot
    from .delta_trainer import plot_delta_nep_parity
    parity_png_path = os.path.join(config.workspace_dir, "delta_nep_parity.png")
    try:
        plot_delta_nep_parity(qc_gs, qc_es, save_path=parity_png_path)
        logger.info(f"[+] Exported Delta-NEP parity plot: {parity_png_path}")
    except Exception as exc:
        logger.warning(f"[!] Could not export parity plot: {exc}")

    qc_passed_overall = bool(qc_gs["qc_passed"] and (qc_es["qc_passed"] if qc_es else True))
    combined_qc = {
        "ground_state": qc_gs,
        "excited_state": qc_es,
        "qc_passed": qc_passed_overall,
        "all_passed": qc_passed_overall,
        # Backwards compatibility aliases
        "train_energy_rmse_meV_atom": qc_gs["train_energy_rmse_meV_atom"],
        "train_force_rmse_eV_A": qc_gs["train_force_rmse_eV_A"],
        "test_energy_rmse_meV_atom": qc_gs["test_energy_rmse_meV_atom"],
        "test_force_rmse_eV_A": qc_gs["test_force_rmse_eV_A"],
        "gs_residual_force_max_eV_A": qc_gs["gs_residual_force_max_eV_A"],
        "pre_refinement_gs_max_force_eV_A": qc_gs.get("pre_refinement_force_eV_A"),
        "refinement_max_displacement_A": qc_gs.get("refinement_displacement_A"),
        "fc_path_energy_max_err_meV": qc_gs.get("fc_path_energy_max_err_meV", 0.0),
        "delta_erel_error_meV": qc_gs.get("delta_erel_error_meV", 0.0),
        "delta_erel_error_pct": qc_gs.get("delta_erel_error_pct", 0.0),
        "thresholds": qc_gs["thresholds"],
        "gates": qc_gs["gates"],
    }
    with open(os.path.join(config.workspace_dir, "delta_nep_qc_report.json"), "w", encoding="utf-8") as f:
        json.dump(combined_qc, f, indent=2)

    qc_report = combined_qc

    stage_5_inputs = {}
    if delta_pot_path and os.path.isfile(delta_pot_path):
        stage_5_inputs["delta_pot"] = calculate_file_sha256(delta_pot_path)
    if config.foundation_potential_path and os.path.isfile(config.foundation_potential_path):
        stage_5_inputs["foundation_potential"] = calculate_file_sha256(config.foundation_potential_path)
    s5_executed = (from_stage <= 5 or 5 in force_stages)
    s5_outs = [f for f in ["delta_nep_qc_report.json", "delta_nep_parity.png", "delta_nep_parity.json"] if os.path.isfile(os.path.join(config.workspace_dir, f))]
    _record_or_verify_stage_manifest(
        5,
        stage_5_inputs,
        s5_outs,
        {"status": "assembled", "qc_passed": qc_report.get("qc_passed", qc_report.get("all_passed", True))},
        was_executed=s5_executed,
    )

    if eff_to_stage <= 5:
        logger.info(f"\n[+] Pipeline stopped after Stage 5 as requested (--to-stage {eff_to_stage}).")
        return {
            "workspace_dir": config.workspace_dir,
            "hybrid_calc": hybrid_calc,
            "qc_report": qc_report,
            "stage": 5,
        }

    # -------------------------------------------------------------------------
    # [STEP 6/6] Normal Modes & Multi-Temperature Optical Lineshapes
    # -------------------------------------------------------------------------
    logger.info("\n[STEP 6/6] Normal Modes & Multi-Temperature Optical Lineshapes...")
    engine = LineshapeEngine(config, hybrid_calc)
    if hybrid_calc_es is not None:
        engine.calc_es = hybrid_calc_es
        engine.paired_calc = paired_calc
    lineshapes = engine.calculate_spectral_density_and_lineshapes(at_gs, at_es)

    total_time = time.time() - t_start
    logger.info("\n" + "=" * 78)
    logger.info(f"      WORKFLOW COMPLETE (Total Walltime: {total_time:.1f} s / {total_time/60.0:.2f} min)")
    logger.info("=" * 78)

    cc_analysis = lineshapes.get("cc_analysis") if isinstance(lineshapes, dict) else None
    cc_figure = cc_analysis.get("figure_path") if cc_analysis else None
    failed_dft = [e["frame_id"] for e in getattr(qe, "last_failed_entries", [])]

    manifest = generate_provenance_manifest(
        config=config,
        at_gs=at_gs,
        at_es=at_es,
        cc_results=cc_analysis,
        delta_pot_path=delta_pot_path,
        delta_pot_es_path=delta_pot_es_path,
        total_time_s=total_time,
    )
    prov_path = write_provenance(config.workspace_dir, manifest)
    logger.info(f"[+] Provenance manifest recorded: {prov_path}")

    stage_6_inputs: Dict[str, Any] = {
        "at_gs": compute_atoms_hash(at_gs),
        "at_es": compute_atoms_hash(at_es),
    }
    if os.path.isfile(gs_xyz):
        stage_6_inputs["relaxed_gs"] = calculate_file_sha256(gs_xyz)
    if os.path.isfile(es_xyz):
        stage_6_inputs["relaxed_es"] = calculate_file_sha256(es_xyz)
    s6_outs = [f for f in ["optical_lineshapes.csv", "spectral_density.csv", "lineshape_summary.json", "normal_modes.csv"] if os.path.isfile(os.path.join(config.workspace_dir, f))]
    write_stage_manifest(config.workspace_dir, 6, config.to_dict(), stage_6_inputs, output_files=s6_outs)
    update_incremental_provenance(config.workspace_dir, 6, {"total_s": lineshapes.get("total_S_discrete", 0.0) if isinstance(lineshapes, dict) else 0.0})

    summary = {
        "pipeline_completed": True,
        "workspace_dir": config.workspace_dir,
        "delta_potential": delta_pot_path,
        "n_dft_frames": len(labeled_frames),
        "n_failed_dft_frames": len(failed_dft),
        "failed_dft_frames": failed_dft,
        "dq_fc": dq_fc,
        "temperatures": config.temperatures,
        "total_walltime_s": total_time,
        "lineshapes": lineshapes,
        "stokes_analysis": cc_analysis,
        "cc_figure": cc_figure,
        "qc_report": qc_report,
        "provenance_path": prov_path,
        "provenance": manifest,
    }
    return summary


def main(argv: Optional[List[str]] = None) -> int:
    """Command-line interface entry point for executing HyDePh workflows.

    Usage:
        hydeph config.yaml
        hydeph run config.yaml [--from-stage 1..6] [--force-stage 1..6]
        hydeph validate config.yaml
    """
    raw_args = list(argv if argv is not None else sys.argv[1:])

    parser = argparse.ArgumentParser(
        prog="hydeph",
        description="HyDePh: High-Definition Hybrid Defect Photoluminescence & Anharmonic Spectroscopy",
    )
    subparsers = parser.add_subparsers(dest="subcommand", help="Available subcommands")

    # validate subcommand
    p_validate = subparsers.add_parser(
        "validate",
        help="Perform pre-flight dry-run validation of configuration and physical parameters",
    )
    p_validate.add_argument("config_path", help="Path to YAML, TOML, or JSON configuration file")

    # run subcommand
    p_run = subparsers.add_parser("run", help="Run the end-to-end HyDePh pipeline")
    p_run.add_argument("config_path", help="Path to YAML, TOML, or JSON configuration file")
    p_run.add_argument(
        "--from-stage",
        type=int,
        default=1,
        choices=range(1, 7),
        help="Resume pipeline execution from specified stage (1..6)",
    )
    p_run.add_argument(
        "--to-stage",
        type=int,
        default=6,
        choices=range(1, 7),
        help="Stop pipeline execution at specified stage (1..6)",
    )
    p_run.add_argument(
        "--stage",
        type=int,
        default=None,
        choices=range(1, 7),
        help="Execute only the specified stage (shortcut for --from-stage N --to-stage N)",
    )
    p_run.add_argument(
        "--prepare-dft",
        "--prepare-frames",
        "--prepare-scf",
        "--prepare-sample-frames",
        dest="prepare_dft",
        action="store_true",
        help="Pre-generate all sample frame Quantum ESPRESSO pw.in input files (GS & ES) and standalone SLURM scripts",
    )
    p_run.add_argument(
        "--prepare-relax",
        "--prepare-relaxation",
        dest="prepare_relax",
        action="store_true",
        help="Pre-generate Quantum ESPRESSO relaxation and SCF input decks and standalone SLURM scripts for Stage 1",
    )
    p_run.add_argument(
        "--force-stage",
        type=str,
        default=None,
        help="Force re-execution of specified stage(s) (e.g. 3 or 'dft_labeling')",
    )
    p_run.add_argument(
        "--max-dft",
        type=int,
        default=None,
        help="Optional override for maximum DFT frames to label",
    )
    p_run.add_argument(
        "--workers",
        type=int,
        default=None,
        help="Optional override for number of concurrent DFT workers",
    )

    # status subcommand
    p_status = subparsers.add_parser("status", help="Print stage manifest table, artifact counts, and recommended next step")
    p_status.add_argument("target", help="Path to config file or workspace directory")

    # qc subcommand
    p_qc = subparsers.add_parser("qc", help="Display Delta-NEP Ground-State and Excited-State Quality Control gate metrics")
    p_qc.add_argument("target", help="Path to config file or workspace directory")

    # lineshape subcommand
    p_lineshape = subparsers.add_parser("lineshape", help="Run Stage 6 lineshapes directly on existing relaxed structures")
    p_lineshape.add_argument("config_path", help="Path to YAML, TOML, or JSON configuration file")
    p_lineshape.add_argument("--smearing", type=float, default=None, help="Phonon broadening/smearing in meV")
    p_lineshape.add_argument("--dephasing", type=float, default=None, help="Instrument dephasing gamma in meV")
    p_lineshape.add_argument("--tau", type=float, default=None, help="Gaussian time-domain apodization tau in fs")
    p_lineshape.add_argument("--embedding", type=str, default=None, choices=["displacement", "force"], help="Phonon embedding method")
    p_lineshape.add_argument("--temperatures", type=str, default=None, help="Comma-separated temperatures in Kelvin (e.g. '10,77,300')")

    # converge subcommand
    p_converge = subparsers.add_parser("converge", help="Scan supercell sizes and smearing parameters for convergence")
    p_converge.add_argument("config_path", help="Path to YAML, TOML, or JSON configuration file")
    p_converge.add_argument("--supercells", type=str, default=None, help="Semicolon-separated supercell sizes (e.g. '1,1,1;2,2,2')")
    p_converge.add_argument("--smearings", type=str, default=None, help="Comma-separated smearing values in meV (e.g. '2.0,5.0,10.0')")

    # Route `hydeph config.yaml [options]` without explicit 'run' subcommand
    known_subs = ("run", "validate", "status", "qc", "lineshape", "converge", "-h", "--help")
    if raw_args and raw_args[0] not in known_subs:
        raw_args.insert(0, "run")

    args = parser.parse_args(raw_args)

    if args.subcommand == "validate":
        setup_logging(console=True)
        from .validator import validate_workflow
        cfg = ToolkitConfig.from_file(args.config_path)
        try:
            validate_workflow(cfg, print_report=True)
            return 0
        except Exception as exc:
            logger.error(f"[X] Validation Failed: {exc}")
            return 1

    elif args.subcommand == "status":
        from .cli_commands import cli_status
        return cli_status(args.target)

    elif args.subcommand == "qc":
        from .cli_commands import cli_qc
        return cli_qc(args.target)

    elif args.subcommand == "lineshape":
        setup_logging(console=True)
        from .cli_commands import cli_lineshape
        return cli_lineshape(args.config_path, args)

    elif args.subcommand == "converge":
        setup_logging(console=True)
        from .cli_commands import cli_converge
        return cli_converge(args.config_path, args)

    elif args.subcommand == "run":
        setup_logging(console=True)
        cfg = ToolkitConfig.from_file(args.config_path)
        if args.max_dft is not None:
            cfg.max_dft_frames = args.max_dft
        if args.workers is not None:
            cfg.n_workers_qe = args.workers

        from_st = args.from_stage
        to_st = args.to_stage
        if args.stage is not None:
            from_st = args.stage
            to_st = args.stage

        run_pipeline(
            cfg,
            from_stage=from_st,
            to_stage=to_st,
            force_stage=args.force_stage,
            prepare_dft_inputs=args.prepare_dft,
            prepare_relaxation_inputs=args.prepare_relax,
        )
        return 0

    else:
        parser.print_help()
        return 0


if __name__ == "__main__":
    sys.exit(main())
