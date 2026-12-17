"""Worker entrypoint executed by individual SLURM array tasks."""

from __future__ import annotations

import os
import sys
import json
import argparse
import logging
from typing import Optional, List, Tuple
import ase.io

from ..config import ToolkitConfig
from ..pipeline import setup_logging
from ..qe_runner import QERunner, resolve_delta_scf_spec
from .slurm_dispatcher import mark_frame_done, is_frame_done, get_array_task_id

logger = logging.getLogger("hydeph.hpc.array_worker")


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="HyDePh SLURM Array Worker for candidate frame labeling.")
    parser.add_argument("--config", required=True, help="Path to resolved HyDePh configuration file.")
    parser.add_argument("--task-id", type=int, default=None, help="SLURM array task ID (defaults to $SLURM_ARRAY_TASK_ID).")
    parser.add_argument("--chunk-size", type=int, default=1, help="Number of frames processed by this task.")
    parser.add_argument("--total-frames", type=int, default=None, help="Total candidate frames in pool.")

    args = parser.parse_args(argv)

    task_id = args.task_id if args.task_id is not None else get_array_task_id()
    if task_id is None:
        logger.error("No valid task ID provided via --task-id or $SLURM_ARRAY_TASK_ID.")
        return 1

    # Load and validate configuration
    cfg = ToolkitConfig.from_file(args.config)
    cfg.validate()
    workspace = cfg.workspace_dir
    setup_logging(workspace)
    cand_file = os.path.join(workspace, "candidate_frames.xyz")

    if not os.path.isfile(cand_file):
        logger.error(f"Candidate frames file not found: {cand_file}")
        return 1

    frames = ase.io.read(cand_file, index=":")
    if not isinstance(frames, list):
        frames = [frames]

    total_frames = args.total_frames or len(frames)
    start_idx = task_id * args.chunk_size
    end_idx = min(len(frames), (task_id + 1) * args.chunk_size)

    if start_idx >= len(frames):
        logger.info(f"Task ID {task_id} out of bounds for {len(frames)} frames. Exiting cleanly.")
        return 0

    target_frames = list(range(start_idx, end_idx))
    logger.info(f"[hpc worker] Task ID {task_id} processing frame indices: {target_frames} of {total_frames}")

    qe = QERunner(
        cfg,
        n_procs=cfg.n_procs_qe,
        pw_exe=cfg.pw_exe,
        mpi_command=cfg.mpi_command,
        mpi_args=cfg.mpi_args,
        n_workers=1,  # Inside an array task, single dedicated worker
        timeout_s=cfg.qe_timeout_s,
    )

    dft_dir = os.path.join(workspace, "dft_calculations")
    dft_es_dir = os.path.join(workspace, "dft_calculations_es")
    os.makedirs(dft_dir, exist_ok=True)

    run_es = bool(
        getattr(cfg, "paired_delta_nep", True)
        and getattr(cfg, "excited_state_method", "delta_scf") == "delta_scf"
    )
    es_cand_mode = getattr(cfg, "dft_es_candidates", "all").lower()
    constrained_occupations: Optional[Tuple[List[float], List[float]]] = None
    if run_es:
        os.makedirs(dft_es_dir, exist_ok=True)
        spec_path = os.path.join(workspace, "delta_scf_spec.json")
        if os.path.isfile(spec_path):
            with open(spec_path, "r", encoding="utf-8") as sf:
                spec = json.load(sf)
            constrained_occupations = (spec["occupations_up"], spec["occupations_down"])

    for idx in target_frames:
        frame = frames[idx]
        cand_idx = frame.info.get("candidate_index", idx)
        frame_id = frame.info.get("frame_id") or frame.info.get("label") or f"frame_{cand_idx:02d}"
        stype = frame.info.get("sample_type", "unknown")
        frame_dir = os.path.join(dft_dir, f"frame_{cand_idx:03d}_{frame_id}")

        # 1. Ground state calculation
        if is_frame_done(frame_dir):
            logger.info(f"Frame {cand_idx} ({frame_id}) GS already completed with .done marker. Skipping.")
        else:
            logger.info(f"Executing Ground State DFT for frame {cand_idx} ({frame_id})...")
            at_res = qe.label_single_frame(frame, frame_dir, n_workers_override=1)
            mark_frame_done(frame_dir, {"energy_eV": at_res.info.get("energy", 0.0), "mode": "gs"})

        # 2. Excited state calculation (if paired Delta-NEP enabled and frame in ES pool)
        if run_es and (es_cand_mode != "fc_path" or stype == "franck_condon"):
            if constrained_occupations is None:
                gs_out = os.path.join(workspace, "qe_gs_relax", "pw.out")
                if not os.path.isfile(gs_out):
                    gs_out = os.path.join(frame_dir, "pw.out")
                spec = resolve_delta_scf_spec(
                    frame,
                    cfg,
                    gs_pw_out_path=gs_out if os.path.isfile(gs_out) else None,
                    workspace_dir=workspace,
                )
                constrained_occupations = (spec["occupations_up"], spec["occupations_down"])

            es_dir = os.path.join(dft_es_dir, f"frame_es_{cand_idx:03d}_{frame_id}")
            if is_frame_done(es_dir):
                logger.info(f"Frame {cand_idx} ({frame_id}) ES already completed with .done marker. Skipping.")
            else:
                logger.info(f"Executing Optical Excited State Delta-SCF for frame {cand_idx} ({frame_id})...")
                at_es_res = qe.label_single_frame(
                    frame,
                    es_dir,
                    nspin=2,
                    occupations_mode="from_input",
                    constrained_occupations=constrained_occupations,
                    n_workers_override=1,
                )
                mark_frame_done(es_dir, {"energy_eV": at_es_res.info.get("energy", 0.0), "mode": "es"})

    logger.info(f"[+] Task {task_id} successfully completed all assigned frames.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
