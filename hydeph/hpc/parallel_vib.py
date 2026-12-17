"""Parallel finite-displacement Hessian evaluator for ASE Vibrations."""

from __future__ import annotations

import copy
import logging
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed
from typing import Any, Dict, List, Tuple
import numpy as np
from ase import Atoms
from ase.vibrations import Vibrations
from ase.parallel import world

from tqdm import tqdm

from ..system_profile import (
    _build_calc_from_spec,
    _contains_real_cpunep,
    _extract_file_backed_calc_spec,
)

logger = logging.getLogger(__name__)
_VIB_WORKER_STATE: Dict[str, Any] = {}


def _init_vib_worker(
    symbols: List[str],
    positions: np.ndarray,
    cell: np.ndarray,
    pbc: np.ndarray,
    masses: np.ndarray,
    calc_spec: Tuple[Any, ...],
    compute_ir: bool,
) -> None:
    """Initializes a persistent Atoms buffer + calculator once per spawned Vibrations worker."""
    _VIB_WORKER_STATE.clear()
    at_buf = Atoms(symbols=symbols, positions=positions, cell=cell, pbc=pbc, masses=masses)
    calc = _build_calc_from_spec(calc_spec)
    at_buf.calc = calc
    at_buf.get_forces()
    _VIB_WORKER_STATE["atoms"] = at_buf
    _VIB_WORKER_STATE["calc"] = calc
    _VIB_WORKER_STATE["ir"] = bool(compute_ir)


def _eval_vib_disp_task(item: Tuple[str, np.ndarray]) -> Tuple[str, Dict[str, Any]]:
    """Evaluates a single Vibrations displacement using the persistent worker Atoms buffer."""
    disp_name, disp_positions = item
    at_buf = _VIB_WORKER_STATE["atoms"]
    calc = _VIB_WORKER_STATE["calc"]
    at_buf.positions[:] = disp_positions
    results: Dict[str, Any] = {"forces": np.asarray(calc.get_forces(at_buf), dtype=float).copy()}
    if _VIB_WORKER_STATE["ir"]:
        results["dipole"] = np.asarray(calc.get_dipole_moment(at_buf), dtype=float).copy()
    return disp_name, results


class ParallelVibrations(Vibrations):
    """High-throughput multi-threaded finite-displacement Hessian evaluator.

    Extends ASE `Vibrations` to compute missing atomic displacements concurrently
    across available CPU cores or GPU calculator instances, significantly accelerating
    supercell phonon evaluations (e.g. 2388 displacements on a 5x5x2 supercell).

    Parameters
    ----------
    atoms : Atoms
        Equilibrium atomic structure.
    name : str
        Prefix for vibration cache files.
    delta : float
        Displacement magnitude in Angstroms (default: 0.01).
    nfree : int
        Number of displacements per coordinate (2 for +/- delta).
    n_workers : int
        Number of concurrent workers for displacement evaluation (default: 4).
    """

    def __init__(
        self,
        atoms: Atoms,
        name: str = "vib",
        delta: float = 0.01,
        nfree: int = 2,
        n_workers: int = 4,
        **kwargs,
    ):
        super().__init__(atoms, name=name, delta=delta, nfree=nfree, **kwargs)
        self.n_workers = max(1, int(n_workers))

    def run_parallel(self, show_progress: bool = True) -> None:
        """Executes finite displacement calculations concurrently across workers.

        Parameters
        ----------
        show_progress : bool
            Whether to display an interactive progress bar.
        """
        if self.n_workers <= 1:
            super().run()
            return

        if not self.cache.writable:
            raise RuntimeError(
                "Cannot run calculation. Cache must be writable."
            )

        self._check_old_pickles()

        # Gather all pending displacements
        all_disps = list(self.iterdisplace(inplace=False))
        total_disps = len(all_disps)
        pending: List[Tuple[Any, Atoms]] = [
            (disp, at) for disp, at in all_disps if disp.name not in self.cache
        ]

        already_cached = total_disps - len(pending)

        logger.info(
            f"[ParallelVibrations] Total displacements: {total_disps} | "
            f"Already cached: {already_cached} | Pending: {len(pending)} | "
            f"Workers: {self.n_workers}"
        )

        if not pending:
            return

        pbar = tqdm(
            total=len(pending),
            desc=f"Normal modes ({self.n_workers} workers)",
            unit="disp",
            disable=not show_progress,
            leave=False,
        )

        import threading

        try:
            # Prefer isolated spawned worker processes for file-backed calorine CPUNEP / HybridDefectCalculator:
            # avoids concurrent _setup_nepy() segfaults and bypasses Python GIL contention.
            calc_spec = _extract_file_backed_calc_spec(self.calc)
            if calc_spec is not None and len(pending) >= 16 and self.n_workers > 1:
                eff_procs = min(int(self.n_workers), len(pending))
                try:
                    mp_ctx = mp.get_context("spawn")
                    init_args = (
                        self.atoms.get_chemical_symbols(),
                        np.asarray(self.atoms.positions, dtype=float).copy(),
                        np.asarray(self.atoms.cell.array, dtype=float).copy(),
                        np.asarray(self.atoms.pbc, dtype=bool).copy(),
                        np.asarray(self.atoms.get_masses(), dtype=float).copy(),
                        calc_spec,
                        bool(getattr(self, "ir", False)),
                    )
                    proc_items = [
                        (disp.name, np.asarray(at_disp.positions, dtype=float).copy())
                        for disp, at_disp in pending
                    ]
                    pending_by_name = {disp.name: disp for disp, _ in pending}
                    chunk = max(1, len(proc_items) // (eff_procs * 4))
                    with ProcessPoolExecutor(
                        max_workers=eff_procs,
                        mp_context=mp_ctx,
                        initializer=_init_vib_worker,
                        initargs=init_args,
                    ) as pool:
                        for disp_name, results in pool.map(_eval_vib_disp_task, proc_items, chunksize=chunk):
                            disp_obj = pending_by_name[disp_name]
                            with self.cache.lock(disp_obj.name) as handle:
                                if handle is not None and world.rank == 0:
                                    handle.save(results)
                            pbar.update(1)
                    return
                except Exception as exc:
                    logger.warning(
                        f"    [!] Spawned Vibrations pool unavailable ({exc}); falling back to in-process evaluation."
                    )

            has_cpunep = _contains_real_cpunep(self.calc)
            if has_cpunep:
                at_buf = self.atoms.copy()
                at_buf.calc = self.calc
                at_buf.get_forces()
                for disp, at_disp in pending:
                    with self.cache.lock(disp.name) as handle:
                        if handle is None:
                            pbar.update(1)
                            continue
                        at_buf.positions[:] = at_disp.positions
                        results = {"forces": np.asarray(self.calc.get_forces(at_buf), dtype=float).copy()}
                        if getattr(self, "ir", False):
                            results["dipole"] = np.asarray(self.calc.get_dipole_moment(at_buf), dtype=float).copy()
                        if world.rank == 0:
                            handle.save(results)
                    pbar.update(1)
                return

            _local = threading.local()
            _calc_lock = threading.Lock()

            def _get_worker_calc(base_calc):
                if not hasattr(_local, "calc") or _local.calc is None:
                    try:
                        _local.calc = copy.deepcopy(base_calc)
                    except Exception:
                        _local.calc = base_calc
                return _local.calc

            def _compute_single_displacement(item: Tuple[Any, Atoms]) -> str:
                disp, at_disp = item
                worker_calc = _get_worker_calc(self.calc)
                at_eval = at_disp.copy()
                at_eval.calc = worker_calc

                with self.cache.lock(disp.name) as handle:
                    if handle is None:
                        return disp.name

                    results = {}
                    if worker_calc is self.calc:
                        with _calc_lock:
                            results["forces"] = worker_calc.get_forces(at_eval)
                            if getattr(self, "ir", False):
                                results["dipole"] = worker_calc.get_dipole_moment(at_eval)
                    else:
                        results["forces"] = worker_calc.get_forces(at_eval)
                        if getattr(self, "ir", False):
                            results["dipole"] = worker_calc.get_dipole_moment(at_eval)

                    if world.rank == 0:
                        handle.save(results)
                return disp.name

            with ThreadPoolExecutor(max_workers=self.n_workers) as pool:
                futures = [pool.submit(_compute_single_displacement, item) for item in pending]
                for fut in as_completed(futures):
                    fut.result()
                    pbar.update(1)
        finally:
            pbar.close()

    def run(self) -> None:
        """Overrides `run` to invoke high-throughput parallel displacement evaluation."""
        self.run_parallel(show_progress=True)
