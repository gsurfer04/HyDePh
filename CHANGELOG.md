# Changelog

All notable changes to HyDePh will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.14.0] - 2026-12-17

### Added
- **Modular Stage 6 Spectroscopy Architecture (`hydeph/hessian.py`, `hydeph/quantum_lineshape.py`, `hydeph/anharmonic_md.py`, `hydeph/lineshape_plotting.py`)**:
  - Split the monolithic `hydeph/lineshape.py` into four focused submodules while preserving full backward-compatible re-exports in `hydeph/lineshape.py`.
- **Ground-State Collision Outlier Screening (`hydeph/delta_trainer.py`, `hydeph/pipeline.py`)**:
  - Added `filter_gs_collision_outliers` to screen unphysical close-contact / high-strain rattle frames before Stage 4/5 ground-state $\Delta$-NEP training and QC evaluation.
- **Audit Regression Suite (`tests/test_audit_regressions.py`)**:
  - Added regression tests covering atomic provenance writes, signed-zero coordinate hashing, non-mutating dry-run validation, process-isolated Hessian evaluation, periodic cutoff deduction, and outlier filtering (`272` passing tests).

### Changed
- **Process-Isolated Parallel Hessian Evaluation (`hydeph/hpc/parallel_vib.py`, `hydeph/system_profile.py`)**:
  - Switched `ParallelVibrations` and `build_spliced_hessian` to a spawned `ProcessPoolExecutor` for file-backed `CPUNEP` / `HybridDefectCalculator` instances (eliminating `calorine`/NEPY C++ thread-safety segfaults on large spliced supercells such as `AlN-VN0`), with automatic threaded fallback for non-picklable calculators and persistent temporary buffer handling.
- **Periodic Bravais Lattice Cutoff Cap & Adaptive $\Delta$-NEP Scaling (`hydeph/delta_trainer.py`)**:
  - Updated `deduce_nep_hyperparameters` to cap automatic radial/angular cutoffs using the shortest nonzero periodic Bravais lattice translation rather than cell perpendicular heights (fixing skewed/hexagonal cells like `SiC-4H-V4plus`), and refined `lambda_e`, `lambda_1`, `fc_endpoint_weight`, and `filter_es_state_crossing_outliers` floor scaling (fixing monolayer `h-BN/C2CB_monolayer`).
- **Atomic Provenance & Non-Mutating Dry-Run Validation (`hydeph/provenance.py`, `hydeph/validator.py`, `hydeph/config.py`)**:
  - Made provenance and stage manifest writes atomic (`_atomic_write_json`) and normalized `-0.0` coordinates in `compute_atoms_hash`.
  - Made `validate_workflow` non-mutating (`create_workspace=False`), added USPP/PAW `ecutrho < 8 * ecutwfc` warnings, surfaced unstable negative-curvature modes in `validate_dominant_modes_dft`, and cached UPF metadata parsing.

### Fixed
- **Hybrid Relaxed Geometry Export (`hydeph/pipeline.py`)**:
  - Added `_write_hybrid_relaxed_xyz` to prevent 0-byte `relaxed_gs_hybrid.xyz` / `relaxed_es_hybrid.xyz` outputs on Stage 5 refinement.
- **QE / CLI / HPC Robustness (`hydeph/qe/`, `hydeph/cli_commands.py`, `hydeph/defect_builder.py`, `hydeph/frame_sampler.py`, `hydeph/calculator.py`, `hydeph/cc_diagram.py`, `hydeph/hpc/`)**:
  - Hardened QC table rendering in `hydeph qc`, config alias precedence (canonical keys always override deprecated synonyms), pseudopotential path resolution, and SLURM array worker / parser edge cases across the three-tier codebase audit.

## [0.13.0] - 2026-12-14

### Added
- **GPU GPUMD Additive `"sum"` Anharmonic MD Backend (`hydeph/config.py`, `hydeph/lineshape.py`, `tests/test_gpumd_md_backend.py`)**:
  - Added `anharmonic_md_backend` (`"auto"`, `"gpumd"`, `"cpu"`) and `gpumd_executable` support (`resolve_gpumd_sum_executable`, `_gpumd_supports_sum_mode`, `_run_gpumd_anharmonic_trajectory`) to propagate `V_base + Delta_NEP` trajectories natively on GPU via GPUMD `dump_observer sum`.
  - Added GPU `add_spring ghost_com` per-layer center-of-mass locking for stacked 2D/vdW crystals (`anharmonic_layer_com_constraint`) plus per-trajectory subprocess timeouts and retry handling.
- **5-System Color-Center Benchmark Suite (`docs/COLOR_CENTER_TESTS.md`)**:
  - Completed end-to-end validation across Diamond $\mathrm{SiV}^-$, $\mathrm{MgO}$ $F^0$, h-BN $V_{\mathrm{B}}^-$, 4H-SiC $\mathrm{V}^{4+}$ ($3d^1$), and polar wurtzite $\mathrm{AlN}$ $V_{\mathrm{N}}^0$.

### Changed
- **Adaptive $\Delta$-NEP Training Profile & QC Gates (`hydeph/config.py`, `hydeph/delta_trainer.py`, `tests/test_qc_and_committee.py`)**:
  - Added dataset-driven heuristics for `nep_lambda_e`, regularization, cutoffs, population size, and `nep_fc_endpoint_weight`, alongside per-atom Franck-Condon path QC gating.

### Fixed
- **Jahn-Teller & Crystal-Field $\Delta\text{SCF}$ Band Selection (`hydeph/qe/parsers.py`, `hydeph/qe/runner.py`, `hydeph/qe/io.py`, `hydeph/defect_builder.py`, `tests/test_delta_scf_spec.py`)**:
  - Added `_find_sub_homo_defect_transition` and `_find_super_lumo_defect_transition` in `parse_qe_band_gap` to resolve optical transitions across JT-split manifolds (e.g., $\mathrm{SiV}^-$ and 4H-SiC $\mathrm{V}^{4+}$), `ground_state_jahn_teller_distortion` pre-nudging, and conservative `from_input` retry mixing (`local-TF`, `mixing_beta=0.08`, `mixing_ndim=12`).
- **ASE `3.29` & Test Warning Cleanups (`hydeph/frame_sampler.py`, `tests/test_cumulant_anharmonic.py`, `tests/test_golden_end_to_end.py`)**:
  - Extracted `_create_exploration_langevin` using `thermalize_momenta` (with `MaxwellBoltzmannDistribution` fallback for ASE `<3.29`), `Stationary`, and `fixcm=False`; aligned `EsShiftCalc` minimum to `at_es` and marked mock golden-test `UserWarning`s so all `260` tests pass warning-free.

## [0.12.1] - 2026-12-02

### Added
- **Stage 2 Foundation-Energy Screening (`hydeph/config.py`, `hydeph/frame_sampler.py`)**:
  - Added `max_sample_energy_above_min_eV_atom` (default `0.12` eV/atom above equilibrium; `null` disables) with Stage 2 manifest cache invalidation.
  - Added `_apply_foundation_energy_guard` to rescale over-strain rattle displacements via harmonic scaling and bisection and filter high-strain MD spikes before Farthest Point Sampling.
- **Layered vdW Per-Layer COM Lock in Stage 5 & Stage 6 Relaxation (`hydeph/lineshape.py`, `hydeph/pipeline.py`)**:
  - Extracted `attach_layer_com_constraint` and applied `(x, y, z)` per-layer center-of-mass locking during Stage 5 hybrid refinement and Stage 6 embedded supercell relaxation for stacked layered crystals ($\ge 2$ sheets), preventing rigid sheet drift and preserving exact DFT core optical forces (`load_dft_optical_forces`).

### Changed
- **Excited-State Outlier Filtering (`hydeph/delta_trainer.py`, `hydeph/qe/runner.py`)**:
  - Upgraded `filter_es_state_crossing_outliers` with excitation-scaled $\Delta E_{\mathrm{vert}}$ bounds (`min_dev_eV=0.25`, `rel_dev_frac=0.35`, `z_thresh=3.5`), downward collapse gating, and Kohn-Sham gap-collapse filtering (`hole_electron_gap_eV`).
  - Unified `_populate_es_frame_metadata` across local excited-state labeling and SLURM output ingestion (`ingest_completed_calculations`) to populate `hole_electron_gap_eV` and `delta_e_vert_eV` uniformly.

### Fixed
- **Doublet & Open-Shell $\Delta\text{SCF}$ Occupations (`hydeph/qe/io.py`, `hydeph/qe/parsers.py`, `hydeph/qe/runner.py`)**:
  - Fixed per-spin-channel electron counts (`n_up`, `n_dw`) when `gap_info` is unavailable or spin-mismatched, rejected invalid `lumo_band <= homo_band` transitions in `build_delta_scf_occupations`, guarded `parse_qe_band_gap` against collapsed ($\le 0.05\ \text{eV}$) channels, and validated `constrained_occupations` on cache reuse.
  - Added step `# 1b` in `submit_relaxations_pure_qe.slurm` to refresh `qe_es_relax/pw.in` `OCCUPATIONS`, `nbnd`, coordinates, and `delta_scf_spec.json` from `qe_gs_relax/pw.out`.
- **Conjugate `qe_gs_on_es` Coordinate Extraction & Stale Resume Refresh (`hydeph/qe/runner.py`, `hydeph/pipeline.py`)**:
  - Prioritized `qe_es_relax/pw.out` over `relaxed_es.xyz` in `submit_relaxations_pure_qe.slurm` step `[3/3]`, validated extracted atom counts against `nat`, stripped `if_pos` columns, and propagated updated `CELL_PARAMETERS`.
  - Refreshed `relaxed_gs.xyz` and `relaxed_es.xyz` on `--from-stage 2` resumption when `qe_*_relax/pw.out` is newer than cached `.xyz` files.
- Expanded automated test coverage across `tests/test_delta_scf_spec.py`, `tests/test_delta_scf_and_paired_nep.py`, `tests/test_leonardo_hpc.py`, `tests/test_sampling_and_lineshape_defaults.py`, `tests/test_qc_and_committee.py`, and `tests/test_phonon_embedding_and_lineshapes.py` (`246` passing tests).

## [0.12.0] - 2026-11-26

### Added
- **2D & Layered vdW Anharmonic MD Controls (`hydeph/config.py`, `hydeph/lineshape.py`)**:
  - Added `anharmonic_planar_md` to clamp out-of-plane $z$-coordinates during anharmonic MD (suppressing unsupported 2D flexural $ZA$ rippling).
  - Added automatic stacked-layer detection (`_detect_stacked_layers`) and per-layer center-of-mass pinning (`_LayerCOMConstraint`, `anharmonic_layer_com_constraint="auto"`) to prevent rigid sheet-on-sheet sliding in layered vdW crystals ($\ge 2$ sheets) while leaving intralayer vibrations unconstrained.
  - Added `anharmonic_md_supercell` (`"auto"`, `"embedded"`, `"dft"`) to control whether anharmonic MD runs on the embedded phonon supercell or the smaller DFT supercell.
  - Added vacuum-axis detection (`_detect_vacuum_axes`) in `resolve_phonon_supercell_repeat` so 2D monolayers and slabs expand only along periodic axes.
- **Quantum ESPRESSO Dispersion & SCF Iteration Controls (`hydeph/config.py`, `hydeph/qe/io.py`)**:
  - Added `vdw_corr`, `dftd3_version`, and `dftd3_threebody` with cache-invalidation checks in `check_pw_in_matches_atoms`.
  - Added `electron_maxstep` (defaulting to `200` for constrained $\Delta\text{SCF}$ `from_input` calculations and QE's default `100` otherwise).
- **Strict SLURM Relaxation & SCF Convergence Guards (`hydeph/qe/runner.py`, `hydeph/pipeline.py`)**:
  - Added `_check_qe_relax_converged` and `_check_qe_scf_converged` checks in `submit_relaxations_pure_qe.slurm` and `require_converged=True` enforcement on Stage 1/Stage 2 resumption so unconverged BFGS or SCF runs fail fast instead of propagating silently.

### Fixed
- **Embedded Phonon Relaxation Units (`hydeph/lineshape.py`)**: Fixed `Ry/Bohr` vs. `eV/Å` force-threshold conversion in `embed_phonon_supercell` LBFGS relaxation.
- **DFT Core Optical Force Geometry Guard (`hydeph/system_profile.py`)**: Added `_pbc_max_disp < 0.015 Å` matching guard to `load_dft_optical_forces` so mismatched unrelaxed `es[0]` / `gs[-1]` frames cannot corrupt core optical forces.
- **Multi-Site Defect Centroid Wrapping (`hydeph/defect_builder.py`)**: Evaluated multi-site MIC defect centroids in the tiled supercell rather than the pristine unit cell, preventing periodic wrapping artifacts on dimer/complex defects.
- **Fixed-Cell `relax` Output Parsing & Compute-Node `qe_gs_on_es` Extraction (`hydeph/qe/parsers.py`, `hydeph/qe/runner.py`)**: Read actual QE cell vectors from adjacent `pw.in` or `pw.out` `crystal axes` when `CELL_PARAMETERS` is omitted, and made `submit_relaxations_pure_qe.slurm` step `[3/3]` extract `ATOMIC_POSITIONS` using only the Python standard library.
- Expanded automated test coverage across `tests/test_anharmonic_physics.py`, `tests/test_leonardo_hpc.py`, `tests/test_unified_workflow.py`, and `tests/test_vc_relax_and_monitoring.py` (`239` passing tests).

## [0.11.0] - 2026-11-19

### Added
- **Unified Property-Aware Stage 6 Workflow (`hydeph/system_profile.py`)**:
  - Added host-stiffness automatic phonon supercell sizing (`phonon_supercell_repeat="auto"`, `resolve_phonon_supercell_repeat`), Alkauskas bulk+core Hessian splicing (`hessian_embedding_mode="auto"`, `build_spliced_hessian`, `is_bulk_phonon_stable`), PES-asymmetry force routing (`assess_relaxation_asymmetry`, `phonon_force_state="auto"`), and automatic MD surface routing (`anharmonic_md_surface="auto"`).
  - Added conjugate ground-state SCF at $\mathbf{R}_{\mathrm{ES}}$ (`qe_gs_on_es`) in Stage 1 (`DefectBuilder._ensure_gs_on_es_scf`) and SLURM (`submit_relaxations_pure_qe.slurm` step `[3/3]`) to supply exact DFT emission forces $\mathbf{F}_{\mathrm{GS}}(\mathbf{R}_{\mathrm{ES}}) - \mathbf{F}_{\mathrm{ES}}(\mathbf{R}_{\mathrm{ES}})$.
  - Added `tests/test_unified_workflow.py` covering auto-sizing, Hessian splicing, PES asymmetry routing, `qe_gs_on_es` loading/SLURM hooks, `extxyz` `.arrays` round-trip, and exact endpoint SCF precedence (test suite expanded to 228 passing tests).

### Changed
- **DFT Optical Force Loading (`load_dft_optical_forces`)**:
  - Prioritized exact relaxation/conjugate endpoint SCFs (`qe_gs_on_es`/`qe_es_relax` and `qe_es_relax[0]`/`qe_gs_relax[-1]`) over Stage 3 active-learning frames (`labeled_dft_frames.xyz`/`labeled_frames_es.xyz`), and added native `extxyz` `.arrays` round-trip support for `dft_optical_forces_{em,abs}`.
- **Benchmark Suite & Verification Scripts**:
  - Removed legacy `benchmarks/CsI/` and updated `scripts/run_benchmarks.py`, `scripts/verify_benchmarks.py`, and `scripts/generate_benchmark_provenance.py` to support hyphenated/digit-prefixed benchmark directories via `importlib`, read real provenance fields from `config.py`/`lineshape_summary.json`, and enforce `n_nve_steps >= 3000` production convergence.
  - Refreshed `benchmarks/diamond-nvminus`, `benchmarks/4H-SiC`, and `benchmarks/NaCl` with full `16 × 3,000`-step (`48 ps`) unified-workflow runs and updated `assets/unified_workflow_3benchmarks.png`.

## [0.10.0] - 2026-11-12

### Added
- **Modular Quantum ESPRESSO Subsystem (`hydeph.qe`)**:
  - Refactored and split the monolithic `qe_runner.py` into modular components under `hydeph/qe/`:
    - `io.py`: Input deck generation (`write_qe_input`), executable resolution (`resolve_pw_executable`), and deck validation.
    - `parsers.py`: Structured output parsing, SCF convergence extraction, and band-gap analysis.
    - `runner.py`: Unified labeling loops, concurrent process management, and failure recovery.
    - `slurm.py`: Standalone HPC deck generators and SLURM batch/array scripts.
  - Re-exported all legacy symbols through `hydeph.qe_runner` for complete backward compatibility.
- **CLI Subcommand Suite**:
  - Added dedicated CLI subcommands in `hydeph/cli_commands.py`:
    - `hydeph status [workspace|config.yaml]`: Inspects stage completion status, manifests, and pending/failed DFT frame pools.
    - `hydeph qc [workspace|config.yaml]`: Displays training and test parity metrics, small-displacement force gates, and Franck-Condon path errors.
    - `hydeph lineshape config.yaml [--smearing] [--dephasing]`: Direct stage-6 spectroscopy sweep without re-running earlier stages.
    - `hydeph converge config.yaml [--repeats] [--smearings]`: Systematic convergence scanner across supercell sizes and smearing parameters.
- **Stage Manifests & Incremental Checkpoint Provenance**:
  - Implemented `write_stage_manifest()` generating `stage_{1..6}_manifest.json` with input SHA256 hashes, output files, tool versions, and upstream manifest hashes.
  - Added `incremental_provenance.json` tracking stage-by-stage outcomes, timestamps, and environment metadata across interrupted runs.
- **Verification & Benchmark Infrastructure**:
  - Added `scripts/run_benchmarks.py` and `scripts/verify_benchmarks.py` automating benchmark sweeps and physical invariant validation across diamond NV-, 4H-SiC, CsI, and NaCl.
  - Added new integration tests (`test_cli_subcommands.py`, `test_embedding_conservation.py`, `test_golden_end_to_end.py`), expanding the test suite to 191 automated tests with a 100% pass rate.
- **Physical Excited-State Surface Dynamics in Anharmonic Cumulant**:
  - Propagates emission trajectories directly on the excited-state surface $V_{\mathrm{ES}}(\mathbf{R})$ (when available) and samples the true instantaneous energy gap $\Delta U(\mathbf{R}(t)) = V_{\mathrm{ES}}(\mathbf{R}(t)) - V_{\mathrm{GS}}(\mathbf{R}(t))$.
  - Implemented exact classical-to-quantum fluctuation-dissipation relation $S_{\mathrm{MD}}(\hbar\omega) = \frac{\tilde{C}_{\mathrm{cl}}(\hbar\omega)}{2 k_B T_{\mathrm{equil}} \hbar\omega}$ using measured NVE equilibration temperature $T_{\mathrm{equil}}$.
  - Removed artificial post-hoc scaling and harmonic blending ($w_{\mathrm{md}} = \text{clip}(T/77)$); reported $S_{\mathrm{anh}}$ as an independent physical observable.
- **Enhanced Quality Control & Committee Epistemic Uncertainty**:
  - Added unrefined pre-BFGS force gate testing hybrid potential fidelity at $\mathbf{R}_{\mathrm{GS}}^{\mathrm{DFT}}$.
  - Implemented dedicated excited-state $\Delta$-NEP QC report (`delta_nep_qc_report.json`) and parity plots.
  - Added bootstrap committee training and uncertainty propagation (`total_S_std`, $S_k^{\mathrm{std}}$, and spectral confidence bands).
- **Physical Sampling & Lineshape Defaults**:
  - Added small-amplitude Hessian rattle frames ($\sigma \in [0.01, 0.03]\ \text{Å}$) for direct force curvature supervision.
  - Centered half of rattle and MD frames around $\mathbf{R}_{\mathrm{ES}}$ (`at_es`).
  - Defaulted `dephasing_temperature_coefficient = 0.0` and `dephasing_gamma_meV = 1.0` to eliminate artificial thermal broadening by default.
  - Scaled auto-smearing $\sigma$ inversely with phonon supercell dimension.

### Changed
- **Strict Configuration Guardrails**:
  - `spin_multiplicity` is now strictly required when `spin_polarized=True` (silent default of 2 removed).
  - Variable-cell relaxation (`vc-relax`) is restricted to pristine bulk cells; defect supercells require explicit `allow_defect_vc_relax=True`.
  - Upgraded `pyproject.toml` ruff target version to `py310`.
  - Removed `is_mocked` and test-inspection branches across core modules via dependency injection.

### Fixed
- **Cache Invalidation & Silent Fallback Elimination**:
  - Expanded `check_pw_in_matches_atoms` to validate atomic coordinates, cell vectors, cutoffs, charge, spin multiplicity, $k$-points, and $\Delta\text{SCF}$ occupation cards.
  - Removed silent fallbacks to unrelaxed frames or incomplete acoustic sum rules.
  - Fixed per-manifold Jahn-Teller trigger to require integer occupations on degenerate manifolds.

## [0.9.0] - 2026-11-11

### Added
- **Variable-Cell Relaxation (`vc-relax`) & Real-Time BFGS Monitoring**:
  - Added `relaxation_calculation: str = "relax"` (`"relax"` or `"vc-relax"`, with aliases `relaxation_mode`, `relax_mode`, `relax_calculation`, `calculation`), `cell_dynamics: str = "bfgs"`, `cell_dofree: str = "all"`, `press_kbar: float = 0.0` (aliases `press`, `cell_pressure_kbar`, `cell_pressure`), and `cell_factor: float = 2.0` to `ToolkitConfig`.
  - Updated `write_qe_input()` to enable `tstress = .true.` and append the `&CELL` namelist when `calculation == "vc-relax"`.
  - Enhanced `parse_qe_relaxation_output()` to parse `CELL_PARAMETERS` (`angstrom`, `bohr`, `alat`) and `ATOMIC_POSITIONS` (`crystal`, `angstrom`, `bohr`, `alat`), updating both the `Atoms` unit cell vectors and Cartesian positions.
  - Upgraded `run_monitored_qe_subprocess()` to log active SCF iterations per ionic step, SCF convergence, and completed BFGS steps with total energy (eV) and gradient error (Ry/Bohr).
- **Configurable SLURM Relaxation Resource Allocation**:
  - Added `slurm_relax_gpus: int = 1`, `slurm_relax_time: Optional[str] = "01:00:00"`, and `slurm_relax_qos: Optional[str] = None` (aliases `relax_gpus`, `relax_time`, `relax_qos`) to `ToolkitConfig`.
- **Canonical Pseudopotential Path Resolution**:
  - Added `resolve_pseudo_path(upf_path, pseudo_dir)` in `hydeph.config` (exported at package root) to resolve absolute, working-directory-relative, and `pseudo_dir`-relative UPF paths without duplicating directory prefixes.
- **Foundation Bulk Dynamic Stability Diagnostics**:
  - Implemented `check_foundation_bulk_stability(pristine_atoms, calc_foundation)` executing finite-difference phonon checks on the pristine unit cell during Stage 2 to detect host lattice instabilities before running DFT calculations.
- **Acoustic Sum Rule (ASR) & Rigid Translation Projection**:
  - Added `acoustic_sum_rule: bool = True` and `displacement_delta: float = 0.01` in `ToolkitConfig`.
  - Implemented `apply_acoustic_sum_rule_and_projection()` in `hydeph.lineshape`, enforcing tensorial ASR ($\sum_j \Phi_{ij} = 0$) and projecting out center-of-mass rigid translations from the mass-weighted dynamical matrix.
- **Whole-Supercell & Hybrid Rattling Strategies**:
  - Added `rattle_mode: str = "hybrid"` (`"hybrid"`, `"core"`, `"whole"`) and `rattle_cutoff: float = 6.0` in `ToolkitConfig` and `FrameSampler`.
  - In `"hybrid"` mode, 70% of rattle frames perturb the defect core ($r < 6.0\ \text{Å}$) and 30% displace all atoms in the supercell to sample long-wavelength bulk restoring forces.
- **Mode-Resolved Imaginary Normal Mode Diagnostics**:
  - Added participation ratios ($PR$) and top displaced atom breakdowns to imaginary mode warnings and errors in `LineshapeEngine`.
- **SLURM Job Array Header & Convergence Skipping**:
  - Included `#SBATCH --array=0-(N-1)%16` automatically in generated `submit_dft_array_pure_qe.slurm` scripts and added `JOB DONE.` checks to skip already-converged frames.

### Changed
- Reduced default SLURM relaxation allocation in `submit_relaxations_pure_qe.slurm` from 4 GPUs / 4 hours to 1 GPU / 1 hour for faster scheduler turnaround on shared cluster partitions.
- Made `QERunner` resolve `pw_exe` lazily at execution time so cluster deck preparation (`--prepare-relax`, `--prepare-dft`, `--to-stage 2`) runs without requiring a local Quantum ESPRESSO binary.
- Generated SLURM submission scripts (`submit_relaxations_pure_qe.slurm`, `submit_dft_array_pure_qe.slurm`, `submit_dft_pure_qe.slurm`) are now copied to the parent project directory alongside `workspace_dir`.

### Fixed
- **Relative `pseudo_dir` Resolution in Subdirectories**:
  - Updated `write_qe_input()` to compute the exact relative path from the calculation subdirectory (`qe_gs_relax/`, `dft_calculations/frame_*/`) to the resolved UPF directory and create a local `pseudo` symlink fallback, fixing `readpp` file-not-found errors when `pseudo_dir` is relative.
- **SLURM Workspace & Frame List Discovery**:
  - Expanded `WORKSPACE_DIR` and `dft_frames_list.txt` lookup paths in generated SLURM scripts to search `$WORK_DIR/output` and `$WORK_DIR/../output` in addition to `$WORK_DIR` and `$WORK_DIR/hydeph_run`.
- **Upstream ASE/NumPy Warnings & Singular Plot Limits**:
  - Scoped warning filters around ASE Maxwell-Boltzmann initialization and `VibrationsData` to suppress upstream NumPy 2.5 shape deprecation and zero-Kelvin divide-by-zero warnings, and guarded `LineshapeEngine` against singular y-axis limits (`y_min == y_max`).

## [0.8.0] - 2026-11-06

### Added
- **HPC & Cluster Subsystem (`hydeph.hpc`)**:
  - Implemented `ClusterProfile` models and hardware definitions for SLURM clusters (`generic_slurm`, `leonardo_booster`, `leonardo_booster_debug`, `leonardo_dcgp`).
  - Added deterministic, user-specified module loading preserving exact library order (e.g., `profile/chem-phys` before `quantum-espresso`) without heuristic bash availability checks or unconfigured defaults.
  - Implemented multi-GPU worker pinning (`get_pinned_worker_env`) isolating concurrent workers across physical GPUs (`CUDA_VISIBLE_DEVICES = worker_idx % gpus_per_node`) with dedicated OpenMP/MKL thread counts.
  - Added Lustre/GPFS atomic completion markers (`mark_frame_done`, `is_frame_done`) preventing race conditions during parallel job array sweeps.
  - Added multi-threaded finite-difference supercell Hessian evaluation via `ParallelVibrations` (`parallel_hessian = True`, `parallel_hessian_workers = 16`), reducing 2,388-displacement Hessian evaluation from ~20 minutes to < 1 minute.
- **Decoupled Pure Quantum ESPRESSO Staged Execution**:
  - Added `--prepare-relax` flag to pre-generate ground-state and excited-state $\Delta\text{SCF}$ input decks and standalone SLURM batch script (`submit_relaxations_pure_qe.slurm`) for compute-node offloading without requiring Python or Conda on compute nodes.
  - Added `--prepare-dft` / `--to-stage 2` input preparation generating individual frame directories (`dft_calculations/frame_*`, `dft_calculations_es/frame_es_*`), SLURM Job Array scripts (`submit_dft_array_pure_qe.slurm` with `dft_frames_list.txt`), and multi-GPU node batch scripts (`submit_dft_pure_qe.slurm`).
  - Added automatic calculation resumption (`--from-stage 2`, `--from-stage 4`) discovering completed `pw.out` files, ingesting converged total energies and forces, and deriving adiabatic Zero-Phonon Line and Stokes energetics directly from disk.
- **Automated Lowest-Energy $\Delta\text{SCF}$ Excitation & Degeneracy Symmetrization**:
  - Automatically identifies in-gap defect frontier orbitals and selects the lowest-energy optical excitation ($\min(\epsilon_{\mathrm{LUMO}} - \epsilon_{\mathrm{HOMO}})$ across spin channels) from ground-state Kohn-Sham eigenvalues when explicit band indices are omitted.
  - Detects degenerate frontier manifolds and symmetrizes fractional occupations across both $g_{\mathrm{H}}$-fold degenerate HOMO holes and $g_{\mathrm{L}}$-fold degenerate LUMO electrons, preventing SCF charge sloshing in high-symmetry defects.
- **Automated Jahn-Teller Detection & Symmetry-Breaking Distortion**:
  - Automatically detects degenerate orbital manifolds ($g_{\mathrm{H}} > 1$ or $g_{\mathrm{L}} > 1$) and applies a coordinated symmetry-breaking displacement (`jahn_teller_amplitude = 0.04 Å`) prior to $\Delta\text{SCF}$ relaxation when `auto_jahn_teller_distortion = True`, resolving physical Jahn-Teller ground/excited states without manual geometry perturbation.
- **Automated Plane-Wave Cutoff Derivation**:
  - Added `auto_resolve_cutoffs()` in `ToolkitConfig`, automatically deriving `ecutwfc` and `ecutrho` based on system element hardness (first-row $2p$ and $3d$ transition-metal elements) and UPF pseudopotential metadata when cutoffs are omitted.
- **4H-SiC $kk$-$\mathrm{VV}^0$ Divacancy Benchmark Reproduction**:
  - Turnkey reproduction and validation against hybrid-DFT calculations and experimental photoluminescence spectra from Jin *et al.* (*Phys. Rev. Materials* **5**, 084603, 2021).
  - Accurately resolved all three literature phonon sideband features: Peak 1 at $-34\ \mathrm{meV}$ (breathing mode), Peak 2 at $-73\ \mathrm{meV}$ (localized defect mode), and Peak 3 at $-96\ \mathrm{meV}$ (bulk optical band edge).
  - Preserved distinct Zero-Phonon Line (ZPL) peak at $300\ \mathrm{K}$ through $(5\times 5\times 2)$ Alkauskas large-supercell phonon embedding.
  - Added digitized experimental comparison curves (`jin_et_al_digitized_kk_10K.csv`) and comparative overlay figures.
- **Dynamic Smart Phonon Axis Scaling & Custom Limits**:
  - Implemented dynamic y-axis scaling in `LineshapeEngine.get_smart_phonon_limits()` ($y_{\max} = \max(1.18, \text{peak\_y} \times 1.15)$), preventing truncation of sharp localized vibronic resonance peaks in multi-temperature spectral density plots.
  - Added `phonon_y_min` and `phonon_y_max` configuration parameters for user-defined phonon plot axis limits.
- **Generalized HPC Documentation**:
  - Replaced cluster-specific guide with generalized `docs/hpc_guide.md`, detailing SLURM job array execution, multi-GPU pinning, decoupled staged workflows, and CINECA Leonardo as a reference architecture.

### Changed
- Replaced heuristic `if module is-avail ...` bash loops in generated SLURM scripts with deterministic `format_slurm_module_lines()`.
- Emptied `default_modules = []` in cluster profiles; modules must be explicitly declared under `modules:` (or aliases `slurm_modules:`, `cluster_modules:`, `hpc_modules:`).
- Added explicit logger warnings when cluster script generation is invoked with an empty module list.
- Calibrated default `max_test_force_rmse_eV_A` quality control threshold to `0.15 eV/Å`.
- Applied TEND prose polishing across documentation, docstrings, error messages, and script templates, pruning throat-clearing, AI clichés, and code-echoing comments.
- Synchronized configuration reference defaults between documentation and `ToolkitConfig` dataclass defaults (`temperatures`, `pseudo_dir`, `n_procs_qe`, `anharmonic_md_steps`).

### Fixed
- **Atomic Shape Broadcasting in Anharmonic Lineshape Engine**:
  - Resolved shape broadcasting mismatch when passing embedded ground-state structures to finite-temperature anharmonic MD by updating `at_es` in the embedded coordinate system.
- **Inverted Excited-State Potential Curvature**:
  - Added defensive validation and harmonic curvature recovery in `ConfigurationCoordinateEngine` when noisy DFT samples produce inverted or negative excited-state relaxation energies.
- **Purged Nonexistent `q-e` Module**:
  - Removed all occurrences of the nonexistent module name `q-e` across codebase, tests, and documentation.
- **SLURM Job Array Path Resolution**:
  - Made `dft_frames_list.txt` and frame directory resolution in SLURM runner scripts robust against submit directory and workspace directory nesting.
- **NEP Executable Discovery**:
  - Extended GPUMD `nep` binary search to inspect user home directory, `$WORK`, and active Conda environment bin paths.

## [0.7.0] - 2026-10-27

### Added
- **Paired Ground + Optical Excited State $\Delta$-NEP Architecture (`A2`, `A7`)**:
  - Established paired $\Delta$-NEP models ($\Delta V_{\text{GS}}$ and $\Delta V_{\text{ES}}$) as the default workflow (`fit_paired_excited_state=True`), allowing accurate independent representation of both ground and optical excited potential energy surfaces.
  - Implemented `PairedDefectCalculator` in `calculator.py` combining foundation potential with both ground- and excited-state $\Delta$-NEPs.
  - Implemented $\Delta\text{SCF}$ constrained-occupation labeling (`occupations='from_input'`) in `QERunner` for Franck-Condon frames, with automated Kohn-Sham orbital defect level detection.
- **Fail-Loud Architecture & Provenance Tracking (`A1`)**:
  - Enforced `allow_fallbacks=False` as strict default across all pipeline stages; failures in ground-state or excited-state DFT relaxations raise fatal exceptions with remediation guidance instead of silently reverting to unoptimized or synthetic models.
  - Added `provenance.json` tracking system environment, software versions, input file SHA256 checksums, and execution metrics.
- **DFT Rigor & Spin Parity (`A3`)**:
  - Standardized on `occupations='fixed'` as the default for localized defect color centers in wide-gap insulators.
  - Scaled convergence thresholds by atom count (`conv_thr = conv_thr_per_atom * N_atoms`).
  - Added automated norm-conserving detection setting `ecutrho = 4 * ecutwfc`.
  - Added HSE hybrid functional support (`hybrid_functional='hse'`).
  - Fixed spin-parity validation bug and prioritized physical anchor frames (GS, ES, Franck-Condon endpoints) in DFT sample budgets.
- **$\Delta$-NEP Quality Control Gates & Committee Ensembles (`A9`)**:
  - Implemented per-atom mean energy offset subtraction $\bar{\Delta E}$ during $\Delta$-NEP dataset preparation and restoration in `HybridDefectCalculator`.
  - Added `evaluate_delta_nep_quality_control()` validating train/test energy and force RMSE, Franck-Condon path maximum error, and GS residual force against automated quality thresholds.
  - Implemented committee ensemble support (`nep_committee_size >= 1`) with uncertainty quantification.
- **Large-Supercell Phonon Embedding & Optical Lineshapes (`A4`, `A5`)**:
  - Implemented `embed_phonon_supercell()` supporting displacement and force-based ($\Delta Q_k = F_k / \omega_k^2$) embedding.
  - Added $(\hbar\omega)^3$ optical photoluminescence prefactor: $I_{\text{PL}}(\hbar\omega) \propto (\hbar\omega)^3 A(\hbar\omega - E_{\text{ZPL}})$.
  - Implemented finite-$T$ Debye-Waller factor $\text{DWF}(T) = \exp(-\sum S_k (2n_k+1))$ and enforced strict continuous $S(\hbar\omega)$ normalization ($\int S(\hbar\omega) d\hbar\omega \equiv \sum S_k$).
  - Configurable Lorentzian instrument broadening (`dephasing_gamma_meV`) and imaginary mode detection guards (`max_imaginary_modes=0`).
  - Exported detailed normal mode decomposition and inverse participation ratios to `normal_modes.csv`.
- **Physical Paired Cumulant Anharmonic Module (`A6`)**:
  - Replaced empirical regime switches and friction broadening with the exact physical energy-gap cumulant method.
  - NVT Langevin thermalization $\to$ NVE `VelocityVerlet` production dynamics (zero thermostat friction).
  - Evaluated physical vertical energy-gap trajectory $\Delta U(t) = V_{\text{ES}}(\mathbf{R}(t)) - V_{\text{GS}}(\mathbf{R}(t))$ using the paired excited-state potential.
  - Applied symmetric harmonic quantum correction factor $Q(\hbar\omega, T) = \frac{\hbar\omega / (k_B T)}{2 \tanh(\hbar\omega / (2 k_B T))}$ to obtain $J_{\text{quant}}(\omega)$ and generating function lineshapes.
  - Implemented Linderälv et al. (*npj Comput. Mater.* 11:101, 2025) Gaussian ACF windowing $\widetilde{C}_{\text{cl}}(t) = C_{\text{cl}}(t)\exp(-\frac{1}{2}(\gamma_{\text{acf}} t / \hbar)^2)$ with $\gamma_{\text{acf}} = 2.0\ \text{meV}$ and configurable multi-trajectory averaging (`anharmonic_n_trajectories`), eliminating finite-time ringing and unphysical multi-phonon comb spikes.
  - Implemented temperature-dependent quadratic ZPL dephasing $\gamma(T) = \gamma_0 + \alpha T^2$ maintaining room-temperature ZPL visibility and finite Debye-Waller factor ($\text{DWF} = 6.59\%$ at 300 K) consistent with experiment (Carbery et al., *Nat. Commun.* 15:8710, 2024).
- **Scientific Regression Test Suite (`D`)**:
  - Added analytic 1D displaced harmonic oscillator tests (Poisson progression, sum rule, first and second moments, finite-$T$ DWF).
  - Added toy force-field analytical Hessian and $S_k$ derivation comparison test.
  - Added Quantum ESPRESSO output parser regression fixtures (converged SCF, unconverged, BFGS $n_{\text{step}}$ exhausted, timeout, spin-polarized bands).
- **Benchmark Suite & Data Reproducibility (`C`)**:
  - Established authentic `benchmarks/` data repository (`diamond-nvminus`, `CsI`, `4H-SiC`, `NaCl`).
  - Updated all plotting scripts (`scripts/make_stiff_vs_soft_diagram.py`, `scripts/make_github_diagram.py`, `examples/plot_experimental_comparison.py`) to read exclusively from `benchmarks/` data.

## [0.6.3] - 2026-10-27

### Fixed
- **Atomic Writing File Format**: Explicitly specified `format="extxyz"` and standardized on `.tmp.xyz` temporary filenames when writing relaxed ground-state (`relaxed_gs.xyz`) and excited-state (`relaxed_es.xyz`) structures in `DefectBuilder`. Previously, temporary files ending in `.tmp` caused ASE to attempt format inference from the extension, raising `UnknownFileTypeError: tmp` and erroneously triggering fallback to synthetic breathing displacement.
- **Array Ambiguity in Defect Coordinate Evaluation**: Fixed `ValueError: The truth value of an array with more than one element is ambiguous` in `DefectBuilder.generate_excited_state_geometry()` by safely checking `defect_pos_list is None or len(defect_pos_list) == 0` instead of truthy evaluation on NumPy coordinate arrays.
- **Scratch Directory Disk Reclamation**: Automatically purged scratch `tmp/` folders (wavefunctions and charge densities) upon successful completion of Quantum ESPRESSO geometry relaxations and frame labeling to avoid disk bloat.

## [0.6.2] - 2026-10-27

### Added
- **Automated UPF Pseudopotential Auto-Discovery**: Implemented automated pseudopotential discovery (`discover_pseudopotential` and `ToolkitConfig.auto_discover_pseudopotentials()`) from `pseudo_dir`. Users no longer need to explicitly populate the `pseudopotentials` dictionary for every element in the host crystal and defect.
- **Relativistic Variant Prioritization**: Discovery logic strictly prioritizes scalar-relativistic pseudopotentials over fully-relativistic (`_FR`) variants required by collinear spin-polarized DFT calculations (`nspin=2`), preventing Quantum ESPRESSO crashes while retaining latest version selection (`1.2` > `1.0`).
- **Subdirectory Discovery Support**: UPF search automatically traverses library subdirectories (e.g., SSSP or ONCVPSP folders) when flat root matches are absent.

### Fixed
- **Missing Element KeyError**: Resolved `KeyError: '<element>'` during `write_qe_input` in ground-state/excited-state DFT relaxation and step 3 candidate frame labeling when `pseudopotentials` was omitted or empty.
- **Informative Pseudopotential Diagnostic Errors**: If a pseudopotential cannot be found in `pseudo_dir`, `write_qe_input` now raises an informative `KeyError` specifying the missing element, the directory searched, and explicit remediation steps.
- **Pipeline Logging Sequence**: `run_pipeline` now executes `config.validate()` prior to printing the pipeline banner, accurately reflecting auto-discovered UPF mappings instead of an empty dictionary.

## [0.6.1] - 2026-10-27

### Added / Changed
- **Default Spin-Proxy Relaxation**: Changed default `excited_state_method` to `"spin_proxy"` in `ToolkitConfig` and `DefectBuilder`, providing ab initio excited-state geometries with Jahn-Teller distortions out-of-the-box.
- **Example Config Structure**: Aligned all example configuration scripts (`run_licl_fcenter.py`, `README.md`, `hydeph/README.md`) to follow the 5-stage Configuration Reference section order.
- **Documentation KaTeX Rendering**: Replaced non-standard `\AA` / `\text{\AA}` macros throughout documentation with standard Unicode `Å` and `\text{Å}` to resolve KaTeX rendering errors on GitHub.

### Fixed
- **Candidate Frame Serialization**: Fixed `KeyError: 'key from calculator already exists in atoms.info'` occurring during `candidate_frames.xyz` extended XYZ serialization. Candidate frames generated from Franck-Condon path, core rattling, and foundation MD with Farthest Point Sampling (FPS) now explicitly detach calculators and strip stale evaluation properties (`energy`, `forces`, `stress`) prior to writing.
- **Atomic File Writing**: Added atomic writes (`.tmp` temporary files followed by `os.replace`) for `candidate_frames.xyz` and DFT training frames (`dft_training_frames.xyz`) to prevent corrupted or truncated files if interrupted mid-run.
- **Calculator Results Isolation**: Ensured labeled DFT frames and Delta-NEP training frames explicitly clear active calculator attachments before saving energies and forces into `.info` and `.arrays`.

## [0.6.0] - 2026-10-26

### Added
- **Automated Spin-Proxy Excited-State Relaxation**: Added `excited_state_method="spin_proxy"` in `DefectBuilder` and `ToolkitConfig`, automating DFT BFGS geometry relaxation using a spin-proxy state ($M_{\mathrm{es}} = M_0 + 2$) to capture Jahn-Teller distortions and physical displacements without empirical breathing-sphere assumptions.
- **DFT Ground-State Relaxation**: Added `ground_state_relax_method` (`"auto"`, `"foundation"`, `"dft"`), coordinating ground- and excited-state relaxations under identical DFT exchange-correlation potential and cell parameters.
- **Quantum ESPRESSO Relaxation Parser & Runner**: Added `run_relaxation()` and `parse_qe_relaxation_output()` in `QERunner`, supporting BFGS ionic dynamics, convergence threshold control (`relax_forc_conv_thr`), step limits (`relax_nstep`), and geometry recovery upon wall-clock timeouts.
- **Supercell Size & Convergence Guidelines**: Added comprehensive guidelines, theoretical background, and a host platform sizing table in `README.md` and `docs/THEORY_WALKTHROUGH.md`, detailing why supercells with $L \ge 10\text{--}12\ \text{Å}$ ($\ge 140\text{--}215$ atoms) are required in stiff crystals (diamond, SiC) to avoid discrete multi-phonon comb artifacts.
- **Supercell Dimension Logging**: `DefectBuilder.build_supercell_and_defect()` logs cell dimensions and warns when supercells are too small ($L < 9\ \text{Å}$) for reliable phonon dispersion.
## [0.5.0] - 2026-10-20

### Added
- **Vectorized Supercell Embedding**: Refactored `DefectBuilder.embed_defect_unitcell()` using NumPy broadcasting and matrix products, yielding 10–50× speedup for large supercells.
- **Universal ASE Atomic Mass Table**: Replaced hand-written mass dictionary in `write_qe_input()` with `ase.data.atomic_masses` and `atomic_numbers`, covering all 118 elements correctly.
- **Gamma-Point Real Wavefunctions**: `write_qe_input()` writes `K_POINTS gamma` when `kpoints == (1, 1, 1)`, enabling half-sphere FFTs and halving memory footprint in Quantum ESPRESSO.
- **Single-Pass QE Output Parsing**: Merged two-pass scanning in `parse_qe_output()` into a single streaming pass that parses total energy and atomic forces simultaneously.
- **Calculator Property Gating**: Added standard ASE property guards in `HybridDefectCalculator.calculate()`, eliminating force calculations when only potential energy is requested.
- **Incremental FPS Distance Tracking**: Optimized `farthest_point_sampling()` to incrementally update a running minimum distance vector instead of recomputing full distance slices.
- **MD Trajectory Streaming**: Streamed candidate MD frames directly to trajectory files in `sample_foundation_md_with_fps()`, reducing in-memory RAM accumulation.
- **Exposed NEP Architecture Parameters**: Added `nep_cutoff_radial`, `nep_cutoff_angular`, `nep_n_max_radial`, `nep_n_max_angular`, `nep_basis_size`, and `nep_l_max` to `ToolkitConfig` and `write_delta_nep_in()`.
- **Exposed QE SCF Parameters**: Added `conv_thr`, `mixing_beta`, `mixing_ndim`, and `diagonalization` to `ToolkitConfig` and `write_qe_input()`.
- **ZPL Derivation & Transparency**: Removed silent 1.945 eV default in `ConfigurationCoordinateEngine`. ZPL is now auto-derived from ground and excited state energies with transparent warnings, or configured explicitly.
- **Numerical Data Export**: Added `export_results()` methods in `LineshapeEngine` and `ConfigurationCoordinateEngine` writing CSV and JSON tables alongside generated figures.
- **CLI Entry Point**: Added `hydeph` command-line executable (`[project.scripts]`) supporting YAML, TOML, and JSON configuration files via `hydeph config.yaml`.
- **Configuration Deserialization & Repr**: Added `ToolkitConfig.from_file()`, `ToolkitConfig.from_dict()`, `ToolkitConfig.to_dict()`, and a readable `__repr__` displaying only non-default fields.
- **Logging Integration**: Replaced raw `print()` calls across all modules with `logging.getLogger(__name__)`.
- **Interactive Progress Bars**: Added `tqdm` progress bars for candidate MD sampling, DFT labelling, and configuration coordinate curves.
- **Chemical Symbol Union**: Fixed `DeltaTrainer.train_delta_nep()` to take the union of chemical elements across all frames, preventing incomplete species definitions on vacancy/substitutional frames.
- **Dependency Upper Bounds & Dev Tools**: Added upper bounds to core dependencies in `pyproject.toml` and `setup.py`, and added `ruff` and `mypy` to dev optional dependencies.
- **Module-Level Physical Constants**: Consolidated physical constants (`HBAR_EV_FS`, `KB_EV_K`, `KB_MEV_K`, `MODE_COUPLING_PREFACTOR`, `NV_ZPL_EV`, `FFT_TIME_POINTS`, `FFT_N`) at module scope.
- **Type Annotations**: Added `from __future__ import annotations` and type annotations across public API classes and methods.
- **WSL2 GPU-Accelerated Workflow Documentation**: Added dedicated documentation and setup guidelines in `README.md` strongly recommending Windows Subsystem for Linux (WSL2) with CUDA-accelerated Quantum ESPRESSO (`pw.x`) for massive speedups on Windows hardware.
- **Dynamic OpenMP Thread Scaling**: `QERunner._resolve_omp_threads()` automatically balances CPU cores across active MPI ranks and concurrent workers, preventing 1-core throttling.
- **Norm-Conserving UPF Cutoff Auto-Detection**: `inspect_upf_metadata()` parses pseudopotential headers and automatically lowers `ecutrho` to $4 \times \text{ecutwfc}$ for Norm-Conserving UPFs, eliminating dense FFT grid overhead.
- **Spin-Parity Mismatch Detection**: Automatically validates electron count parity against `spin_multiplicity` / `tot_magnetization` to prevent fractional-spin occupations and artificial metallic charge sloshing.
- **Davidson Subspace & Band Trimming**: Configures `diago_david_ndim = 2` and sizes `nbnd` compactly for gapped defect supercells.

### Changed
- Moved benchmark driver scripts (`run_licl_fcenter.py`, `plot_experimental_comparison.py`) from package root (`hydeph/`) to `examples/`.
- Consolidated `run_pipeline()` parameters (`max_dft_frames`, `n_procs_qe`, `n_workers_qe`) into `ToolkitConfig`.
- Replaced `getattr()` dataclass access patterns with direct attribute access.
- Reduced DFT process polling sleep to responsive intervals and configured `OMP_NUM_THREADS="1"` per worker to prevent thread contention.
- Moved `FixAtoms` import to module level in `defect_builder.py`.
- Relaxed `calorine` dependency cap to allow calorine >= 4.0.

## [0.4.0] - 2026-10-20

### Added
- Smart calculation resumption and budget allocation across candidate categories.
- Type-balanced DFT frame quota preservation across Franck-Condon, rattling, and MD pools.
- Cross-platform Microsoft MPI and Windows executable resolution.

## [0.3.1] - 2026-10-19

### Added
- 1D Franck-Condon configuration coordinate diagram engine and Stokes shift analysis (`cc_diagram.py`).

## [0.3.0] - 2026-10-18

### Added
- Dual-regime anharmonic spectroscopy: quantum generating functions for weak-to-intermediate coupling ($S < 10$) and semiclassical Marcus convolution for strong electron-phonon coupling ($S \ge 10$).
