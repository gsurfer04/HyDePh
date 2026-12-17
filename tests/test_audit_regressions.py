"""Regression tests covering fixes across Tiers 1-3 of the HyDePh codebase audit."""

import os
import json
import numpy as np
from ase import Atoms
from ase.calculators.calculator import Calculator, all_changes

from hydeph.config import ToolkitConfig
from hydeph.calculator import HybridDefectCalculator
from hydeph.provenance import compute_atoms_hash
from hydeph.validator import validate_workflow, validate_dominant_modes_dft
from hydeph.frame_sampler import FrameSampler, farthest_point_sampling
from hydeph.delta_trainer import (
    _compute_training_digest,
    deduce_nep_hyperparameters,
    filter_es_state_crossing_outliers,
    filter_gs_collision_outliers,
)
from hydeph.qe.io import write_qe_input, check_pw_in_matches_atoms
from hydeph.qe.parsers import parse_qe_relaxation_output, parse_qe_band_gap
from hydeph.qe.runner import QERunner
from hydeph.hessian import _apply_defect_sites_to_supercell, apply_acoustic_sum_rule_and_projection
from hydeph.quantum_lineshape import compute_quantum_lineshape, compute_lineshape_fwhm
from hydeph.anharmonic_md import _LayerCOMConstraint, _PlanarOutOfPlaneConstraint
from hydeph.system_profile import (
    _bulk_phonon_cache_key,
    _contains_real_cpunep,
    compute_core_hessian_columns,
)
from hydeph.hpc.parallel_vib import ParallelVibrations
from hydeph.pipeline import _write_hybrid_relaxed_xyz
from hydeph.lineshape import LineshapeEngine
from hydeph.cli_commands import cli_qc


class _LinearMockCalc(Calculator):
    implemented_properties = ["energy", "forces"]

    def __init__(self, k_scale: float = 1.0):
        super().__init__()
        self.k_scale = float(k_scale)

    def calculate(self, atoms=None, properties=("energy", "forces"), system_changes=all_changes):
        super().calculate(atoms, properties, system_changes)
        pos = np.asarray(atoms.positions, dtype=float)
        # Translationally invariant pairwise harmonic spring relative to center of geometry
        r0 = np.arange(len(atoms) * 3, dtype=float).reshape(-1, 3) * 0.01
        d0 = r0 - np.mean(r0, axis=0, keepdims=True)
        disp = (pos - np.mean(pos, axis=0, keepdims=True)) - d0
        self.results["energy"] = 0.5 * self.k_scale * float(np.sum(disp ** 2))
        self.results["forces"] = -self.k_scale * disp


def test_hybrid_calculator_none_foundation_and_atoms_none():
    """HybridDefectCalculator supports foundation_pot_path=None and atoms=None state lookup."""
    base = _LinearMockCalc(1.0)
    delta = _LinearMockCalc(0.2)
    hyb_no_found = HybridDefectCalculator(foundation_pot_path=None, calc_delta=delta)
    assert hyb_no_found.calc_base is None

    hyb = HybridDefectCalculator(calc_base=base, calc_delta=delta)
    at = Atoms("Si2", positions=[[0, 0, 0], [0, 0, 2.3]], cell=[10, 10, 10], pbc=True)
    at.calc = hyb
    e1 = at.get_potential_energy()
    e_cached = hyb.get_potential_energy()
    fe = hyb.get_property("free_energy")
    assert np.isclose(e1, e_cached)
    assert np.isclose(e1, fe)


def test_config_from_dict_canonical_precedence_and_repr_and_vdw(tmp_path):
    """Canonical keys win over deprecated aliases regardless of key order; repr has no side effects."""
    p_file = tmp_path / "p.xyz"
    Atoms("C2", positions=[[0, 0, 0], [0, 0, 1.4]], cell=[5, 5, 5], pbc=True).write(str(p_file))
    pot_file = tmp_path / "nep.txt"
    pot_file.write_text("dummy\n", encoding="utf-8")

    cfg1 = ToolkitConfig.from_dict({
        "pristine_cell_path": str(p_file),
        "foundation_potential_path": str(pot_file),
        "spin_multiplicity": 1,
        "slurm_modules": ["canon_mod"],
        "modules": ["legacy_mod"],
        "vdw_corr": "vdw-df",
        "workspace_dir": str(tmp_path / "ws_should_not_exist"),
    })
    assert cfg1.slurm_modules == ["canon_mod"]
    assert "canon_mod" in repr(cfg1)
    assert cfg1.validate(create_workspace=False) is True
    assert not os.path.exists(str(tmp_path / "ws_should_not_exist"))

    # Dry-run validate_workflow does not create workspace_dir either
    cfg1.pseudopotentials = {"C": str(tmp_path / "C.upf")}
    (tmp_path / "C.upf").write_text('<PP_HEADER z_valence="4.0" pseudo_type="NC" />\n', encoding="utf-8")
    rep = validate_workflow(cfg1, print_report=False)
    assert rep["valid"] is True
    assert not os.path.exists(cfg1.workspace_dir)


def test_nc_upf_regex_no_false_positive_on_zinc_or_francium(tmp_path):
    """Elements containing substring 'nc' (like zinc_pbe.upf) must not be classified as NC by filename."""
    p_file = tmp_path / "zn.xyz"
    Atoms("Zn2", positions=[[0, 0, 0], [0, 0, 2.5]], cell=[8, 8, 8], pbc=True).write(str(p_file))
    pot_file = tmp_path / "nep.txt"
    pot_file.write_text("dummy\n", encoding="utf-8")
    upf = tmp_path / "zinc_pbe.upf"
    upf.write_text("<UPF>\n</UPF>\n", encoding="utf-8")

    cfg = ToolkitConfig(
        pristine_cell_path=str(p_file),
        foundation_potential_path=str(pot_file),
        pseudopotentials={"Zn": str(upf)},
        spin_multiplicity=1,
    )
    # Non-NC (PAW/USPP) uses >= 8 * ecutwfc (320 Ry) rather than 4 * ecutwfc (160 Ry)
    assert cfg.ecutrho >= 8.0 * cfg.ecutwfc


def test_atoms_hash_normalizes_negative_zero():
    """compute_atoms_hash treats +0.0 and -0.0 symmetrically."""
    at_pos = Atoms("C", positions=[[0.0, 0.0, 0.0]], cell=[5, 5, 5], pbc=True)
    at_neg = Atoms("C", positions=[[-0.0, -0.0, -0.0]], cell=[5, 5, 5], pbc=True)
    assert compute_atoms_hash(at_pos) == compute_atoms_hash(at_neg)


def test_validate_dominant_modes_flags_unstable_curvature(tmp_path):
    """validate_dominant_modes_dft must mark negative DFT mode curvature as unstable."""
    at = Atoms("C2", positions=[[0, 0, 0], [0, 0, 1.5]], cell=[8, 8, 8], pbc=True)
    cfg = ToolkitConfig(pristine_cell_path="p.xyz", workspace_dir=str(tmp_path), spin_multiplicity=1)
    hyb = _LinearMockCalc(2.0)

    def _unstable_dft(atoms):
        # Negative restoring force -> unstable curvature k_dft < 0
        return atoms.positions * 2.0

    rep = validate_dominant_modes_dft(
        cfg,
        at,
        [{"mode_index": 0, "hw_meV": 50.0, "S_k": 1.0, "displacement": np.array([[0.0, 0.0, 1.0], [0.0, 0.0, -1.0]])}],
        hyb,
        dft_evaluator=_unstable_dft,
        workspace_dir=str(tmp_path),
    )
    assert rep["all_modes_stable"] is False
    assert rep["modes"][0]["hw_diff_pct"] == 100.0


def test_fps_unique_indices_and_fc_lambdas_deduplication(tmp_path):
    """FPS never picks duplicates on degenerate distances, and n_points=8 FC lambdas are unique."""
    feats = np.zeros((5, 3), dtype=float)
    chosen = farthest_point_sampling(feats, 4)
    assert len(chosen) == 4
    assert len(set(chosen)) == 4

    lams = FrameSampler.compute_fc_lambdas(8)
    assert len(lams) == 8
    for i in range(len(lams)):
        for j in range(i + 1, len(lams)):
            assert abs(lams[i] - lams[j]) > 1e-3


def test_training_digest_and_hexagonal_hyperparameters_and_es_outlier_guard():
    """Training digest captures committee/seed/symbols and deduce uses perpendicular cell heights."""
    # Skewed 60 deg cell with a=b=10 A -> perpendicular height is 10 * sin(60) = 8.66 A
    cell = [[10.0, 0.0, 0.0], [5.0, 5.0 * np.sqrt(3.0), 0.0], [0.0, 0.0, 10.0]]
    fr = Atoms("C2", positions=[[0, 0, 0], [1.4, 0, 0]], cell=cell, pbc=True)
    fr.info["energy"] = -1.0
    fr.arrays["forces"] = np.zeros((2, 3))

    cfg_a = ToolkitConfig(pristine_cell_path="p.xyz", spin_multiplicity=1, nep_committee_size=1, random_seed=1, nep_cutoff_radial="auto")
    cfg_b = ToolkitConfig(pristine_cell_path="p.xyz", spin_multiplicity=1, nep_committee_size=3, random_seed=1, nep_cutoff_radial="auto")
    assert _compute_training_digest([fr], 30, 8, 100, config=cfg_a) != _compute_training_digest([fr], 30, 8, 100, config=cfg_b)

    hp = deduce_nep_hyperparameters([fr], cfg_a)
    assert np.isclose(hp["cutoff_radial"], 4.80, atol=1e-6)  # 120/60 deg hex keeps true NN image distance 10.0 A

    # Skewed cell with short diagonal |b - a| < |a|, |b|
    skew_cell = [[10.0, 0.0, 0.0], [8.0, 6.0, 0.0], [0.0, 0.0, 10.0]]
    fr_skew = Atoms("C2", positions=[[0, 0, 0], [1.4, 0, 0]], cell=skew_cell, pbc=True)
    fr_skew.info["energy"] = -1.0
    fr_skew.arrays["forces"] = np.zeros((2, 3))
    hp_skew = deduce_nep_hyperparameters([fr_skew], cfg_a)
    # Shortest nonzero Bravais vector is b - a = (-2, 6, 0) with norm sqrt(40) ~ 6.325 A -> clipped to floor 3.50 A
    assert hp_skew["min_cell_L_A"] < 6.4
    assert np.isclose(hp_skew["cutoff_radial"], 3.50, atol=1e-6)

    # Filter skips dropping when remaining < 6 and protects pristine_rattle frames
    gs_frames = []
    es_frames = []
    for i in range(6):
        g = fr.copy()
        g.info = {"frame_id": f"f{i}", "energy": -10.0, "sample_type": "pristine_rattle" if i == 5 else "core_rattle"}
        e = fr.copy()
        e.info = {"frame_id": f"f{i}", "energy": -8.0 if i < 5 else -1.0, "sample_type": "pristine_rattle" if i == 5 else "core_rattle", "dft_gap_eV": 2.0}
        gs_frames.append(g)
        es_frames.append(e)
    kept, dropped = filter_es_state_crossing_outliers(gs_frames, es_frames)
    assert len(kept) == 6
    assert dropped == []

    # High-force + large std(dE/N) dataset must not over-weight lambda_e / endpoint weights or over-regularize
    hf_frames = []
    for i in range(6):
        f_hf = Atoms("C2", positions=[[0, 0, 0], [1.4, 0, 0]], cell=[10, 10, 10], pbc=True)
        f_hf.info["energy"] = 2.0 * (0.019 if i % 2 == 0 else -0.019)
        f_hf.arrays["forces"] = np.full((2, 3), 0.85)
        hf_frames.append(f_hf)
    cfg_auto = ToolkitConfig(
        pristine_cell_path="p.xyz",
        spin_multiplicity=1,
        nep_lambda_e="auto",
        nep_lambda_1="auto",
        nep_lambda_2="auto",
        nep_fc_endpoint_weight="auto",
    )
    hp_hf = deduce_nep_hyperparameters(hf_frames, cfg_auto)
    assert hp_hf["lambda_e"] < 5.0
    assert hp_hf["lambda_1"] <= 0.035
    assert hp_hf["fc_endpoint_weight"] == 4.0

    # Sub-1 eV emitter smooth large-rattle distortions (without KS collapse) are retained
    sub_gs, sub_es = [], []
    for i in range(10):
        g = fr.copy()
        g.info = {"frame_id": f"m_{i}", "sample_type": "core_rattle", "energy": 0.0}
        e = fr.copy()
        dev = 0.87 + 0.10 * ((i % 3) - 1)
        if i == 8:
            dev = 0.29
        elif i == 9:
            dev = 0.41
        e.info = {"frame_id": f"m_{i}", "sample_type": "core_rattle", "energy": dev}
        sub_gs.append(g)
        sub_es.append(e)
    kept_sub, dropped_sub = filter_es_state_crossing_outliers(sub_gs, sub_es)
    assert dropped_sub == []
    assert len(kept_sub) == 10

    # Legacy GS bond-collision rattle filter removes extreme (> 0.5 eV/at + collision force) frames
    # while protecting Franck-Condon / pristine frames and moderate physical distortions (< 0.45 eV/at)
    gs_mix = []
    for i in range(9):
        g = fr.copy()
        g.info = {"frame_id": f"g_{i}", "sample_type": "core_rattle", "energy": -20.0 + 0.3 * i * 0.1}
        g.arrays["forces"] = np.full((2, 3), 5.0)
        gs_mix.append(g)
    g_fc = fr.copy()
    g_fc.info = {"frame_id": "fc_01", "sample_type": "franck_condon", "energy": -10.0}
    g_fc.arrays["forces"] = np.full((2, 3), 30.0)
    gs_mix.append(g_fc)
    g_coll = fr.copy()
    g_coll.info = {"frame_id": "r_coll", "sample_type": "core_rattle", "energy": -18.2}  # +0.9 eV/at
    g_coll.arrays["forces"] = np.full((2, 3), 28.0)
    gs_mix.append(g_coll)
    kept_gs, dropped_gs = filter_gs_collision_outliers(gs_mix)
    assert dropped_gs == ["r_coll"]
    assert len(kept_gs) == 10


def test_qe_parsers_and_io_fixes(tmp_path):
    """parse_qe_relaxation_output rejects post-final-coords SCF failure and check_pw_in handles bohr/multi-k."""
    pw_fail = tmp_path / "fail_final_scf.out"
    pw_fail.write_text(
        """
Begin final coordinates
ATOMIC_POSITIONS (angstrom)
  C  0.0  0.0  0.0
End final coordinates
   convergence NOT achieved after 100 iterations: stopping
   !    total energy              =     -10.0 Ry
""",
        encoding="utf-8",
    )
    tmpl = Atoms("C", positions=[[0, 0, 0]], cell=[5, 5, 5], pbc=True)
    at_fail, _ = parse_qe_relaxation_output(str(pw_fail), tmpl, require_converged=True)
    assert at_fail is None

    # nspin=1 with expected_homo_band and expected_lumo_band
    pw_bands = tmp_path / "nspin1.out"
    pw_bands.write_text(
        """
     number of electrons       =         8.00
     End of self-consistent calculation
     k = 0.0000 0.0000 0.0000     bands (ev):
    -10.0  -5.0  -1.0   0.0   2.5   4.0
     the Fermi energy is     1.0000 ev
""",
        encoding="utf-8",
    )
    ginfo = parse_qe_band_gap(str(pw_bands), expected_homo_band=3, expected_lumo_band=5)
    assert ginfo is not None
    assert ginfo["homo_band"] == 3
    assert ginfo["lumo_band"] == 5
    assert np.isclose(ginfo["gap_eV"], 3.5)

    # check_pw_in_matches_atoms supports K_POINTS (automatic) and bohr cells
    upf = tmp_path / "C.upf"
    upf.write_text('<PP_HEADER z_valence="4.0" pseudo_type="NC" />\n', encoding="utf-8")
    cfg = ToolkitConfig(
        pristine_cell_path="p.xyz",
        pseudo_dir=str(tmp_path),
        pseudopotentials={"C": "C.upf"},
        ecutwfc=80.0,
        ecutrho=320.0,
        kpoints=(2, 2, 2),
        spin_multiplicity=1,
        workspace_dir=str(tmp_path),
    )
    pw_in = tmp_path / "pw.in"
    at_test = Atoms("C", positions=[[0.0, 0.0, 0.0]], cell=[5.0, 5.0, 5.0], pbc=True)
    write_qe_input(at_test, str(pw_in), cfg)
    assert check_pw_in_matches_atoms(str(pw_in), at_test, config=cfg) is True


def test_ingest_recovers_canonical_fc_lambdas(tmp_path):
    """ingest_completed_calculations recovers non-uniform FC lambda=0.5 for fc_02."""
    ws = tmp_path / "ws_fc"
    dft_dir = ws / "dft_calculations"
    fdir = dft_dir / "frame_002_fc_02"
    fdir.mkdir(parents=True)
    at = Atoms("C", positions=[[0, 0, 0]], cell=[5, 5, 5], pbc=True)
    upf = tmp_path / "C.upf"
    upf.write_text('<PP_HEADER z_valence="4.0" pseudo_type="NC" />\n', encoding="utf-8")
    cfg = ToolkitConfig(
        pristine_cell_path="p.xyz",
        pseudo_dir=str(tmp_path),
        pseudopotentials={"C": "C.upf"},
        spin_multiplicity=1,
        n_fc_frames=7,
        workspace_dir=str(ws),
        pw_exe="pw.x",
    )
    write_qe_input(at, str(fdir / "pw.in"), cfg)
    (fdir / "pw.out").write_text(
        """
     !    total energy              =     -10.0 Ry
     Forces acting on atoms (cartesian axes, Ry/au):
     atom    1 type  1   force =   0.0  0.0  0.0
     JOB DONE.
""",
        encoding="utf-8",
    )
    qe = QERunner(cfg, pw_exe="pw.x")
    gs_frames, _ = qe.ingest_completed_calculations(None)
    assert len(gs_frames) == 1
    assert np.isclose(gs_frames[0].info["lambda"], 0.5)


def test_hessian_interstitial_and_rank3_asr_and_fwhm_and_lineshape():
    """Verify interstitial site embedding, Rank-3 ASR null space, and Nyquist-safe quantum lineshape."""
    pris = Atoms("Si2", positions=[[0, 0, 0], [1.5, 1.5, 1.5]], cell=[3.0, 3.0, 3.0], pbc=True).repeat((2, 2, 2))
    defect = pris.copy()
    defect.append("C")
    defect.positions[-1] = [3.1, 3.1, 3.1]
    at_large = pris.repeat((2, 2, 2))
    c_small = np.array([3.0, 3.0, 3.0])
    c_large = np.array([6.0, 6.0, 6.0])
    _apply_defect_sites_to_supercell(pris, defect, at_large, c_small, c_large)
    assert at_large.get_chemical_symbols().count("C") == 1

    # Rank-3 ASR projection gives zero rigid translation modes
    rng = np.random.default_rng(123)
    raw = rng.normal(size=(12, 12))
    H_rand = 0.5 * (raw + raw.T)
    at4 = Atoms("C4", positions=[[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]], cell=[6, 6, 6], pbc=True)
    H_asr = apply_acoustic_sum_rule_and_projection(H_rand, at4)
    np.testing.assert_allclose(H_asr, H_asr.T, atol=1e-12)
    eigvals = np.linalg.eigvalsh(H_asr)
    assert np.count_nonzero(np.abs(eigvals) < 1e-10) >= 3

    # Constraints round-trip cleanly
    lcom = _LayerCOMConstraint([np.array([0, 1])], [np.array([1.0, 2.0, 0.0])], axes=(0, 1))
    lcom_rt = _LayerCOMConstraint(**lcom.todict()["kwargs"])
    assert len(lcom_rt.ref_coms) == 1 and len(lcom_rt.ref_coms[0]) == 2
    pcon = _PlanarOutOfPlaneConstraint(np.array([3.0, 3.0]), axis=1)
    assert pcon.todict()["kwargs"]["axis"] == 1

    # Sharp-line quantum lineshape & FWHM interpolation
    hw_g = np.linspace(1.0, 80.0, 200)
    s_g = np.exp(-0.5 * ((hw_g - 40.0) / 3.0) ** 2) * 20.0
    eg, a_sharp = compute_quantum_lineshape(hw_g, s_g, temp_k=4.0, dephasing_gamma_meV=0.2, e_min_meV=-200.0, e_max_meV=60.0, n_e=2000)
    trapz_fn = np.trapezoid if hasattr(np, "trapezoid") else np.trapz
    assert np.isclose(trapz_fn(a_sharp, eg), 1.0, atol=1e-3)

    # Exact FWHM check on analytical Gaussian with sigma=10 -> FWHM = 2*sqrt(2*ln2)*10 = 23.5482 meV
    x_g = np.linspace(-50.0, 50.0, 201)
    y_g = np.exp(-0.5 * (x_g / 10.0) ** 2)
    fwhm = compute_lineshape_fwhm(x_g, y_g)
    assert np.isclose(fwhm, 23.5482, atol=0.05)


def test_committee_uncertainty_and_bulk_cache_key_and_cli_qc(tmp_path):
    """HybridDefectCalculator committee computes finite total_S_std; bulk cache key depends on calculator."""
    at_gs = Atoms("C2", positions=[[0, 0, 0], [0, 0, 1.4]], cell=[6, 6, 6], pbc=True)
    at_es = Atoms("C2", positions=[[0, 0, 0], [0, 0, 1.45]], cell=[6, 6, 6], pbc=True)

    assert _bulk_phonon_cache_key(at_gs, _LinearMockCalc(1.0), (2, 2, 2), 0.01) != _bulk_phonon_cache_key(
        at_gs, _LinearMockCalc(3.0), (2, 2, 2), 0.01
    )

    p_path = tmp_path / "p.xyz"
    at_gs.write(str(p_path))
    cfg = ToolkitConfig(
        pristine_cell_path=str(p_path),
        workspace_dir=str(tmp_path),
        supercell_repeat=(1, 1, 1),
        phonon_supercell_repeat=(1, 1, 1),
        temperatures=[10.0],
        enable_anharmonic=False,
        plot_configuration_coordinate=False,
        export_normal_modes=False,
        spin_multiplicity=1,
        parallel_hessian=False,
    )
    comm_calc = HybridDefectCalculator(
        calc_base=_LinearMockCalc(10.0),
        calc_delta=[_LinearMockCalc(1.0), _LinearMockCalc(6.0)],
    )
    engine = LineshapeEngine(cfg, comm_calc)
    res = engine.calculate_spectral_density_and_lineshapes(at_gs, at_es)
    assert res["total_S_std"] is not None
    assert np.isfinite(res["total_S_std"])
    assert res["total_S_std"] > 0.0

    # cli_qc supports modern bool-gate reports with delta_nep_qc_report_excited_state.json
    qc_ws = tmp_path / "qc_ws"
    qc_ws.mkdir()
    (qc_ws / "delta_nep_qc_report.json").write_text(
        json.dumps({
            "qc_passed": True,
            "test_force_rmse_eV_A": 0.03,
            "thresholds": {"max_test_force_rmse_eV_A": 0.1},
            "gates": {"test_force_rmse": True},
        }),
        encoding="utf-8",
    )
    (qc_ws / "delta_nep_qc_report_excited_state.json").write_text(
        json.dumps({
            "qc_passed": False,
            "test_force_rmse_eV_A": 0.15,
            "thresholds": {"max_test_force_rmse_eV_A": 0.1},
            "gates": {"test_force_rmse": False},
        }),
        encoding="utf-8",
    )
    assert cli_qc(str(qc_ws)) == 1


def test_cpunep_hessian_thread_safety_and_hybrid_xyz_export(tmp_path):
    """CPUNEP evaluation reuses a persistent buffer without concurrent _setup_nepy races; hybrid xyz avoids 0-byte collision."""
    import threading
    import ase.io
    from ase.calculators.singlepoint import SinglePointCalculator

    set_atoms_threads = []
    eval_threads = set()

    class _FakeCPUNEP(_LinearMockCalc):
        def set_atoms(self, atoms):
            set_atoms_threads.append(threading.get_ident())
            self.atoms = atoms
            self.results = {}

        def calculate(self, atoms=None, properties=("energy", "forces"), system_changes=all_changes):
            eval_threads.add(threading.get_ident())
            super().calculate(atoms, properties, system_changes)

    _FakeCPUNEP.__name__ = "CPUNEP"
    _FakeCPUNEP.__module__ = "calorine.calculators.cpunep"

    hyb = HybridDefectCalculator(calc_base=_FakeCPUNEP(2.0), calc_delta=_FakeCPUNEP(1.0))
    assert _contains_real_cpunep(hyb) is True

    at = Atoms("C2", positions=[[0, 0, 0], [0, 0, 1.4]], cell=[6, 6, 6], pbc=True)
    orig_pos = at.positions.copy()
    H_par = compute_core_hessian_columns(at, hyb, np.array([0, 1]), delta=0.01, n_workers=4)
    H_ser = compute_core_hessian_columns(at, hyb, np.array([0, 1]), delta=0.01, n_workers=1)
    assert np.allclose(H_par, H_ser, atol=1e-12)
    assert np.allclose(at.positions, orig_pos)
    assert len(set_atoms_threads) == 0  # HybridDefectCalculator._eval_subcalc avoids set_atoms rebuilds
    assert len(eval_threads) == 1

    set_atoms_threads.clear()
    eval_threads.clear()
    at_v = at.copy()
    at_v.calc = _FakeCPUNEP(2.0)
    pv = ParallelVibrations(at_v, name=str(tmp_path / "pvib"), delta=0.01, n_workers=4)
    pv.run_parallel(show_progress=False)
    assert len(set_atoms_threads) <= 2  # Never rebuilt per displacement (12 disps)
    assert len(eval_threads) == 1

    # _write_hybrid_relaxed_xyz must not leave 0-byte file when atoms.info['energy'] collides with calc.results['energy']
    at_h = at.copy()
    at_h.info["energy"] = -10.0
    at_h.calc = SinglePointCalculator(at_h, energy=-12.5, forces=np.zeros((2, 3)))
    out_xyz = tmp_path / "relaxed_gs_hybrid.xyz"
    _write_hybrid_relaxed_xyz(str(out_xyz), at_h)
    assert out_xyz.stat().st_size > 0
    read_back = ase.io.read(str(out_xyz))
    assert np.isclose(float(read_back.info["hybrid_energy_eV"]), -12.5)
    e_read = float(read_back.info["energy"]) if "energy" in read_back.info else float(read_back.get_potential_energy())
    assert np.isclose(e_read, -10.0)
