"""Tests for Delta-SCF spec resolution, in-gap level diagram, and state continuity checks."""

import json
import pytest
from ase import Atoms

from hydeph.config import ToolkitConfig
from hydeph.qe_runner import (
    resolve_delta_scf_spec,
    parse_qe_band_gap,
    QERunner,
)


def test_resolve_delta_scf_spec_strict_upf_valence(tmp_path):
    """Verify that resolve_delta_scf_spec raises ValueError when UPF is missing or lacks z_valence."""
    atoms = Atoms("Si2", positions=[[0, 0, 0], [1.35, 1.35, 1.35]], cell=[5.43, 5.43, 5.43], pbc=True)
    cfg = ToolkitConfig(
        pristine_cell_path="dummy.xyz",
        foundation_potential_path="dummy.txt",
        workspace_dir=str(tmp_path),
        pseudopotentials={"Si": "Si_missing.upf"},
    )
    # Missing UPF file on disk
    with pytest.raises((ValueError, FileNotFoundError)):
        resolve_delta_scf_spec(atoms, cfg, workspace_dir=str(tmp_path))

    # UPF file exists but has no z_valence
    bad_upf = tmp_path / "Si_bad.upf"
    bad_upf.write_text("<UPF version=\"2.0.1\">\n</UPF>\n", encoding="utf-8")
    cfg.pseudopotentials = {"Si": str(bad_upf)}
    with pytest.raises(ValueError, match="Could not parse valence electron count"):
        resolve_delta_scf_spec(atoms, cfg, workspace_dir=str(tmp_path))


def test_resolve_delta_scf_spec_valid(tmp_path):
    """Verify that resolve_delta_scf_spec writes delta_scf_spec.json and constructs exact occupations."""
    atoms = Atoms("C2", positions=[[0, 0, 0], [1.5, 1.5, 1.5]], cell=[5, 5, 5], pbc=True)
    upf = tmp_path / "C.upf"
    upf.write_text('<PP_HEADER\nz_valence="4.000000000000000E+00"\n/>\n', encoding="utf-8")

    cfg = ToolkitConfig(
        pristine_cell_path="dummy.xyz",
        foundation_potential_path="dummy.txt",
        workspace_dir=str(tmp_path),
        pseudopotentials={"C": str(upf)},
        tot_charge=0.0,
        spin_polarized=True,
        spin_multiplicity=1,  # singlet
        delta_scf_homo_band=4,
        delta_scf_lumo_band=5,
        delta_scf_spin_channel=2,
        delta_scf_lumo_degeneracy=2,
    )

    spec = resolve_delta_scf_spec(atoms, cfg, workspace_dir=str(tmp_path))
    assert spec["nelec"] == 8
    assert spec["tot_magnetization"] == 0
    assert spec["spin_channel"] == 2
    assert spec["homo_band"] == 4
    assert spec["lumo_band"] == 5
    assert spec["lumo_degeneracy"] == 2
    assert spec["occupations_down"][3] == 0.0  # promoted hole
    assert spec["occupations_down"][4] == 0.5  # degenerate fraction 1/2
    assert spec["occupations_down"][5] == 0.5

    spec_file = tmp_path / "delta_scf_spec.json"
    assert spec_file.is_file()
    with open(spec_file, "r", encoding="utf-8") as f:
        loaded = json.load(f)
    assert loaded["nelec"] == 8


def test_parse_qe_band_gap_level_diagram(tmp_path):
    """Verify that parse_qe_band_gap produces an in-gap level diagram."""
    pw_out = tmp_path / "pw.out"
    sample_text = """
     number of electrons       =        8.00 (up:   4.00, down:   4.00)
     total magnetization       =        0.00 Bohr mag/cell

 ------ SPIN UP ------------
          k =   0.0000 0.0000 0.0000 (   100 PWs)   bands (ev):
   -15.2000 -10.5000  -5.2000  -1.2000   3.5000   4.2000   5.1000   6.0000

 ------ SPIN DOWN ----------
          k =   0.0000 0.0000 0.0000 (   100 PWs)   bands (ev):
   -15.2000 -10.5000  -5.2000  -1.4000   1.8000   1.8020   5.1000   6.0000

     the spin up/dw Fermi energies are    -0.5000   -0.6000 ev
"""
    pw_out.write_text(sample_text, encoding="utf-8")

    res = parse_qe_band_gap(str(pw_out))
    assert res is not None
    assert "level_diagram" in res
    assert "Band" in res["level_diagram"]
    assert "Candidate Optical Transitions:" in res["level_diagram"]
    assert res["homo_band"] == 4
    assert res["lumo_band"] == 5
    assert res["spin_channel"] == 2  # down channel has smaller gap (3.2 eV vs 4.7 eV)
    assert res["lumo_degeneracy"] == 2  # 1.8000 and 1.8020 within 5 meV


def test_es_continuity_outlier_detection(tmp_path, monkeypatch):
    """Verify that label_excited_state_frames flags state-crossing outliers."""
    atoms = Atoms("C2", positions=[[0, 0, 0], [1.5, 1.5, 1.5]], cell=[5, 5, 5], pbc=True)
    upf = tmp_path / "C.upf"
    upf.write_text('<PP_HEADER\nz_valence="4.000000000000000E+00"\n/>\n', encoding="utf-8")

    cfg = ToolkitConfig(
        pristine_cell_path="dummy.xyz",
        foundation_potential_path="dummy.txt",
        workspace_dir=str(tmp_path),
        pseudopotentials={"C": str(upf)},
        tot_charge=0.0,
        spin_polarized=False,
    )
    runner = QERunner(cfg)

    # Mock label_single_frame to return synthetic energies
    energies_es = [-18.0, -18.1, -22.0, -18.05]  # frame 2 has inverted/anomalous energy
    call_idx = 0

    def mock_label_single_frame(atoms, calc_dir, retry=False, occupations_mode=None, constrained_occupations=None, worker_idx=0):
        nonlocal call_idx
        at = atoms.copy()
        at.info["energy"] = energies_es[call_idx % len(energies_es)]
        at.arrays["forces"] = np.zeros((len(atoms), 3))
        call_idx += 1
        return at

    import numpy as np
    monkeypatch.setattr(runner, "label_single_frame", mock_label_single_frame)

    # Create 4 candidate frames with ground state energies of -20.0 eV
    # Normal delta_e_vert = +2.0 eV. Frame 2: -22.0 - (-20.0) = -2.0 eV (sign reversal!)
    frames = []
    for i in range(4):
        f = atoms.copy()
        f.info = {
            "candidate_index": i,
            "frame_id": f"fc_{i:02d}",
            "sample_type": "franck_condon",
            "energy": -20.0,
        }
        frames.append(f)

    # Pass pre-set constrained occupations to bypass DFT gs lookup
    labeled = runner.label_excited_state_frames(
        frames=frames,
        at_gs=atoms,
        constrained_occupations=([1.0]*4, [1.0]*4),
        n_workers=1,
    )
    assert len(labeled) == 4
    assert labeled[0].info["delta_e_vert_eV"] == pytest.approx(2.0)
    assert labeled[2].info["delta_e_vert_eV"] == pytest.approx(-2.0)
    assert labeled[2].info.get("delta_scf_state_crossing_outlier") is True
    assert labeled[0].info.get("delta_scf_state_crossing_outlier") is None


def test_attach_gap_info_skips_multiline_diagram_for_extxyz_roundtrip(tmp_path):
    """Verify QERunner omits multiline level_diagram and band arrays from atoms.info so extxyz round-trips."""
    import ase.io
    from hydeph.qe.io import write_qe_input

    atoms = Atoms("C2", positions=[[0.0, 0.0, 0.0], [1.5, 1.5, 1.5]], cell=[5.0, 5.0, 5.0], pbc=True)
    upf = tmp_path / "C.upf"
    upf.write_text('<PP_HEADER\nz_valence="4.000000000000000E+00"\n/>\n', encoding="utf-8")

    cfg = ToolkitConfig(
        pristine_cell_path="dummy.xyz",
        foundation_potential_path="dummy.txt",
        workspace_dir=str(tmp_path),
        pseudopotentials={"C": str(upf)},
        tot_charge=0.0,
        spin_polarized=True,
        spin_multiplicity=3,
    )
    runner = QERunner(cfg)
    calc_dir = tmp_path / "calc"
    calc_dir.mkdir()
    write_qe_input(atoms, str(calc_dir / "pw.in"), cfg, tot_magnetization=2)

    (calc_dir / "pw.out").write_text(
        """
     number of electrons       =        8.00 (up:   5.00, down:   3.00)
     total magnetization       =        2.00 Bohr mag/cell

 ------ SPIN UP ------------
          k =   0.0000 0.0000 0.0000 (   100 PWs)   bands (ev):
   -15.2000 -10.5000  -5.2000  -2.0000  -1.2000   3.5000   4.2000   5.1000

 ------ SPIN DOWN ----------
          k =   0.0000 0.0000 0.0000 (   100 PWs)   bands (ev):
   -15.2000 -10.5000  -5.2000   1.8000   2.5000   3.9000   4.5000   5.2000

     the spin up/dw Fermi energies are    -0.5000   -0.6000 ev
!    total energy              =     -20.00000000 Ry

     Forces acting on atoms (cartesian axes, Ry/au):
     atom    1 type  1   force =     0.00000000     0.00000000     0.00000000
     atom    2 type  1   force =     0.00000000     0.00000000     0.00000000

     JOB DONE.
""",
        encoding="utf-8",
    )

    at_lab = runner.label_single_frame(atoms, str(calc_dir))
    assert "dft_gap_eV" in at_lab.info
    assert "dft_level_diagram" not in at_lab.info
    assert "dft_u_bands" not in at_lab.info
    assert "dft_d_bands" not in at_lab.info

    xyz_path = tmp_path / "labeled.xyz"
    ase.io.write(str(xyz_path), [at_lab], format="extxyz")
    reloaded = ase.io.read(str(xyz_path), index=":")
    assert len(reloaded) == 1
    assert reloaded[0].info["dft_gap_eV"] == pytest.approx(at_lab.info["dft_gap_eV"])


def test_parse_qe_band_gap_prefers_ingap_minority_lumo_over_cbm(tmp_path):
    """When majority spin LUMO sits at host CBM while minority spin LUMO is an in-gap defect orbital, select minority spin."""
    pw_out = tmp_path / "pw_vv0.out"
    pw_out.write_text(
        """
     number of electrons       =       10.00 (up:   6.00, down:   4.00)
     total magnetization       =        2.00 Bohr mag/cell

 ------ SPIN UP ------------
          k =   0.0000 0.0000 0.0000 (   100 PWs)   bands (ev):
    2.0000   4.0000   6.0000   8.5000   9.9469   9.9480  11.5431  12.7000

 ------ SPIN DOWN ----------
          k =   0.0000 0.0000 0.0000 (   100 PWs)   bands (ev):
    2.0000   4.0000   6.0000   9.2458  11.0803  11.0820  11.5560  12.7000

     the spin up/dw Fermi energies are    10.4000   10.2000 ev
""",
        encoding="utf-8",
    )

    res = parse_qe_band_gap(str(pw_out))
    assert res is not None
    assert res["spin"] == "down"
    assert res["spin_channel"] == 2
    assert res["homo_band"] == 4
    assert res["lumo_band"] == 5
    assert res["gap_eV"] == pytest.approx(1.8345, abs=1e-3)


def test_extract_and_attach_adiabatic_energetics_reads_calculator_energies(tmp_path):
    """Verify XYZ frames whose energies live on SinglePointCalculator (not .info['energy']) recover ZPL and relaxation."""
    import ase.io
    from ase.calculators.singlepoint import SinglePointCalculator
    from hydeph.qe_runner import extract_and_attach_adiabatic_energetics

    def make_frame(sample_type, lam, energy):
        fr = Atoms("SiC", positions=[[0, 0, 0], [1.5, 0, 0]], cell=[6, 6, 6], pbc=True)
        fr.info = {"sample_type": sample_type, "lambda": lam}
        fr.calc = SinglePointCalculator(fr, energy=energy)
        return fr

    gs_0 = make_frame("franck_condon", 0.0, -100.0)
    gs_1 = make_frame("franck_condon", 1.0, -99.8)
    es_0 = make_frame("franck_condon", 0.0, -98.5)
    es_1 = make_frame("franck_condon", 1.0, -98.8)

    xyz_gs = tmp_path / "labeled_gs.xyz"
    xyz_es = tmp_path / "labeled_es.xyz"
    ase.io.write(str(xyz_gs), [gs_0, gs_1], format="extxyz")
    ase.io.write(str(xyz_es), [es_0, es_1], format="extxyz")

    reloaded_gs = ase.io.read(str(xyz_gs), index=":")
    reloaded_es = ase.io.read(str(xyz_es), index=":")
    assert "energy" not in reloaded_gs[0].info

    at_gs = Atoms("SiC", positions=[[0, 0, 0], [1.5, 0, 0]], cell=[6, 6, 6], pbc=True)
    at_es = Atoms("SiC", positions=[[0, 0, 0], [1.6, 0, 0]], cell=[6, 6, 6], pbc=True)
    res = extract_and_attach_adiabatic_energetics(reloaded_gs, reloaded_es, at_gs=at_gs, at_es=at_es)
    assert res["e_zpl_exact_eV"] == pytest.approx(1.2)
    assert res["erel_gs_eV"] == pytest.approx(0.2)
    assert res["erel_es_eV"] == pytest.approx(0.3)
    assert at_gs.info["e_zpl_exact_eV"] == pytest.approx(1.2)


def test_resolve_delta_scf_spec_doublet_without_gs_output(tmp_path):
    """Verify doublet systems without GS pw.out use n_dw (not n_up) when defaulting to spin-down."""
    from hydeph.qe_runner import build_delta_scf_occupations

    atoms = Atoms("NC", positions=[[0, 0, 0], [1.4, 0, 0]], cell=[6, 6, 6], pbc=True)
    n_upf = tmp_path / "N.upf"
    c_upf = tmp_path / "C.upf"
    n_upf.write_text('<PP_HEADER z_valence="5.0" />\n', encoding="utf-8")
    c_upf.write_text('<PP_HEADER z_valence="4.0" />\n', encoding="utf-8")

    cfg = ToolkitConfig(
        pristine_cell_path="dummy.xyz",
        foundation_potential_path="dummy.txt",
        workspace_dir=str(tmp_path),
        pseudopotentials={"N": str(n_upf), "C": str(c_upf)},
        tot_charge=0.0,
        spin_polarized=True,
        spin_multiplicity=2,  # nelec=9 -> n_up=5, n_dw=4
    )

    spec = resolve_delta_scf_spec(atoms, cfg, workspace_dir=str(tmp_path))
    assert spec["nelec"] == 9
    assert spec["tot_magnetization"] == 1
    assert spec["spin_channel"] == 2
    assert spec["homo_band"] == 4
    assert spec["lumo_band"] == 5
    assert sum(spec["occupations_up"]) == pytest.approx(5.0)
    assert sum(spec["occupations_down"]) == pytest.approx(4.0)
    assert all(0.0 <= x <= 1.0 for x in spec["occupations_up"] + spec["occupations_down"])

    with pytest.raises(ValueError, match="Cannot promote from HOMO band 5 in spin channel 2"):
        build_delta_scf_occupations(
            nelec=9, tot_magnetization=1, nbnd=10, homo_band=5, lumo_band=6, spin_channel=2
        )


def test_parse_qe_band_gap_doublet_c2cb_like_prefers_spin_up(tmp_path):
    """When spin-up transition (5->6) has much smaller gap than spin-down (4->5), select spin-up."""
    pw_out = tmp_path / "pw_doublet.out"
    pw_out.write_text(
        """
     number of electrons       =        9.00 (up:   5.00, down:   4.00)
     total magnetization       =        1.00 Bohr mag/cell

 ------ SPIN UP ------------
          k =   0.0000 0.0000 0.0000 (   100 PWs)   bands (ev):
    1.0000   2.0000   3.0000   4.4255   7.6372   8.7500   8.9305   9.1000

 ------ SPIN DOWN ----------
          k =   0.0000 0.0000 0.0000 (   100 PWs)   bands (ev):
    1.0000   2.0000   3.0000   4.5171   8.4161   8.8693   8.9409   9.1000

     highest occupied, lowest unoccupied level (ev):     7.6372    8.4161
""",
        encoding="utf-8",
    )

    res = parse_qe_band_gap(str(pw_out))
    assert res is not None
    assert res["spin_channel"] == 1
    assert res["homo_band"] == 5
    assert res["lumo_band"] == 6
    assert res["gap_eV"] == pytest.approx(1.1128, abs=1e-3)


def test_parse_qe_band_gap_degenerate_gs_selects_sub_homo_optical_transition(tmp_path):
    """For degenerate-GS defects (e.g. SiV- 2E_g), prefer sub-HOMO e_u->e_g over intra-JT or CBM promotion."""
    pw_out = tmp_path / "pw_siv.out"
    pw_out.write_text(
        """
     number of electrons       =       31.00 (up:  16.00, down:  15.00)
     total magnetization       =        1.00 Bohr mag/cell

 ------ SPIN UP ------------
          k =   0.0000 0.0000 0.0000 (   100 PWs)   bands (ev):
    5.000 6.000 7.000 8.000 9.000 10.000 11.810 11.850
   11.910 12.616 12.638 12.833 12.853 13.105 14.045 14.143
   17.350 17.351

 ------ SPIN DOWN ----------
          k =   0.0000 0.0000 0.0000 (   100 PWs)   bands (ev):
    5.002 6.003 7.005 8.004 9.005 10.006 11.814 11.857
   11.917 12.750 12.820 12.884 12.889 13.109 14.318 14.355
   17.353 17.356

     the spin up/dw Fermi energies are    15.1000   14.3370 ev
""",
        encoding="utf-8",
    )

    res = parse_qe_band_gap(str(pw_out))
    assert res is not None
    # Spin DOWN bands 10-11 (12.750, 12.820 eV) are spin-split vs UP (12.616, 12.638 eV),
    # while bands 15-16 (14.318->14.355 eV) are an intra-manifold 0.037 eV JT doublet.
    assert res["spin_channel"] == 2
    assert res["homo_band"] == 11
    assert res["lumo_band"] == 16
    assert res["sub_homo_excitation"] is True
    assert res["gap_eV"] == pytest.approx(14.355 - 12.820, abs=1e-3)


def test_resolve_delta_scf_spec_and_es_metadata_sub_homo_degeneracy(tmp_path):
    """Verify resolve_delta_scf_spec and _populate_es_frame_metadata use resolved sub-HOMO bands and degeneracies."""
    atoms = Atoms("C4", positions=[[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]], cell=[6, 6, 6], pbc=True)
    upf = tmp_path / "C.upf"
    upf.write_text('<PP_HEADER\nz_valence="4.0"\n/>\n', encoding="utf-8")

    gs_out = tmp_path / "pw_gs.out"
    gs_out.write_text(
        """
     number of electrons       =       17.00 (up:   9.00, down:   8.00)
     total magnetization       =        1.00 Bohr mag/cell

 ------ SPIN UP ------------
          k =   0.0000 0.0000 0.0000 (   100 PWs)   bands (ev):
    1.000 2.000 3.000 4.000 10.000 10.001 12.000 14.000
   14.100 17.500

 ------ SPIN DOWN ----------
          k =   0.0000 0.0000 0.0000 (   100 PWs)   bands (ev):
    1.001 2.001 3.002 4.002 10.200 10.201 12.010 14.300
   14.340 17.502

     the spin up/dw Fermi energies are    15.0000   14.3200 ev
""",
        encoding="utf-8",
    )

    cfg = ToolkitConfig(
        pristine_cell_path="dummy.xyz",
        foundation_potential_path="dummy.txt",
        workspace_dir=str(tmp_path),
        pseudopotentials={"C": str(upf)},
        tot_charge=-1.0,
        spin_polarized=True,
        spin_multiplicity=2,
        delta_scf_spin_channel=2,
        delta_scf_homo_band=6,
        delta_scf_lumo_band=9,
    )
    spec = resolve_delta_scf_spec(atoms, cfg, gs_pw_out_path=str(gs_out), workspace_dir=str(tmp_path))
    # Band 6 is degenerate with band 5 (10.200, 10.201 eV), whereas band 8 (HOMO=14.300) was non-degenerate
    assert spec["homo_band"] == 6
    assert spec["lumo_band"] == 9
    assert spec["homo_degeneracy"] == 2
    assert spec["detected_homo_degeneracy"] == 2
    assert spec["sub_homo_excitation"] is True
    assert spec["occupations_down"][4] == pytest.approx(0.5)
    assert spec["occupations_down"][5] == pytest.approx(0.5)
    assert spec["occupations_down"][7] == pytest.approx(1.0)
    assert spec["occupations_down"][8] == pytest.approx(1.0)

    # Verify ES metadata parser uses configured sub-HOMO bands for hole_electron_gap_eV
    es_dir = tmp_path / "dft_calculations_es" / "frame_es_000_fc_00"
    es_dir.mkdir(parents=True)
    (es_dir / "pw.out").write_text(gs_out.read_text(encoding="utf-8"), encoding="utf-8")
    runner = QERunner(cfg)
    at_lab = atoms.copy()
    at_lab.info["energy"] = -98.0
    runner._populate_es_frame_metadata(at_lab, atoms.copy(), str(es_dir))
    assert at_lab.info["hole_electron_gap_eV"] == pytest.approx(14.340 - 10.201, abs=1e-3)


def test_ground_state_jahn_teller_auto_retry_on_scf_failure(tmp_path, monkeypatch):
    """Verify relax_ground_state applies JT perturbation + Gaussian smearing retry on fixed-occ SCF failure."""
    from hydeph.defect_builder import DefectBuilder

    atoms = Atoms(
        "C6Si",
        positions=[
            [5.0, 5.0, 5.0],
            [6.9, 5.0, 5.0],
            [3.1, 5.0, 5.0],
            [5.0, 6.9, 5.0],
            [5.0, 3.1, 5.0],
            [5.0, 5.0, 6.9],
            [5.0, 5.0, 5.0],
        ],
        cell=[10.0, 10.0, 10.0],
        pbc=True,
    )
    atoms.info["defect_center"] = [5.0, 5.0, 5.0]
    upf = tmp_path / "C.upf"
    upf.write_text('<PP_HEADER\nz_valence="4.0"\n/>\n', encoding="utf-8")

    cfg = ToolkitConfig(
        pristine_cell_path="dummy.xyz",
        foundation_potential_path="dummy.txt",
        workspace_dir=str(tmp_path),
        pseudopotentials={"C": str(upf), "Si": str(upf)},
        spin_polarized=True,
        spin_multiplicity=2,
        ground_state_jahn_teller_distortion="auto",
        allow_fallbacks=False,
    )

    calls = []

    class FakeQERunner:
        def run_relaxation(self, at, calc_dir, tot_magnetization=None, nspin=None, force_rerun=False, **kwargs):
            calls.append({"positions": at.positions.copy(), "kwargs": dict(kwargs)})
            if len(calls) == 1:
                import os
                os.makedirs(calc_dir, exist_ok=True)
                with open(os.path.join(calc_dir, "pw.out"), "w", encoding="utf-8") as f:
                    f.write("     convergence NOT achieved after 100 iterations: stopping\n")
                raise RuntimeError("QE relaxation failed")
            res = at.copy()
            res.info["energy"] = -100.0
            return res

    db = DefectBuilder(cfg, calc_qe=FakeQERunner())
    out = db.relax_ground_state(atoms)
    assert len(calls) == 2
    assert calls[0]["kwargs"].get("occupations_mode") is None
    assert calls[1]["kwargs"].get("occupations_mode") == "smearing"
    assert calls[1]["kwargs"].get("degauss") == pytest.approx(0.002)
    # JT perturbation changed initial geometry on retry
    import numpy as np
    assert np.max(np.abs(calls[1]["positions"] - calls[0]["positions"])) > 0.01
    assert out.info["gs_source"] == "dft"


def test_prepare_relaxations_slurm_step1b_sub_homo_sync(tmp_path):
    """Verify SLURM step 1b updates ES Delta-SCF occupations with sub-HOMO optical transition matching parse_qe_band_gap."""
    import re
    import subprocess
    import sys

    atoms = Atoms("C4", positions=[[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]], cell=[6, 6, 6], pbc=True)
    upf = tmp_path / "C.upf"
    upf.write_text('<PP_HEADER\nz_valence="4.0"\n/>\n', encoding="utf-8")

    cfg = ToolkitConfig(
        pristine_cell_path="dummy.xyz",
        foundation_potential_path="dummy.txt",
        workspace_dir=str(tmp_path),
        pseudopotentials={"C": str(upf)},
        tot_charge=-1.0,
        spin_polarized=True,
        spin_multiplicity=2,
        hpc_scheduler="slurm",
        slurm_modules=["dummy_mod"],
    )
    runner = QERunner(cfg)
    runner.prepare_relaxation_inputs(atoms, calc_dir_base=str(tmp_path), write_slurm_scripts=True)
    slurm_txt = (tmp_path / "submit_relaxations_pure_qe.slurm").read_text(encoding="utf-8")
    m = re.search(r"python3 - \"\$WORKSPACE_DIR\" <<'PYEOF_ES'\n(.*?)\nPYEOF_ES", slurm_txt, re.DOTALL)
    assert m is not None

    gs_out = tmp_path / "qe_gs_relax" / "pw.out"
    gs_out.write_text(
        """
     number of electrons       =       31.00 (up:  16.00, down:  15.00)
     total magnetization       =        1.00 Bohr mag/cell

 ------ SPIN UP ------------
          k =   0.0000 0.0000 0.0000 (   100 PWs)   bands (ev):
    5.000 6.000 7.000 8.000 9.000 10.000 11.810 11.850
   11.910 12.616 12.638 12.833 12.853 13.105 14.045 14.143
   17.350 17.351

 ------ SPIN DOWN ----------
          k =   0.0000 0.0000 0.0000 (   100 PWs)   bands (ev):
    5.002 6.003 7.005 8.004 9.005 10.006 11.814 11.857
   11.917 12.750 12.820 12.884 12.889 13.109 14.318 14.355
   17.353 17.356

     the spin up/dw Fermi energies are    15.1000   14.3370 ev
ATOMIC_POSITIONS (angstrom)
  C  0.0  0.0  0.0
  C  1.0  0.0  0.0
  C  0.0  1.0  0.0
  C  0.0  0.0  1.0
""",
        encoding="utf-8",
    )

    step1b_py = tmp_path / "run_1b.py"
    step1b_py.write_text(m.group(1), encoding="utf-8")
    proc = subprocess.run([sys.executable, str(step1b_py), str(tmp_path)], capture_output=True, text=True)
    assert proc.returncode == 0, proc.stderr

    spec = json.loads((tmp_path / "delta_scf_spec.json").read_text(encoding="utf-8"))
    assert spec["spin_channel"] == 2
    assert spec["homo_band"] == 11
    assert spec["lumo_band"] == 16


def test_write_qe_input_from_input_retry_uses_conservative_mixing(tmp_path):
    """Verify retry=True on >100-atom from_input Delta-SCF lowers mixing_beta, adds local-TF, and keeps >=200 steps."""
    from hydeph.qe.io import write_qe_input, build_delta_scf_occupations

    atoms = Atoms("C2" * 54, positions=[[i * 1.4, 0, 0] for i in range(108)], cell=[20, 20, 20], pbc=True)
    upf = tmp_path / "C.upf"
    upf.write_text('<PP_HEADER\nz_valence="4.0"\n/>\n', encoding="utf-8")

    cfg = ToolkitConfig(
        pristine_cell_path="dummy.xyz",
        foundation_potential_path="dummy.txt",
        workspace_dir=str(tmp_path),
        pseudopotentials={"C": str(upf)},
        spin_polarized=False,
        spin_multiplicity=1,
        ecutwfc=50.0,
        ecutrho=200.0,
    )
    occ_up, occ_dw = build_delta_scf_occupations(
        nelec=432, tot_magnetization=0, nbnd=224, homo_band=216, lumo_band=217, spin_channel=1
    )
    pw_retry = tmp_path / "pw_retry.in"
    write_qe_input(atoms, str(pw_retry), cfg, retry=True, constrained_occupations=(occ_up, occ_dw))
    txt = pw_retry.read_text(encoding="utf-8")
    assert "mixing_beta = 0.08" in txt
    assert "mixing_ndim = 12" in txt
    assert "mixing_mode = 'local-TF'" in txt
    assert "electron_maxstep = 200" in txt


def test_parse_qe_band_gap_gs_jt_selects_super_lumo_crystal_field_transition(tmp_path):
    """For 3d^1 V4+-like doublet (JT-split 2E GS), promote over empty JT partner into upper 3d manifold."""
    pw_out = tmp_path / "pw_v4plus.out"
    pw_out.write_text(
        """
     number of electrons       =       19.00 (up:  10.00, down:   9.00)
     total magnetization       =        1.00 Bohr mag/cell

 ------ SPIN UP ------------
          k =   0.0000 0.0000 0.0000 (   100 PWs)   bands (ev):
    5.000 6.000 7.000 8.000 9.000 9.250 9.415 9.425
    9.426 10.686 10.870 11.990 11.999 12.090 12.418 12.440

 ------ SPIN DOWN ----------
          k =   0.0000 0.0000 0.0000 (   100 PWs)   bands (ev):
    5.001 6.002 7.003 8.001 9.004 9.255 9.421 9.426
    9.427 11.369 12.108 12.168 12.212 12.214 12.419 12.441

     the spin up/dw Fermi energies are    10.7770    9.4270 ev
""",
        encoding="utf-8",
    )

    res = parse_qe_band_gap(str(pw_out))
    assert res is not None
    # Spin UP bands 10-11 (10.686, 10.870 eV) are an intra-manifold 0.184 eV GS JT doublet;
    # band 12 (11.990 eV vs DOWN 12.168 eV) is the lowest spin-split upper 3d level.
    assert res["spin_channel"] == 1
    assert res["homo_band"] == 10
    assert res["lumo_band"] == 12
    assert res["gap_eV"] == pytest.approx(11.990 - 10.686, abs=1e-3)




