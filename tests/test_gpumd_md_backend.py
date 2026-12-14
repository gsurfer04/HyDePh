import os
import stat
import numpy as np
import pytest
from ase import Atoms, units

from hydeph.config import ToolkitConfig
from hydeph.lineshape import (
    _GPUMD_SUM_CAPABILITY_CACHE,
    _parse_gpumd_tracked_xyz,
    _run_gpumd_anharmonic_trajectory,
    _write_gpumd_model_xyz,
    resolve_gpumd_sum_executable,
)


def test_config_anharmonic_md_backend_validation(tmp_path):
    p = tmp_path / "pristine.xyz"
    p.write_text("1\n\nC 0 0 0\n", encoding="utf-8")
    f = tmp_path / "nep.txt"
    f.write_text("nep4 1 C\n", encoding="utf-8")
    for mode in ("auto", "gpumd", "cpu"):
        cfg = ToolkitConfig(
            pristine_cell_path=str(p),
            foundation_potential_path=str(f),
            spin_polarized=False,
            anharmonic_md_backend=mode,
        )
        cfg.validate()
    with pytest.raises(ValueError, match="anharmonic_md_backend"):
        ToolkitConfig(
            pristine_cell_path=str(p),
            foundation_potential_path=str(f),
            spin_polarized=False,
            anharmonic_md_backend="invalid_backend",
        ).validate()


def test_resolve_gpumd_sum_executable_checks_capability(tmp_path):
    _GPUMD_SUM_CAPABILITY_CACHE.clear()
    unpatched = tmp_path / "gpumd_old"
    unpatched.write_bytes(b"ELF_FAKE_GPUMD_NO_SUM")
    unpatched.chmod(unpatched.stat().st_mode | stat.S_IEXEC)

    patched = tmp_path / "gpumd_sum"
    patched.write_bytes(b"ELF_FAKE_GPUMD use the sum of potentials")
    patched.chmod(patched.stat().st_mode | stat.S_IEXEC)

    cfg_old = ToolkitConfig(pristine_cell_path="pristine.xyz", gpumd_executable=str(unpatched))
    assert resolve_gpumd_sum_executable(cfg_old) != str(unpatched)

    cfg_new = ToolkitConfig(pristine_cell_path="pristine.xyz", gpumd_executable=str(patched))
    assert resolve_gpumd_sum_executable(cfg_new) == str(patched)


def test_gpumd_model_xyz_and_tracked_parser_roundtrip(tmp_path):
    atoms = Atoms(
        symbols=["C", "Si", "C"],
        positions=[[0.0, 0.0, 0.0], [1.5, 1.5, 1.5], [3.0, 3.0, 3.0]],
        cell=[10.0, 10.0, 10.0],
        pbc=True,
    )
    tracked_mask = np.array([True, True, False])
    model_path = tmp_path / "model.xyz"
    _write_gpumd_model_xyz(str(model_path), atoms, tracked_mask)
    lines = model_path.read_text(encoding="utf-8").splitlines()
    assert lines[0] == "3"
    assert "Properties=species:S:1:pos:R:3:group:I:1" in lines[1]
    assert lines[2].endswith(" 1")
    assert lines[3].endswith(" 1")
    assert lines[4].endswith(" 0")

    tracked_xyz = tmp_path / "tracked.xyz"
    tracked_xyz.write_text(
        "2\n"
        'Lattice="10 0 0 0 10 0 0 0 10" Properties=species:S:1:pos:R:3:vel:R:3\n'
        "C 0.1 0.0 0.0 0.01 0.0 0.0\n"
        "Si 1.5 1.6 1.5 0.0 0.02 0.0\n"
        "2\n"
        'Lattice="10 0 0 0 10 0 0 0 10" Properties=species:S:1:pos:R:3:vel:R:3\n'
        "C 9.9 0.0 0.0 -0.01 0.0 0.0\n"
        "Si 1.5 1.4 1.5 0.0 -0.02 0.0\n",
        encoding="utf-8",
    )
    pos, vel = _parse_gpumd_tracked_xyz(str(tracked_xyz), n_tracked=2)
    assert pos.shape == (2, 2, 3)
    assert vel.shape == (2, 2, 3)
    assert np.allclose(pos[1, 0], [9.9, 0.0, 0.0])
    assert np.allclose(vel[0, 1], [0.0, 0.02, 0.0])


def test_run_gpumd_anharmonic_trajectory_mic_and_observables(tmp_path, monkeypatch):
    atoms = Atoms(
        symbols=["C", "Si", "C"],
        positions=[[0.0, 0.0, 0.0], [1.5, 1.5, 1.5], [5.0, 5.0, 5.0]],
        cell=[10.0, 10.0, 10.0],
        pbc=True,
    )
    f_core = np.array([[2.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]])
    u_opt = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]])
    r_ref = atoms.get_positions().copy()

    captured_run_in = {}

    class _DummyCompleted:
        returncode = 0
        stdout = ""
        stderr = ""

    def fake_run(cmd, cwd, capture_output, text, check, timeout=None):
        captured_run_in["text"] = (tmp_path / "copied_run.in")
        run_text = open(os.path.join(cwd, "run.in"), encoding="utf-8").read()
        captured_run_in["content"] = run_text
        # Frame 0: atom 0 moved +0.1 A; Frame 1: wrapped to 9.9 A (-0.1 A MIC)
        with open(os.path.join(cwd, "tracked.xyz"), "w", encoding="utf-8") as fh:
            fh.write(
                "1\nheader\n"
                "C 0.1 0.0 0.0 0.05 0.0 0.0\n"
                "1\nheader\n"
                "C 9.9 0.0 0.0 -0.05 0.0 0.0\n"
            )
        with open(os.path.join(cwd, "thermo.out"), "w", encoding="utf-8") as fh:
            fh.write("76.0 0.0 0.0\n78.0 0.0 0.0\n")
        return _DummyCompleted()

    monkeypatch.setattr("hydeph.lineshape.subprocess.run", fake_run)

    du, v_opt, t_eq = _run_gpumd_anharmonic_trajectory(
        gpumd_bin="/fake/gpumd",
        pot_base_path="/fake/nep_base.txt",
        pot_delta_path="/fake/nep_delta.txt",
        at_start=atoms,
        T=77.0,
        dt_fs=1.0,
        n_therm=400,
        n_steps=4,
        u_opt=u_opt,
        f_core=f_core,
        r_ref=r_ref,
        seed=42,
    )
    assert "dump_observer sum 400 400 0 0" in captured_run_in["content"]
    assert "dump_observer sum 4 4 0 0" in captured_run_in["content"]
    assert "dump_xyz 2 tracked.xyz group 0 1 velocity" in captured_run_in["content"]
    # Frame 0: -2.0 * (+0.1) * 1000 = -200 meV; Frame 1: -2.0 * (-0.1) * 1000 = +200 meV
    assert np.allclose(du, [-200.0, 200.0])
    assert np.allclose(v_opt, [0.05 / units.fs, -0.05 / units.fs])
    assert np.isclose(t_eq, 77.0)


def test_run_gpumd_anharmonic_trajectory_emits_layer_com_springs(monkeypatch):
    atoms = Atoms(
        symbols=["B", "N", "B", "N"],
        positions=[
            [0.0, 0.0, 0.0],
            [1.4, 0.0, 0.0],
            [0.0, 0.0, 3.33],
            [1.4, 0.0, 3.33],
        ],
        cell=[10.0, 10.0, 6.66],
        pbc=True,
    )
    f_core = np.zeros((4, 3))
    f_core[0, 0] = 1.0
    u_opt = f_core.copy()
    r_ref = atoms.get_positions().copy()

    captured = {}

    class _DummyCompleted:
        returncode = 0
        stdout = ""
        stderr = ""

    def fake_run(cmd, cwd, capture_output, text, check, timeout=None):
        captured["model"] = open(os.path.join(cwd, "model.xyz"), encoding="utf-8").read()
        captured["run_in"] = open(os.path.join(cwd, "run.in"), encoding="utf-8").read()
        with open(os.path.join(cwd, "tracked.xyz"), "w", encoding="utf-8") as fh:
            fh.write("1\nheader\nB 0.0 0.0 0.0 0.0 0.0 0.0\n")
        with open(os.path.join(cwd, "thermo.out"), "w", encoding="utf-8") as fh:
            fh.write("10.0 0.0 0.0\n")
        return _DummyCompleted()

    monkeypatch.setattr("hydeph.lineshape.subprocess.run", fake_run)

    _run_gpumd_anharmonic_trajectory(
        gpumd_bin="/fake/gpumd",
        pot_base_path="/fake/nep_base.txt",
        pot_delta_path="/fake/nep_delta.txt",
        at_start=atoms,
        T=10.0,
        dt_fs=1.0,
        n_therm=400,
        n_steps=4,
        u_opt=u_opt,
        f_core=f_core,
        r_ref=r_ref,
        seed=7,
        layer_groups=[np.array([0, 1]), np.array([2, 3])],
        layer_com_axes=(0, 1),
    )

    assert "Properties=species:S:1:pos:R:3:group:I:2" in captured["model"]
    assert "add_spring ghost_com 1 0 0 0 0 decouple " in captured["run_in"]
    assert "add_spring ghost_com 1 1 0 0 0 decouple " in captured["run_in"]
    assert " 0 0 0 0 continue 0" in captured["run_in"]
