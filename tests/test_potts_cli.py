import shlex
import sys
from pathlib import Path

import numpy as np
import pytest
from peapods import Potts, RandomCluster
from peapods.cli import main

EXAMPLE = Path(__file__).resolve().parents[1] / "examples" / "potts.toml"


@pytest.fixture
def run(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)

    def invoke(flags):
        monkeypatch.setattr(sys, "argv", ["peapods", "potts", *shlex.split(flags)])
        main()

    return invoke


def test_archive_cannot_truncate_a_hard_link_to_resume_file(run, capsys):
    state = Path("state.chk")
    Potts((3, 4), 3, critical=True, seed=9).save(state)
    original = state.read_bytes()
    Path("tail.npz").hardlink_to(state)
    with pytest.raises(SystemExit) as exc:
        run("--resume state.chk --n-sweeps 5 -o tail")
    assert exc.value.code == 2 and "--output" in capsys.readouterr().err
    assert Path("tail.npz").read_bytes() == state.read_bytes() == original


def test_example_with_cli_overrides_matches_python(run, capsys):
    seed = 2**64 - 1
    run(
        f"--config {shlex.quote(str(EXAMPLE))} --algorithm wolff --beta 0.5 "
        f"--seed {seed} --warmup-sweeps 2 --n-sweeps 11"
    )
    text = capsys.readouterr().out
    assert "samples=2" in text and "winding(row,col)" in text

    model = Potts((16, 16), 3, beta=0.5, seed=seed, algorithm="wolff")
    points = [[4, 4], [4, 12], [12, 12], [12, 4]]
    expected = model.sample(
        11, warmup_sweeps=2, measure_interval=5, points=points, annulus=((8, 8), 1, 6)
    )
    with np.load("potts.npz", allow_pickle=False) as data:
        assert data["model"] == "potts" and data["q"] == 3
        assert data["algorithm"] == "wolff" and data["p"] == model.p
        assert data["boundary"] == "periodic" and data["seed"].item() == seed
        assert data["start_steps"] == 0 and data["steps"] == 13
        assert data["n_sweeps"] == 11 and data["warmup_sweeps"] == 2
        assert data["measure_interval"] == 5
        np.testing.assert_array_equal(data["shape"], model.shape)
        np.testing.assert_array_equal(data["points"], points)
        np.testing.assert_array_equal(data["annulus"], [8, 8, 1, 6])
        for key, values in expected.items():
            np.testing.assert_array_equal(data[key], values)
    np.testing.assert_array_equal(Potts.load("potts.chk").colors, model.colors)


def test_fk_resume_from_remainder_with_new_observables(run, capsys):
    run(
        "--model fk --q 0.75 --p 0.4 --shape 5 6 --boundary open "
        "--n-sweeps 5 --measure-interval 3 --checkpoint state.chk"
    )
    run(
        "--model fk --resume state.chk --checkpoint state.chk --n-sweeps 7 "
        "--measure-interval 2 --point 0 1 --point 4 5 --annulus 2 2 1 2 -o tail"
    )
    text = capsys.readouterr().out
    assert "steps=5->12 samples=3" in text and "crossing(row,col)" in text
    with np.load("tail.npz", allow_pickle=False) as data:
        assert "energy" not in data and "magnetization" not in data
        assert data["model"] == "fk" and data["algorithm"] == "sweeny"
        assert data["start_steps"] == 5 and data["steps"] == 12
        model = RandomCluster(
            (5, 6), 0.75, p=0.4, boundary="open", seed=data["seed"].item()
        )
        expected = model.sample(
            7,
            warmup_sweeps=5,
            measure_interval=2,
            points=[(0, 1), (4, 5)],
            annulus=((2, 2), 1, 2),
        )
        for key, values in expected.items():
            np.testing.assert_array_equal(data[key], values)
    np.testing.assert_array_equal(RandomCluster.load("state.chk").bonds, model.bonds)


def test_real_q_toml_and_coupling_override(run):
    Path("fk.toml").write_text(
        '[model]\nmodel = "fk"\nq = 1.5\nshape = [3, 4]\ncritical = true\n'
        '[sampling]\nn_sweeps = 8\n[output]\noutput = "result.npz"\n'
    )
    run("--config fk.toml --p 0")
    with np.load("result.npz", allow_pickle=False) as data:
        assert data["algorithm"] == "cm" and data["q"] == 1.5
        assert np.all(data["n_clusters"] == 12)
        assert not data["span"].any()


@pytest.mark.parametrize(
    "args, message",
    [
        ("--model fk --shape 4 4 --q 1.5 --beta 0.1", "--beta"),
        ("--model fk --shape 4 4 --q 0.5 --critical", "q >= 1"),
        ("--shape 4 4 --q 3 --p 0.4 --critical", "not allowed"),
        ("--resume state.chk --seed 0", "--resume"),
        ("--checkpoint samples.npz -o samples", "--output"),
    ],
)
def test_invalid_combinations_report_errors_without_writing(run, capsys, args, message):
    with pytest.raises(SystemExit) as exc:
        run(f"--n-sweeps 10 {args}")
    assert exc.value.code == 2
    assert message in capsys.readouterr().err
    assert not list(Path.cwd().iterdir())


def test_config_typo_is_not_silently_ignored(run, capsys):
    Path("bad.toml").write_text("[sampling]\nmeasurement_interval = 5\n")
    with pytest.raises(SystemExit):
        run("--config bad.toml --n-sweeps 10")
    assert "measurement_interval" in capsys.readouterr().err
