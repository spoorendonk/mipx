"""Tests for run_thread_smoke.py: what fails a smoke, with a stand-in solver."""

from __future__ import annotations

import csv
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))

import run_thread_smoke as smoke

# Answers by model name and arm; `path` records the parallel mode of each run.
SOLVER = """#!/usr/bin/env python3
import sys
from pathlib import Path

args = sys.argv[1:]
name = Path(args[0]).name.removesuffix(".mps")
on = "--feature" in args
mode = args[args.index("--parallel-mode") + 1]
assert args[args.index("--threads") + 1] == "4"
with open(Path(__file__).with_name("path"), "a") as log:
    log.write(f"{name} {'on' if on else 'off'} {mode}\\n")
status, objective, nodes = "Optimal", 10.0, 5
if name == "wrong" and on and mode == "opportunistic":
    objective = 11.0
if name == "lost" and on:
    status = "Time limit"
if name == "once" and on and mode == "deterministic":
    status = "Time limit"
if name == "toogood" and on:
    status, objective = "Time limit", 9.0
if name == "crash" and on:
    sys.exit(3)
if name == "differs" and on:
    nodes = 6
print(f"Status: {status}\\nObjective: {objective}\\nNodes: {nodes}\\nLP iterations: 7")
"""
MODELS = ("good", "wrong", "lost", "once", "toogood", "crash", "differs")


@pytest.fixture
def data(tmp_path: Path) -> Path:
    solver = tmp_path / "solver"
    solver.write_text(SOLVER)
    solver.chmod(0o755)
    for name in MODELS:
        (tmp_path / f"{name}.mps").touch()
    (tmp_path / "miplib.solu").write_text("".join(f"=opt= {name} 10\n" for name in MODELS))
    return tmp_path


def run(data: Path, *args: str) -> int:
    return smoke.main(
        [
            "--binary",
            str(data / "solver"),
            "--data-dir",
            str(data),
            "--on=--feature",
            "--off=",
            *args,
        ]
    )


def test_pass_runs_both_modes(data: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert run(data, "good", "once", "--jobs", "1") == 0
    assert capsys.readouterr().out.splitlines()[-1] == (
        "PASS: 4 threads, mode both, 2 models, "
        "solved 5/6 runs with --feature and 2/2 with the defaults"
    )
    assert (data / "path").read_text().splitlines()[:4] == [
        "good on deterministic",
        "good off deterministic",
        "good on opportunistic",
        "good on opportunistic",
    ]


@pytest.mark.parametrize(
    ("model", "reason"),
    [
        ("wrong", "opportunistic: wrong"),
        ("toogood", "deterministic: wrong"),
        ("crash", "crash (exit code 3)"),
        ("lost", "in no run with it on"),
    ],
)
def test_failures(data: Path, capsys: pytest.CaptureFixture[str], model: str, reason: str) -> None:
    assert run(data, "good", model) == 1
    assert reason in capsys.readouterr().out


def test_mode_judges_the_mode_where_the_feature_acts(
    data: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert run(data, "once") == 0
    (data / "path").unlink()
    assert run(data, "once", "--mode", "deterministic") == 1
    assert "in no run with it on" in capsys.readouterr().out
    assert sorted((data / "path").read_text().splitlines()) == [
        "once off deterministic",
        "once on deterministic",
    ]
    (data / "path").unlink()
    assert run(data, "once", "--mode", "opportunistic") == 0
    assert sorted((data / "path").read_text().splitlines()) == [
        "once off opportunistic",
        *["once on opportunistic"] * 3,
    ]


def test_hang(
    data: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    (data / "solver").write_text("#!/bin/sh\nexec sleep 30\n")
    monkeypatch.setattr(smoke, "HANG_GRACE", 0.1)
    assert run(data, "good", "--time-limit", "0.1", "--repeats", "1") == 1
    assert "hang" in capsys.readouterr().out


def test_one_thread_only(data: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert run(data, "good", "--one-thread-only") == 0
    assert "PASS: 4 threads, off on several threads, 1 models" in capsys.readouterr().out
    assert run(data, "differs", "--one-thread-only") == 1
    assert "the arms differ" in capsys.readouterr().out
    assert run(data, "lost", "--one-thread-only") == 1


def test_listed_optimum_is_the_reference(data: Path) -> None:
    with smoke.MODELS.open(newline="") as file:
        listed = {row["name"]: float(row["optimum"]) for row in csv.DictReader(file)}
    with smoke.MODELS.with_name("heldout_register.csv").open(newline="") as file:
        register = {row["name"]: row["optimum"] for row in csv.DictReader(file)}
    assert len(listed) >= 20
    assert listed == {name: float(register[name]) for name in listed}
    name = next(iter(listed))
    (data / f"{name}.mps").touch()
    with (data / "miplib.solu").open("a") as solu:  # The list wins over the file.
        solu.write(f"=opt= {name} 10\n")
    solver = (data / "solver").read_text()
    assert run(data, name) == 1  # The stand-in answers 10, a wrong answer here.
    (data / "solver").write_text(solver.replace("10.0", str(listed[name])))
    assert run(data, name) == 0


def test_unknown_model(data: Path) -> None:
    assert run(data, "good", "absent") == 2
