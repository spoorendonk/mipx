import csv
import os
import stat
import subprocess
import sys
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[2]
COMPARE_SCRIPT = REPO_ROOT / "tests" / "perf" / "run_pdlp_lp_compare.py"
GATE_SCRIPT = REPO_ROOT / "tests" / "perf" / "run_pdlp_lp_regression_gate.py"


def make_executable(path: Path) -> None:
    mode = path.stat().st_mode
    path.chmod(mode | stat.S_IXUSR)


def test_compare_script_includes_cupdlpx_rows(tmp_path: Path) -> None:
    instances_dir = tmp_path / "netlib"
    instances_dir.mkdir()
    (instances_dir / "toy.mps.gz").write_bytes(b"")

    mipx = tmp_path / "fake_mipx.sh"
    mipx.write_text(
        """#!/usr/bin/env bash
cat <<'OUT'
PDLP backend: CPU
Status: Optimal
Objective: -8
Iterations: 34
Work units: 56
Time: 0.02s
OUT
""",
        encoding="utf-8",
    )
    make_executable(mipx)

    cupdlpx = tmp_path / "fake_cupdlpx.sh"
    cupdlpx.write_text(
        """#!/usr/bin/env bash
cat <<'OUT'
Solution Summary
  Status                 : OPTIMAL
  Solve time             : 0.0187 sec
  Iterations             : 600
  Primal objective       : -8
OUT
""",
        encoding="utf-8",
    )
    make_executable(cupdlpx)

    out_csv = tmp_path / "compare.csv"
    cmd = [
        sys.executable,
        str(COMPARE_SCRIPT),
        "--mipx-binary",
        str(mipx),
        "--cupdlpx-binary",
        str(cupdlpx),
        "--instances-dir",
        str(instances_dir),
        "--output",
        str(out_csv),
        "--repeats",
        "1",
        "--threads",
        "1",
        "--time-limit",
        "1",
        "--no-highs",
        "--no-cuopt",
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, env=os.environ.copy())
    assert proc.returncode == 0, proc.stdout + "\n" + proc.stderr

    rows = list(csv.DictReader(out_csv.open(encoding="utf-8")))
    assert {row["solver"] for row in rows} == {"mipx_pdlp_cpu", "mipx_pdlp_gpu", "cupdlpx"}

    cupdlpx_row = next(row for row in rows if row["solver"] == "cupdlpx")
    assert cupdlpx_row["status"] == "optimal"
    assert cupdlpx_row["objective"] == "-8"
    assert cupdlpx_row["iterations"] == "600"
    assert cupdlpx_row["time_seconds"] == "0.018700"

    mipx_row = next(row for row in rows if row["solver"] == "mipx_pdlp_cpu")
    assert mipx_row["backend"] == "cpu"


def test_compare_script_enforces_external_time_limit(tmp_path: Path) -> None:
    instances_dir = tmp_path / "netlib"
    instances_dir.mkdir()
    (instances_dir / "toy.mps.gz").write_bytes(b"")

    sleeper = tmp_path / "fake_timeout_solver.sh"
    sleeper.write_text(
        """#!/usr/bin/env bash
sleep 2
cat <<'OUT'
Status: Optimal
Objective: -8
Iterations: 34
Work units: 56
Time: 2s
OUT
""",
        encoding="utf-8",
    )
    make_executable(sleeper)

    out_csv = tmp_path / "compare_timeout.csv"
    cmd = [
        sys.executable,
        str(COMPARE_SCRIPT),
        "--mipx-binary",
        str(sleeper),
        "--instances-dir",
        str(instances_dir),
        "--output",
        str(out_csv),
        "--repeats",
        "1",
        "--threads",
        "1",
        "--time-limit",
        "0.1",
        "--no-cupdlpx",
        "--no-highs",
        "--no-cuopt",
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, env=os.environ.copy())
    assert proc.returncode == 0, proc.stdout + "\n" + proc.stderr

    rows = list(csv.DictReader(out_csv.open(encoding="utf-8")))
    assert rows
    assert {row["status"] for row in rows} == {"time_limit"}


def test_compare_script_can_skip_mipx_cpu_lane(tmp_path: Path) -> None:
    instances_dir = tmp_path / "netlib"
    instances_dir.mkdir()
    (instances_dir / "toy.mps.gz").write_bytes(b"")

    mipx = tmp_path / "fake_mipx_gpu.sh"
    mipx.write_text(
        """#!/usr/bin/env bash
cat <<'OUT'
PDLP backend: GPU
Status: Optimal
Objective: -8
Iterations: 34
Work units: 56
Time: 0.02s
OUT
""",
        encoding="utf-8",
    )
    make_executable(mipx)

    out_csv = tmp_path / "compare_gpu_only.csv"
    cmd = [
        sys.executable,
        str(COMPARE_SCRIPT),
        "--mipx-binary",
        str(mipx),
        "--instances-dir",
        str(instances_dir),
        "--output",
        str(out_csv),
        "--repeats",
        "1",
        "--threads",
        "1",
        "--time-limit",
        "1",
        "--no-mipx-cpu",
        "--no-cupdlpx",
        "--no-highs",
        "--no-cuopt",
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, env=os.environ.copy())
    assert proc.returncode == 0, proc.stdout + "\n" + proc.stderr

    rows = list(csv.DictReader(out_csv.open(encoding="utf-8")))
    assert len(rows) == 1
    assert rows[0]["solver"] == "mipx_pdlp_gpu"
    assert rows[0]["backend"] == "gpu"


def norm_echo_solver(path: Path) -> None:
    """A fake mipx whose iteration count tells which norm it was asked for."""
    path.write_text(
        """#!/usr/bin/env bash
iters=0
while [[ $# -gt 0 ]]; do
  if [[ "$1" == "--pdlp-opt-norm" ]]; then
    [[ "$2" == "l2" ]] && iters=2
    [[ "$2" == "linf" ]] && iters=8
  fi
  shift
done
cat <<OUT
PDLP backend: CPU
Status: Optimal
Objective: -8
Iterations: ${iters}
Work units: ${iters}
Time: 0.02s
OUT
""",
        encoding="utf-8",
    )
    make_executable(path)


def test_compare_script_runs_each_requested_norm(tmp_path: Path) -> None:
    instances_dir = tmp_path / "netlib"
    instances_dir.mkdir()
    (instances_dir / "toy.mps.gz").write_bytes(b"")
    mipx = tmp_path / "fake_mipx.sh"
    norm_echo_solver(mipx)

    def rows(*extra: str) -> dict[str, str]:
        out_csv = tmp_path / "norms.csv"
        cmd = [sys.executable, str(COMPARE_SCRIPT), "--mipx-binary", str(mipx)]
        cmd += ["--instances-dir", str(instances_dir), "--output", str(out_csv), "--repeats", "1"]
        cmd += ["--no-cupdlpx", "--no-highs", "--no-cuopt", *extra]
        proc = subprocess.run(cmd, capture_output=True, text=True, env=os.environ.copy())
        assert proc.returncode == 0, proc.stdout + "\n" + proc.stderr
        with out_csv.open(encoding="utf-8") as f:
            return {row["solver"]: row["iterations"] for row in csv.DictReader(f)}

    assert rows() == {"mipx_pdlp_cpu": "2", "mipx_pdlp_gpu": "2"}
    assert rows("--mipx-opt-norms", "l2,linf", "--no-mipx-gpu") == {
        "mipx_pdlp_cpu": "2",
        "mipx_pdlp_cpu_linf": "8",
    }


def run_gate(tmp_path: Path, candidate: Path, baseline: Path) -> subprocess.CompletedProcess[str]:
    instances_dir = tmp_path / "netlib"
    instances_dir.mkdir(exist_ok=True)
    (instances_dir / "toy.mps.gz").write_bytes(b"")
    cmd = [sys.executable, str(GATE_SCRIPT), "--candidate-binary", str(candidate)]
    cmd += ["--baseline-binary", str(baseline), "--netlib-dir", str(instances_dir)]
    cmd += ["--tmp-dir", str(tmp_path / "out"), "--repeats", "1", "--min-common-instances", "1"]
    return subprocess.run(cmd, capture_output=True, text=True, env=os.environ.copy())


def test_regression_gate_checks_both_norms(tmp_path: Path) -> None:
    baseline = tmp_path / "baseline.sh"
    norm_echo_solver(baseline)
    proc = run_gate(tmp_path, baseline, baseline)
    assert proc.returncode == 0, proc.stdout + "\n" + proc.stderr
    for name in ("algo_cpu", "algo_cpu_linf", "algo_gpu_forced", "algo_gpu_forced_linf"):
        assert f"=== PDLP gate: {name} (work_units) ===" in proc.stdout

    # A regression under Linf alone fails it.
    candidate = tmp_path / "candidate.sh"
    candidate.write_text(
        baseline.read_text(encoding="utf-8").replace("iters=8", "iters=9"), encoding="utf-8"
    )
    make_executable(candidate)
    proc = run_gate(tmp_path, candidate, baseline)
    assert proc.returncode != 0
    assert "=== PDLP gate: algo_cpu_linf " in proc.stdout
    assert "algo_gpu_forced_linf" not in proc.stdout  # it stopped at the CPU lane
