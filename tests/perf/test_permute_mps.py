"""permute_mps.py writes the same model in another row and column order (#778)."""

from __future__ import annotations

from collections import Counter
from pathlib import Path

import mipx
import permute_mps
import pytest

DATA = Path(__file__).resolve().parents[1] / "data"

# Every section the permutation keeps by name, two integer blocks, a free row
# after the objective, a ranged row, a maximization, and a comment and a blank
# line, which the copy drops.
MODEL = """\
NAME          PERMTEST
OBJSENSE
    MAX
ROWS
 N  PROFIT
 L  CAP
 G  MIN1
 E  BAL
 L  R4
 N  FREE
COLUMNS
    MARKER    'MARKER'                 'INTORG'
    X1        PROFIT    5              CAP       3
    X1        MIN1      1              FREE      1
    X2        PROFIT    4              CAP       2
    X2        BAL       1
    MARKER    'MARKER'                 'INTEND'
    Y1        PROFIT    1              CAP       1
    Y1        BAL       -1             R4        1
* a comment inside COLUMNS

    MARKER2   'MARKER'                 'INTORG'
    X3        PROFIT    3              CAP       4
    X3        R4        1
    X4        PROFIT    1              CAP       1
    X5        PROFIT    1              CAP       1
    MARKER2   'MARKER'                 'INTEND'
    Y2        PROFIT    2              MIN1      1
    Y2        R4        2
RHS
    RHS       CAP       10             MIN1      1
    RHS       BAL       0              R4        6
    RHS       PROFIT    -7
RANGES
    RNG       R4        4
BOUNDS
 UP BND       X1        3
 UP BND       X2        2
 UP BND       Y1        2.5
 BV BND       X3
 PL BND       X5
 LO BND       Y2        0.5
 UP BND       Y2        1.5
ENDATA
"""

SEEDS = range(1, 6)


def canonical(lines: list[str]) -> dict[str, object]:
    """The model as sets keyed by name: what a permutation must not change."""
    rows: list[tuple[str, str]] = []
    cols: dict[str, tuple[bool, Counter[tuple[str, str]]]] = {}
    other: Counter[tuple[str, str]] = Counter()
    section = ""
    integer = False
    for line in lines:
        if not line.strip() or line.startswith("*"):
            continue
        if not line[0].isspace():
            section = line.split()[0]
            other[(section, " ".join(line.split()))] += 1
            continue
        t = line.split()
        if section == "ROWS":
            rows.append((t[0], t[1]))
        elif section == "COLUMNS" and t[1] == "'MARKER'":
            integer = t[2] == "'INTORG'"
        elif section == "COLUMNS":
            entries = cols.setdefault(t[0], (integer, Counter()))[1]
            for row, value in zip(t[1::2], t[2::2], strict=True):
                entries[(row, value)] += 1
        else:
            other[(section, " ".join(t))] += 1
    return {
        "objective": next(r for r in rows if r[0] == "N"),
        "rows": Counter(rows),
        "cols": cols,
        "other": other,
    }


def column_order(lines: list[str]) -> list[str]:
    i = lines.index("COLUMNS")
    t = [line.split() for line in lines[i + 1 :] if line[:1].isspace()]
    return list(dict.fromkeys(x[0] for x in t if x[1] != "'MARKER'"))


@pytest.mark.parametrize("seed", SEEDS)
def test_permuted_copy_has_the_same_rows_columns_and_sections(seed: int) -> None:
    lines = MODEL.splitlines()
    copy = permute_mps.permute(lines, seed)
    assert canonical(copy) == canonical(lines)
    assert copy[: copy.index("ROWS") + 2] == [
        "NAME          PERMTEST",
        "OBJSENSE",
        "    MAX",
        "ROWS",
        " N  PROFIT",
    ]
    # RHS, RANGES and BOUNDS keep their lines in their order.
    assert copy[copy.index("RHS") :] == lines[lines.index("RHS") :]


def test_a_section_between_rows_and_columns_is_refused() -> None:
    lines = MODEL.replace("COLUMNS\n", "USERCUTS\n L  CUT1\nCOLUMNS\n").splitlines()
    with pytest.raises(ValueError, match="between ROWS and COLUMNS"):
        permute_mps.permute(lines, 1)


def test_seeds_give_different_orders() -> None:
    lines = MODEL.splitlines()
    copies = [permute_mps.permute(lines, seed) for seed in SEEDS]
    assert len({tuple(column_order(c)) for c in copies}) > 1
    rows = [tuple(c[c.index("ROWS") + 1 : c.index("COLUMNS")]) for c in copies]
    assert len(set(rows)) > 1
    assert permute_mps.permute(lines, 3) == copies[2]


def solve(path: Path) -> tuple[mipx.LpProblem, float]:
    model = mipx.read_mps(str(path))
    solver = mipx.MipSolver()
    solver.set_verbose(False)
    solver.set_heuristic_mode(mipx.HeuristicRuntimeMode.Deterministic)
    solver.load(model)
    result = solver.solve()
    assert result.status == mipx.Status.Optimal
    return model, result.objective


def by_name(model: mipx.LpProblem) -> dict[str, object]:
    cols = {
        n: (model.obj[j], model.col_lower[j], model.col_upper[j], model.col_type[j])
        for j, n in enumerate(model.col_names)
    }
    rows = {n: (model.row_lower[i], model.row_upper[i]) for i, n in enumerate(model.row_names)}
    return {"sense": model.sense, "offset": model.obj_offset, "cols": cols, "rows": rows}


@pytest.mark.parametrize(("source", "optimum"), [("model", None), ("cli_features.mps", -22.0)])
@pytest.mark.parametrize("seed", SEEDS)
def test_permuted_copy_reads_as_the_same_model_with_the_same_optimum(
    tmp_path: Path, source: str, optimum: float | None, seed: int
) -> None:
    src = tmp_path / "model.mps.gz" if source == "model" else DATA / source
    if source == "model":
        permute_mps.write_lines(src, MODEL.splitlines())
    dst = tmp_path / "permuted.mps.gz"
    assert permute_mps.main(["permute_mps.py", str(src), str(dst), str(seed)]) == 0
    lines, copy_lines = permute_mps.read_lines(src), permute_mps.read_lines(dst)
    assert canonical(copy_lines) == canonical(lines)  # the matrix too, by name
    model, objective = solve(src)
    copy, copy_objective = solve(dst)
    if source == "model":  # integer without a bound is [0, 1], with a PL [0, inf) (#877)
        upper = dict(zip(copy.col_names, copy.col_upper, strict=True))
        assert (upper["X4"], upper["X5"]) == (1.0, float("inf"))
    assert copy.col_names != model.col_names or copy.row_names != model.row_names
    assert by_name(copy) == by_name(model)
    assert copy_objective == pytest.approx(objective, rel=1e-9, abs=1e-9)
    if optimum is not None:
        assert objective == pytest.approx(optimum)
