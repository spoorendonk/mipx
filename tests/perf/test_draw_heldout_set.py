"""draw_heldout_set.py draws by its rules, and its register is sound (#949, #1109)."""

from __future__ import annotations

import csv
from collections import Counter
from typing import TYPE_CHECKING

import draw_heldout_set as draw
import pytest

if TYPE_CHECKING:
    from pathlib import Path


OTHER_SOURCES = {
    "miplib2010",
    "miplib2010-submissions",
    "miplib2003",
    "miplib2003-contrib",
    "miplib3",
    "miplib2",
    "mittelmann",
}


def row(name: str, which: str, screen: str = "unsolved", **read: str) -> draw.Row:
    base = {"name": name, "known": "optimal", "optimum": "1", "sha256": "0", "set": which}
    base |= {"family": name, "screen": screen, "pool": ""}
    return base | dict.fromkeys(draw.KINDS, "") | read


@pytest.fixture
def register(tmp_path: Path) -> Path:
    rows = [
        row("a", "1", cuts="12"),
        row("b", "1"),
        row("c", "2"),
        row("d", "2", branching="7"),
        row("e", "10"),
        row("f", ""),
        *(row(f"r{i}", "reserve", "solved" if i < 4 else "unsolved") for i in range(8)),
        row("s", "reserve", "solved", cuts="12"),
    ]
    path = tmp_path / "register.csv"
    draw.write_register(path, rows)
    return path


def drawn(capsys: pytest.CaptureFixture[str]) -> list[str]:
    return [line.split(",")[0] for line in capsys.readouterr().out.splitlines()[1:]]


def test_draw_skips_a_set_with_any_model_read_for_the_kind(
    register: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert draw.main(["cuts", "--issue", "20", "--register", str(register)]) == 0
    assert drawn(capsys) == ["c", "d"]


def test_draw_marks_the_set_for_its_kind_only_and_the_next_draw_moves_on(
    register: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    args = ["cuts", "--register", str(register)]
    draw.main([*args, "--issue", "20"])
    rows = {r["name"]: r for r in draw.read_register(register)}
    assert [rows[n]["cuts"] for n in "abcde"] == ["12", "", "20", "20", ""]
    assert rows["d"]["branching"] == "7"
    capsys.readouterr()
    assert draw.main([*args, "--issue", "21"]) == 0
    assert drawn(capsys) == ["e"]
    assert draw.main([*args, "--issue", "22"]) == 1
    assert drawn(capsys) == []


def test_dry_run_changes_nothing(register: Path) -> None:
    before = register.read_bytes()
    draw.main(["cuts", "--issue", "20", "--dry-run", "--register", str(register)])
    assert register.read_bytes() == before


def test_reserve_draw_is_unread_balanced_and_repeatable(register: Path) -> None:
    rows = draw.read_register(register)
    first = draw.from_reserve(rows, "cuts", 4, 20)
    assert first == draw.from_reserve(rows, "cuts", 4, 20)
    assert Counter(r["screen"] for r in first) == {"solved": 2, "unsolved": 2}
    assert "s" not in {r["name"] for r in first}
    assert draw.from_reserve(rows, "cuts", 9, 20) == []
    assert len(draw.from_reserve(rows, "branching", 9, 20)) == 9


@pytest.fixture
def pool(tmp_path: Path) -> Path:
    """Solved: 6 unused for cuts, 6 used once. Unsolved: 6. All read for branching by #7."""
    rows = [
        *(row(f"s{i}", "", pool="solved", branching="7") for i in range(6)),
        *(row(f"t{i}", "", pool="solved", branching="7", cuts="12") for i in range(6)),
        *(row(f"u{i}", "", pool="unsolved", branching="7") for i in range(6)),
        row("out", "1"),
    ]
    path = tmp_path / "pool.csv"
    draw.write_register(path, rows)
    return path


def pool_names(
    path: Path, kind: str, counts: tuple[int, int], seed: int, without: set[str] | None = None
) -> list[str]:
    rows = draw.read_register(path)
    parts = {"solved": counts[0], "unsolved": counts[1]}
    return [r["name"] for r in draw.from_pool(rows, [kind], parts, seed, without or set())]


def test_a_pool_draw_takes_the_least_used_for_its_kind_first(pool: Path) -> None:
    names = pool_names(pool, "cuts", (8, 3), 20)
    assert len(names) == len(set(names)) == 11
    assert {f"s{i}" for i in range(6)} < set(names[:8])
    assert all(n[0] in "st" for n in names[:8])
    assert all(n[0] == "u" for n in names[8:])


def test_a_pool_draw_is_random_among_equals_and_repeatable(pool: Path) -> None:
    draws = [tuple(pool_names(pool, "branching", (4, 2), seed)) for seed in range(20)]
    assert draws == [tuple(pool_names(pool, "branching", (4, 2), seed)) for seed in range(20)]
    assert len(set(draws)) > 1


def test_a_pool_draw_has_at_most_two_of_a_family_over_both_parts(pool: Path) -> None:
    rows = draw.read_register(pool)
    for r in rows:
        r["family"] = "one" if r["name"] in ("s0", "s1", "u0", "u1", "u2", "u3") else r["name"]
    draw.write_register(pool, rows)
    for seed in range(20):
        names = pool_names(pool, "cuts", (6, 2), seed)
        assert {"s0", "s1"} < set(names[:6])  # The six unused ones, so two of the family.
        assert names[6:] == ["u4", "u5"]
        assert pool_names(pool, "cuts", (6, 3), seed) == []


def test_a_pool_draw_leaves_out_what_the_issues_it_follows_from_read(
    pool: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    args = ["heuristics", "--pool", "--issue", "20", "--solved", "5", "--unsolved", "2"]
    args += ["--register", str(pool)]
    assert draw.main([*args, "--follows", "12", "--leave-out", "s0", "--dry-run"]) == 0
    assert drawn(capsys)[:5] == ["s1", "s2", "s3", "s4", "s5"]
    assert draw.main([*args, "--follows", "12", "7", "--dry-run"]) == 1  # Read by one of them.
    with pytest.raises(SystemExit, match="typo"):
        draw.main([*args, "--leave-out", "typo"])


def test_a_pool_draw_is_marked_and_not_drawn_again_for_its_issue(
    pool: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    args = ["cuts", "--pool", "--issue", "20", "--solved", "6", "--unsolved", "3"]
    args += ["--register", str(pool)]
    assert draw.main(args) == 0
    first = drawn(capsys)
    marked = [r["name"] for r in draw.read_register(pool) if "20" in draw.issues(r, "cuts")]
    assert sorted(marked) == sorted(first)
    assert draw.main(args) == 0
    second = drawn(capsys)
    assert len(second) == 9
    assert not set(first) & set(second)


def test_a_pool_draw_spares_the_sets_that_are_unread_for_its_kinds(
    pool: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    rows = draw.read_register(pool)
    for r in rows:
        r["set"] = {"s0": "1", "s1": "1", "t0": "2", "t1": "2"}.get(r["name"], r["set"])
        r["heuristics"] = "9" if r["name"] == "s0" else ""
    draw.write_register(pool, rows)
    args = ["--pool", "--issue", "20", "--unsolved", "2", "--register", str(pool)]

    # Set 1 is unread for cuts. Set 2 is read for them, so its models are free.
    assert draw.main(["cuts", *args, "--solved", "11", "--dry-run"]) == 1
    capsys.readouterr()
    assert draw.main(["cuts", *args, "--solved", "10", "--dry-run"]) == 0
    assert {"t0", "t1"} < set(drawn(capsys))
    # For heuristics it is the other way round, so both kinds together spare both sets.
    assert draw.main(["cuts", *args, "--also", "heuristics", "--solved", "9"]) == 1
    capsys.readouterr()
    assert draw.main(["cuts", *args, "--also", "heuristics", "--solved", "8"]) == 0
    names = set(drawn(capsys))
    assert len(names) == 10
    assert not names & {"s0", "s1", "t0", "t1"}

    rows = draw.read_register(pool)
    for kind in ("cuts", "heuristics"):
        assert {r["name"] for r in rows if "20" in draw.issues(r, kind)} == names
    assert {r["set"] for r in draw.next_set(rows, "cuts")} == {"1"}
    assert {r["set"] for r in draw.next_set(rows, "heuristics")} == {"2"}


def test_a_pool_draw_says_its_parts_and_seeds(
    pool: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    args = ["cuts", "--pool", "--solved", "2", "--unsolved", "1", "--dry-run"]
    draw.main([*args, "--issue", "20", "--register", str(pool)])
    rows = list(csv.DictReader(capsys.readouterr().out.splitlines()))
    assert [r["pool"] for r in rows] == ["solved", "solved", "unsolved"]
    assert {(r["seeds"], r["main_seeds"]) for r in rows} == {("201 202 203 204", "")}


def test_main_solves_two_copies_at_least_and_no_two_issues_share_a_seed() -> None:
    assert draw.copy_seeds(20, 1) == {"seeds": "201", "main_seeds": "202"}
    assert draw.copy_seeds(20, 2) == {"seeds": "201 202", "main_seeds": ""}
    most = [set(draw.copy_seeds(n, draw.MAX_COPIES)["seeds"].split()) for n in (20, 21)]
    assert [len(s) for s in most] == [draw.MAX_COPIES] * 2
    assert not most[0] & most[1]


@pytest.mark.parametrize(
    "extra",
    [
        ["--follows", "7"],
        ["--leave-out", "s0"],
        ["--also", "heuristics"],
        ["--solved", "2"],
        ["--unsolved", "0"],
        ["--copies", "4"],
        ["--pool", "--also", "cuts"],
        ["--pool", "--reserve", "3"],
        ["--pool", "--solved", "0"],
        ["--pool", "--copies", "10"],
    ],
)
def test_options_that_do_not_go_together_are_refused(pool: Path, extra: list[str]) -> None:
    before = pool.read_text()
    with pytest.raises(SystemExit):
        draw.main(["cuts", "--issue", "20", "--register", str(pool), *extra])
    assert pool.read_text() == before


def test_status_counts_unread_and_solved_models_per_kind(register: Path) -> None:
    lines = draw.status(draw.read_register(register)).splitlines()
    cuts = 2 + draw.KINDS.index("cuts")
    cells = {line.split()[0]: line.replace(" (", "(").split() for line in lines[1:5]}
    assert {name: cell[1] for name, cell in cells.items()} == {
        "1": "2",
        "2": "2",
        "10": "1",
        "reserve": "9",
    }
    assert [cells[n][cuts] for n in ("1", "2", "reserve")] == ["1(0)", "2(0)", "8(4)"]
    assert cells["reserve"][2] == "9(5)"


def test_a_draw_needs_an_issue(register: Path) -> None:
    with pytest.raises(SystemExit):
        draw.main(["cuts", "--register", str(register)])


def test_a_draw_says_where_each_model_is(
    register: Path,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    urls = tmp_path / "urls.csv"
    urls.write_text("name,url,member\nd,https://x.org/old.tar,old/d.mps\n")
    monkeypatch.setattr(draw, "URLS", urls)
    draw.main(["cuts", "--issue", "20", "--register", str(register)])
    rows = {r["name"]: r for r in csv.DictReader(capsys.readouterr().out.splitlines())}
    assert rows["c"]["url"] == "https://miplib.zib.de/WebData/instances/c.mps.gz"
    assert (rows["d"]["url"], rows["d"]["member"]) == ("https://x.org/old.tar", "old/d.mps")


def test_the_register_is_sound() -> None:
    rows = draw.read_register(draw.REGISTER)
    names = [r["name"] for r in rows]
    assert names == sorted(set(names))
    assert {r["source"] for r in rows} == {"benchmark", "collection", *OTHER_SOURCES}
    assert {r["known"] for r in rows} <= {"optimal", "best", "infeasible", "none"}
    for r in rows:
        assert (r["optimum"] != "") == (r["known"] in ("optimal", "best")), r["name"]
        assert all(i.isdigit() for k in draw.KINDS for i in draw.issues(r, k)), r["name"]
    pool = [r for r in rows if r["set"]]
    assert all(r["source"] != "benchmark" and len(r["sha256"]) == 64 for r in pool)
    assert {r["screen"] for r in pool} <= {"solved", "unsolved"}
    assert max(Counter(r["family"] for r in pool).values()) <= 3


def test_the_pool_is_sound() -> None:
    rows = draw.read_register(draw.REGISTER)
    assert {r["pool"] for r in rows} == {"", *draw.POOL_PARTS}
    for r in rows:
        assert len(r["sha256"]) == 64 or not r["pool"], r["name"]
        if r["pool"] and r["source"] != "benchmark":  # A benchmark model is there by #902's run.
            assert r["screen"] == r["pool"], r["name"]
            assert r["pool"] == "unsolved" or 1 <= float(r["seconds"]) <= 120, r["name"]


def test_every_kind_can_draw_from_the_pool() -> None:
    rows = draw.read_register(draw.REGISTER)
    for kind in draw.KINDS:
        drawn = draw.from_pool(rows, [kind], {"solved": 30, "unsolved": 15}, 1, set())
        assert Counter(r["pool"] for r in drawn) == {"solved": 30, "unsolved": 15}
        assert max(Counter(r["family"] for r in drawn).values()) <= draw.POOL_FAMILY


def test_every_model_outside_the_collection_has_a_url() -> None:
    urls = draw.read_register(draw.URLS)
    assert all(u["url"].startswith("https://") for u in urls)
    other = {r["name"] for r in draw.read_register(draw.REGISTER) if r["source"] in OTHER_SOURCES}
    assert [u["name"] for u in urls] == sorted(other)


def test_the_register_holds_the_whole_benchmark_set() -> None:
    with (draw.REGISTER.parent / "miplib_benchmark.csv").open(newline="") as f:
        benchmark = {r["name"] for r in csv.DictReader(f)}
    rows = draw.read_register(draw.REGISTER)
    assert {r["name"] for r in rows if r["source"] == "benchmark"} == benchmark
