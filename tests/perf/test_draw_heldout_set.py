"""draw_heldout_set.py draws unread sets only, and the register it draws from is sound (#949)."""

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
    return base | {"screen": screen} | dict.fromkeys(draw.KINDS, "") | read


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


def test_status_counts_unread_and_solved_models_per_kind(register: Path) -> None:
    lines = draw.status(draw.read_register(register)).splitlines()
    cuts = 2 + draw.KINDS.index("cuts")
    cells = {line.split()[0]: line.replace(" (", "(").split() for line in lines[1:-1]}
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
