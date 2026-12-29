"""Tests for dmiplib.py: draws of D-MIPLIB models, and the score by problem type (#1110)."""

from __future__ import annotations

import csv
import hashlib
from typing import TYPE_CHECKING

import dmiplib
import pytest

if TYPE_CHECKING:
    from pathlib import Path


def text(number: int) -> bytes:
    return f"minimize\n x{number}\nend\n".encode()


@pytest.fixture
def place(tmp_path: Path) -> Path:
    """A copy of the dataset with two levels of 5 models, the levels file and an empty record."""
    for level, extra in (("CA/easy", {}), ("MMCN/medium-BI", {"format": "mps"})):
        (tmp_path / "data" / level).mkdir(parents=True)
        with (tmp_path / "data" / level / "test.csv").open("w", newline="") as f:
            writer = csv.DictWriter(f, ["", "MILP", *extra])
            writer.writeheader()
            writer.writerows({"": n, "MILP": repr(text(n)), **extra} for n in range(5))
    csv_val = (tmp_path / "data/CA/easy/test.csv").read_text()
    (tmp_path / "data/CA/easy/val.csv").write_text(csv_val)
    (tmp_path / "levels.csv").write_text(
        "level,test,val,train,part\nCA/easy,5,2,0,time\nMMCN/medium-BI,4,0,0,gap\n"
    )
    (tmp_path / "used.csv").write_text("name,sha256,issue\n")
    return tmp_path


def run(place: Path, command: str, *args: str) -> int:
    common = ["--models", str(place / "models"), "--used", str(place / "used.csv")]
    if command == "draw":
        common += ["--levels", str(place / "levels.csv")]
    return dmiplib.main([command, *common, "--source", (place / "data").as_uri(), *args])


def used(place: Path) -> list[dmiplib.Row]:
    return dmiplib.read_csv(place / "used.csv")


def test_a_draw_writes_the_sets_models_and_records_them(place: Path) -> None:
    run(place, "draw", "--issue", "7", "--count", "2", "--part", "time")
    rows = used(place)
    assert len(rows) == 2
    for row in rows:
        level, split, number = dmiplib.parse_name(row["name"])
        assert (level, split) == ("CA/easy", "test")  # the only level of the part
        assert (place / "models" / f"{row['name']}.lp").read_bytes() == text(number)
        assert row["sha256"] == hashlib.sha256(text(number)).hexdigest()
        assert row["issue"] == "7"


def test_a_draw_takes_as_many_of_each_level_of_both_parts(place: Path) -> None:
    run(place, "draw", "--issue", "7", "--count", "2")
    levels = [dmiplib.parse_name(r["name"])[0] for r in used(place)]
    assert levels == ["CA/easy"] * 2 + ["MMCN/medium-BI"] * 2


def test_no_model_is_drawn_twice_and_a_short_level_draws_nothing(place: Path) -> None:
    args = ("--count", "3", "--part", "time")
    run(place, "draw", "--issue", "7", *args)
    run(place, "draw", "--issue", "8", *args)
    names = [r["name"] for r in used(place)]
    assert len(set(names)) == 6
    # The first split is used up before the next one is drawn from.
    assert sum("-test-" in n for n in names) == 5
    with pytest.raises(SystemExit, match="only 1 unused"):
        run(place, "draw", "--issue", "9", *args)
    assert [r["name"] for r in used(place)] == names


def test_a_level_can_be_named_and_gives_its_first_models_only(place: Path) -> None:
    run(place, "draw", "--issue", "7", "--count", "4", "--level", "MMCN/medium-BI")
    names = [r["name"] for r in used(place)]
    assert names == [f"MMCN-medium-BI-test-{n}" for n in range(4)]
    assert (place / "models" / "MMCN-medium-BI-test-3.mps").is_file()
    with pytest.raises(SystemExit, match="CA/none"):
        run(place, "draw", "--issue", "7", "--count", "1", "--level", "CA/none")


def test_a_level_named_twice_is_drawn_once(place: Path) -> None:
    levels = ("CA/easy", "MMCN/medium-BI", "CA/easy")
    run(place, "draw", "--issue", "7", "--count", "1", "--level", *levels)
    drawn = [dmiplib.parse_name(r["name"])[0] for r in used(place)]
    assert drawn == ["CA/easy", "MMCN/medium-BI"]


def test_a_draw_is_repeatable_and_seeded_with_the_issue() -> None:
    level = {"level": "CA/easy", "test": "100", "val": "0", "train": "0"}
    assert dmiplib.pick(level, set(), 6, 7) == dmiplib.pick(level, set(), 6, 7)
    assert dmiplib.pick(level, set(), 6, 7) != dmiplib.pick(level, set(), 6, 8)


def test_fetch_gets_drawn_models_again_and_checks_them(place: Path) -> None:
    run(place, "draw", "--issue", "7", "--count", "2")
    first = used(place)[0]["name"]
    for path in (place / "models").iterdir():
        path.unlink()
    run(place, "fetch", first)
    assert [p.stem for p in (place / "models").iterdir()] == [first]
    record = place / "used.csv"
    record.write_text(record.read_text().replace(used(place)[0]["sha256"], "0" * 64))
    with pytest.raises(SystemExit, match="SHA-256"):
        run(place, "fetch")
    with pytest.raises(SystemExit, match="not in"):
        run(place, "fetch", "CA-easy-test-99")


def result(*cells: str) -> dmiplib.Row:
    return dict(zip(("name", "main", "new", "main_gap", "new_gap"), cells, strict=True))


def test_the_score_weighs_types_alike_whatever_their_models() -> None:
    rows = [
        result("CA-easy-test-0", "3", "1", "", ""),  # 2 / 4
        result("CA-easy-test-1", "7", "3", "0.01", ""),  # 4 / 8; solved, so no gap
        result("CA-easy-test-2", "", "", "3", "1.5"),  # solved by neither: not in the ratio
        result("MMCN-medium-BI-test-0", "24", "", "", "5"),  # (99 + 1) / 25
        result("SRPN-easy-test-0", "", "", "", "250"),  # no point; a gap over 100 %
    ]
    lines = dmiplib.score(rows, 99).splitlines()
    assert "| CA | 3 | 2 | 2 | 0.500 | 1.00 | 0.50 |" in lines
    assert "| MMCN | 1 | 1 | 0 | 4.000 | 0.00 | 5.00 |" in lines
    assert "| SRPN | 1 | 0 | 0 | none solved | 100.00 | 100.00 |" in lines
    assert lines[-1] == (
        "Each type counted once: time ratio 1.414 over 2 types, "
        "gap 33.67 % (main) and 35.17 % (new) over 3 types."
    )


def test_a_types_levels_in_two_parts_are_scored_apart(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    (tmp_path / "results.csv").write_text(
        "name,main,new,main_gap,new_gap\n"
        "MMCN-very-easy-BI-test-0,3,1,,\n"
        "MMCN-medium-BI-test-0,,,6,4\n"
    )
    dmiplib.main(["score", str(tmp_path / "results.csv"), "--limit", "120"])
    time, gap = capsys.readouterr().out.split("Part: ")[1:]
    assert time.startswith("time")
    assert "| MMCN | 1 | 1 | 1 | 0.500 | 0.00 | 0.00 |" in time
    assert gap.startswith("gap")
    assert "| MMCN | 1 | 0 | 0 | none solved | 6.00 | 4.00 |" in gap


def test_a_result_of_an_unknown_level_is_refused() -> None:
    with pytest.raises(SystemExit, match="no level screened"):
        dmiplib.score_parts([result("CA-hard-test-0", "1", "1", "", "")], 120, [])


def test_the_record_and_the_levels_are_sound() -> None:
    levels = {r["level"]: r for r in dmiplib.read_csv(dmiplib.LEVELS)}
    assert {r["part"] for r in levels.values()} == {"", *dmiplib.PARTS}
    for part in dmiplib.PARTS:
        types = [name.partition("/")[0] for name, r in levels.items() if r["part"] == part]
        assert len(types) == len(set(types))  # one level a type
    rows = dmiplib.read_csv(dmiplib.USED)
    names = [r["name"] for r in rows]
    assert len(names) == len(set(names))
    for row in rows:
        level, split, number = dmiplib.parse_name(row["name"])
        assert number < int(levels[level][split])
        assert len(row["sha256"]) == 64
        assert row["issue"].isdigit()
