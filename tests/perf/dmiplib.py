#!/usr/bin/env python3
"""Draw unread models of Distributional MIPLIB, and score two arms by problem type (#1110).

D-MIPLIB (https://huggingface.co/datasets/dmiplib/D-MIPLIB, CC BY 4.0 for the
types used here) has many alike models per problem type and level. The levels to
draw from are in tests/perf/dmiplib_levels.csv, in two parts, one for times and
one for gaps, each with one level a type. A test takes the same number of models
of each level, none of which any test has had before: tests/perf/dmiplib_used.csv
records every model drawn.

Usage:
  dmiplib.py draw --issue N --count K --models DIR    # K models of each level of both parts
  dmiplib.py draw --issue N --count K --models DIR --part time    # of the part for times
  dmiplib.py draw --issue N --count K --models DIR --level CA/easy ...   # of these levels
  dmiplib.py fetch --models DIR [NAME ...]    # drawn models again, their SHA-256 checked
  dmiplib.py score RESULTS.csv --limit S      # per part: time ratio and gap, by type and overall

A draw writes the models into DIR, prints them as CSV and records them. Commit
the record before the first run on them. A file of the dataset is read from the
web only up to the last model wanted.

RESULTS.csv has the columns name, main, new, main_gap and new_gap: the model's
name as drawn, each arm's seconds, empty if it did not solve the model within
the limit, and then its final gap in %, empty if it has no point.
"""

from __future__ import annotations

import argparse
import ast
import csv
import hashlib
import io
import random
import sys
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path
from statistics import fmean, geometric_mean
from typing import TextIO

HERE = Path(__file__).resolve().parent
LEVELS = HERE / "dmiplib_levels.csv"
USED = HERE / "dmiplib_used.csv"
# A fixed revision of the dataset, so that a name stays the same model.
SOURCE = (
    "https://huggingface.co/datasets/dmiplib/D-MIPLIB/resolve/"
    "3e1075b54fcac1c7fef35c2f038628dd66ffeff5"
)
SPLITS = ("test", "val", "train")  # in the order they are used up
PARTS = ("time", "gap")
SHIFT = 1.0  # seconds added to both times of a ratio
Row = dict[str, str]


def read_csv(path: Path) -> list[Row]:
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def parse_name(name: str) -> tuple[str, str, int]:
    """Level, split and number: MMCN/medium-BI, test and 7 of MMCN-medium-BI-test-7."""
    level, split, number = name.rsplit("-", 2)
    return level.replace("-", "/", 1), split, int(number)


def problem_type(name: str) -> str:
    return name.partition("-")[0]


def pick(level: Row, used: set[str], count: int, issue: int) -> list[str]:
    """The names of COUNT unused models, the same ones for the same record and issue.

    A split is used up before the next one is drawn from.
    """
    rng = random.Random(f"{issue} {level['level']}")
    names: list[str] = []
    for split in SPLITS:
        prefix = f"{level['level'].replace('/', '-')}-{split}-"
        left = [f"{prefix}{n}" for n in range(int(level[split])) if f"{prefix}{n}" not in used]
        names += sorted(rng.sample(left, min(count - len(names), len(left))), key=parse_name)
    if len(names) < count:
        raise SystemExit(f"{level['level']} has only {len(names)} unused models")
    return names


def fetch_file(level: str, split: str, numbers: set[int], models: Path, source: str) -> Row:
    """Writes the models of one file with these numbers into MODELS: their SHA-256 by name."""
    hashes: Row = {}
    with urllib.request.urlopen(f"{source}/{level}/{split}.csv", timeout=60) as response:
        rows = csv.DictReader(io.TextIOWrapper(response, encoding="utf-8", newline=""))
        for number, row in enumerate(rows):
            if number in numbers:
                # Each model is stored as the text of a Python bytes literal.
                data: bytes = ast.literal_eval(row["MILP"])
                name = f"{level.replace('/', '-')}-{split}-{number}"
                (models / f"{name}.{row.get('format') or 'lp'}").write_bytes(data)
                hashes[name] = hashlib.sha256(data).hexdigest()
            if len(hashes) == len(numbers):
                return hashes
    raise SystemExit(f"{level}/{split}.csv has no model {max(numbers)}")


def fetch(names: list[str], models: Path, source: str) -> Row:
    """Writes these models into MODELS: their SHA-256 by name, in the order of NAMES."""
    csv.field_size_limit(sys.maxsize)
    models.mkdir(parents=True, exist_ok=True)
    files: dict[tuple[str, str], set[int]] = {}
    for level, split, number in map(parse_name, names):
        files.setdefault((level, split), set()).add(number)
    hashes: Row = {}
    for (level, split), numbers in files.items():
        hashes |= fetch_file(level, split, numbers, models, source)
    return {name: hashes[name] for name in names}


def draw(args: argparse.Namespace) -> None:
    levels = {r["level"]: r for r in read_csv(args.levels)}
    parts = [args.part] if args.part else PARTS
    of_parts = [name for name, r in levels.items() if r["part"] in parts]
    chosen = list(dict.fromkeys(args.level or of_parts))  # each once, or a model is drawn twice
    if unknown := set(chosen) - set(levels):
        raise SystemExit(f"not in {args.levels.name}: {', '.join(sorted(unknown))}")
    rows = read_csv(args.used)
    used = {r["name"] for r in rows}
    names = [n for level in chosen for n in pick(levels[level], used, args.count, args.issue)]
    drawn = [
        {"name": name, "sha256": sha256, "issue": str(args.issue)}
        for name, sha256 in fetch(names, args.models, args.source).items()
    ]
    write_rows(sys.stdout, drawn)
    with args.used.open("w", newline="") as f:
        write_rows(f, rows + drawn)


def write_rows(out: TextIO, rows: list[Row]) -> None:
    writer = csv.DictWriter(out, ["name", "sha256", "issue"], lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)


def fetch_again(args: argparse.Namespace) -> None:
    known = {r["name"]: r["sha256"] for r in read_csv(args.used)}
    names = args.names or list(known)
    if unknown := set(names) - set(known):
        raise SystemExit(f"not in {args.used.name}: {', '.join(sorted(unknown))}")
    for name, sha256 in fetch(names, args.models, args.source).items():
        if sha256 != known[name]:
            raise SystemExit(f"{name} is not the model drawn: its SHA-256 differs")


@dataclass
class Tally:
    """The results on the models of one problem type."""

    models: int = 0
    main_solved: int = 0
    new_solved: int = 0
    ratios: list[float] = field(default_factory=list)
    main_gaps: list[float] = field(default_factory=list)
    new_gaps: list[float] = field(default_factory=list)


def final_gap(seconds: str, gap: str) -> float:
    """0 for a solved run, else the gap in %, at most 100, also of a run without a point."""
    return 0.0 if seconds else min(float(gap or 100), 100.0)


def tally(rows: list[Row], limit: float) -> dict[str, Tally]:
    types: dict[str, Tally] = {}
    for row in rows:
        of = types.setdefault(problem_type(row["name"]), Tally())
        main, new = row["main"], row["new"]
        of.models += 1
        of.main_solved += main != ""
        of.new_solved += new != ""
        of.main_gaps.append(final_gap(main, row["main_gap"]))
        of.new_gaps.append(final_gap(new, row["new_gap"]))
        if main or new:
            of.ratios.append((float(new or limit) + SHIFT) / (float(main or limit) + SHIFT))
    return types


def score(rows: list[Row], limit: float) -> str:
    """The table per type of one part, and its means over the types, as Markdown.

    A type's time ratio is the geometric mean of (new + 1 s) / (main + 1 s) over
    the models that either arm solves, an unsolved run at the limit. Its gap is
    the mean over all its models.
    """
    types = tally(rows, limit)
    lines = [
        "| Type | Models | Solved, main | Solved, new | Time ratio | Gap %, main | Gap %, new |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for name, of in types.items():
        ratio = f"{geometric_mean(of.ratios):.3f}" if of.ratios else "none solved"
        lines.append(
            f"| {name} | {of.models} | {of.main_solved} | {of.new_solved} | {ratio} "
            f"| {fmean(of.main_gaps):.2f} | {fmean(of.new_gaps):.2f} |"
        )
    ratios = [geometric_mean(of.ratios) for of in types.values() if of.ratios]
    main_gap = fmean(fmean(of.main_gaps) for of in types.values())
    new_gap = fmean(fmean(of.new_gaps) for of in types.values())
    ratio = f"{geometric_mean(ratios):.3f} over {len(ratios)} types" if ratios else "none solved"
    lines += ["", f"Each type counted once: time ratio {ratio}, "]
    lines[-1] += f"gap {main_gap:.2f} % (main) and {new_gap:.2f} % (new) over {len(types)} types."
    return "\n".join(lines)


def score_parts(rows: list[Row], limit: float, levels: list[Row]) -> str:
    """Each part's score on its own: a type may have a level in both."""
    part_of = {r["level"]: r["part"] for r in levels}
    parts: dict[str, list[Row]] = {}
    for row in rows:
        level = parse_name(row["name"])[0]
        if level not in part_of:
            raise SystemExit(f"{row['name']} is of no level screened")
        parts.setdefault(part_of[level], []).append(row)
    return "\n\n".join(
        f"Part: {part or 'none'}\n\n{score(of_part, limit)}" for part, of_part in parts.items()
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=(__doc__ or "").partition("\n")[0])
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("draw", "fetch"):
        command = commands.add_parser(name)
        command.add_argument("--models", type=Path, required=True, help="folder for the models")
        command.add_argument("--used", type=Path, default=USED)
        command.add_argument("--source", default=SOURCE, help="another copy of the dataset, a URL")
        if name == "draw":
            command.add_argument("--issue", type=int, required=True, help="the draw's seed")
            command.add_argument("--count", type=int, required=True, help="models of each level")
            command.add_argument("--part", choices=PARTS, help="of this part's levels only")
            command.add_argument("--level", action="extend", nargs="+", help="these levels instead")
            command.add_argument("--levels", type=Path, default=LEVELS)
        else:
            command.add_argument("names", nargs="*", metavar="NAME")
    scorer = commands.add_parser("score")
    scorer.add_argument("results", type=Path)
    scorer.add_argument("--limit", type=float, required=True, help="the time limit, seconds")
    args = parser.parse_args(argv)
    if args.command == "draw":
        draw(args)
    elif args.command == "fetch":
        fetch_again(args)
    else:
        print(score_parts(read_csv(args.results), args.limit, read_csv(LEVELS)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
