#!/usr/bin/env python3
"""Draw the next unread held-out set for a kind of change, and mark it as read (#949).

A held-out model judges a change of a default only if no earlier change of that
kind was judged, or tuned, on it. The register, tests/perf/heldout_register.csv,
has one row per model of the benchmark set and per other model that was read or
screened. It has one column per kind of change, with the numbers of the issues
that read the model for that kind.

Usage:
  draw_heldout_set.py                          # what is left, per set and kind
  draw_heldout_set.py KIND --issue N           # draw the next unread set, mark it
  draw_heldout_set.py KIND --issue N --reserve 20   # or 20 models of the reserve
  draw_heldout_set.py KIND --issue N --dry-run      # show the draw, mark nothing

Prints the drawn models as CSV (name, known, optimum, sha256, and where to get
them: url and, for an archive, member). Commit the changed register before the
first run on them.
"""

from __future__ import annotations

import argparse
import csv
import io
import random
import sys
from pathlib import Path

REGISTER = Path(__file__).resolve().parent / "heldout_register.csv"
URLS = REGISTER.with_name("heldout_urls.csv")  # Of the models outside MIPLIB 2017's collection.
COLLECTION_URL = "https://miplib.zib.de/WebData/instances/{}.mps.gz"
KINDS = ("branching", "heuristics", "cuts", "presolve", "conflicts", "node_lp")
RESERVE = "reserve"
OUTPUT = ("name", "known", "optimum", "sha256", "url", "member")
Row = dict[str, str]


def read_register(path: Path) -> list[Row]:
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def write_register(path: Path, rows: list[Row]) -> None:
    part = path.with_suffix(".part")
    with part.open("w", newline="") as f:
        writer = csv.DictWriter(f, list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    part.rename(path)


def issues(row: Row, kind: str) -> list[str]:
    return row[kind].split()


def set_names(rows: list[Row]) -> list[str]:
    """The fresh sets, in the order they are drawn."""
    return sorted({r["set"] for r in rows} - {"", RESERVE}, key=int)


def next_set(rows: list[Row], kind: str) -> list[Row]:
    """The first set of which no model was read for this kind; empty if none is left."""
    for name in set_names(rows):
        models = [r for r in rows if r["set"] == name]
        if not any(issues(r, kind) for r in models):
            return models
    return []


def solved(row: Row) -> bool:
    return row["screen"] == "solved"


def from_reserve(rows: list[Row], kind: str, count: int, seed: int) -> list[Row]:
    """COUNT reserve models unread for this kind, with the reserve's share of solved ones.

    Empty if fewer are left.
    """
    left = sorted(
        (r for r in rows if r["set"] == RESERVE and not issues(r, kind)), key=lambda r: r["name"]
    )
    if count > len(left):
        return []
    yes = [r for r in left if solved(r)]
    no = [r for r in left if not solved(r)]
    take = round(count * len(yes) / len(left)) if left else 0
    rng = random.Random(seed)
    return sorted(rng.sample(yes, take) + rng.sample(no, count - take), key=lambda r: r["name"])


def mark(drawn: list[Row], kind: str, issue: int) -> None:
    for row in drawn:
        row[kind] = " ".join([*issues(row, kind), str(issue)])


def status(rows: list[Row]) -> str:
    """Per set and kind: how many models are unread, and how many of these main solved."""
    lines = [f"{'set':8} {'models':>6}  " + "  ".join(f"{k:>10}" for k in KINDS)]
    for name in [*set_names(rows), RESERVE]:
        models = [r for r in rows if r["set"] == name]
        cells = []
        for kind in KINDS:
            unread = [r for r in models if not issues(r, kind)]
            cells.append(f"{len(unread)} ({sum(map(solved, unread))})")
        lines.append(f"{name:8} {len(models):6}  " + "  ".join(f"{c:>10}" for c in cells))
    return "\n".join([*lines, "Per kind: the models not read for it yet (of these, solved)."])


def as_csv(drawn: list[Row]) -> str:
    places = {r["name"]: r for r in read_register(URLS)}
    out = io.StringIO()
    writer = csv.DictWriter(out, OUTPUT, extrasaction="ignore", lineterminator="\n")
    writer.writeheader()
    for row in drawn:
        place = {"url": COLLECTION_URL.format(row["name"]), "member": ""}
        writer.writerow(row | places.get(row["name"], place))
    return out.getvalue()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=(__doc__ or "").partition("\n")[0])
    parser.add_argument("kind", nargs="?", choices=KINDS)
    parser.add_argument("--issue", type=int, help="the issue whose change the set will judge")
    parser.add_argument("--reserve", type=int, metavar="COUNT", help="draw from the reserve")
    parser.add_argument("--dry-run", action="store_true", help="do not mark the set as read")
    parser.add_argument("--register", type=Path, default=REGISTER)
    args = parser.parse_args(argv)
    rows = read_register(args.register)
    if args.kind is None:
        print(status(rows))
        return 0
    if args.issue is None:
        parser.error("a draw needs --issue")
    if args.reserve is not None and args.reserve < 1:
        parser.error("--reserve needs a positive count")
    if args.reserve is None:
        drawn = next_set(rows, args.kind)
    else:
        drawn = from_reserve(rows, args.kind, args.reserve, args.issue)
    if not drawn:
        print(f"not enough models unread for {args.kind} are left:", file=sys.stderr)
        print(status(rows), file=sys.stderr)
        return 1
    print(as_csv(drawn), end="")
    if not args.dry_run:
        mark(drawn, args.kind, args.issue)
        write_register(args.register, rows)
    return 0


if __name__ == "__main__":
    sys.exit(main())
