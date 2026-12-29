#!/usr/bin/env python3
"""Draw the models that judge a change of a default, and mark them as read (#949, #1109).

A held-out model judges a change of a default only if no earlier change of that
kind was judged, or tuned, on it. The register, tests/perf/heldout_register.csv,
has one row per model of the benchmark set and per other model that was read or
screened. It has one column per kind of change, with the numbers of the issues
that read the model for that kind.

Usage:
  draw_heldout_set.py                          # what is left, per set and kind
  draw_heldout_set.py KIND --issue N           # draw the next unread set, mark it
  draw_heldout_set.py KIND --issue N --reserve 20   # or 20 models of the reserve
  draw_heldout_set.py KIND --issue N --pool [--follows M ...] [--leave-out NAME ...]
                      [--also KIND ...]
  draw_heldout_set.py KIND --issue N --dry-run      # show the draw, mark nothing

--pool draws, for the solved count and the time ratio, from the models that main
solves with a tree in 1 to 120 s, and for the gaps from those it leaves with an
incumbent and a tree. They are not unread: a draw takes the least used for the
kind first, at random among equals, and at most 2 of a family. It leaves out
every model that the register lists for issue N itself or for an issue it
follows from (--follows), those named with --leave-out, and every set that no
change of the kind has read, which one use would spoil. A change of further kinds
names them with --also: they count in the same way and are marked too.

Prints the drawn models as CSV (name, known, optimum, sha256, and where to get
them: url and, for an archive, member). With --pool also the pool's part, and the
permute_mps.py seeds: `seeds` for the copies that every arm solves and, with one
copy per arm, `main_seeds` for a second one that main alone solves. Commit the
changed register before the first run on them.
"""

from __future__ import annotations

import argparse
import csv
import io
import random
import sys
from collections import Counter
from pathlib import Path

REGISTER = Path(__file__).resolve().parent / "heldout_register.csv"
URLS = REGISTER.with_name("heldout_urls.csv")  # Of the models outside MIPLIB 2017's collection.
COLLECTION_URL = "https://miplib.zib.de/WebData/instances/{}.mps.gz"
KINDS = ("branching", "heuristics", "cuts", "presolve", "conflicts", "node_lp")
RESERVE = "reserve"
OUTPUT = ("name", "known", "optimum", "sha256", "url", "member")
POOL_PARTS = ("solved", "unsolved")
POOL_FAMILY = 2  # At most this many models of a family in a draw from the pool.
POOL_DEFAULTS = {"solved": 30, "unsolved": 15, "copies": 4}  # By main against itself (#1109).
MAX_COPIES = 9  # Per arm: an issue has the seeds from ten times its number on, up to nine.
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


def unread_sets(rows: list[Row], kind: str) -> list[list[Row]]:
    """The sets of which no model was read for this kind, in the order they are drawn."""
    sets = [[r for r in rows if r["set"] == name] for name in set_names(rows)]
    return [models for models in sets if not any(issues(r, kind) for r in models)]


def next_set(rows: list[Row], kind: str) -> list[Row]:
    """The first set of which no model was read for this kind; empty if none is left."""
    return next(iter(unread_sets(rows, kind)), [])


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


def left_out(rows: list[Row], read_by: set[str], names: set[str]) -> set[str]:
    """NAMES and the models that the register lists, for any kind, for the issues READ_BY."""
    listed = {r["name"] for r in rows if any(read_by & set(issues(r, k)) for k in KINDS)}
    return listed | names


def from_pool(
    rows: list[Row], kinds: list[str], counts: dict[str, int], seed: int, without: set[str]
) -> list[Row]:
    """As many models of each part of the pool as COUNTS says, the least used for KINDS first.

    None is of a set that is still unread for one of KINDS. Empty if either part
    has too few left, WITHOUT and the family limit applied.
    """
    without = without | {
        r["name"] for k in kinds for models in unread_sets(rows, k) for r in models
    }
    rng = random.Random(seed)
    families: Counter[str] = Counter()
    drawn: list[Row] = []
    for part, count in counts.items():
        left = sorted(
            (r for r in rows if r["pool"] == part and r["name"] not in without),
            key=lambda r: r["name"],
        )
        rng.shuffle(left)
        # Stable: random among equals.
        left.sort(key=lambda r: sum(len(issues(r, k)) for k in kinds))
        taken: list[Row] = []
        for row in left:
            if len(taken) < count and families[row["family"]] < POOL_FAMILY:
                families[row["family"]] += 1
                taken.append(row)
        if len(taken) < count:
            return []
        drawn += sorted(taken, key=lambda r: r["name"])
    return drawn


def copy_seeds(issue: int, copies: int) -> dict[str, str]:
    """The seeds of the permuted copies, which no other issue has.

    Main solves at least two copies of a model, to show how far it moves between them.
    """
    seeds = [str(10 * issue + k) for k in range(1, max(copies, 2) + 1)]
    return {"seeds": " ".join(seeds[:copies]), "main_seeds": " ".join(seeds[copies:])}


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
    lines.append("Per kind: the models not read for it yet (of these, solved).")
    for part in POOL_PARTS:
        models = [r for r in rows if r["pool"] == part]
        uses = [sum(len(issues(r, k)) for r in models) / max(1, len(models)) for k in KINDS]
        cells = "  ".join(f"{u:10.1f}" for u in uses)
        lines.append(f"{part:8} {len(models):6}  {cells}")
    return "\n".join([*lines, "The pool's two parts: the mean number of uses of a model."])


def as_csv(drawn: list[Row], seeds: dict[str, str] | None = None) -> str:
    """The models with their places, and for a draw from the pool their parts and copies' SEEDS."""
    places = {r["name"]: r for r in read_register(URLS)}
    out = io.StringIO()
    columns = OUTPUT if seeds is None else (*OUTPUT, "pool", *seeds)
    writer = csv.DictWriter(out, columns, extrasaction="ignore", lineterminator="\n")
    writer.writeheader()
    for row in drawn:
        place = {"url": COLLECTION_URL.format(row["name"]), "member": ""}
        writer.writerow(row | places.get(row["name"], place) | (seeds or {}))
    return out.getvalue()


def parse_args(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=(__doc__ or "").partition("\n")[0])
    parser.add_argument("kind", nargs="?", choices=KINDS)
    parser.add_argument("--issue", type=int, help="the issue whose change the set will judge")
    parser.add_argument("--reserve", type=int, metavar="COUNT", help="draw from the reserve")
    parser.add_argument("--pool", action="store_true", help="draw from the pool of used models")
    parser.add_argument(
        "--follows", type=int, nargs="+", default=[], metavar="ISSUE",
        help="the issues that the change follows from: leave out the models they read",
    )  # fmt: skip
    parser.add_argument(
        "--leave-out", nargs="+", default=[], metavar="NAME", help="leave out these models too"
    )
    parser.add_argument(
        "--also", nargs="+", default=[], choices=KINDS, metavar="KIND",
        help="further kinds of the same change",
    )  # fmt: skip
    parser.add_argument("--solved", type=int, help="of the pool's solved (default 30)")
    parser.add_argument("--unsolved", type=int, help="of its unsolved (default 15)")
    parser.add_argument("--copies", type=int, help="copies per arm (default 4)")
    parser.add_argument("--dry-run", action="store_true", help="do not mark the models as read")
    parser.add_argument("--register", type=Path, default=REGISTER)
    args = parser.parse_args(argv)
    if args.kind is not None and args.issue is None:
        parser.error("a draw needs --issue")
    if args.reserve is not None and args.reserve < 1:
        parser.error("--reserve needs a positive count")
    if args.pool and args.reserve is not None:
        parser.error("--pool and --reserve are two different draws")
    sizes = [getattr(args, name) for name in POOL_DEFAULTS]
    if not args.pool and (args.follows or args.leave_out or args.also or sizes != [None] * 3):
        parser.error("without --pool, the options of a draw from it would be ignored")
    for name, size in zip(POOL_DEFAULTS, sizes, strict=True):
        setattr(args, name, POOL_DEFAULTS[name] if size is None else size)
    if args.pool and not (args.solved > 0 and args.unsolved >= 0):
        parser.error("--solved needs a positive count and --unsolved one of at least 0")
    if not 1 <= args.copies <= MAX_COPIES:
        parser.error(f"--copies is from 1 to {MAX_COPIES}")
    if len({args.kind, *args.also}) <= len(args.also):
        parser.error("--also names further kinds, each once")
    return args


def draw_models(rows: list[Row], args: argparse.Namespace) -> list[Row]:
    if args.pool:
        names = set(args.leave_out)
        unknown = names - {r["name"] for r in rows}
        if unknown:
            raise SystemExit(f"--leave-out: not in the register: {' '.join(sorted(unknown))}")
        without = left_out(rows, {str(i) for i in [args.issue, *args.follows]}, names)
        counts = {"solved": args.solved, "unsolved": args.unsolved}
        return from_pool(rows, [args.kind, *args.also], counts, args.issue, without)
    if args.reserve is not None:
        return from_reserve(rows, args.kind, args.reserve, args.issue)
    return next_set(rows, args.kind)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    rows = read_register(args.register)
    if args.kind is None:
        print(status(rows))
        return 0
    drawn = draw_models(rows, args)
    if not drawn:
        what = "in the pool" if args.pool else f"unread for {args.kind}"
        print(f"not enough models {what} are left:", file=sys.stderr)
        print(status(rows), file=sys.stderr)
        return 1
    print(as_csv(drawn, copy_seeds(args.issue, args.copies) if args.pool else None), end="")
    if not args.dry_run:
        for kind in [args.kind, *args.also]:
            mark(drawn, kind, args.issue)
        write_register(args.register, rows)
    return 0


if __name__ == "__main__":
    sys.exit(main())
