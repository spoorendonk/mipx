"""Write a row- and column-permuted copy of an MPS model (#777, #778).

A smoke that compares two arms on one instance reads one search path: on many
MIPs `--seed` does not move the root sub-MIPs or the tree (#777), so repeats or
seeds run the same path again. A permuted copy is the same model with its rows
and columns in another order, which moves the path as chance would. Compare
arms on permuted copies, not on repeats or seeds.

The ROWS lines (all but the first N row, the objective, which stays first) and
the COLUMNS blocks are shuffled with random.Random(SEED). Every column keeps
its own lines and its integer markers. Every other section (NAME, OBJSENSE,
RHS, RANGES, BOUNDS, ...) is kept as it is: those are keyed by name. Comment
and blank lines are dropped.

Usage: permute_mps.py IN.mps[.gz] OUT.mps[.gz] SEED
"""

from __future__ import annotations

import gzip
import random
import sys
from dataclasses import dataclass, field
from pathlib import Path

# Sections written before ROWS, as they are.
HEAD_SECTIONS = ("NAME", "OBJSENSE", "OBJSENCE", "OBJNAME", "ROWS")


def read_lines(path: Path) -> list[str]:
    if path.suffix == ".gz":
        with gzip.open(path, "rt") as f:
            return f.read().splitlines()
    return path.read_text().splitlines()


def write_lines(path: Path, lines: list[str]) -> None:
    text = "\n".join(lines) + "\n"
    if path.suffix == ".gz":
        with gzip.open(path, "wt") as f:
            f.write(text)
    else:
        path.write_text(text)


@dataclass
class Parts:
    """An MPS model cut into what is kept in place and what is shuffled."""

    head: list[str] = field(default_factory=list)  # up to and including the ROWS header
    rows: list[str] = field(default_factory=list)  # the ROWS lines
    # Each column's lines, and whether it sits between integer markers.
    cols: dict[str, tuple[bool, list[str]]] = field(default_factory=dict)
    tail: list[str] = field(default_factory=list)  # RHS, RANGES, BOUNDS, ... and ENDATA


def add_column_line(cols: dict[str, tuple[bool, list[str]]], line: str, integer: bool) -> bool:
    """Files a COLUMNS line under its column; returns whether integer markers are open."""
    t = line.split()
    if len(t) >= 3 and t[1] == "'MARKER'":
        return t[2] == "'INTORG'"
    cols.setdefault(t[0], (integer, []))[1].append(line)
    return integer


def split(lines: list[str]) -> Parts:
    parts = Parts()
    section: str | None = None
    integer = False
    for line in lines:
        if not line.strip() or line.startswith("*"):
            continue
        if not line[0].isspace():
            if section == "ROWS" and line.split()[0] != "COLUMNS":
                # head and tail go before ROWS and after COLUMNS: say so, not move it
                raise ValueError(f"a section between ROWS and COLUMNS: {line!r}")
            section = line.split()[0]
        if section == "COLUMNS":
            if line[0].isspace():  # the header is written again by join()
                integer = add_column_line(parts.cols, line, integer)
        elif section == "ROWS" and line[0].isspace():
            parts.rows.append(line)
        elif section is None or section in HEAD_SECTIONS:
            parts.head.append(line)
        else:
            parts.tail.append(line)
    return parts


def join(parts: Parts, rows: list[str], order: list[str]) -> list[str]:
    """The model's lines with its rows and columns in the given order."""
    out = parts.head + rows + ["COLUMNS"]
    for k, name in enumerate(order):
        is_int, body = parts.cols[name]
        if is_int:
            out.append(f"    M{k}  'MARKER'  'INTORG'")
        out.extend(body)
        if is_int:
            out.append(f"    M{k}  'MARKER'  'INTEND'")
    return out + parts.tail


def permute(lines: list[str], seed: int) -> list[str]:
    """The lines of a row- and column-permuted copy of the MPS model `lines`."""
    parts = split(lines)
    rng = random.Random(seed)
    first_n = next((i for i, r in enumerate(parts.rows) if r.split()[0] == "N"), None)
    obj = [] if first_n is None else [parts.rows[first_n]]
    rest = [r for i, r in enumerate(parts.rows) if i != first_n]
    rng.shuffle(rest)
    order = list(parts.cols)
    rng.shuffle(order)
    return join(parts, obj + rest, order)


def main(argv: list[str]) -> int:
    if len(argv) != 4:
        print(__doc__, file=sys.stderr)
        return 2
    src, dst, seed = Path(argv[1]), Path(argv[2]), int(argv[3])
    write_lines(dst, permute(read_lines(src), seed))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
