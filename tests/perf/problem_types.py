#!/usr/bin/env python3
"""Write public instances of six problem types as MPS, and score two arms on them (#1173).

The types are job shop, warehouse location, aircraft landing, generalised
assignment, multicommodity fixed-charge network design and lot sizing. The files
they come from are in tests/perf/problem_types_sources.csv, each with its URL and
SHA-256. The models are in tests/perf/problem_types_models.csv,
each with the SHA-256 of its MPS file, its known value and its part of the set.

Usage:
  problem_types.py fetch --data DIR                        # the sources, their SHA-256 checked
  problem_types.py draw --data DIR --issue N --count K     # K models a type, into the list
  problem_types.py write --data DIR --models DIR [NAME ...]    # the set's models, or these
  problem_types.py screen --data DIR --models DIR --highs BIN --out DIR ...
                                                           # all listed, mipx against HiGHS
  problem_types.py score RESULTS.csv --limit S             # per part, by type and overall

`write` makes the same bytes each time and checks them against the list. A name
that is not in the list is written too, and said to be unchecked. RESULTS.csv is
as dmiplib.py describes it. `screen` fetches and writes what is missing, then hands
the list and its other options to run_miplib_benchmark.py: the same command goes on
with a run that was cut.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import random
import re
import sys
import tarfile
import urllib.request
import zipfile
from collections import defaultdict
from dataclasses import dataclass, field
from decimal import Decimal
from functools import cache
from pathlib import Path
from typing import TYPE_CHECKING

import dmiplib
import run_miplib_benchmark

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable

HERE = Path(__file__).resolve().parent
SOURCES = HERE / "problem_types_sources.csv"
MODELS = HERE / "problem_types_models.csv"
FIELDS = ("name", "part", "status", "optimum", "sha256", "issue")
Number = int | Decimal


# --- A model, and its MPS file ---


def text(value: Number) -> str:
    """The number in full: no exponent, no trailing zeros, nothing rounded."""
    plain = format(Decimal(value), "f")
    return (plain.rstrip("0").rstrip(".") if "." in plain else plain) or "0"


@dataclass
class Mps:
    """A minimization model. Every column has a finite lower bound and 0 as its default."""

    rows: list[tuple[str, str, Number]] = field(default_factory=list)  # name, sense, right side
    columns: dict[str, list[tuple[str, Number]]] = field(default_factory=dict)
    bounds: dict[str, tuple[Number, Number | None]] = field(default_factory=dict)
    integers: set[str] = field(default_factory=set)

    def column(
        self, name: str, cost: Number = 0, lower: Number = 0, upper: Number | None = None
    ) -> str:
        self.columns[name] = [("cost", cost)] if cost else []
        self.bounds[name] = (lower, upper)
        return name

    def binary(self, name: str, cost: Number = 0) -> str:
        self.integers.add(name)
        return self.column(name, cost, 0, 1)

    def row(
        self, name: str, terms: Iterable[tuple[str, Number]], sense: str, right: Number
    ) -> None:
        self.rows.append((name, sense, right))
        for column, value in terms:
            if value:
                self.columns[column].append((name, value))

    def lines(self, name: str) -> Iterable[str]:
        yield f"NAME {name}"
        yield "ROWS"
        yield " N cost"
        yield from (f" {sense} {row}" for row, sense, _ in self.rows)
        yield "COLUMNS"
        integer = False
        for column, entries in self.columns.items():
            if (column in self.integers) != integer:
                integer = not integer
                yield f" MARKER 'MARKER' '{'INTORG' if integer else 'INTEND'}'"
            # A column without an entry still has to be named once.
            yield from (f" {column} {row} {text(v)}" for row, v in entries or [("cost", 0)])
        if integer:
            yield " MARKER 'MARKER' 'INTEND'"
        yield "RHS"
        yield from (f" rhs {row} {text(right)}" for row, _, right in self.rows if right)
        yield "BOUNDS"
        for column, (lower, upper) in self.bounds.items():
            if lower:
                yield f" LO bnd {column} {text(lower)}"
            if upper is not None:
                yield f" UP bnd {column} {text(upper)}"
        yield "ENDATA"

    def bytes(self, name: str) -> bytes:
        return "".join(f"{line}\n" for line in self.lines(name)).encode()


# --- Job shop ---

Job = list[tuple[int, int]]  # the machine and the time of each operation, in order


def greedy_length(jobs: list[Job]) -> int:
    """The length of a schedule: always the operation that can start first, of the
    job with the most work left on a tie."""
    ready = [0] * len(jobs)
    free: dict[int, int] = defaultdict(int)  # by machine
    step = [0] * len(jobs)
    left = [sum(time for _, time in job) for job in jobs]
    for _ in range(sum(map(len, jobs))):
        _, _, j = min(
            (max(ready[j], free[jobs[j][step[j]][0]]), -left[j], j)
            for j in range(len(jobs))
            if step[j] < len(jobs[j])
        )
        machine, time = jobs[j][step[j]]
        ready[j] = free[machine] = max(ready[j], free[machine]) + time
        left[j] -= time
        step[j] += 1
    return max(ready)


def job_shop(jobs: list[Job]) -> Mps:
    """Start times, an order binary a pair of operations on a machine, the makespan.

    No schedule longer than the greedy one is feasible, which gives each start a
    window and each big-M the least value that these windows allow.
    """
    model = Mps()
    length = greedy_length(jobs)
    model.column("makespan", 1, max(sum(t for _, t in job) for job in jobs), length)
    on_machine: dict[int, list[tuple[int, str, int, int, int]]] = defaultdict(list)
    for j, job in enumerate(jobs):
        head, tail = 0, sum(time for _, time in job)
        for k, (machine, time) in enumerate(job):
            start = model.column(f"s_{j}_{k}", 0, head, length - tail)
            on_machine[machine].append((j, start, time, head, length - tail))
            head, tail = head + time, tail - time
            after = (f"s_{j}_{k + 1}", 1) if k + 1 < len(job) else ("makespan", 1)
            if k + 1 == len(job):
                model.row(f"end_{j}", [after, (start, -1)], "G", time)
        for k, (_, time) in enumerate(job[:-1]):
            model.row(f"next_{j}_{k}", [(f"s_{j}_{k + 1}", 1), (f"s_{j}_{k}", -1)], "G", time)
    for machine, operations in sorted(on_machine.items()):
        for a, (i, first, time_i, early_i, late_i) in enumerate(operations):
            for j, second, time_j, early_j, late_j in operations[a + 1 :]:
                before = model.binary(f"y_{machine}_{i}_{j}")  # i before j
                big = max(0, late_i + time_i - early_j)
                model.row(
                    f"ij_{machine}_{i}_{j}",
                    [(second, 1), (first, -1), (before, -big)], "G", time_i - big,
                )  # fmt: skip
                big = max(0, late_j + time_j - early_i)
                model.row(
                    f"ji_{machine}_{i}_{j}",
                    [(first, 1), (second, -1), (before, big)], "G", time_j,
                )  # fmt: skip
    return model


# --- Capacitated warehouse location ---


@dataclass
class Location:
    capacity: list[Number]
    fixed: list[Number]
    demands: list[Number]
    costs: list[list[Number]]  # by customer, then warehouse: of all of the demand

    def first(self, sites: int, customers: int) -> Location:
        """The problem of the first SITES and CUSTOMERS alone.

        Capacities and fixed costs shrink with the number of customers. At their
        full size a few sites serve so few customers that no capacity matters.
        """
        share = Decimal(customers) / len(self.demands)
        return Location(
            [value * share for value in self.capacity[:sites]],
            [value * share for value in self.fixed[:sites]],
            self.demands[:customers],
            [row[:sites] for row in self.costs[:customers]],
        )


def location(data: Location, single: bool) -> Mps:
    """SINGLE: each customer is served by one warehouse. Otherwise it may be split."""
    model = Mps()
    sites, customers = range(len(data.capacity)), range(len(data.demands))
    for i in sites:
        model.binary(f"y_{i}", data.fixed[i])
    add = model.binary if single else model.column
    for j in customers:
        for i in sites:
            add(f"x_{i}_{j}", data.costs[j][i])
        model.row(f"serve_{j}", [(f"x_{i}_{j}", 1) for i in sites], "E", 1)
    for i in sites:
        load = [(f"x_{i}_{j}", data.demands[j]) for j in customers]
        model.row(f"capacity_{i}", [*load, (f"y_{i}", -data.capacity[i])], "L", 0)
        for j in customers:
            model.row(f"open_{i}_{j}", [(f"x_{i}_{j}", 1), (f"y_{i}", -1)], "L", 0)
    return model


# --- Aircraft landing ---


@dataclass
class Plane:
    earliest: int
    target: int
    latest: int
    early_cost: Number  # a unit of time before the target
    late_cost: Number
    separation: list[int]  # the least time until each other plane lands after it


def landing(planes: list[Plane], runways: int) -> Mps:
    """Landing times with an order binary a pair; planes on different runways are not separated."""
    model = Mps()
    for i, p in enumerate(planes):
        model.column(f"t_{i}", 0, p.earliest, p.latest)
        model.column(f"early_{i}", p.early_cost, 0, p.target - p.earliest)
        model.column(f"late_{i}", p.late_cost, 0, p.latest - p.target)
        times = [(f"t_{i}", 1), (f"early_{i}", 1), (f"late_{i}", -1)]
        model.row(f"target_{i}", times, "E", p.target)
        if runways > 1:
            lanes = [(model.binary(f"r_{i}_{r}"), 1) for r in range(runways)]
            model.row(f"runway_{i}", lanes, "E", 1)
    for i in range(len(planes)):
        for j in range(i + 1, len(planes)):
            separate(model, planes, i, j, runways)
    return model


def separate(model: Mps, planes: list[Plane], i: int, j: int, runways: int) -> None:
    """The rows that keep two planes apart, none if their windows do."""
    # How far `b` could land too early after `a`: the big-M of the row for a before b.
    short = {
        (a, b): planes[a].latest + planes[a].separation[b] - planes[b].earliest
        for a, b in ((i, j), (j, i))
    }
    possible = [(a, b) for a, b in short if planes[a].earliest <= planes[b].latest]
    if any(short[pair] <= 0 for pair in possible):
        return  # one lands first in every solution, and early enough
    together = ""
    if runways > 1:
        together = model.column(f"z_{i}_{j}", 0, 0, 1)
        for r in range(runways):
            both = [(f"r_{i}_{r}", 1), (f"r_{j}_{r}", 1), (together, -1)]
            model.row(f"same_{i}_{j}_{r}", both, "L", 1)
    first = model.binary(f"d_{i}_{j}") if len(possible) == 2 else ""  # i before j
    for a, b in possible:
        gap = planes[a].separation[b]
        terms: list[tuple[str, Number]] = [(f"t_{b}", 1), (f"t_{a}", -1)]
        right = 0 if together else gap
        if together:
            terms.append((together, -gap))
        if first and a == i:  # off unless first is 1
            terms.append((first, -short[a, b]))
            right -= short[a, b]
        elif first:
            terms.append((first, short[a, b]))
        model.row(f"apart_{a}_{b}", terms, "G", right)


# --- Generalised assignment ---


@dataclass
class Assignment:
    costs: list[list[int]]  # by agent, then job
    loads: list[list[int]]
    capacity: list[int]


def assignment(data: Assignment) -> Mps:
    model = Mps()
    agents, jobs = range(len(data.capacity)), range(len(data.costs[0]))
    for i in agents:
        for j in jobs:
            model.binary(f"x_{i}_{j}", data.costs[i][j])
    for j in jobs:
        model.row(f"job_{j}", [(f"x_{i}_{j}", 1) for i in agents], "E", 1)
    for i in agents:
        load = [(f"x_{i}_{j}", data.loads[i][j]) for j in jobs]
        model.row(f"agent_{i}", load, "L", data.capacity[i])
    return model


# --- Multicommodity fixed-charge network design ---


@dataclass
class Design:
    nodes: int
    arcs: list[tuple[int, int, int, int, int]]  # tail, head, unit cost, capacity, fixed cost
    commodities: list[tuple[int, int, int]]  # origin, destination, demand


def network_design(data: Design, strong: bool) -> Mps:
    """STRONG adds a row a commodity and arc: it flows there only if the arc is open."""
    model = Mps()
    for a, (_, _, _, _, fixed) in enumerate(data.arcs):
        model.binary(f"y_{a}", fixed)
    for k, (origin, destination, demand) in enumerate(data.commodities):
        balance: dict[int, list[tuple[str, Number]]] = {n: [] for n in range(1, data.nodes + 1)}
        for a, (tail, head, unit, capacity, _) in enumerate(data.arcs):
            flow = model.column(f"x_{k}_{a}", unit, 0, min(demand, capacity))
            balance[tail].append((flow, 1))
            balance[head].append((flow, -1))
        for node, terms in balance.items():
            supply = demand * ((node == origin) - (node == destination))
            model.row(f"flow_{k}_{node}", terms, "E", supply)
    for a, (_, _, _, capacity, _) in enumerate(data.arcs):
        flows: list[tuple[str, Number]] = [(f"x_{k}_{a}", 1) for k in range(len(data.commodities))]
        model.row(f"capacity_{a}", [*flows, (f"y_{a}", -capacity)], "L", 0)
        if strong:
            for k, (_, _, demand) in enumerate(data.commodities):
                most = min(demand, capacity)
                model.row(f"open_{k}_{a}", [(f"x_{k}_{a}", 1), (f"y_{a}", -most)], "L", 0)
    return model


# --- Lot sizing with setups carried over ---


@dataclass
class LotSizing:
    demands: list[list[Number]]  # by item, then period
    capacity: list[Number]  # by period
    holding: list[Number]  # by item, as are the next three
    unit_time: list[Number]
    setup_cost: list[Number]
    setup_time: list[Number]
    overtime_cost: Number


def lot_sizing(data: LotSizing) -> Mps:
    """The model of the instances' description (Suerie 2002), on one machine.

    The setup of one item may be carried over into the next period, which the
    published values allow. x is the lot, i the stock at the period's end, y the
    setup, w the setup carried into the period, q whether the period may have
    more than one setup, o the overtime.
    """
    model = Mps()
    items, periods = range(len(data.demands)), range(len(data.capacity))
    for t in periods:
        for j in items:
            model.column(f"x_{j}_{t}")
            model.column(f"i_{j}_{t}", data.holding[j])
            model.binary(f"y_{j}_{t}", data.setup_cost[j])
            if t:
                model.binary(f"w_{j}_{t}", -data.setup_cost[j])
        model.column(f"o_{t}", data.overtime_cost)
        if 0 < t < periods[-1]:
            model.column(f"q_{t}", 0, 0, 1)
    for t in periods:
        load: list[tuple[str, Number]] = [(f"o_{t}", -1)]
        for j in items:
            before = [(f"i_{j}_{t - 1}", 1)] if t else []
            flow = [*before, (f"x_{j}_{t}", 1), (f"i_{j}_{t}", -1)]
            model.row(f"stock_{j}_{t}", flow, "E", data.demands[j][t])
            most = sum(data.demands[j][t:])
            model.row(f"setup_{j}_{t}", [(f"x_{j}_{t}", 1), (f"y_{j}_{t}", -most)], "L", 0)
            load += [(f"x_{j}_{t}", data.unit_time[j]), (f"y_{j}_{t}", data.setup_time[j])]
            if t:
                load.append((f"w_{j}_{t}", -data.setup_time[j]))
                model.row(f"had_{j}_{t}", [(f"w_{j}_{t}", 1), (f"y_{j}_{t - 1}", -1)], "L", 0)
                model.row(f"has_{j}_{t}", [(f"w_{j}_{t}", 1), (f"y_{j}_{t}", -1)], "L", 0)
        model.row(f"capacity_{t}", load, "L", data.capacity[t])
        if t:
            model.row(f"carry_{t}", [(f"w_{j}_{t}", 1) for j in items], "L", 1)
        if 0 < t < periods[-1]:
            keep_setup(model, items, t)
    return model


def keep_setup(model: Mps, items: range, t: int) -> None:
    """An item is carried through the whole of period T only if T has no other setup."""
    setups = [(f"y_{j}_{t}", 1) for j in items]
    model.row(f"more_{t}", [*setups, (f"q_{t}", -len(items))], "L", 1)
    for j in items:
        kept = [(f"w_{j}_{t + 1}", 1), (f"w_{j}_{t}", 1), (f"q_{t}", 1)]
        model.row(f"kept_{j}_{t}", kept, "L", 2)


# --- The sources ---


def integers(words: Iterable[str]) -> list[int]:
    return [int(word) for word in words]


def decimals(words: Iterable[str]) -> list[Number]:
    return [Decimal(word) for word in words]


class Words:
    """The words of a file, taken in order."""

    def __init__(self, content: str) -> None:
        self.words = content.split()
        self.at = 0

    def take(self, count: int) -> list[str]:
        self.at += count
        if self.at > len(self.words):
            raise ValueError("the file is too short")
        return self.words[self.at - count : self.at]

    def end(self) -> None:
        if self.at != len(self.words):
            raise ValueError(f"{len(self.words) - self.at} words are left at the file's end")


def read_job_shops(content: str) -> dict[str, list[Job]]:
    """OR-Library's jobshop1: each instance follows a line with its name and one of text."""
    shops = {}
    for part in re.split(r"^ *instance +", content, flags=re.MULTILINE)[1:]:
        name, _, rest = part.partition("\n")
        rows = [r.split() for r in rest.splitlines() if re.fullmatch(r"[\d\s]+", r) and r.strip()]
        (jobs, machines), table = integers(rows[0]), [integers(r) for r in rows[1:]]
        if len(table) != jobs or any(len(r) != 2 * machines for r in table):
            raise ValueError(f"{name} is not {jobs} jobs on {machines} machines")
        shops[name.strip()] = [list(zip(r[::2], r[1::2], strict=True)) for r in table]
    return shops


def read_location(content: str, capacity: int) -> Location:
    """CAPACITY stands in for the word `capacity` in the file."""
    words = Words(content.replace("capacity", str(capacity)))
    sites, customers = integers(words.take(2))
    pairs = [decimals(words.take(2)) for _ in range(sites)]
    rows = [decimals(words.take(1 + sites)) for _ in range(customers)]
    words.end()
    return Location(
        [c for c, _ in pairs], [f for _, f in pairs], [r[0] for r in rows], [r[1:] for r in rows]
    )


def read_planes(content: str) -> list[Plane]:
    words = Words(content)
    count, _ = integers(words.take(2))
    planes = []
    for _ in range(count):
        _, earliest, target, latest = integers(words.take(4))
        early, late = decimals(words.take(2))
        separation = integers(words.take(count))
        planes.append(Plane(earliest, target, latest, early, late, separation))
    words.end()
    return planes


def read_assignments(content: str) -> list[Assignment]:
    words = Words(content)
    problems = []
    for _ in range(int(words.take(1)[0])):
        agents, jobs = integers(words.take(2))
        costs = [integers(words.take(jobs)) for _ in range(agents)]
        loads = [integers(words.take(jobs)) for _ in range(agents)]
        problems.append(Assignment(costs, loads, integers(words.take(agents))))
    words.end()
    return problems


def read_design(content: str) -> Design:
    words = Words(content.partition("\n")[2])  # after the line MULTIGEN.DAT:
    nodes, arcs, commodities = integers(words.take(3))
    rows = [integers(words.take(7)) for _ in range(arcs)]
    design = Design(
        nodes,
        [(tail, head, unit, capacity, fixed) for tail, head, unit, capacity, fixed, *_ in rows],
        [tuple(integers(words.take(3))) for _ in range(commodities)],  # type: ignore[misc]
    )
    words.end()
    return design


def read_lot_sizing(files: dict[str, str]) -> LotSizing:
    """FILES are the instance's .prn files by name, in lower case."""

    def numbers(name: str) -> list[Number]:
        # Some files end with a DOS end-of-file character.
        return decimals(re.split(r"[,\s\x1a]+", files[f"{name}.prn"].strip(", \r\n\x1a")))

    def by_item(name: str) -> list[Number]:
        """Rows of machine, item and value."""
        values = numbers(name)
        if values[1::3] != list(range(1, items + 1)):
            raise ValueError(f"{name} does not list the items in order")
        return values[2::3]

    items, periods, machines = map(int, numbers("index"))
    if machines != 1 or any(numbers("l0")) or any(numbers("lt")):
        raise ValueError("not one machine without stock at the start and the end")
    demands = numbers("p-bedarf")
    lots = LotSizing(
        [demands[j * periods : (j + 1) * periods] for j in range(items)],
        numbers("kapaz"),
        numbers("lagkost"),
        by_item("prodkoef"),
        numbers("ruestk"),
        by_item("ruestz"),
        numbers("ueber-ks")[0],
    )
    if len(demands) != items * periods or len(lots.capacity) != periods:
        raise ValueError(f"not {items} items over {periods} periods")
    return lots


def is_listed(content: bytes, row: dmiplib.Row) -> bool:
    return hashlib.sha256(content).hexdigest() == row["sha256"]


class Data:
    """The sources in a folder, each checked against its SHA-256 when it is first read."""

    def __init__(self, folder: Path, sources: Path = SOURCES) -> None:
        self.folder = folder
        self.sources = {r["file"]: r for r in dmiplib.read_csv(sources)}
        self.text = cache(self._text)
        self.archive = cache(self._archive)
        self.lots = cache(self._lots)

    def raw(self, file: str) -> bytes:
        path = self.folder / file
        if not path.is_file():
            raise SystemExit(f"{path} is missing: run `problem_types.py fetch` first")
        content = path.read_bytes()
        if not is_listed(content, self.sources[file]):
            raise SystemExit(f"{path} is not the source listed: run `problem_types.py fetch`")
        return content

    def _text(self, file: str) -> str:
        return self.raw(file).decode("latin-1")

    def _archive(self, file: str) -> dict[str, str]:
        """The files of an archive by their names without folders. Nothing is unpacked to disk."""
        return {
            name.rpartition("/")[2]: content.decode("latin-1")
            for name, content in members(self.raw(file), file).items()
        }

    def _lots(self, group: str) -> dict[str, dict[str, str]]:
        """The lot sizing instances of a group, data or datam: the files of each by name."""
        outer = members(self.raw("testdata.tar.bz2"), "testdata.tar.bz2")
        instances: dict[str, dict[str, str]] = defaultdict(dict)
        for name, content in members(outer[f"testdata/{group}.tar.bz2"], ".tar").items():
            instance, _, file = name.partition("/")
            instances[instance][file.lower()] = content.decode("latin-1")
        return instances

    def fetch(self) -> None:
        self.folder.mkdir(parents=True, exist_ok=True)
        for file, source in self.sources.items():
            path = self.folder / file
            if path.is_file() and is_listed(path.read_bytes(), source):
                continue
            request = urllib.request.Request(source["url"], headers={"User-Agent": "curl/8"})
            with urllib.request.urlopen(request, timeout=60) as response:
                content = response.read()
            if not is_listed(content, source):
                raise SystemExit(f"{source['url']} is not the source listed: its SHA-256 differs")
            path.write_bytes(content)


def members(content: bytes, name: str) -> dict[str, bytes]:
    if name.endswith(".zip"):
        with zipfile.ZipFile(io.BytesIO(content)) as z:
            return {n: z.read(n) for n in z.namelist() if not n.endswith("/")}
    with tarfile.open(fileobj=io.BytesIO(content)) as t:
        return {m.name: t.extractfile(m).read() for m in t if m.isfile()}  # type: ignore[union-attr]


# --- The models a type offers ---


@dataclass(frozen=True)
class Candidate:
    """A model that a draw may take. Those of one GROUP, formulations of an
    instance, are drawn together."""

    name: str
    size: str  # a draw spreads over these
    build: Callable[[Data], Mps]
    group: str = ""


# Jobs and machines, the instances, and how many of their jobs to take: with all
# of them hardly any is solved in minutes. Known values are for all jobs only.
FIVE_MACHINES = [f"la{n:02}" for n in range(1, 16)]
TEN_MACHINES = [
    "abz5", "abz6", "ft10", *(f"la{n}" for n in range(16, 21)),
    *(f"orb{n:02}" for n in range(1, 11)),
]  # fmt: skip
SHOPS = {
    "8x5": (FIVE_MACHINES, 8),
    "9x5": (FIVE_MACHINES, 9),
    "10x5": (FIVE_MACHINES[:5], 10),
    "7x10": (TEN_MACHINES, 7),
    "8x10": (TEN_MACHINES, 8),
    "10x10": (TEN_MACHINES, 10),
}


def shop_candidates() -> list[Candidate]:
    def build(name: str, count: int) -> Callable[[Data], Mps]:
        return lambda data: job_shop(read_job_shops(data.text("jobshop1.txt"))[name][:count])

    return [
        Candidate(f"jobshop-{name}-{count}", size, build(name, count))
        for size, (names, count) in SHOPS.items()
        for name in names
    ]


# The files hold 100 sites and 1000 customers, whose models take over a minute at the
# root, so a model takes the first sites and customers. OR-Library's other files, cap41
# to cap134, and its small assignment problems are left out: they take two seconds at most.
CAPACITIES = {
    "capa": (8000, 10000, 12000, 14000),
    "capb": (5000, 6000, 7000, 8000),
    "capc": (5000, 5750, 6500, 7250),
}
LOCATION_SIZES = ((50, 200), (50, 400), (100, 400), (100, 1000))


def location_candidates() -> list[Candidate]:
    def build(file: str, capacity: int, size: tuple[int, int], single: bool) -> Callable[..., Mps]:
        def model(data: Data) -> Mps:
            return location(read_location(data.text(f"{file}.txt"), capacity).first(*size), single)

        return model

    return [
        Candidate(
            f"location-{file}-{capacity}-{sites}x{customers}-{kind}",
            f"{sites}x{customers} {kind}",
            build(file, capacity, (sites, customers), kind == "single"),
        )
        for kind in ("split", "single")
        for sites, customers in LOCATION_SIZES
        for file, capacities in CAPACITIES.items()
        for capacity in capacities
    ]


# Files airland1 to airland13, and how many of their planes to take.
PLANES = {
    **{file: (n,) for file, n in enumerate((10, 15, 20, 20, 20, 30, 44, 50), 1)},
    9: (30, 50, 100), 10: (30, 50, 150), 11: (30, 50), 12: (30, 50), 13: (30, 50),
}  # fmt: skip


def landing_candidates() -> list[Candidate]:
    def build(file: int, count: int, runways: int) -> Callable[[Data], Mps]:
        # A plane's separations from the planes left out are not read.
        return lambda data: landing(read_planes(data.text(f"airland{file}.txt"))[:count], runways)

    return [
        Candidate(f"landing-{file}-{count}-r{runways}", str(count), build(file, count, runways))
        for file, counts in PLANES.items()
        for count in counts
        for runways in range(1, 4)
    ]


AGENTS_JOBS = ((5, 100), (5, 200), (10, 100), (10, 200), (20, 100), (20, 200))


def assignment_candidates() -> list[Candidate]:
    def build(kind: str, number: int) -> Callable[[Data], Mps]:
        return lambda data: assignment(read_assignments(data.text(f"gap{kind}.txt"))[number])

    return [
        Candidate(f"assign-{kind}-{m}-{n}", f"{kind} {m}x{n}", build(kind, at))
        for kind in "abcd"
        for at, (m, n) in enumerate(AGENTS_JOBS)
    ]


# Nodes, arcs and commodities as the names say, before double arcs were left out.
C_SIZES = {
    "20-230-40": (33, 35, 36, 41, 42, 43, 44),
    "20-230-200": (37, 38, 39, 40, 45, 46, 47, 48),
    "30-520-100": (49, 50, 51, 52),
    "30-520-400": (53, 54, 55, 56),
    "30-700-100": (57, 58, 59, 60),
    "30-700-400": (61, 62, 63, 64),
}
C_PLUS = (
    "25_100_10_F_L_5", "25_100_10_F_T_5", "25_100_10_V_L_5",
    "25_100_30_F_L_5", "25_100_30_F_T_5", "25_100_30_V_T_5",
    "100_400_10_F_L_10", "100_400_10_F_T_10", "100_400_10_V_L_10",
    "100_400_30_F_L_10", "100_400_30_F_T_10", "100_400_30_V_T_10",
)  # fmt: skip


def design_candidates() -> list[Candidate]:
    def build(archive: str, file: str, strong: bool) -> Callable[[Data], Mps]:
        return lambda data: network_design(read_design(data.archive(archive)[file]), strong)

    files = [(size, "C.tgz", f"c{n}") for size, names in C_SIZES.items() for n in names]
    files += [("-".join(n.split("_")[:3]), "CPlus.tgz", f"c{n}") for n in C_PLUS]
    files += [(f"r{x:02}", "R.tgz", f"r{x:02}.{y}") for x in range(1, 19) for y in range(1, 10)]
    return [
        Candidate(f"netdesign-{name}-{kind}", size, build(archive, f"{name}.dow", strong), name)
        for size, archive, name in files
        for kind, strong in (("weak", False), ("strong", True))
    ]


# Items and periods, with the first and the last number of the instances of this size.
LOTS = {
    "data": {
        "10x20": (401, 580), "20x20": (581, 760), "30x20": (761, 940),
        "12x15": (351, 355), "24x15": (356, 360), "6x30": (361, 365),
        "12x30": (366, 370), "24x30": (371, 375),
    },
    "datam": {"4x20": (401, 580), "6x20": (581, 760), "8x20": (761, 940)},
}  # fmt: skip


def lot_candidates() -> list[Candidate]:
    def build(group: str, instance: str) -> Callable[[Data], Mps]:
        return lambda data: lot_sizing(read_lot_sizing(data.lots(group)[instance]))

    return [
        Candidate(f"lotsize-{group}-{n}", f"{group} {size}", build(group, f"test{n:04}"))
        for group, sizes in LOTS.items()
        for size, (first, last) in sizes.items()
        for n in range(first, last + 1)
    ]


TYPES: dict[str, Callable[[], list[Candidate]]] = {
    "jobshop": shop_candidates,
    "location": location_candidates,
    "landing": landing_candidates,
    "assign": assignment_candidates,
    "netdesign": design_candidates,
    "lotsize": lot_candidates,
}


def candidate(name: str) -> Candidate:
    of_type = TYPES.get(dmiplib.problem_type(name))
    for c in of_type() if of_type else ():
        if c.name == name:
            return c
    raise SystemExit(f"no model is named {name}")


# --- The commands ---


def pick(candidates: list[Candidate], count: int, seed: str) -> list[Candidate]:
    """COUNT models, one of each size in turn until all are taken, in the type's order.

    The models of a group count each, but are taken together or not at all.
    """
    rng = random.Random(seed)
    sizes: dict[str, dict[str, list[Candidate]]] = defaultdict(lambda: defaultdict(list))
    for c in candidates:
        sizes[c.size][c.group or c.name].append(c)
    queues = []
    for groups in sizes.values():
        queue = list(groups.values())
        rng.shuffle(queue)
        queues.append(queue)
    rng.shuffle(queues)
    taken: set[str] = set()
    while any(queues):
        for queue in queues:
            if queue and len(taken) + len(queue[-1]) <= count:
                taken |= {c.name for c in queue.pop()}
            else:
                queue.clear()
    return [c for c in candidates if c.name in taken]


def read_list(path: Path) -> dict[str, dmiplib.Row]:
    return {r["name"]: r for r in dmiplib.read_csv(path)}


def draw(args: argparse.Namespace) -> None:
    """Adds the models to the list, without a part or a known value."""
    data = Data(args.data, args.sources)
    listed = read_list(args.list)
    for kind in args.type or TYPES:
        left = [c for c in TYPES[kind]() if c.name not in listed]
        for c in pick(left, args.count, f"{args.issue} {kind}"):
            digest = hashlib.sha256(c.build(data).bytes(c.name)).hexdigest()
            row = (c.name, "", "unknown", "", digest, str(args.issue))
            listed[c.name] = dict(zip(FIELDS, row, strict=True))
    with args.list.open("w", newline="") as f:
        writer = csv.DictWriter(f, FIELDS, lineterminator="\n")
        writer.writeheader()
        writer.writerows(listed.values())


def write(args: argparse.Namespace) -> None:
    data = Data(args.data, args.sources)
    listed = read_list(args.list)
    args.models.mkdir(parents=True, exist_ok=True)
    for name in args.names or [n for n, r in listed.items() if r["part"] or args.all]:
        path = args.models / f"{name}.mps"
        if name in listed and path.is_file() and is_listed(path.read_bytes(), listed[name]):
            continue
        content = candidate(name).build(data).bytes(name)
        if name not in listed:
            print(f"{name} is not in the list: its SHA-256 is unchecked", file=sys.stderr)
        elif not is_listed(content, listed[name]):
            raise SystemExit(f"{name} is not the model listed: its SHA-256 differs")
        path.write_bytes(content)


def screen(args: argparse.Namespace, options: list[str]) -> int:
    """Solves every model listed, in a part or not, with both solvers."""
    options = [*options, "--list", str(args.list), "--models", str(args.models)]
    run_miplib_benchmark.parse_args(options)  # refuses a wrong one before the work
    Data(args.data, args.sources).fetch()
    args.names, args.all = [], True
    write(args)
    return run_miplib_benchmark.main(options)


def score(rows: list[dmiplib.Row], limit: float, listed: dict[str, dmiplib.Row]) -> str:
    """Each part's score on its own, by dmiplib.py's rule."""
    parts: dict[str, list[dmiplib.Row]] = defaultdict(list)
    for row in rows:
        if row["name"] not in listed or not listed[row["name"]]["part"]:
            raise SystemExit(f"{row['name']} is in no part of the set")
        parts[listed[row["name"]]["part"]].append(row)
    return "\n\n".join(
        f"Part: {part}\n\n{dmiplib.score(parts[part], limit)}"
        for part in dmiplib.PARTS
        if part in parts
    )


def parse_args(argv: list[str] | None) -> tuple[argparse.Namespace, list[str]]:
    """The arguments, and for `screen` those that are the runner's."""
    parser = argparse.ArgumentParser(description=(__doc__ or "").partition("\n")[0])
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("fetch", "draw", "write", "screen"):
        command = commands.add_parser(name)
        command.add_argument("--data", type=Path, required=True, help="folder for the sources")
        command.add_argument("--sources", type=Path, default=SOURCES)
        if name != "fetch":
            command.add_argument("--list", type=Path, default=MODELS)
        if name == "draw":
            command.add_argument("--issue", type=int, required=True, help="the draw's seed")
            command.add_argument("--count", type=int, required=True, help="models of each type")
            command.add_argument("--type", choices=TYPES, action="append", help="only this type")
        if name in ("write", "screen"):
            command.add_argument("--models", type=Path, required=True, help="folder for the MPS")
        if name == "write":
            command.add_argument("--all", action="store_true", help="those in no part too")
            command.add_argument("names", nargs="*", metavar="NAME")
    scorer = commands.add_parser("score")
    scorer.add_argument("results", type=Path)
    scorer.add_argument("--limit", type=float, required=True, help="the time limit, seconds")
    scorer.add_argument("--list", type=Path, default=MODELS)
    args, options = parser.parse_known_args(argv)
    if options and args.command != "screen":
        parser.error(f"unrecognized arguments: {' '.join(options)}")
    return args, options


def main(argv: list[str] | None = None) -> int:
    args, options = parse_args(argv)
    if args.command == "screen":
        return screen(args, options)
    if args.command == "fetch":
        Data(args.data, args.sources).fetch()
    elif args.command == "draw":
        draw(args)
    elif args.command == "write":
        write(args)
    else:
        print(score(dmiplib.read_csv(args.results), args.limit, read_list(args.list)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
