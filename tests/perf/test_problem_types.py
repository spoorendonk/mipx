"""Tests for problem_types.py: each model against an optimum found by enumeration (#1173).

HiGHS solves the tiny models, so that mipx is not what vouches for them.
"""

from __future__ import annotations

import hashlib
import io
import itertools
import math
import tarfile
from collections import Counter
from decimal import Decimal
from typing import TYPE_CHECKING

import dmiplib
import highspy
import problem_types as pt
import pytest
from highs_panel_report import check_point, read_model

if TYPE_CHECKING:
    from collections.abc import Iterator
    from pathlib import Path


@pytest.fixture
def optimum(tmp_path: Path):  # noqa: ANN201
    """Solves a model from its MPS file; the point is checked by the benches' own reader."""

    def solve(model: pt.Mps) -> float:
        path = tmp_path / "tiny.mps"
        path.write_bytes(model.bytes("tiny"))
        highs = highspy.Highs()
        highs.silent()
        highs.setOptionValue("mip_rel_gap", 0.0)
        assert highs.readModel(str(path)) == highspy.HighsStatus.kOk
        highs.run()
        if highs.getModelStatus() != highspy.HighsModelStatus.kOptimal:
            return math.inf
        value = highs.getInfo().objective_function_value
        names = [highs.getColName(i)[1] for i in range(highs.getNumCol())]
        point = dict(zip(names, highs.getSolution().col_value, strict=True))
        objective, violation = check_point(read_model(path), point)
        assert violation < 1e-6
        assert objective == pytest.approx(value)
        return value

    return solve


# --- Job shop ---

SHOP = [[(0, 3), (1, 2), (2, 2)], [(1, 4), (0, 1), (2, 3)], [(2, 2), (1, 3), (0, 4)]]


def shortest_shop(jobs: list[pt.Job]) -> int:
    """The best over all orders of the jobs on each machine."""
    machines = sorted({m for job in jobs for m, _ in job})
    best = 10**9
    for orders in itertools.product(itertools.permutations(range(len(jobs))), repeat=len(machines)):
        queue = {m: list(order) for m, order in zip(machines, orders, strict=True)}
        ready, free, step = [0] * len(jobs), dict.fromkeys(machines, 0), [0] * len(jobs)
        moved = True
        while moved:
            moved = False
            for j, job in enumerate(jobs):
                if step[j] < len(job) and queue[job[step[j]][0]][0] == j:
                    machine, time = job[step[j]]
                    ready[j] = free[machine] = max(ready[j], free[machine]) + time
                    queue[machine].pop(0)
                    step[j] += 1
                    moved = True
        if all(s == len(job) for s, job in zip(step, jobs, strict=True)):  # else a deadlock
            best = min(best, max(ready))
    return best


@pytest.mark.parametrize("last", [4, 1, 9])
def test_job_shop(optimum, last: int) -> None:
    jobs = [*SHOP[:2], [*SHOP[2][:2], (0, last)]]
    best = shortest_shop(jobs)
    assert best <= pt.greedy_length(jobs)
    assert optimum(pt.job_shop(jobs)) == pytest.approx(best)


# --- Location, with whole units, as an optimum has them ---


def cheapest_sites(data: pt.Location, single: bool) -> float:
    sites = range(len(data.capacity))

    def splits(demand: int) -> list[tuple[int, ...]]:
        every = itertools.product(range(demand + 1), repeat=len(data.capacity))
        return [s for s in every if sum(s) == demand and (not single or max(s) == demand)]

    best = math.inf
    for shares in itertools.product(*(splits(int(d)) for d in data.demands)):
        load = [sum(s[i] for s in shares) for i in sites]
        if any(load[i] > data.capacity[i] for i in sites):
            continue
        cost = sum(data.fixed[i] for i in sites if load[i])
        for share, demand, costs in zip(shares, data.demands, data.costs, strict=True):
            cost += sum(costs[i] * share[i] / demand for i in sites)
        best = min(best, float(cost))
    return best


def test_location_split_and_single_source(optimum) -> None:
    numbers = "3 3  4 7.5  4 6  5 12.  3 3 9 12  2 8 2 5  2 6.5 7 1"
    data = pt.read_location(numbers, 0)
    assert data.fixed == [Decimal("7.5"), 6, 12]
    split, single = (cheapest_sites(data, s) for s in (False, True))
    assert split < single
    assert optimum(pt.location(data, single=False)) == pytest.approx(split)
    assert optimum(pt.location(data, single=True)) == pytest.approx(single)


def test_a_cut_location_problem_keeps_its_proportions() -> None:
    whole = pt.Location([60, 80, 50], [9, 8, 7], [10, 20, 30, 40], [[1, 2, 3]] * 4)
    assert whole.first(3, 4) == whole
    assert whole.first(2, 1) == pt.Location([15, 20], [Decimal("2.25"), 2], [10], [[1, 2]])


# --- Aircraft landing ---


def cheapest_landing(planes: list[pt.Plane], runways: int) -> float:
    windows = [range(p.earliest, p.latest + 1) for p in planes]
    pairs = list(itertools.permutations(range(len(planes)), 2))
    best = math.inf
    for lanes in itertools.product(range(runways), repeat=len(planes)):
        for times in itertools.product(*windows):
            if all(
                lanes[a] != lanes[b]
                or times[a] > times[b]
                or (times[a] < times[b] and times[b] - times[a] >= planes[a].separation[b])
                for a, b in pairs
            ):
                cost = sum(
                    p.early_cost * max(0, p.target - t) + p.late_cost * max(0, t - p.target)
                    for p, t in zip(planes, times, strict=True)
                )
                best = min(best, float(cost))
    return best


@pytest.mark.parametrize("runways", [1, 2, 3])
def test_landing(optimum, runways: int) -> None:
    # The separations are not symmetric, and the last plane's window is after the first one's.
    planes = pt.read_planes(
        "4 10  0 1 3 6 2 1.5  9 4 3 2   0 2 3 8 1 2  2 9 5 2   0 2 4 9 3 1  3 1 9 4"
        "   0 8 9 12 5 5  1 1 1 9"
    )
    best = cheapest_landing(planes, runways)
    assert optimum(pt.landing(planes, runways)) == pytest.approx(best)
    assert (best > 0) == (runways < 3)


def test_landing_leaves_out_what_the_windows_settle() -> None:
    apart = [pt.Plane(0, 1, 2, 1, 1, [0, 3]), pt.Plane(5, 6, 9, 1, 1, [3, 0])]
    assert not pt.landing(apart, 1).integers
    near = [apart[0], pt.Plane(4, 6, 9, 1, 1, [3, 0])]  # one order, but not far enough
    model = pt.landing(near, 1)
    assert not model.integers
    assert ("apart_0_1", "G", 3) in model.rows


# --- Generalised assignment ---


def test_assignment(optimum) -> None:
    content = "1  3 5  4 8 1 6 3  7 2 5 5 9  3 6 4 2 8  5 3 6 4 5  2 6 3 7 4  6 4 5 3 5  8 9 7"
    (data,) = pt.read_assignments(content)
    best = math.inf
    for agents in itertools.product(range(3), repeat=5):
        load = Counter()
        for j, i in enumerate(agents):
            load[i] += data.loads[i][j]
        if all(load[i] <= data.capacity[i] for i in range(3)):
            best = min(best, sum(data.costs[i][j] for j, i in enumerate(agents)))
    assert optimum(pt.assignment(data)) == pytest.approx(best)


# --- Network design: unit by unit over the paths ---

DESIGN = """ MULTIGEN.DAT:
 4 6 2
 1 2 2 3 10 1 1
 1 3 1 2 14 1 2
 2 3 1 4 3 1 3
 2 4 6 3 9 1 4
 3 4 1 4 11 1 5
 3 2 1 2 4 1 6
 1 4 3
 2 4 2
"""


def paths(design: pt.Design, at: int, to: int, seen: tuple[int, ...] = ()) -> Iterator[tuple]:
    if at == to:
        yield ()
    for a, (tail, head, *_) in enumerate(design.arcs):
        if tail == at and head not in seen:
            for rest in paths(design, head, to, (*seen, at)):
                yield (a, *rest)


def test_network_design_has_one_optimum_in_both_formulations(optimum) -> None:
    design = pt.read_design(DESIGN)
    units = [
        itertools.combinations_with_replacement(list(paths(design, o, d)), demand)
        for o, d, demand in design.commodities
    ]
    best = math.inf
    for choice in itertools.product(*units):
        flow = Counter(a for of in choice for path in of for a in path)
        if all(flow[a] <= arc[3] for a, arc in enumerate(design.arcs)):
            best = min(
                best, sum(design.arcs[a][2] * f + design.arcs[a][4] for a, f in flow.items())
            )
    weak, strong = (pt.network_design(design, s) for s in (False, True))
    assert optimum(weak) == pytest.approx(best)
    assert optimum(strong) == pytest.approx(best)
    assert len(strong.rows) == len(weak.rows) + 6 * 2


# --- Lot sizing ---


def cheapest_lots(data: pt.LotSizing) -> float:
    """Over all lots in whole units, and the item whose setup each period hands on."""
    items, periods = len(data.demands), len(data.capacity)
    plans = []
    for demand in data.demands:
        lots = itertools.product(range(int(sum(demand)) + 1), repeat=periods)
        plans.append(
            [
                x for x in lots
                if sum(x) == sum(demand)
                and all(sum(x[: t + 1]) >= sum(demand[: t + 1]) for t in range(periods))
            ]
        )  # fmt: skip
    best = math.inf
    for lots in itertools.product(*plans):
        stock = sum(
            data.holding[j] * (sum(lots[j][: t + 1]) - sum(data.demands[j][: t + 1]))
            for j in range(items)
            for t in range(periods)
        )
        for kept in itertools.product((None, *range(items)), repeat=periods - 1):
            state, cost = (None, *kept, None), stock
            for t in range(periods):
                made = {j for j in range(items) if lots[j][t]} | {state[t + 1]} - {None}
                setups = made - {state[t]}
                if state[t] == state[t + 1] and setups:
                    setups = made  # its setup is lost to the others in between
                time = sum(data.unit_time[j] * lots[j][t] for j in range(items))
                time += sum(data.setup_time[j] for j in setups)
                cost += sum(data.setup_cost[j] for j in setups)
                cost += data.overtime_cost * max(0, time - data.capacity[t])
            best = min(best, float(cost))
    return best


def lot_files(**changed: str) -> dict[str, str]:
    files = {
        "index": "2, 3, 1", "p-bedarf": "2.00, 1.00, 2.00 \n1.00, 2.00, 1.00 \n",
        "kapaz": "6, 5, 6 \n\x1a", "lagkost": "1.50, 1.00 ", "l0": "0, 0", "lt": "0, 0",
        "prodkoef": "1, 1, 1.00 \n 1, 2, 1.00 \n", "ruestk": "9.00 \n 7.00 \n",
        "ruestz": "1, 1, 2.00 \n 1, 2, 1.00 \n", "ueber-ks": "50",
    }  # fmt: skip
    return {f"{name}.prn": content for name, content in (files | changed).items()}


@pytest.mark.parametrize("capacity", ["6, 5, 6", "4, 4, 4", "9, 1, 9", "3, 3, 3"])
def test_lot_sizing_carries_setups_over(optimum, capacity: str) -> None:
    data = pt.read_lot_sizing(lot_files(kapaz=capacity))
    assert optimum(pt.lot_sizing(data)) == pytest.approx(cheapest_lots(data))


def test_lot_sizing_refuses_what_the_model_lacks() -> None:
    with pytest.raises(ValueError, match="stock"):
        pt.read_lot_sizing(lot_files(l0="0, 4"))
    with pytest.raises(ValueError, match="periods"):
        pt.read_lot_sizing(lot_files(kapaz="6, 5"))


# --- The files ---


def test_the_mps_file_is_exact_and_the_same_each_time() -> None:
    assert [pt.text(Decimal(v)) for v in ("6739.72500", "7500.", "0.0", "1E+3", "-0.5")] == [
        "6739.725", "7500", "0", "1000", "-0.5",
    ]  # fmt: skip
    model = pt.Mps()
    model.column("a", 3, 2)
    model.binary("b")
    model.column("c", 1, -1, 4)
    model.row("r", [("a", 1), ("b", 0), ("c", Decimal("0.10"))], "G", 5)
    assert model.bytes("m").decode().splitlines() == [
        "NAME m", "ROWS", " N cost", " G r", "COLUMNS", " a cost 3", " a r 1",
        " MARKER 'MARKER' 'INTORG'", " b cost 0", " MARKER 'MARKER' 'INTEND'",
        " c cost 1", " c r 0.1", "RHS", " rhs r 5", "BOUNDS", " LO bnd a 2",
        " UP bnd b 1", " LO bnd c -1", " UP bnd c 4", "ENDATA",
    ]  # fmt: skip


def test_job_shops_are_read_by_name() -> None:
    content = "text\n instance ab1\n\n +++\n A 2x2 instance\n 2 2\n 0 5 1 6\n 1 7 0 8\n +++\n"
    content += " instance ab2\n +++\n Other\n 1 2\n 1 3 0 4\n"
    assert pt.read_job_shops(content) == {
        "ab1": [[(0, 5), (1, 6)], [(1, 7), (0, 8)]],
        "ab2": [[(1, 3), (0, 4)]],
    }
    with pytest.raises(ValueError, match="ab1"):
        pt.read_job_shops(content.replace(" 1 7 0 8\n", ""))


def test_a_short_or_long_file_is_refused() -> None:
    with pytest.raises(ValueError, match="too short"):
        pt.read_location("1 1 5 5 3", 0)
    with pytest.raises(ValueError, match="1 words are left"):
        pt.read_location("1 1 5 5 3 4 9", 0)
    assert pt.read_location("1 1 capacity 5 3 4", 70).capacity == [70]


# --- Candidates, draws and the list ---


def test_every_type_names_each_model_once() -> None:
    for kind, candidates in pt.TYPES.items():
        names = [c.name for c in candidates()]
        assert len(names) == len(set(names)) >= 24
        assert {dmiplib.problem_type(n) for n in names} == {kind}
    assert pt.candidate("landing-9-100-r2").size == "100"
    with pytest.raises(SystemExit, match="landing-14-30-r1"):
        pt.candidate("landing-14-30-r1")


def test_a_draw_spreads_over_the_sizes_and_keeps_formulations_together() -> None:
    def shops(seed: str) -> list[str]:
        return [c.name for c in pt.pick(pt.shop_candidates(), 24, seed)]

    sizes = Counter(pt.candidate(name).size for name in shops("1 jobshop"))
    assert sizes == dict.fromkeys(pt.SHOPS, 4)
    assert shops("1 jobshop") == shops("1 jobshop")
    assert shops("1 jobshop") != shops("2 jobshop")
    designs = pt.pick(pt.design_candidates(), 29, "1 netdesign")
    assert len(designs) == 28  # no half pair
    assert set(Counter(c.group for c in designs).values()) == {2}
    assert len(pt.pick(pt.shop_candidates(), 99, "1 jobshop")) == len(pt.shop_candidates())


@pytest.fixture
def place(tmp_path: Path) -> Path:
    """A folder of sources with one location file, and an empty list."""
    (tmp_path / "data").mkdir()
    rows = []
    for name in ("cap41", "cap61"):
        content = b"2 1 capacity 3 4 2 3 5 6"
        (tmp_path / "origin").mkdir(exist_ok=True)
        (tmp_path / "origin" / f"{name}.txt").write_bytes(content)
        url = (tmp_path / "origin" / f"{name}.txt").as_uri()
        rows.append(f"{name}.txt,{url},{hashlib.sha256(content).hexdigest()}\n")
    (tmp_path / "sources.csv").write_text("file,url,sha256\n" + "".join(rows))
    (tmp_path / "list.csv").write_text(",".join(pt.FIELDS) + "\n")
    return tmp_path


def run(place: Path, command: str, *args: str) -> int:
    common = ["--data", str(place / "data"), "--sources", str(place / "sources.csv")]
    if command != "fetch":
        common += ["--list", str(place / "list.csv")]
    return pt.main([command, *common, *args])


@pytest.fixture
def _two(monkeypatch: pytest.MonkeyPatch) -> None:
    """The location type offers two models only, from a source of `place`."""

    def build(data: pt.Data) -> pt.Mps:
        return pt.location(pt.read_location(data.text("cap41.txt"), 5), single=False)

    two = [pt.Candidate(f"location-{n}", "s", build) for n in "ab"]
    monkeypatch.setitem(pt.TYPES, "location", lambda: two)


@pytest.mark.usefixtures("_two")
def test_draw_and_write(place: Path) -> None:
    with pytest.raises(SystemExit, match="fetch"):
        run(place, "draw", "--issue", "7", "--count", "1", "--type", "location")
    run(place, "fetch")
    for _ in range(2):
        run(place, "draw", "--issue", "7", "--count", "1", "--type", "location")
    rows = dmiplib.read_csv(place / "list.csv")
    assert sorted(r["name"] for r in rows) == ["location-a", "location-b"]  # never one twice
    models = place / "models"
    run(place, "write", "--models", str(models))
    assert not list(models.iterdir())  # none is in a part yet
    run(place, "write", "--models", str(models), "--all")
    for row in rows:
        content = (models / f"{row['name']}.mps").read_bytes()
        assert hashlib.sha256(content).hexdigest() == row["sha256"]
    text = (place / "list.csv").read_text()
    (place / "list.csv").write_text(text.replace(rows[0]["sha256"], "0" * 64))
    with pytest.raises(SystemExit, match="SHA-256"):
        run(place, "write", "--models", str(models), rows[0]["name"])


@pytest.mark.usefixtures("_two")
def test_screen_gets_all_models_and_runs_them(place: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    calls = []
    monkeypatch.setattr(
        pt.run_miplib_benchmark, "main", lambda options: calls.append(options) or 3
    )  # the exit code while pairs are left
    run(place, "fetch")
    run(place, "draw", "--issue", "7", "--count", "2", "--type", "location")
    (place / "data" / "cap41.txt").unlink()
    models = place / "models"
    options = ["--highs", "bin/highs", "--out", str(place / "out"), "--jobs", "8"]
    for _ in range(2):  # the second time everything is there
        assert run(place, "screen", "--models", str(models), *options) == 3
    assert sorted(p.name for p in models.iterdir()) == ["location-a.mps", "location-b.mps"]
    handed = [*options, "--list", str(place / "list.csv"), "--models", str(models)]
    assert calls == [handed, handed]
    (models / "location-a.mps").write_text("cut short")
    run(place, "screen", "--models", str(models), *options)
    assert (models / "location-a.mps").read_text().endswith("ENDATA\n")
    for command in ("screen", "write"):
        with pytest.raises(SystemExit):
            run(place, command, "--models", str(models), *options, "--no-such-option")


def test_a_changed_source_is_refused(place: Path) -> None:
    run(place, "fetch")
    (place / "data" / "cap61.txt").write_text("cut sho")
    with pytest.raises(SystemExit, match="fetch"):
        pt.Data(place / "data", place / "sources.csv").raw("cap61.txt")
    run(place, "fetch")  # gets it again
    assert (place / "data" / "cap61.txt").read_bytes() == b"2 1 capacity 3 4 2 3 5 6"
    (place / "data" / "cap61.txt").unlink()
    (place / "origin" / "cap61.txt").write_text("an error page")
    with pytest.raises(SystemExit, match="SHA-256"):
        run(place, "fetch")
    assert not (place / "data" / "cap61.txt").exists()


def test_archives_are_read_in_memory(tmp_path: Path) -> None:
    def tar(files: dict[str, bytes]) -> bytes:
        out = io.BytesIO()
        with tarfile.open(fileobj=out, mode="w:gz") as t:
            for name, content in files.items():
                info = tarfile.TarInfo(name)
                info.size = len(content)
                t.addfile(info, io.BytesIO(content))
        return out.getvalue()

    inner = tar({"test0401/KAPAZ.PRN": b"5", "test0402/kapaz.prn": b"6"})
    content = tar({"testdata/datam.tar.bz2": inner})
    (tmp_path / "testdata.tar.bz2").write_bytes(content)
    digest = hashlib.sha256(content).hexdigest()
    (tmp_path / "s.csv").write_text(f"file,url,sha256\ntestdata.tar.bz2,-,{digest}\n")
    lots = pt.Data(tmp_path, tmp_path / "s.csv").lots("datam")
    assert lots == {"test0401": {"kapaz.prn": "5"}, "test0402": {"kapaz.prn": "6"}}


def test_the_parts_are_scored_apart() -> None:
    listed = {
        "assign-a-5-100": {"part": "time"},
        "jobshop-la16-10": {"part": "gap"},
        "jobshop-ft10-7": {"part": ""},
    }
    columns = ("name", "main", "new", "main_gap", "new_gap")
    rows = [
        dict(zip(columns, ("jobshop-la16-10", "", "", "6", "4"), strict=True)),
        dict(zip(columns, ("assign-a-5-100", "3", "1", "", ""), strict=True)),
    ]
    time, gap = pt.score(rows, 120, listed).split("Part: ")[1:]
    assert time.startswith("time")
    assert "| assign | 1 | 1 | 1 | 0.500 | 0.00 | 0.00 |" in time
    assert "| jobshop | 1 | 0 | 0 | none solved | 6.00 | 4.00 |" in gap
    with pytest.raises(SystemExit, match="ft10-7"):
        pt.score([{**rows[0], "name": "jobshop-ft10-7"}], 120, listed)


def test_the_list_and_the_sources_are_sound() -> None:
    sources = dmiplib.read_csv(pt.SOURCES)
    assert len({r["file"] for r in sources}) == len(sources)
    assert all(len(r["sha256"]) == 64 for r in sources)
    listed = pt.read_list(pt.MODELS)
    for name, row in listed.items():
        assert pt.candidate(name).name == name
        assert row["part"] in ("", *dmiplib.PARTS)
        assert row["status"] in ("optimal", "best", "unknown")
        assert (row["optimum"] == "") == (row["status"] == "unknown")
        assert len(row["sha256"]) == 64
    instances: dict[tuple[str, str], set[str]] = {}
    for name, row in listed.items():
        if name.startswith("netdesign-"):  # both formulations or neither, with one optimum
            other = listed[name.replace("-weak", "-strong")]
            assert all(row[f] == other[f] for f in ("part", "status", "optimum"))
        instance = pt.candidate(name).group or name
        instances.setdefault((dmiplib.problem_type(name), row["part"]), set()).add(instance)
    for kind in pt.TYPES:
        assert 10 <= len(instances[kind, "time"]) <= 20
        assert 1 <= len(instances[kind, "gap"]) <= 5
