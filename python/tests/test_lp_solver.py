import math
import random
from pathlib import Path

# A plain import, not pytest.importorskip: see test_api.py (#255).
import mipx
import pytest

NUM_COLS = 12
COVER_ROWS = 7
CAP_ROWS = 3


def data_path(name: str) -> Path:
    return Path(__file__).resolve().parents[2] / "tests" / "data" / name


def write_family_base(path: Path) -> Path:
    """min c x over 0 <= x <= 10, cover rows a x >= b and capacity rows sum x <= cap."""
    rng = random.Random(12345)
    lines = [
        "Minimize",
        " obj: " + " + ".join(f"{1 + 9 * rng.random():.6f} x{j}" for j in range(NUM_COLS)),
    ]
    lines.append("Subject To")
    for i in range(COVER_ROWS):
        terms = {
            j: 1 + 4 * rng.random()
            for j in range(NUM_COLS)
            if rng.random() < 0.4 or j in (i, i + 1)
        }
        rhs = 0.25 * 10 * sum(terms.values())
        lines.append(
            f" c{i}: " + " + ".join(f"{a:.6f} x{j}" for j, a in terms.items()) + f" >= {rhs:.6f}"
        )
    for r in range(CAP_ROWS):
        cols = [j for j in range(NUM_COLS) if rng.random() < 0.4 or j in (2 * r, 2 * r + 1)]
        lines.append(
            f" k{r}: " + " + ".join(f"x{j}" for j in cols) + f" <= {0.6 * 10 * len(cols):.6f}"
        )
    lines.append("Bounds")
    lines.extend(f" 0 <= x{j} <= 10" for j in range(NUM_COLS))
    lines.append("End")
    path.write_text("\n".join(lines) + "\n")
    return path


def member(base: Path, seed: int, eps: float) -> mipx.LpProblem:
    """The base LP with its costs, finite sides and upper bounds each scaled by a
    factor in [1 - eps, 1 + eps]: the same structure."""
    rng = random.Random(seed)

    def scale(values: list[float]) -> list[float]:
        return [v * (1 + eps * (2 * rng.random() - 1)) if math.isfinite(v) else v for v in values]

    lp = mipx.read_lp(str(base))
    lp.obj = scale(lp.obj)
    lp.row_lower = scale(lp.row_lower)
    lp.row_upper = scale(lp.row_upper)
    lp.col_upper = scale(lp.col_upper)
    return lp


def cold_objective(lp: mipx.LpProblem) -> float:
    solver = mipx.DualSimplexSolver()
    solver.load(lp)
    result = solver.solve()
    assert result.status == mipx.Status.Optimal
    return float(result.objective)


def test_basis_round_trips_into_a_fresh_solver(tmp_path: Path) -> None:
    lp = member(write_family_base(tmp_path / "base.lp"), 1, 0.1)
    first = mipx.DualSimplexSolver()
    first.load(lp)
    assert first.get_basis() == []
    cold = first.solve()
    assert cold.status == mipx.Status.Optimal
    assert cold.iterations > 0
    basis = first.get_basis()
    assert len(basis) == lp.num_cols + lp.num_rows
    assert basis.count(mipx.BasisStatus.Basic) == lp.num_rows

    second = mipx.DualSimplexSolver()
    second.load(lp)
    second.set_basis(basis)
    warm = second.solve()
    assert warm.status == mipx.Status.Optimal
    assert warm.iterations == 0
    assert warm.objective == pytest.approx(cold.objective, rel=1e-9)
    assert second.get_objective() == pytest.approx(cold.objective, rel=1e-9)
    assert second.get_primal_values() == pytest.approx(first.get_primal_values(), abs=1e-7)
    assert len(second.get_dual_values()) == lp.num_rows
    assert len(second.get_reduced_costs()) == lp.num_cols


def test_set_basis_refuses_a_basis_the_solver_would_ignore(tmp_path: Path) -> None:
    lp = member(write_family_base(tmp_path / "base.lp"), 2, 0.1)
    solver = mipx.DualSimplexSolver()
    solver.load(lp)
    slack = [mipx.BasisStatus.AtLower] * lp.num_cols + [mipx.BasisStatus.Basic] * lp.num_rows
    with pytest.raises(ValueError, match="statuses"):
        solver.set_basis(slack[:-1])
    with pytest.raises(ValueError, match="Basic"):
        solver.set_basis([mipx.BasisStatus.AtLower] + slack[1:-1] + [mipx.BasisStatus.AtLower])
    solver.set_basis(slack)  # the slack basis: accepted
    assert solver.solve().status == mipx.Status.Optimal


def test_values_and_basis_are_only_of_a_solve_of_the_loaded_model(tmp_path: Path) -> None:
    base = write_family_base(tmp_path / "base.lp")
    solver = mipx.DualSimplexSolver()
    with pytest.raises(RuntimeError, match="load"):
        solver.solve()
    lp = member(base, 4, 0.1)
    solver.load(lp)
    for getter in (
        solver.get_objective,
        solver.get_primal_values,
        solver.get_dual_values,
        solver.get_reduced_costs,
    ):
        with pytest.raises(RuntimeError, match="no solve"):
            getter()
    assert solver.solve().status == mipx.Status.Optimal
    assert len(solver.get_basis()) == lp.num_cols + lp.num_rows

    solver.clear_basis()
    assert solver.get_basis() == []
    with pytest.raises(RuntimeError, match="no solve"):
        solver.get_primal_values()

    # A smaller model loaded into a solver that solved a larger one: no basis,
    # no values of the old model.
    small = tmp_path / "small.lp"
    small.write_text("Minimize\n obj: x + y\nSubject To\n r: x + y >= 1\nEnd\n")
    assert solver.solve().status == mipx.Status.Optimal
    solver.load(mipx.read_lp(str(small)))
    assert solver.get_basis() == []
    with pytest.raises(RuntimeError, match="no solve"):
        solver.get_primal_values()
    assert solver.solve().objective == pytest.approx(1.0)
    assert len(solver.get_primal_values()) == 2


def test_mismatched_array_lengths_raise(tmp_path: Path) -> None:
    lp = member(write_family_base(tmp_path / "base.lp"), 5, 0.1)
    lp.obj = lp.obj[:-1]
    with pytest.raises(ValueError, match="obj"):
        mipx.DualSimplexSolver().load(lp)
    with pytest.raises(ValueError, match="obj"):
        mipx.BasisStore().solve(lp)


def test_iteration_limit_stops_the_solve(tmp_path: Path) -> None:
    lp = member(write_family_base(tmp_path / "base.lp"), 3, 0.1)
    solver = mipx.DualSimplexSolver()
    solver.load(lp)
    solver.set_iteration_limit(1)
    assert solver.get_iteration_limit() == 1
    assert solver.solve().status == mipx.Status.IterLimit


def test_work_limit_stops_the_solve(tmp_path: Path) -> None:
    lp = member(write_family_base(tmp_path / "base.lp"), 3, 0.1)
    free = mipx.DualSimplexSolver()
    free.load(lp)
    assert free.get_work_limit() == 0
    assert free.solve().status == mipx.Status.Optimal
    work = free.solve_work()
    assert work > 0
    assert 0 < free.setup_work() <= work

    capped = mipx.DualSimplexSolver()
    capped.load(lp)
    capped.set_work_limit(1)
    assert capped.get_work_limit() == 1
    assert capped.solve().status == mipx.Status.IterLimit
    assert capped.solve_work() >= 1


def test_store_warm_starts_a_family_and_solves_a_new_structure_cold(tmp_path: Path) -> None:
    base = write_family_base(tmp_path / "base.lp")
    options = mipx.BasisStoreOptions()
    assert options.capacity == 4
    assert options.pick == mipx.BasisStorePick.Latest
    assert options.guard_share == pytest.approx(0.1)
    assert options.guard_proven_factor == pytest.approx(2.5)
    assert options.guard_retry == 8
    assert options.guard_presolve_growth == pytest.approx(1.05)
    store = mipx.BasisStore(options)

    for seed, warm in ((11, False), (12, True)):
        lp = member(base, seed, 0.1)
        got = store.solve(lp)
        assert got.result.status == mipx.Status.Optimal
        assert got.result.objective == pytest.approx(cold_objective(lp), rel=1e-6)
        assert got.violation <= 1e-6
        assert len(got.primals) == lp.num_cols
        assert got.key_matched == warm
        assert got.warm_started == warm
        assert not got.guard_fired
        assert not got.work_cap_fired
        assert not got.presolved_again
        assert got.work >= got.warm_work
        assert (got.work_cap > 0) == warm
        assert not got.warm_skipped
        assert (got.warm_setup_work > 0) == warm
        assert got.warm_setup_work <= got.warm_work
    key = mipx.BasisStore.structure_key(member(base, 13, 0.1))
    assert store.num_keys() == 1
    assert store.size(key) == 2

    # An upper bound that becomes infinite is a structure the store has not seen.
    lp = member(base, 14, 0.1)
    upper = lp.col_upper
    upper[3] = math.inf
    lp.col_upper = upper
    assert mipx.BasisStore.structure_key(lp) != key
    got = store.solve(lp)
    assert got.result.status == mipx.Status.Optimal
    assert got.result.objective == pytest.approx(cold_objective(lp), rel=1e-6)
    assert not got.key_matched
    assert not got.warm_started
    assert store.num_keys() == 2

    store.clear()
    assert store.num_keys() == 0


def test_store_options_and_refusals() -> None:
    options = mipx.BasisStoreOptions()
    options.capacity = 2
    options.pick = mipx.BasisStorePick.Nearest
    assert mipx.BasisStore(options).options().capacity == 2
    options.guard_share = -1.0
    with pytest.raises(ValueError):
        mipx.BasisStore(options)
    options.guard_share = 0.1
    options.guard_proven_factor = math.inf
    with pytest.raises(ValueError):
        mipx.BasisStore(options)
    with pytest.raises(ValueError):
        mipx.BasisStore().solve(mipx.read_mps(str(data_path("mps_sos.mps"))))
