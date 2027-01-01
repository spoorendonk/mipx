#include "mip/implied_integers.h"
#include "mipx/bound_conflict.h"
#include "mipx/bound_reasons.h"
#include "mipx/cut_pool.h"
#include "mipx/domain.h"
#include "mipx/dual_simplex.h"
#include "mipx/lp_problem.h"
#include "mipx/mip_solver.h"
#include "mipx/mip_stats.h"
#include "mipx/objective_propagator.h"
#include "mipx/separators.h"

#include <algorithm>
#include <catch2/catch_test_macros.hpp>
#include <catch2/generators/catch_generators.hpp>
#include <catch2/matchers/catch_matchers_floating_point.hpp>
#include <cmath>
#include <random>
#include <span>
#include <tuple>
#include <utility>
#include <vector>

using namespace mipx;

namespace {

struct Row {
    std::vector<Real> coefs;  // dense
    Real lower;
    Real upper;
};

/// A model with these rows and columns over [0, 100].
LpProblem model(const std::vector<VarType>& types, const std::vector<Row>& rows) {
    LpProblem lp;
    lp.num_cols = static_cast<Index>(types.size());
    lp.obj.assign(types.size(), 1.0);
    lp.col_lower.assign(types.size(), 0.0);
    lp.col_upper.assign(types.size(), 100.0);
    lp.col_type = types;
    lp.num_rows = static_cast<Index>(rows.size());
    std::vector<Triplet> entries;
    for (Index i = 0; i < lp.num_rows; ++i) {
        for (Index j = 0; j < lp.num_cols; ++j) {
            if (rows[i].coefs[j] != 0.0) {
                entries.push_back({i, j, rows[i].coefs[j]});
            }
        }
        lp.row_lower.push_back(rows[i].lower);
        lp.row_upper.push_back(rows[i].upper);
    }
    lp.matrix = SparseMatrix(lp.num_rows, lp.num_cols, std::move(entries));
    return lp;
}

constexpr VarType I = VarType::Integer;
constexpr VarType C = VarType::Continuous;

/// x0 integer, y1 = x0 + 1, y2 = y1 + 1, ...: length continuous columns, the
/// rows from the last to the first.
LpProblem chain(Index length) {
    std::vector<VarType> types(length + 1, C);
    types[0] = I;
    std::vector<Row> rows;
    for (Index k = length; k >= 1; --k) {
        Row row{std::vector<Real>(length + 1, 0.0), 1.0, 1.0};
        row.coefs[k] = 1.0;
        row.coefs[k - 1] = -1.0;
        rows.push_back(row);
    }
    return model(types, rows);
}

using Columns = std::vector<Index>;

/// Every family, with the single-row rules or with the newer ones that some
/// families have in their place.
CutFamilyConfig allFamilies(bool newer) {
    CutFamilyConfig config;
    config.intersection_cut = true;
    config.multi_row = true;
    config.flow_cover = true;
    config.aggregate = true;
    config.path = true;
    config.tableau = true;
    config.cmir_delta_search = newer;
    config.implied_bound_probing = newer;
    config.clique_search = newer;
    config.mod_k_aggregation = newer;
    config.cut_generation_covers = newer;
    return config;
}

/// The cuts at the LP optimum, with the marked columns or without.
std::vector<Cut> cutsAtRoot(const LpProblem& problem, const CutFamilyConfig& config, bool marked) {
    DualSimplexSolver lp;
    lp.setVerbose(false);
    lp.load(problem);
    if (lp.solve().status != Status::Optimal) {
        return {};
    }
    SeparatorManager manager;
    manager.setConfig(config);
    manager.setMaxCutsPerFamily(50);
    manager.setGlobalRowCount(problem.num_rows);
    if (marked) {
        manager.setImpliedIntegers(ImpliedIntegers::byEquations(problem));
    }
    CutPool pool;
    CutSeparationStats stats;
    manager.separate(lp, problem, lp.getPrimalValues(), pool, stats);
    std::vector<Cut> cuts;
    for (Index i = 0; i < pool.size(); ++i) {
        cuts.push_back(pool[i]);
    }
    return cuts;
}

Real activity(std::span<const Index> cols, std::span<const Real> values,
              const std::vector<Real>& x) {
    Real sum = 0.0;
    for (std::size_t k = 0; k < cols.size(); ++k) {
        sum += values[k] * x[cols[k]];
    }
    return sum;
}

/// x0, x1 integer over [0, 4]; y2 = a x0 + b x1 + c and y3 = d y2 + x1 + e
/// continuous, their bounds often not whole; z4 continuous over [0, 1.5]; two
/// rows over all of them.
LpProblem randomChain(std::mt19937& rng) {
    const auto pick = [&](int lo, int hi) {
        return static_cast<Real>(std::uniform_int_distribution<int>(lo, hi)(rng));
    };
    const Real c = pick(-2, 2);
    const Real e = pick(-2, 2);
    std::vector<Row> rows = {{{-pick(-2, 3), -pick(1, 3), 1, 0, 0}, c, c},
                             {{0, -1, -pick(1, 2), 1, 0}, e, e}};
    for (int r = 0; r < 2; ++r) {
        rows.push_back(
            {{pick(-3, 5) / 2, pick(-3, 5) / 2, pick(1, 7) / 2, pick(1, 7) / 3, pick(-2, 2)},
             -kInf,
             pick(5, 60) / 2});
    }
    LpProblem lp = model({I, I, C, C, C}, rows);
    lp.col_upper = {4, 4, pick(4, 20) / 2, pick(4, 30) / 2, 1.5};
    lp.col_lower = {0, 0, pick(-5, 1) / 2, pick(-5, 1) / 2, 0};
    lp.obj = {pick(-2, 2), pick(-2, 2), -pick(1, 4), -pick(1, 4), pick(-1, 1)};
    return lp;
}

/// How far randomChain's optimum may be from the enumerated one. The solver takes
/// a point with a row or an integer column off by 1e-6, and the chain and the
/// costs multiply that: an error of 1e-6 in the first equation alone is up to
/// 4 * 1e-6 + 4 * 2e-6 of objective.
constexpr Real kChainObjectiveTol = 1e-4;

/// randomChain's solutions: for each x, z4 at both ends of its range.
std::vector<std::vector<Real>> solutionsOf(const LpProblem& lp) {
    std::vector<std::vector<Real>> found;
    const auto value = [&](Index i, Index j) {
        const auto row = lp.matrix.row(i);
        for (Index k = 0; k < row.size(); ++k) {
            if (row.indices[k] == j) {
                return row.values[k];
            }
        }
        return 0.0;
    };
    for (int x0 = 0; x0 <= 4; ++x0) {
        for (int x1 = 0; x1 <= 4; ++x1) {
            std::vector<Real> x = {static_cast<Real>(x0), static_cast<Real>(x1), 0, 0, 0};
            x[2] = lp.row_upper[0] - value(0, 0) * x[0] - value(0, 1) * x[1];
            x[3] = lp.row_upper[1] - value(1, 1) * x[1] - value(1, 2) * x[2];
            bool feasible = true;
            for (const Index j : {2, 3}) {
                feasible = feasible && lp.col_lower[j] <= x[j] && x[j] <= lp.col_upper[j];
            }
            Real lo = lp.col_lower[4];
            Real hi = lp.col_upper[4];
            for (const Index i : {2, 3}) {
                const auto row = lp.matrix.row(i);
                const Real rest = lp.row_upper[i] - activity(row.indices, row.values, x);
                const Real a = value(i, 4);
                if (a > 0.0) {
                    hi = std::min(hi, rest / a);
                } else if (a < 0.0) {
                    lo = std::max(lo, rest / a);
                } else {
                    feasible = feasible && rest >= -1e-9;
                }
            }
            if (feasible && lo <= hi + 1e-9) {
                for (const Real z : {lo, hi}) {
                    x[4] = z;
                    found.push_back(x);
                }
            }
        }
    }
    return found;
}

/// Three machines, seven jobs: 21 binary columns, then the load of each machine
/// as a continuous column that an equation defines, with a cost and a bound
/// that is not whole.
struct Assignment {
    static constexpr Index kMachines = 3;
    static constexpr Index kJobs = 7;
    static constexpr Index kLoad = kMachines * kJobs;
    LpProblem lp;
    Real best = kInf;

    explicit Assignment(std::mt19937& rng) {
        const auto pick = [&](int lo, int hi) {
            return static_cast<Real>(std::uniform_int_distribution<int>(lo, hi)(rng));
        };
        lp.num_cols = kLoad + kMachines;
        lp.num_rows = kJobs + kMachines;
        lp.col_lower.assign(lp.num_cols, 0.0);
        lp.col_upper.assign(lp.num_cols, 1.0);
        lp.col_type.assign(lp.num_cols, VarType::Binary);
        lp.row_lower.assign(lp.num_rows, 0.0);
        lp.row_upper.assign(lp.num_rows, 0.0);
        std::vector<Real> size(kJobs);
        Real total = 0.0;
        for (auto& s : size) {
            s = pick(5, 20);
            total += s;
        }
        std::vector<Triplet> entries;
        for (Index m = 0; m < kMachines; ++m) {
            for (Index j = 0; j < kJobs; ++j) {
                lp.obj.push_back(pick(5, 25));
                entries.push_back({j, m * kJobs + j, 1.0});
                entries.push_back({kJobs + m, m * kJobs + j, -size[j]});
            }
        }
        for (Index j = 0; j < kJobs; ++j) {
            lp.row_lower[j] = lp.row_upper[j] = 1.0;
        }
        for (Index m = 0; m < kMachines; ++m) {
            lp.obj.push_back(pick(0, 6) / 4);
            lp.col_type[kLoad + m] = VarType::Continuous;
            lp.col_upper[kLoad + m] = std::ceil(total / kMachines) + pick(0, 6) / 2 + 0.5;
            entries.push_back({kJobs + m, kLoad + m, 1.0});
        }
        lp.matrix = SparseMatrix(lp.num_rows, lp.num_cols, std::move(entries));
        for (int code = 0; code < 2187; ++code) {  // 3^7
            std::vector<Real> load(kMachines, 0.0);
            Real cost = 0.0;
            for (int j = 0, rest = code; j < kJobs; ++j, rest /= kMachines) {
                load[rest % kMachines] += size[j];
                cost += lp.obj[rest % kMachines * kJobs + j];
            }
            bool fits = true;
            for (Index m = 0; m < kMachines; ++m) {
                fits = fits && load[m] <= lp.col_upper[kLoad + m];
                cost += lp.obj[kLoad + m] * load[m];
            }
            best = fits ? std::min(best, cost) : best;
        }
    }
};

}  // namespace

TEST_CASE("ImpliedIntegers: an equation marks its one continuous column", "[implint]") {
    // y = 3 x0 + 2 x1 + 1
    CHECK(ImpliedIntegers::byEquations(model({I, I, C}, {{{-3, -2, 1}, 1, 1}})) == Columns{2});
    // A coefficient of two with everything else even.
    CHECK(ImpliedIntegers::byEquations(model({I, I, C}, {{{4, 6, -2}, 8, 8}})) == Columns{2});
    // Its own bounds do not have to be whole.
    LpProblem bounds = model({I, I, C}, {{{-3, -2, 1}, 1, 1}});
    bounds.col_lower[2] = 0.5;
    CHECK(ImpliedIntegers::byEquations(bounds) == Columns{2});
}

TEST_CASE("ImpliedIntegers: rows that mark nothing", "[implint]") {
    const auto none = [](const LpProblem& lp) { return ImpliedIntegers::byEquations(lp).empty(); };
    CHECK(none(model({I, I, C}, {{{-3, -2, 1}, -kInf, 1}})));  // no equation
    CHECK(none(model({I, I, C}, {{{-3, -2, 1}, 1, 2}})));      // a range
    CHECK(none(model({I, I, C}, {{{-3, -2.5, 1}, 1, 1}})));    // a fractional multiple
    CHECK(none(model({I, I, C}, {{{-3, -2, 1}, 0.5, 0.5}})));  // a fractional side
    CHECK(none(model({I, I, C}, {{{-1, -1, 0.5}, 1, 1}})));    // a small coefficient
    CHECK(none(model({I, C, C}, {{{-3, 1, 1}, 1, 1}})));       // two continuous columns
    CHECK(none(model({I, I, VarType::SemiContinuous}, {{{-3, -2, 1}, 1, 1}})));
    // In a best solution only, which of() takes.
    const LpProblem best = model({I, I, C}, {{{1, 1, 1}, -kInf, 3}});
    CHECK(none(best));
    CHECK(ImpliedIntegers(best).of(2) == Implied::AtBest);
}

TEST_CASE("ImpliedIntegers: a marked column counts for the next equation", "[implint]") {
    // y1 = x0 + 1 and 2 y1 - y2 = 0, while y3 shares its row with y4.
    const LpProblem lp =
        model({I, C, C, C, C},
              {{{0, 2, -1, 0, 0}, 0, 0}, {{-1, 1, 0, 0, 0}, 1, 1}, {{0, 1, 0, 1, 1}, 4, 4}});
    CHECK(ImpliedIntegers::byEquations(lp) == Columns{1, 2});
    // The objective's rule takes one step only.
    CHECK(ImpliedIntegers(lp).of(1) == Implied::ByEquation);
    CHECK(ImpliedIntegers(lp).of(2) == Implied::No);

    // Two equations in the same column: it is marked once.
    CHECK(ImpliedIntegers::byEquations(
              model({I, C, C}, {{{-1, 1, 0}, 1, 1}, {{-2, 1, 0}, 0, 0}, {{0, 1, -1}, 0, 0}})) ==
          Columns{1, 2});

    // A continuous column fixed at a whole value counts, at another not.
    LpProblem fixed = model({I, C, C}, {{{-1, 1, 1}, 1, 1}});
    fixed.col_lower[1] = fixed.col_upper[1] = 3.0;
    CHECK(ImpliedIntegers::byEquations(fixed) == Columns{2});
    fixed.col_lower[1] = fixed.col_upper[1] = 3.5;
    CHECK(ImpliedIntegers::byEquations(fixed).empty());
}

TEST_CASE("ImpliedIntegers: a chain ends where its error is too large", "[implint]") {
    // Each equation may be off by 1e-6, and passes that on.
    CHECK(ImpliedIntegers::byEquations(chain(6)) == Columns{1, 2, 3, 4, 5, 6});
    CHECK(ImpliedIntegers::byEquations(chain(30), 5.5e-6) == Columns{1, 2, 3, 4, 5});
    CHECK(ImpliedIntegers::byEquations(chain(30), 1.0).size() == 30);
    // y2 = 1000 y1 is off by a thousand times what y1 is.
    const LpProblem steep = model({I, C, C}, {{{-1, 1, 0}, 1, 1}, {{0, -1000, 1}, 0, 0}});
    CHECK(ImpliedIntegers::byEquations(steep) == Columns{1});
}

TEST_CASE("ImpliedIntegers: typed integer, a column's bounds are whole", "[implint]") {
    LpProblem lp = model({I, C, C, C}, {{{-1, 1, 0, 0}, 1, 1}});
    lp.col_lower = {0, 0.5, 0.25, 0.25};
    lp.col_upper = {9, 3.5, 0.75, 3.5};
    const LpProblem typed = withIntegerColumns(lp, Columns{1, 2});
    CHECK(typed.col_type == std::vector<VarType>{I, I, C, C});
    CHECK(typed.col_lower == std::vector<Real>{0, 1, 0.25, 0.25});
    CHECK(typed.col_upper == std::vector<Real>{9, 3, 0.75, 3.5});
}

TEST_CASE("ImpliedIntegers: a cut that only the mark allows", "[implint][cuts]") {
    // y2 = x0 + x1 with 2 y2 <= 3, so y2 <= 1.
    LpProblem lp = model({I, I, C}, {{{-1, -1, 1}, 0, 0}, {{0, 0, 2}, -kInf, 3}});
    lp.obj = {0.0, 0.0, -1.0};
    CutFamilyConfig config;
    config.gomory = config.mir = config.cover = config.implied_bound = config.clique = false;
    config.zero_half = config.mixing = config.cmir = config.strong_cg = false;
    config.lifted_cover = config.tableau = false;
    config.mod_k = true;
    config.mod_k_aggregation = false;
    CHECK(cutsAtRoot(lp, config, false).empty());
    const auto cuts = cutsAtRoot(lp, config, true);
    REQUIRE(cuts.size() == 1);
    CHECK(cuts[0].indices == Columns{2});
    CHECK(cuts[0].values == std::vector<Real>{1.0});
    CHECK(cuts[0].upper == 1.0);
}

TEST_CASE("ImpliedIntegers: cuts on marked columns keep every solution", "[implint][cuts]") {
    std::mt19937 rng(1149);
    Int changed = 0;
    Int fractional_bounds = 0;
    for (int t = 0; t < 400; ++t) {
        const LpProblem lp = randomChain(rng);
        REQUIRE(ImpliedIntegers::byEquations(lp) == Columns{2, 3});
        const auto points = solutionsOf(lp);
        const auto cuts = cutsAtRoot(lp, allFamilies(t % 2 == 1), true);
        CAPTURE(t);
        for (const Cut& cut : cuts) {
            for (const auto& x : points) {
                const Real value = activity(cut.indices, cut.values, x);
                CHECK(value <= cut.upper + 1e-6);
                CHECK(value >= cut.lower - 1e-6);
            }
        }
        const auto without = cutsAtRoot(lp, allFamilies(t % 2 == 1), false);
        changed += !std::ranges::equal(cuts, without, [](const Cut& a, const Cut& b) {
            return a.indices == b.indices && a.values == b.values && a.upper == b.upper;
        });
        fractional_bounds += lp.col_upper[2] != std::round(lp.col_upper[2]) ? 1 : 0;
    }
    CHECK(changed > 100);
    CHECK(fractional_bounds > 100);
}

TEST_CASE("ImpliedIntegers: the optimum with cuts on marked columns", "[implint][cuts]") {
    std::mt19937 rng(11490);
    Int feasible = 0;
    for (int t = 0; t < 200; ++t) {
        const LpProblem lp = randomChain(rng);
        Real best = kInf;
        for (const auto& x : solutionsOf(lp)) {
            best = std::min(best, activity(Columns{0, 1, 2, 3, 4}, lp.obj, x));
        }
        feasible += best < kInf ? 1 : 0;
        for (const bool presolve : {false, true}) {
            CAPTURE(t, presolve);
            MipSolver solver;
            solver.setVerbose(false);
            solver.setGapTolerance(0.0);
            solver.setPresolve(presolve);
            solver.setCutFamilyConfig(allFamilies(t % 2 == 1));
            solver.setTreeCutsEnabled(true);
            solver.setImpliedIntegerCuts(true);
            solver.load(lp);
            const auto result = solver.solve();
            if (best == kInf) {
                CHECK(result.status == Status::Infeasible);
                continue;
            }
            REQUIRE(result.status == Status::Optimal);
            CHECK_THAT(result.objective, Catch::Matchers::WithinAbs(best, kChainObjectiveTol));
        }
    }
    CHECK(feasible > 100);
}

TEST_CASE("ImpliedIntegers: propagation rounds a marked column's bounds", "[implint][domain]") {
    // y2 = x0 + x1, and a second row over y2 alone.
    const auto propagated = [](Real side, bool marked) {
        const LpProblem lp = model({I, I, C}, {{{-1, -1, 1}, 0, 0}, {{0, 0, 1}, -kInf, side}});
        DomainPropagator dp;
        dp.load(lp);
        if (marked) {
            dp.setImpliedIntegers(ImpliedIntegers::byEquations(lp));
        }
        REQUIRE(dp.propagate());
        return std::pair{dp.getUpper(2), dp.getUpper(0)};
    };
    CHECK(propagated(2.5, false).first >= 2.5);
    CHECK(propagated(2.5, true) == std::pair{2.0, 2.0});
    // A marked column can be 1e-5 below 3 in a solution, so 3 is kept.
    CHECK(propagated(3.0 - 0.8e-5, true) == std::pair{3.0, 3.0});
    CHECK(propagated(3.0 - 1.2e-5, true) == std::pair{2.0, 2.0});

    // Bounds that come from outside: a branch, and a lower bound.
    const LpProblem lp = model({I, I, C}, {{{-1, -1, 1}, 0, 0}});
    DomainPropagator dp;
    dp.load(lp);
    dp.setImpliedIntegers(Columns{2});
    dp.setBound(2, 1.3, 4.7);
    CHECK(dp.getLower(2) == 2.0);
    CHECK(dp.getUpper(2) == 4.0);
    // Loaded again, the marks are gone.
    dp.load(lp);
    dp.setBound(2, 1.3, 4.7);
    CHECK(dp.getLower(2) == 1.3);
    CHECK(dp.getUpper(2) == 4.7);
}

TEST_CASE("ImpliedIntegers: a rounded bound stops at a bound just off a whole number",
          "[implint][domain]") {
    // y2 = x0 + x1 with one bound of y2 loaded 5e-7 off 3, and a row that rounds
    // the other one to 3. The point (3, 0, 3) is within the tolerances.
    const LpProblem rows = model({I, I, C}, {{{-1, -1, 1}, 0, 0}, {{0, 0, 1}, 2.5, 3.5}});
    const auto propagated = [&](Real lower, Real upper, bool reasons) {
        LpProblem lp = rows;
        lp.col_lower[2] = lower;
        lp.col_upper[2] = upper;
        DomainPropagator dp;
        dp.load(lp, reasons);
        dp.setImpliedIntegers(ImpliedIntegers::byEquations(lp));
        const bool feasible = dp.propagate();
        return std::tuple{feasible, dp.getLower(2), dp.getUpper(2)};
    };
    for (const bool reasons : {false, true}) {
        CAPTURE(reasons);
        const Real below = 3.0 - 5e-7;
        const Real above = 3.0 + 5e-7;
        CHECK(propagated(0.0, below, reasons) == std::tuple{true, below, below});
        CHECK(propagated(above, 100.0, reasons) == std::tuple{true, above, above});
        // Past the margin no whole number is left.
        CHECK_FALSE(std::get<0>(propagated(0.0, 3.0 - 1.2e-5, reasons)));
        CHECK_FALSE(std::get<0>(propagated(3.0 + 1.2e-5, 100.0, reasons)));
    }

    // The same for a bound that comes from outside.
    LpProblem lp = rows;
    lp.col_upper[2] = 3.0 - 5e-7;
    DomainPropagator dp;
    dp.load(lp);
    dp.setImpliedIntegers(Columns{2});
    dp.setBound(2, 2.5, 100.0);
    CHECK(dp.getLower(2) == 3.0 - 5e-7);
    CHECK(dp.getUpper(2) == 3.0 - 5e-7);
    CHECK(dp.propagate());
}

TEST_CASE("ImpliedIntegers: the objective row's bound of a marked column rounds",
          "[implint][domain]") {
    // min 2 y2 with y2 = x0 + x1: under the cutoff 5, y2 <= 2.5.
    LpProblem lp = model({I, I, C}, {{{-1, -1, 1}, 0, 0}});
    lp.obj = {0.0, 0.0, 2.0};
    ObjectivePropagator objective;
    objective.load(lp);
    for (const bool reasons : {false, true}) {
        CAPTURE(reasons);
        DomainPropagator dp;
        dp.load(lp, reasons);
        dp.setImpliedIntegers(Columns{2});
        dp.setObjectiveCutoff(&objective, 5.0);
        dp.pushCheckpoint();
        REQUIRE(dp.propagate());
        CHECK(dp.getUpper(2) == 2.0);
        CHECK(dp.getUpper(0) == 2.0);
        dp.popCheckpoint();
        CHECK(dp.getUpper(2) == 100.0);

        // No whole number is left: the domain is empty, by the cutoff.
        LpProblem above = lp;
        above.col_lower[2] = 2.2;
        dp.load(above, reasons);
        dp.setImpliedIntegers(Columns{2});
        dp.setObjectiveCutoff(&objective, 5.0);
        CHECK_FALSE(dp.propagate());
        CHECK(dp.objectiveInfeasible());
        if (reasons) {
            REQUIRE(dp.boundReasons()->contradiction());
            CHECK(dp.boundReasons()->contradiction()->scope.cutoff == 5.0);
        }
    }
}

TEST_CASE("ImpliedIntegers: a conflict through a rounded bound names discrete columns",
          "[implint][conflicts]") {
    // y2 = x0 + x1, z3 = 0 gives 2 y2 <= 3 and w4 = 1 gives 2 y2 >= 2.2. Between
    // 1.1 and 1.5 there is no whole number.
    LpProblem lp = model(
        {I, I, C, VarType::Binary, VarType::Binary},
        {{{-1, -1, 1, 0, 0}, 0, 0}, {{0, 0, 2, -10, 0}, -kInf, 3}, {{0, 0, 2, 0, -2.2}, 0, kInf}});
    lp.col_upper = {5, 5, 10, 1, 1};
    DomainPropagator dp;
    dp.load(lp, true);
    dp.setImpliedIntegers(ImpliedIntegers::byEquations(lp));
    dp.setBranchBound(3, true, 0.0, 1);
    REQUIRE(dp.propagate());
    CHECK(dp.getUpper(2) == 1.0);
    const auto& trail = *dp.boundReasons();
    const auto& reason = trail.reason(trail.current(2, true));
    CHECK(reason.endpoint.value == 1.0);
    CHECK(reason.level == 1);
    std::vector<Index> premises;
    for (const auto id : reason.supports.ids()) {
        premises.push_back(trail.reason(id).endpoint.col);
    }
    CHECK(premises == Columns{3});

    dp.setBranchBound(4, false, 1.0, 2);
    REQUIRE_FALSE(dp.propagate());
    const auto learned = analyzeBoundConflict(trail);
    REQUIRE(learned);
    CHECK_FALSE(learned->scope.node_local);
    CHECK(learned->scope.cutoff == kInf);
    REQUIRE(learned->literals.size() == 2);
    for (const auto& literal : learned->literals) {
        CHECK((literal.variable == 3 ? literal.is_upper && literal.bound == 0.0
                                     : literal.variable == 4 && literal.bound == 1.0));
    }
    // The checker knows only the model's types, so it refuses this proof.
    CHECK_FALSE(checkGlobalBoundContradiction(lp, trail, learned->literals));
}

TEST_CASE("ImpliedIntegers: the optimum with marked columns' bounds rounded",
          "[implint][conflicts]") {
    std::mt19937 rng(11500);
    for (int t = 0; t < 200; ++t) {
        const LpProblem lp = randomChain(rng);
        Real best = kInf;
        for (const auto& x : solutionsOf(lp)) {
            best = std::min(best, activity(Columns{0, 1, 2, 3, 4}, lp.obj, x));
        }
        for (const bool presolve : {false, true}) {
            CAPTURE(t, presolve);
            MipSolver solver;
            solver.setVerbose(false);
            solver.setGapTolerance(0.0);
            solver.setPresolve(presolve);
            solver.setCutsEnabled(t % 2 == 1);
            solver.setImpliedIntegerCuts(t % 4 == 1);
            solver.setImpliedIntegerBounds(true);
            solver.load(lp);
            const auto result = solver.solve();
            if (best == kInf) {
                CHECK(result.status == Status::Infeasible);
                continue;
            }
            REQUIRE(result.status == Status::Optimal);
            CHECK_THAT(result.objective, Catch::Matchers::WithinAbs(best, kChainObjectiveTol));
        }
    }
}

TEST_CASE("ImpliedIntegers: conflicts and fixings on rounded bounds keep the optimum",
          "[implint][conflicts]") {
    const Int threads = GENERATE(1, 3);
    // The loop keeps the row bounds itself, so each is on alone.
    const auto [pre_lp_bounds, loop] =
        GENERATE(std::pair{false, false}, std::pair{true, false}, std::pair{false, true});
    CAPTURE(threads, pre_lp_bounds, loop);
    std::mt19937 rng(11501);
    Int feasible = 0;
    Int fixings = 0;
    Int explained = 0;
    Int learned = 0;
    for (int t = 0; t < 40; ++t) {
        const Assignment model(rng);
        feasible += model.best < kInf ? 1 : 0;
        for (const bool lp_cutoff : {false, true}) {
            CAPTURE(t, lp_cutoff);
            MipSolver solver;
            solver.setVerbose(false);
            solver.setGapTolerance(0.0);
            solver.setPresolve(false);
            solver.setCutsEnabled(false);
            solver.setNumThreads(threads);
            solver.setParallelConflicts(threads > 1);
            solver.setLpObjectiveCutoffEnabled(lp_cutoff);
            solver.setBoundConflictLearningEnabled(t % 3 != 1);
            solver.setConflictRayShorteningEnabled(t % 3 != 2);
            solver.setPreLpPropagationBoundsEnabled(pre_lp_bounds);
            solver.setNodePropagationLoopEnabled(loop);
            solver.setImpliedIntegerBounds(true);
            solver.load(model.lp);
            const auto result = solver.solve();
            fixings += solver.getRcFixingStats().tree_local_tightenings;
            explained += solver.getConflictStats().rc_bounds_explained;
            learned += solver.getConflictStats().bound_conflicts_learned;
            if (model.best == kInf) {
                CHECK(result.status == Status::Infeasible);
                continue;
            }
            REQUIRE(result.status == Status::Optimal);
            CHECK_THAT(result.objective, Catch::Matchers::WithinAbs(model.best, 1e-5));
        }
    }
    CHECK(feasible > 20);
    CHECK(fixings > 0);
    CHECK(explained > 0);
    CHECK(learned > 0);
}

TEST_CASE("ImpliedIntegers: a marked column is a branching candidate beside the integer ones",
          "[implint][branching]") {
    // y0 = 3 x1 + 2 x2.
    LpProblem lp = model({C, I, I}, {{{1, -3, -2}, 0, 0}});
    lp.obj = {0.0, 0.0, 0.0};
    DualSimplexSolver solver;
    solver.setVerbose(false);
    solver.load(lp);
    REQUIRE(solver.solve().status == Status::Optimal);

    struct Setup {
        bool marked = true;
        Int probes = 0;
        Real gain = 9.0;  // Of y0 per unit; 1 of the others.
        Int threshold = 1;
        BranchScoreMode mode = BranchScoreMode::LargerGain;
    };
    const auto chosen = [&](const std::vector<Real>& point, const Setup& setup) {
        ReliabilityBranching rule;
        rule.reset(lp.num_cols);
        rule.setScoreMode(setup.mode);
        rule.setReliabilityThreshold(setup.threshold);
        rule.setStrongBranchProbeBudget(setup.probes);
        for (Index j = 0; j < lp.num_cols; ++j) {
            for (const bool up : {false, true}) {
                rule.updatePseudoCost(j, up, j == 0 ? setup.gain : 1.0);
            }
        }
        if (setup.marked) {
            rule.setImpliedIntegers(ImpliedIntegers::byEquations(lp));
        }
        BranchingTelemetry telemetry;
        return rule.select(solver, lp, point, lp.col_lower, lp.col_upper, 0.0, false, telemetry)
            .variable;
    };

    // With samples enough to be reliable, and without.
    for (const Int threshold : {1, 4}) {
        CAPTURE(threshold);
        CHECK(chosen({1.5, 0.5, 0.0}, {.threshold = threshold}) == 0);
        CHECK(chosen({1.5, 0.5, 0.0}, {.marked = false, .threshold = threshold}) == 1);
        // A tie goes to the integer column, though y0 comes first.
        CHECK(chosen({1.5, 0.5, 0.0}, {.gain = 1.0, .threshold = threshold}) == 1);
    }
    // Probes that all find a gain of zero tie as well, and y0, the most
    // fractional, is probed first.
    CHECK(chosen({1.5, 0.3, 0.3}, {.probes = 8, .threshold = 4}) == 1);
    // So do a probed y0 and a reliable integer column. With s3 >= 1.5 - y0 at a
    // cost of 3, and y0 at 1, y0 <= 1 gains 1 and y0 >= 2 gains 0.5; x1 is
    // predicted to gain cost / 2.
    LpProblem priced = model({C, I, I, C}, {{{1, -3, -2, 0}, 0, 0}, {{1, 0, 0, 1}, 1.5, kInf}});
    priced.obj = {1.0, 0.0, 0.0, 3.0};
    DualSimplexSolver priced_solver;
    priced_solver.setVerbose(false);
    priced_solver.load(priced);
    REQUIRE(priced_solver.solve().objective == 1.5);
    for (const auto& [cost, expected] : {std::pair{1.9, 0}, {2.0, 1}, {2.1, 1}}) {
        CAPTURE(cost);
        ReliabilityBranching rule;
        rule.reset(priced.num_cols);
        rule.setStrongBranchProbeBudget(8);
        rule.setStrongBranchLpBudgetEnabled(true);
        rule.setProbeUntilBestReliable(true);
        rule.setImpliedIntegers(Columns{0});
        for (const bool up : {false, true}) {
            rule.updatePseudoCost(0, up, 9.0);
            for (int k = 0; k < 100; ++k) {
                rule.updatePseudoCost(1, up, cost);
            }
        }
        BranchingTelemetry telemetry;
        const std::vector<Real> point = {1.5, 0.5, 0.0, 0.0};
        CHECK(rule.select(priced_solver, priced, point, priced.col_lower, priced.col_upper, 1.5,
                          false, telemetry)
                  .variable == expected);
        CHECK(telemetry.strong_branch_probes > 0);
    }
    // The integer columns are whole: the point is integral.
    CHECK(chosen({1.5, 1.0, 0.0}, {}) == -1);
    // Too close to a whole number.
    CHECK(chosen({2.0 - 5e-5, 0.5, 0.0}, {}) == 1);
    CHECK(chosen({1.0 + 5e-5, 0.5, 0.0}, {}) == 1);
    CHECK(chosen({1.0 + 2e-4, 0.5, 0.0}, {}) == 0);
    // One child would have no whole number within the bounds, where 2 is one
    // for the tolerance's sake.
    lp.col_upper[0] = 2.0 - 5e-7;
    CHECK(chosen({1.5, 0.5, 0.0}, {}) == 1);
    CHECK(chosen({0.5, 0.5, 0.0}, {}) == 0);
    lp.col_upper[0] = 100.0;
    lp.col_lower[0] = 0.5;
    CHECK(chosen({0.75, 0.5, 0.0}, {}) == 1);

    ReliabilityBranching rule;
    rule.reset(lp.num_cols);
    rule.setImpliedIntegers(Columns{0});
    CHECK(rule.canBranchOnImplied(0, 1.5, 0.0, 9.0));
    CHECK_FALSE(rule.canBranchOnImplied(1, 1.5, 0.0, 9.0));
    CHECK_FALSE(rule.canBranchOnImplied(0, kInf, 0.0, kInf));
    rule.reset(lp.num_cols);
    CHECK_FALSE(rule.canBranchOnImplied(0, 1.5, 0.0, 9.0));
}

TEST_CASE("ImpliedIntegers: the optimum with branches on marked columns", "[implint][branching]") {
    const Int threads = GENERATE(1, 3);
    CAPTURE(threads);
    std::mt19937 rng(1151);
    Int branchings = 0;
    const auto check = [&](const LpProblem& lp, Real best, Real tol, int t) {
        for (const bool on : {true, false}) {
            CAPTURE(t, on);
            MipSolver solver;
            solver.setVerbose(false);
            solver.setGapTolerance(0.0);
            solver.setPresolve(false);
            solver.setCutsEnabled(false);
            solver.setNumThreads(threads);
            solver.setParallelConflicts(threads > 1);
            solver.setBoundConflictLearningEnabled(t % 3 != 1);
            solver.setConflictRayShorteningEnabled(t % 3 != 2);
            solver.setTightenRefutedSidesEnabled(t % 2 == 1);
            solver.setImpliedIntegerBounds(t % 4 > 1);
            solver.setImpliedIntegerBranching(on);
            solver.load(lp);
            const auto result = solver.solve();
            const Int count = solver.getLpStats().implied_integer_branchings;
            if (on) {
                branchings += count;
            } else {
                CHECK(count == 0);
            }
            if (best == kInf) {
                CHECK(result.status == Status::Infeasible);
                continue;
            }
            REQUIRE(result.status == Status::Optimal);
            CHECK_THAT(result.objective, Catch::Matchers::WithinAbs(best, tol));
        }
    };
    for (int t = 0; t < 40; ++t) {
        const Assignment model(rng);
        check(model.lp, model.best, 1e-5, t);
    }
    for (int t = 0; t < 100; ++t) {
        const LpProblem lp = randomChain(rng);
        Real best = kInf;
        for (const auto& x : solutionsOf(lp)) {
            best = std::min(best, activity(Columns{0, 1, 2, 3, 4}, lp.obj, x));
        }
        check(lp, best, kChainObjectiveTol, t);
    }
    CHECK(branchings > 0);
}

TEST_CASE("ImpliedIntegers: a node reuses the marked column its sibling branched on",
          "[implint][branching]") {
    // Three blocks y = 3 x1 + 2 x2 with s >= 2.5 - y, at a cost of 1 for y and
    // about 2.2 for s. Each has y = 2.5 in the LP, by x1 = 5/6 alone, as x2 costs
    // 0.1. It gains 0.5 at y >= 3 and about 0.6 at y <= 2, and 0.5 and 0.125 on
    // x1. After a branch on y in one block both children stay below the optimum
    // of 9, with the y of the other two still at 2.5.
    LpProblem lp = model({C, I, I, C, C, I, I, C, C, I, I, C},
                         {{{1, -3, -2, 0, 0, 0, 0, 0, 0, 0, 0, 0}, 0, 0},
                          {{1, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0}, 2.5, kInf},
                          {{0, 0, 0, 0, 1, -3, -2, 0, 0, 0, 0, 0}, 0, 0},
                          {{0, 0, 0, 0, 1, 0, 0, 1, 0, 0, 0, 0}, 2.5, kInf},
                          {{0, 0, 0, 0, 0, 0, 0, 0, 1, -3, -2, 0}, 0, 0},
                          {{0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 1}, 2.5, kInf}});
    lp.obj = {1.0, 0.0, 0.1, 2.2, 1.0, 0.0, 0.1, 2.22, 1.0, 0.0, 0.1, 2.24};
    MipSolver solver;
    solver.setVerbose(false);
    solver.setGapTolerance(0.0);
    solver.setPresolve(false);
    solver.setCutsEnabled(false);
    solver.setNumThreads(1);
    solver.setImpliedIntegerBranching(true);
    solver.load(lp);
    const auto result = solver.solve();
    REQUIRE(result.status == Status::Optimal);
    CHECK_THAT(result.objective, Catch::Matchers::WithinAbs(9.0, 1e-5));
    CHECK(solver.getLpStats().implied_integer_branchings > 1);
    CHECK(solver.getSearchStats().sibling_cache_hits > 0);
}
