#include "mip/implied_integers.h"
#include "mipx/cut_pool.h"
#include "mipx/dual_simplex.h"
#include "mipx/lp_problem.h"
#include "mipx/mip_solver.h"
#include "mipx/separators.h"

#include <algorithm>
#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_floating_point.hpp>
#include <cmath>
#include <random>
#include <span>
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
            CHECK_THAT(result.objective, Catch::Matchers::WithinAbs(best, 1e-5));
        }
    }
    CHECK(feasible > 100);
}
