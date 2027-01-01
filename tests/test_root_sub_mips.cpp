#include "../src/mip/lurking_bounds.h"
#include "../src/mip/sub_mip.h"
#include "enumerated_models.h"
#include "mipx/dual_simplex.h"
#include "mipx/lp_problem.h"
#include "mipx/mip_solver.h"
#include "mipx/mip_stats.h"
#include "portable_random.h"

#include <algorithm>
#include <array>
#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_floating_point.hpp>
#include <cmath>
#include <cstdint>
#include <iterator>
#include <map>
#include <numeric>
#include <optional>
#include <random>
#include <span>
#include <string>
#include <tuple>
#include <vector>

using namespace mipx;
using Catch::Matchers::WithinAbs;

namespace {

void maximize(LpProblem& lp) {
    lp.sense = Sense::Maximize;
    for (Real& c : lp.obj) {
        c = -c;
    }
}

/// The root keeps the weak point of its start heuristic, so that the
/// sub-MIPs have an incumbent and something to find.
void useWeakRoot(MipSolver& solver) {
    solver.setVerbose(false);
    solver.setGapTolerance(0.0);
    solver.setRootHeuristicThresholds(0, 0);
    solver.setRootRestart(false);
    solver.setCutsEnabled(false);
}

/// Enough close solutions for 12 stalled nodes in a row, also in a nested sub-MIP.
LpProblem randomKnapsacks(std::mt19937& rng, Index columns, Index rows) {
    LpProblem lp;
    lp.num_cols = columns;
    lp.num_rows = rows;
    lp.col_lower.assign(columns, 0.0);
    lp.col_upper.assign(columns, 1.0);
    lp.col_type.assign(columns, VarType::Binary);
    lp.row_lower.assign(rows, -kInf);
    for (Index j = 0; j < columns; ++j) {
        lp.obj.push_back(-static_cast<Real>(test::drawInt(rng, 10, 60)));
    }
    std::vector<Triplet> entries;
    for (Index i = 0; i < rows; ++i) {
        Real total = 0.0;
        for (Index j = 0; j < columns; ++j) {
            const Real a = test::drawInt(rng, 10, 60);
            entries.push_back({i, j, a});
            total += a;
        }
        lp.row_upper.push_back(std::floor(total / 2.0));
    }
    lp.matrix = SparseMatrix(rows, columns, entries);
    return lp;
}

/// Equality knapsacks through a drawn point: a rounding seldom meets them.
LpProblem randomEqualities(std::mt19937& rng, Index columns, Index rows) {
    LpProblem lp = randomKnapsacks(rng, columns, rows);
    std::vector<Real> point;
    for (Index j = 0; j < columns; ++j) {
        point.push_back(test::drawInt(rng, 0, 1));
    }
    for (Index i = 0; i < rows; ++i) {
        const auto row = lp.matrix.row(i);
        Real activity = 0.0;
        for (Index k = 0; k < row.size(); ++k) {
            activity += row.values[k] * point[row.indices[k]];
        }
        lp.row_lower[i] = activity;
        lp.row_upper[i] = activity;
    }
    return lp;
}

/// Covering rows over a fifth of the columns each: a sub-MIP takes over 10000 LP
/// iterations.
LpProblem randomCover(std::mt19937& rng, Index columns, Index rows) {
    LpProblem lp;
    lp.num_cols = columns;
    lp.num_rows = rows;
    lp.obj.assign(columns, 1.0);
    lp.col_lower.assign(columns, 0.0);
    lp.col_upper.assign(columns, 1.0);
    lp.col_type.assign(columns, VarType::Binary);
    lp.row_lower.assign(rows, 1.0);
    lp.row_upper.assign(rows, kInf);
    std::vector<Triplet> entries;
    for (Index i = 0; i < rows; ++i) {
        for (Index j = 0; j < columns; ++j) {
            if (test::drawInt(rng, 0, 9) < 2) {
                entries.push_back({i, j, 1.0});
            }
        }
    }
    lp.matrix = SparseMatrix(rows, columns, entries);
    return lp;
}

/// HiGHS's addRootRedcost as written, each new bound compared with all of its
/// column's: what LurkingBounds::record has to keep.
class ScannedBounds {
public:
    struct Counts {
        Int ties = 0;         // Steps kept beside one at an equal cutoff.
        Int removed = 0;      // Steps a new one took out.
        Int dominated = 0;    // Bounds a kept step refused.
        Int wide_steps = 0;   // Columns with more bounds than the limit.
        Int fewer_steps = 0;  // Calls with a lower limit.
        Int unordered = 0;    // Neighbours whose bounds do not loosen strictly.
    };

    void record(const std::vector<VarType>& types, const std::vector<Real>& lower,
                const std::vector<Real>& upper, const std::vector<Real>& costs, Real objective,
                Counts& counts) {
        constexpr Real kTol = 1e-6;
        steps_.resize(2 * types.size());
        Int large = 0;
        for (std::size_t j = 0; j < types.size(); ++j) {
            large += types[j] != VarType::Continuous && upper[j] - lower[j] >= 512.0 &&
                     std::abs(costs[j]) > kTol;
        }
        int shift = 0;
        std::frexp(large / 10, &shift);
        const int exponent = shift > 5 ? 10 - std::min(shift, 10) + 5 : 10;
        counts.fewer_steps += exponent < 10;
        const std::int64_t limit = std::int64_t{1} << exponent;
        for (std::size_t j = 0; j < types.size(); ++j) {
            if (types[j] == VarType::Continuous || lower[j] >= upper[j] ||
                std::abs(costs[j]) <= kTol) {
                continue;
            }
            const bool is_upper = costs[j] > 0.0;
            const std::int64_t sign = is_upper ? 1 : -1;
            const Real from = is_upper ? lower[j] : upper[j];
            const Real to = is_upper ? upper[j] : lower[j];
            if (std::abs(from) >= 1e9) {
                continue;
            }
            const std::int64_t first = std::llround(from);
            const std::int64_t last =
                std::abs(to) >= 1e9 ? first + sign * limit : std::llround(to) - sign;
            const std::int64_t range = sign * (last - first);
            const std::int64_t step = range > limit ? (range + limit - 1) >> exponent : 1;
            counts.wide_steps += step > 1;
            auto& steps = steps_[2 * j + (is_upper ? 1 : 0)];
            for (std::int64_t k = 0; k <= range; k += step) {
                const Real units =
                    static_cast<Real>(sign * k) + static_cast<Real>(sign) * (1.0 - 10.0 * kTol);
                const Real cutoff = units * costs[j] + objective;
                if (!(cutoff < objective + kTol)) {
                    add(steps, cutoff, sign, first + sign * k, step, counts);
                }
            }
        }
    }

    [[nodiscard]] std::vector<LurkingBounds::Change> collect() const {
        std::vector<LurkingBounds::Change> changes;
        for (std::size_t i = 0; i < steps_.size(); ++i) {
            for (const auto& [cutoff, bound] : steps_[i]) {
                changes.push_back(
                    {cutoff, static_cast<Index>(i / 2), static_cast<Real>(bound), i % 2 == 1});
            }
        }
        std::ranges::sort(changes, [](const auto& a, const auto& b) {
            return std::tie(b.cutoff, a.col, a.is_upper, a.bound) <
                   std::tie(a.cutoff, b.col, b.is_upper, b.bound);
        });
        return changes;
    }

private:
    using Steps = std::multimap<Real, std::int64_t>;

    static void add(Steps& steps, Real cutoff, std::int64_t sign, std::int64_t bound,
                    std::int64_t step, Counts& counts) {
        const auto position = steps.lower_bound(cutoff);
        for (auto it = position; it != steps.end(); ++it) {
            if (sign * it->second < sign * bound + step) {
                ++counts.dominated;
                return;
            }
        }
        counts.ties += position != steps.end() && position->first == cutoff;
        const auto added = steps.emplace_hint(position, cutoff, bound);
        for (auto it = steps.begin(); it != added;) {
            if (sign * it->second >= sign * bound) {
                it = steps.erase(it);
                ++counts.removed;
            } else {
                ++it;
            }
        }
        counts.unordered +=
            (added != steps.begin() && sign * std::prev(added)->second >= sign * bound) ||
            (std::next(added) != steps.end() && sign * std::next(added)->second <= sign * bound);
    }

    std::vector<Steps> steps_;  // A column's lower bounds, then its upper bounds.
};

}  // namespace

TEST_CASE("Objective cutoff: only better points are found", "[rootsubmip]") {
    std::mt19937 rng(7650);
    Int solved = 0;
    for (Int k = 0; k < 60; ++k) {
        LpProblem lp = randomModel(rng, 4 + k % 5);
        if (k % 2 == 1) {
            maximize(lp);
        }
        const std::optional<Real> optimum = enumerateOptimum(lp);
        if (!optimum) {
            continue;
        }
        ++solved;
        const Real better = lp.sense == Sense::Minimize ? -1.0 : 1.0;
        for (const bool presolve : {false, true}) {
            CAPTURE(k, *optimum, presolve);
            MipSolver solver;
            solver.setVerbose(false);
            solver.setGapTolerance(0.0);
            solver.setPresolve(presolve);
            solver.load(lp);

            // The costs are integers, so one off the optimum leaves only it.
            solver.setObjectiveCutoff(*optimum - better);
            const MipResult found = solver.solve();
            REQUIRE(found.status == Status::Optimal);
            CHECK_THAT(found.objective, WithinAbs(*optimum, kObjTol));
            CHECK(holds(lp, found.solution, 1e-6));

            solver.setObjectiveCutoff(*optimum);
            const MipResult none = solver.solve();
            CHECK(none.status == Status::Infeasible);
            CHECK(none.solution.empty());
            CHECK(none.gap == kInf);

            solver.setObjectiveCutoff(std::nullopt);
            const MipResult plain = solver.solve();
            REQUIRE(plain.status == Status::Optimal);
            CHECK_THAT(plain.objective, WithinAbs(*optimum, kObjTol));
        }
    }
    CHECK(solved > 20);
}

TEST_CASE("Objective cutoff: a model presolve solves outright", "[rootsubmip]") {
    LpProblem lp;
    lp.num_cols = 1;
    lp.obj = {1.0};
    lp.col_lower = {2.0};
    lp.col_upper = {5.0};
    lp.col_type = {VarType::Integer};
    lp.matrix = SparseMatrix(0, 1, {});
    MipSolver solver;
    solver.setVerbose(false);
    solver.load(lp);
    solver.setObjectiveCutoff(3.0);
    const MipResult found = solver.solve();
    REQUIRE(found.status == Status::Optimal);
    REQUIRE(found.solution.size() == 1);
    CHECK_THAT(found.solution[0], WithinAbs(2.0, 1e-9));
    solver.setObjectiveCutoff(2.0);
    const MipResult none = solver.solve();
    CHECK(none.status == Status::Infeasible);
    CHECK(none.solution.empty());
}

TEST_CASE("Objective cutoff: a model without columns", "[rootsubmip]") {
    LpProblem lp;
    lp.obj_offset = 2.0;
    lp.matrix = SparseMatrix(0, 0, {});
    for (const bool presolve : {false, true}) {
        CAPTURE(presolve);
        MipSolver solver;
        solver.setVerbose(false);
        solver.setPresolve(presolve);
        solver.load(lp);
        solver.setObjectiveCutoff(3.0);
        const MipResult found = solver.solve();
        CHECK(found.status == Status::Optimal);
        CHECK_THAT(found.objective, WithinAbs(2.0, 1e-9));
        solver.setObjectiveCutoff(2.0);
        CHECK(solver.solve().status == Status::Infeasible);
    }
}

TEST_CASE("Objective cutoff: a root restart keeps it", "[rootsubmip]") {
    std::mt19937 rng(7655);
    Int restarts = 0;
    for (Int k = 0; k < 150; ++k) {
        LpProblem lp = randomModel(rng, 4 + k % 5);
        if (k % 2 == 1) {
            maximize(lp);
        }
        const std::optional<Real> optimum = enumerateOptimum(lp);
        if (!optimum) {
            continue;
        }
        const Real worse = lp.sense == Sense::Minimize ? 1.0 : -1.0;
        MipSolver solver;
        useWeakRoot(solver);
        solver.setRootRestart(true);
        solver.load(lp);
        // Loose, so that the root has an incumbent to fix columns with; then
        // the optimum itself, which leaves nothing to find.
        for (const Real slack : {30.0, 5.0, 0.0}) {
            CAPTURE(k, *optimum, slack);
            solver.setObjectiveCutoff(*optimum + worse * slack);
            const MipResult result = solver.solve();
            restarts += solver.getRootRestartStats().restarts;
            if (slack == 0.0) {
                CHECK(result.status == Status::Infeasible);
                CHECK(result.solution.empty());
                continue;
            }
            REQUIRE(result.status == Status::Optimal);
            CHECK_THAT(result.objective, WithinAbs(*optimum, kObjTol));
            CHECK(holds(lp, result.solution, 1e-6));
        }
    }
    CHECK(restarts > 0);
}

TEST_CASE("Lurking bounds: what reduced costs fix at lower cutoffs", "[rootsubmip]") {
    const std::array types{VarType::Integer, VarType::Integer, VarType::Continuous};
    const std::array<Real, 3> lower{0.0, 1.0, 0.0};
    const std::array<Real, 3> upper{3.0, 2.0, 9.0};
    const std::array<Real, 3> reduced_costs{2.0, -5.0, 4.0};
    LurkingBounds lurking;
    CHECK(lurking.empty());
    lurking.record(types, lower, upper, reduced_costs, 10.0);
    CHECK_FALSE(lurking.empty());

    // Column 0 leaves 0 at a cost of 2 a unit, column 1 leaves 2 at 5.
    auto changes = lurking.collect(lower, upper);
    REQUIRE(changes.size() == 4);
    const std::array<Real, 4> cutoffs{16.0, 15.0, 14.0, 12.0};
    const std::array<Index, 4> cols{0, 1, 0, 0};
    const std::array<Real, 4> bounds{2.0, 2.0, 1.0, 0.0};
    for (std::size_t i = 0; i < changes.size(); ++i) {
        CAPTURE(i);
        CHECK_THAT(changes[i].cutoff, WithinAbs(cutoffs[i], 1e-3));
        CHECK(changes[i].cutoff < cutoffs[i]);
        CHECK(changes[i].col == cols[i]);
        CHECK(changes[i].bound == bounds[i]);
        CHECK(changes[i].is_upper == (cols[i] == 0));
    }

    // A better root LP replaces what it dominates and keeps the rest.
    lurking.record(types, lower, upper, std::array<Real, 3>{2.0, 0.0, 0.0}, 11.5);
    changes = lurking.collect(lower, upper);
    REQUIRE(changes.size() == 4);
    CHECK_THAT(changes[0].cutoff, WithinAbs(17.5, 1e-3));
    CHECK_THAT(changes[1].cutoff, WithinAbs(15.5, 1e-3));
    CHECK(changes[2].col == 1);

    // Bounds already that tight are left out.
    const std::array<Real, 3> tight_upper{1.0, 2.0, 9.0};
    changes = lurking.collect(lower, tight_upper);
    REQUIRE(changes.size() == 2);
    CHECK(changes[0].col == 1);
    CHECK(changes[1].bound == 0.0);
}

TEST_CASE("Lurking bounds: a column the rows hold at a bound", "[rootsubmip]") {
    const std::array types{VarType::Integer};
    const std::array<Real, 1> lower{0.0};
    const std::array<Real, 1> upper{3.0};
    for (const Real cost : {kInf, -kInf}) {
        CAPTURE(cost);
        LurkingBounds lurking;
        lurking.record(types, lower, upper, std::array<Real, 1>{cost}, 10.0);
        const auto changes = lurking.collect(lower, upper);
        REQUIRE(changes.size() == 1);
        CHECK(changes[0].cutoff == kInf);
        CHECK(changes[0].is_upper == (cost > 0.0));
        CHECK(changes[0].bound == (cost > 0.0 ? 0.0 : 3.0));
    }
}

TEST_CASE("Lurking bounds: the neighbours decide as the whole list does", "[rootsubmip]") {
    std::mt19937 rng(983);
    const auto draw = [&](Int low, Int high) {
        return std::uniform_int_distribution<Int>(low, high)(rng);
    };
    ScannedBounds::Counts counts;
    for (Int k = 0; k < 80; ++k) {
        // The last one has enough large domains for fewer steps a column.
        const bool many = k == 79;
        const Index n = many ? 450 : draw(1, 6);
        std::vector<VarType> types(n, VarType::Integer);
        std::vector<Real> lower(n);
        std::vector<Real> upper(n);
        for (Index j = 0; j < n; ++j) {
            if (!many && draw(0, 9) == 0) {
                types[j] = VarType::Continuous;
            }
            const std::array<Int, 5> ranges{1, 4, 40, 1500, 5000};
            lower[j] = draw(-5, 5);
            upper[j] = lower[j] + draw(1, ranges[many ? 4 : draw(0, 4)]);
            if (draw(0, 9) == 0) {
                (draw(0, 1) == 0 ? lower[j] : upper[j]) = draw(0, 1) == 0 ? -kInf : kInf;
            }
        }
        // At the large objective the small costs round to equal cutoffs.
        const Real base = draw(0, 3) == 0 ? 1e11 : 0.0;
        LurkingBounds lurking;
        ScannedBounds scanned;
        for (Int round = 0; round < (many ? 2 : 8); ++round) {
            const Real objective = base + draw(0, 6);
            std::vector<Real> costs(n);
            for (Real& cost : costs) {
                const std::array<Real, 8> sizes{0.0, 1.5e-6, 1e-5, 0.01, 0.5, 1.0, 3.0, kInf};
                cost = sizes[draw(0, 7)] * (draw(0, 1) == 0 ? 1.0 : -1.0);
            }
            lurking.record(types, lower, upper, costs, objective);
            scanned.record(types, lower, upper, costs, objective, counts);
            const std::vector<Real> no_lower(n, -kInf);
            const std::vector<Real> no_upper(n, kInf);
            const auto kept = lurking.collect(no_lower, no_upper);
            const auto expected = scanned.collect();
            CAPTURE(k, round);
            REQUIRE(kept.size() == expected.size());
            CHECK(std::ranges::equal(kept, expected, [](const auto& a, const auto& b) {
                return a.cutoff == b.cutoff && a.col == b.col && a.bound == b.bound &&
                       a.is_upper == b.is_upper;
            }));
            // Later root LPs have tighter bounds.
            for (Index j = 0; j < n; ++j) {
                if (draw(0, 3) == 0 && upper[j] - lower[j] > 1.0) {
                    if (std::isfinite(lower[j]) && draw(0, 1) == 0) {
                        lower[j] += 1.0;
                    } else if (std::isfinite(upper[j])) {
                        upper[j] -= 1.0;
                    }
                }
            }
        }
    }
    CHECK(counts.unordered == 0);
    CHECK(counts.ties > 100);
    CHECK(counts.removed > 1000);
    CHECK(counts.dominated > 1000);
    CHECK(counts.wide_steps > 100);
    CHECK(counts.fewer_steps > 0);
}

TEST_CASE("Basic degenerate reduced costs bound the LP away from the bound", "[rootsubmip]") {
    std::mt19937 rng(7653);
    Int finite = 0;
    Int infinite = 0;
    for (Int k = 0; k < 400; ++k) {
        LpProblem lp = randomModel(rng, 4 + k % 5);
        if (k % 2 == 1) {
            maximize(lp);
        }
        const Real better = lp.sense == Sense::Minimize ? 1.0 : -1.0;
        DualSimplexSolver solver;
        solver.setVerbose(false);
        solver.load(lp);
        std::vector<Index> cols(lp.num_cols);
        std::iota(cols.begin(), cols.end(), 0);
        std::vector<Real> none(lp.num_cols, 0.0);
        CHECK(solver.addBasicDegenerateReducedCosts(cols, 1e-6, none) == 0);
        if (solver.solve().status != Status::Optimal) {
            continue;
        }
        const Real optimum = solver.getObjective();
        const auto primals = solver.getPrimalValues();
        const auto plain = solver.getReducedCosts();
        auto extended = plain;
        (void)solver.addBasicDegenerateReducedCosts(cols, 1e-6, extended);
        // The LP is as it was.
        CHECK(solver.getPrimalValues() == primals);
        CHECK(solver.getReducedCosts() == plain);
        const LpResult again = solver.solve();
        CHECK(again.status == Status::Optimal);
        CHECK(again.iterations == 0);
        CHECK_THAT(again.objective, WithinAbs(optimum, 1e-9));
        for (const Index j : cols) {
            if (extended[j] == plain[j]) {
                continue;
            }
            CAPTURE(k, j, extended[j], primals[j], lp.col_lower[j], lp.col_upper[j]);
            const Real cost = better * extended[j];
            REQUIRE(std::abs(cost) >= 1e-6);
            const bool at_lower = cost > 0.0;
            CHECK_THAT(primals[j], WithinAbs(at_lower ? lp.col_lower[j] : lp.col_upper[j], 1e-6));
            // Half a unit off its bound, the column costs at least that much.
            LpProblem moved = lp;
            (at_lower ? moved.col_lower[j] : moved.col_upper[j]) += at_lower ? 0.5 : -0.5;
            DualSimplexSolver check;
            check.setVerbose(false);
            check.load(moved);
            const Status status = check.solve().status;
            if (std::isinf(cost)) {
                ++infinite;
                CHECK(status == Status::Infeasible);
            } else if (status != Status::Infeasible) {
                ++finite;
                REQUIRE(status == Status::Optimal);
                CHECK(better * (check.getObjective() - optimum) >= 0.5 * std::abs(cost) - 1e-6);
            }
        }
    }
    CAPTURE(finite, infinite);
    CHECK(finite > 0);
    CHECK(infinite > 0);
}

TEST_CASE("Root sub-MIPs: nested solves run them down to the last level", "[rootsubmip]") {
    std::mt19937 rng(7654);
    Int deepest = 0;
    Int last_ran = 0;
    for (Int k = 0; k < 70; ++k) {
        // The small ones often end at a sub-MIP's root, before it has its own.
        const LpProblem lp = k < 60 ? randomModel(rng, 4 + k % 5) : randomKnapsacks(rng, 25, 5);
        for (const Int level :
             {1, MipSolver::kMaxRootSubMipLevel - 1, MipSolver::kMaxRootSubMipLevel}) {
            MipSolver solver;
            useWeakRoot(solver);
            solver.setRootSubMipsEnabled(true);
            solver.setRootSubMipLevel(level);
            solver.load(lp);
            (void)solver.solve();
            const Int sub_mips =
                solver.getRootReducedCostStats().sub_mips + solver.getSubMipRensStats().sub_mips;
            CAPTURE(k, level, sub_mips);
            if (level == 1) {
                deepest = std::max(deepest, solver.getDeepestRootSubMipLevel());
            } else if (level < MipSolver::kMaxRootSubMipLevel) {
                // Its sub-MIPs are of the last level and have none of their own.
                // The stats are the last root's, the level is every root's.
                const Int reached = solver.getDeepestRootSubMipLevel();
                CHECK(
                    (reached == MipSolver::kMaxRootSubMipLevel || (reached == 0 && sub_mips == 0)));
                last_ran += sub_mips > 0 ? 1 : 0;
            } else {
                CHECK(sub_mips == 0);
                CHECK(solver.getDeepestRootSubMipLevel() == 0);
            }
        }
    }
    // Those of a level 1 solve are of level 2 and run some of level 3.
    CHECK(deepest >= 3);
    CHECK(last_ran > 0);
}

TEST_CASE("Root sub-MIPs: the budget scales a sub-MIP's iterations in full", "[rootsubmip]") {
    // 100 iterations, 40 of them in a sub-MIP of its own that left a quarter
    // of the columns unfixed, in a sub-MIP that left half unfixed: the count
    // takes half of all 100, where HiGHS takes half of 60 + 10 (#765).
    CHECK_THAT(budgetedSubMipIterations(100, 0.5), WithinAbs(50.0, 1e-12));
    CHECK_THAT(budgetedSubMipIterations(100, 1.0), WithinAbs(100.0, 1e-12));
    CHECK(budgetedSubMipIterations(0, 0.5) == 0.0);
    // Those 50 left out do not raise the budget of a sub-MIP (#938), only that
    // of a solve of its own.
    CHECK_THAT(rootSubMipAllowance(150.0, 50.0, true), WithinAbs(80.0, 1e-12));
    CHECK_THAT(rootSubMipAllowance(150.0, 50.0, false), WithinAbs(10007.5, 1e-9));
}

TEST_CASE("Root sub-MIPs: the cut rows are the LP's rows after the model's", "[rootsubmip]") {
    LpProblem lp;
    lp.num_cols = 3;
    lp.obj = {-1.0, -2.0, -3.0};
    lp.col_lower = {0.0, 0.0, 0.0};
    lp.col_upper = {4.0, 4.0, 4.0};
    lp.col_type.assign(3, VarType::Integer);
    lp.num_rows = 1;
    lp.row_lower = {-kInf};
    lp.row_upper = {9.0};
    lp.row_names = {"r"};
    lp.matrix = SparseMatrix(1, 3, {{0, 0, 1.0}, {0, 1, 2.0}, {0, 2, 400.0}});
    DualSimplexSolver solver;
    solver.load(lp);
    const std::vector<Index> starts{0, 2};
    const std::vector<Index> cols{0, 2, 1};
    const std::vector<Real> values{1.0, 3.0, 5.0};
    const std::vector<Real> lower{-kInf, 1.0};
    const std::vector<Real> upper{6.0, kInf};
    solver.addRows(starts, cols, values, lower, upper);

    LpProblem sub = lp;
    addCutRows(sub, solver);
    REQUIRE(sub.num_rows == 3);
    REQUIRE(sub.matrix.numRows() == 3);
    CHECK(sub.row_names.size() == 3);
    CHECK(sub.row_lower == std::vector<Real>{-kInf, -kInf, 1.0});
    REQUIRE(sub.row_upper.size() == 3);
    CHECK(sub.row_upper[2] == kInf);
    CHECK_THAT(sub.row_upper[1], WithinAbs(6.0, 1e-12));
    const std::array<std::array<Real, 3>, 3> rows{
        {{1.0, 2.0, 400.0}, {1.0, 0.0, 3.0}, {0.0, 5.0, 0.0}}};
    for (Index i = 0; i < 3; ++i) {
        for (Index j = 0; j < 3; ++j) {
            CHECK_THAT(sub.matrix.coeff(i, j), WithinAbs(rows[i][j], 1e-12));
        }
    }
    addCutRows(sub, solver);  // It has them all now.
    CHECK(sub.num_rows == 3);
}

TEST_CASE("Root sub-MIPs: they take the root's cuts and keep the optimum", "[rootsubmip]") {
    std::mt19937 rng(938);
    Int with_cuts = 0;
    for (Int k = 0; k < 100; ++k) {
        const LpProblem lp = randomModel(rng, 5 + k % 5);
        const std::optional<Real> optimum = enumerateOptimum(lp);
        if (!optimum) {
            continue;
        }
        for (const Int level : {0, 1}) {
            CAPTURE(k, level, *optimum);
            MipSolver solver;
            useWeakRoot(solver);
            solver.setCutsEnabled(true);
            solver.setRootSubMipsEnabled(true);
            solver.setRootSubMipLevel(level);
            solver.load(lp);
            const MipResult result = solver.solve();
            REQUIRE(result.status == Status::Optimal);
            CHECK_THAT(result.objective, WithinAbs(*optimum, kObjTol));
            REQUIRE(holds(lp, result.solution, 1e-6));
            const Int cut_rows = std::max(solver.getRootReducedCostStats().cut_rows,
                                          solver.getSubMipRensStats().cut_rows);
            if (level == 0) {
                with_cuts += cut_rows > 0 ? 1 : 0;
            } else {
                CHECK(cut_rows == 0);
            }
        }
    }
    CAPTURE(with_cuts);
    CHECK(with_cuts > 0);
}

// #1095: a RENS dive LP at the work cap is solved again on an LP's defaults,
// with the root's cuts in it, and one below the cap keeps its path.
TEST_CASE("Root sub-MIPs: a RENS dive LP at its work cap is solved again", "[rootsubmip]") {
    std::mt19937 rng(1095);
    Int resolved = 0;
    Int resolved_with_cuts = 0;
    for (Int k = 0; k < 100; ++k) {
        const LpProblem lp = randomModel(rng, 5 + k % 5);
        const std::optional<Real> optimum = enumerateOptimum(lp);
        if (!optimum) {
            continue;
        }
        CAPTURE(k, *optimum);
        const auto solve = [&](std::uint64_t cap, MipRootSubMipStats& rens) {
            MipSolver solver;
            useWeakRoot(solver);
            solver.setCutsEnabled(true);
            solver.setNumThreads(1);
            solver.setRootSubMipsEnabled(true);
            solver.setRootLpWorkCap(cap);
            solver.load(lp);
            MipResult result = solver.solve();
            rens = solver.getSubMipRensStats();
            REQUIRE(result.status == Status::Optimal);
            CHECK_THAT(result.objective, WithinAbs(*optimum, kObjTol));
            REQUIRE(holds(lp, result.solution, 1e-6));
            return result;
        };
        MipRootSubMipStats rens;
        const MipResult without = solve(0, rens);
        CHECK(rens.dive_lps_resolved == 0);
        const Int dive_nodes = rens.dive_nodes;
        const MipResult below = solve(std::uint64_t{1} << 60, rens);
        CHECK(rens.dive_lps_resolved == 0);
        CHECK(rens.dive_nodes == dive_nodes);
        CHECK(below.nodes == without.nodes);
        CHECK(below.lp_iterations == without.lp_iterations);
        CHECK(below.work_units == without.work_units);
        CHECK(below.solution == without.solution);

        (void)solve(1, rens);
        CHECK(rens.dive_lps_resolved <= rens.dive_nodes);
        resolved += rens.dive_lps_resolved;
        if (rens.dive_lps_resolved > 0) {
            resolved_with_cuts += rens.cut_rows > 0 ? 1 : 0;
        }
    }
    CAPTURE(resolved, resolved_with_cuts);
    CHECK(resolved > 0);
    CHECK(resolved_with_cuts > 0);
}

// #1098: the solve's cap holds for the root LPs of its sub-MIPs, at every level.
TEST_CASE("Root sub-MIPs: a sub-MIP's root LP takes over the work cap", "[rootsubmip]") {
    std::mt19937 rng(1098);
    Int resolved = 0;
    Int resolved_in_nested = 0;
    for (Int k = 0; k < 12; ++k) {
        const LpProblem lp = randomKnapsacks(rng, 30, 5);
        CAPTURE(k);
        MipRootSubMipStats stats;
        const auto solve = [&](std::uint64_t cap) {
            MipSolver solver;
            useWeakRoot(solver);
            solver.setNumThreads(1);
            solver.setRootSubMipsEnabled(true);
            solver.setRootLpWorkCap(cap);
            solver.load(lp);
            MipResult result = solver.solve();
            stats = solver.getRootReducedCostStats();
            REQUIRE(result.status == Status::Optimal);
            REQUIRE(holds(lp, result.solution, 1e-6));
            return result;
        };
        const MipResult without = solve(0);
        CHECK(stats.root_lps_resolved == 0);
        const MipResult below = solve(std::uint64_t{1} << 60);
        CHECK(stats.root_lps_resolved == 0);
        CHECK(below.nodes == without.nodes);
        CHECK(below.lp_iterations == without.lp_iterations);
        CHECK(below.work_units == without.work_units);
        CHECK(below.solution == without.solution);

        const MipResult at = solve(1);
        CHECK_THAT(at.objective, WithinAbs(without.objective, kObjTol));
        resolved += stats.root_lps_resolved;
        // More than one a sub-MIP: the rest are those of sub-MIPs nested in it.
        resolved_in_nested += stats.root_lps_resolved > stats.sub_mips ? 1 : 0;
    }
    CAPTURE(resolved, resolved_in_nested);
    CHECK(resolved > 0);
    CHECK(resolved_in_nested > 0);

    const LpProblem lp = randomModel(rng, 5);
    const DualSimplexOptions options = DualSimplexOptions::mip();
    MipSolver without_cap;
    loadSubMip(without_cap, lp, {.lp_options = options});
    CHECK(without_cap.getRootLpWorkCap() == 0);
    MipSolver with_cap;
    loadSubMip(with_cap, lp, {.lp_options = options, .root_lp_work_cap = 7});
    CHECK(with_cap.getRootLpWorkCap() == 7);
}

TEST_CASE("Root sub-MIPs: a sub-MIP's node limit counts its own sub-MIPs'", "[rootsubmip]") {
    std::mt19937 rng(9380);
    Int ended_by_nested = 0;
    Int limit_gone_at_root = 0;
    for (Int k = 0; k < 20; ++k) {
        const LpProblem lp = randomKnapsacks(rng, 30, 5);
        // At 30 the LP allowance can stop RENS first, at 3 only the nodes do.
        const Int limit = k % 2 == 0 ? 30 : 3;
        for (const Int level : {0, 1}) {
            CAPTURE(k, level, limit);
            MipSolver solver;
            useWeakRoot(solver);
            solver.setPresolve(false);
            solver.setSubMipStallNodes(0);
            solver.setRootSubMipsEnabled(true);
            solver.setRootSubMipLevel(level);
            solver.setNodeLimit(limit);
            solver.load(lp);
            const MipResult result = solver.solve();
            const Int nested = solver.getNestedSubMipNodes();
            CAPTURE(result.nodes, nested);
            if (level == 0) {
                CHECK(nested == 0);
                continue;
            }
            if (result.status == Status::NodeLimit) {
                CHECK(result.nodes + nested >= limit);
                // The root counts even when its sub-MIPs used the limit up.
                CHECK((result.nodes + nested == limit || result.nodes == 1));
                ended_by_nested += nested > 0 ? 1 : 0;
            }
            // Every column is binary, so what the first sub-MIP's fixings left
            // open is one minus its fixing rate. RENS does not start after it.
            const MipRootSubMipStats& first = solver.getRootReducedCostStats();
            if (first.sub_mips > 0 &&
                (1.0 - first.fixing_rate) * static_cast<Real>(first.sub_mip_nodes) >= limit + 1) {
                ++limit_gone_at_root;
                CHECK_FALSE(solver.getSubMipRensStats().ran);
            }
        }
    }
    CAPTURE(ended_by_nested, limit_gone_at_root);
    CHECK(ended_by_nested > 0);
    CHECK(limit_gone_at_root > 0);
}

// #874's, #915's, #929's and #999's defaults were measured with sub-MIPs that run without them.
TEST_CASE("Root sub-MIPs: a sub-MIP leaves out the whole solve's defaults", "[rootsubmip]") {
    std::mt19937 rng(874);
    LpProblem lp = randomModel(rng, 5);
    const DualSimplexOptions options = DualSimplexOptions::mip();
    const SubMipSettings settings{.lp_options = options, .presolve = true, .cuts = true};
    const auto loaded = [&] {
        MipSolver sub;
        loadSubMip(sub, lp, settings);
        CHECK_FALSE(sub.getRootCutRecheck());
        CHECK_FALSE(sub.getRootCutOrthogonalSelection());
        CHECK_FALSE(sub.getRootCutRetryBackoff());
        CHECK_FALSE(sub.getRowVariableBounds());
        CHECK_FALSE(sub.getCutFamilyConfig().path);
        CHECK_FALSE(sub.getCutFamilyConfig().tableau);
        CHECK_FALSE(sub.getCutFamilyConfig().clique_search);
        CHECK(sub.getBranchScoreMode() == BranchScoreMode::LargerGain);
        CHECK_FALSE(sub.getStrongBranchLpBudgetEnabled());
        CHECK_FALSE(sub.getInheritBoundsEnabled());
        CHECK_FALSE(sub.getObjectiveIntegralityEnabled());
        CHECK_FALSE(sub.getPreRootLocalMipEnabled());
        CHECK_FALSE(sub.getPreRootSetSearchEnabled());
        return sub.getRootPresolveOptions();
    };
    PresolveOptions expected = PresolveOptions::mip();
    expected.enable_probing = false;
    expected.enable_aggregator_long_pass = false;
    expected.enable_covering_dominated_columns = false;
    REQUIRE(lp.hasIntegers());
    CHECK(loaded() == expected);
    // With every integer column fixed away it is an LP, with an LP's rules.
    lp.col_type.assign(lp.col_type.size(), VarType::Continuous);
    CHECK(loaded() == PresolveOptions::dualSimplex());
}

TEST_CASE("Nested sub-MIP cut rounds: from level 2 on, and passed on", "[rootsubmip]") {
    std::mt19937 rng(9770);
    const LpProblem lp = randomModel(rng, 5);
    const DualSimplexOptions options = DualSimplexOptions::mip();
    for (const Int rounds : {0, 5}) {
        for (const Int level : {0, 1, 2, 3}) {
            CAPTURE(rounds, level);
            MipSolver sub;
            loadSubMip(
                sub, lp,
                {.lp_options = options, .root_submip_level = level, .nested_cut_rounds = rounds});
            const bool on = rounds > 0 && level > 1;
            CHECK(sub.getNestedSubMipCutRounds() == rounds);
            CHECK(sub.getRootCutOrthogonalSelection() == on);
            CHECK(sub.getCutFamilyConfig().path == on);
            CHECK(sub.getRootCutLimits().rounds == (on ? rounds : 0));
            CHECK(sub.getRootCutLimits().time_share == 0.0);
            CHECK_FALSE(sub.getCutFamilyConfig().tableau);
            CHECK_FALSE(sub.getRootCutRetryBackoff());
        }
    }
    MipSolver solver;
    CHECK(solver.getNestedSubMipCutRounds() == 0);
    solver.setNestedSubMipCutRounds(-1);
    CHECK(solver.getNestedSubMipCutRounds() == 0);
}

TEST_CASE("Nested sub-MIP cut rounds: reach the nested sub-MIPs", "[rootsubmip]") {
    std::mt19937 rng(9771);
    Int changed = 0;
    for (Int k = 0; k < 10; ++k) {
        const LpProblem lp = randomKnapsacks(rng, 40, 5);
        CAPTURE(k);
        const auto solveWith = [&](MipSolver& solver, bool sub_mips, Int rounds) {
            useWeakRoot(solver);
            solver.setRootSubMipsEnabled(sub_mips);
            solver.setSubMipRinsEnabled(sub_mips);
            solver.setSubMipDefaultsShare(0.0);  // Else the rounds do nothing.
            solver.setNestedSubMipCutRounds(rounds);
            solver.load(lp);
            return solver.solve();
        };
        MipSolver none;
        const MipResult reference = solveWith(none, false, 0);
        REQUIRE(reference.status == Status::Optimal);
        std::array<Int, 2> iterations{};
        for (const Int on : {0, 1}) {
            CAPTURE(on);
            MipSolver solver;
            const MipResult result = solveWith(solver, true, on * 5);
            REQUIRE(result.status == Status::Optimal);
            CHECK_THAT(result.objective, WithinAbs(reference.objective, kObjTol));
            REQUIRE(holds(lp, result.solution, 1e-6));
            iterations[on] = solver.getRootReducedCostStats().lp_iterations +
                             solver.getSubMipRensStats().lp_iterations +
                             solver.getSubMipRinsStats().lp_iterations;
        }
        changed += iterations[0] != iterations[1] ? 1 : 0;
    }
    CAPTURE(changed);
    CHECK(changed > 0);
}

TEST_CASE("Sub-MIP defaults: a sub-MIP keeps them and passes the share on", "[rootsubmip]") {
    std::mt19937 rng(10940);
    const LpProblem lp = randomModel(rng, 5);
    const DualSimplexOptions options = DualSimplexOptions::mip();
    REQUIRE(lp.hasIntegers());
    const MipSolver whole;
    CHECK(whole.getNodeCuts());
    CHECK(whole.getNodeTableauCuts());
    CHECK(whole.getProbeUntilBestReliable());
    CHECK(whole.getBoundConflictLearningEnabled());
    CHECK(whole.getNodeCliquePropagation());
    CHECK(whole.getCliqueMaxBinaries() == 100'000'000);
    for (const double share : {0.0, 0.5}) {
        for (const Int level : {0, 1, 2}) {
            CAPTURE(share, level);
            MipSolver sub;
            loadSubMip(sub, lp,
                       {.lp_options = options,
                        .root_submip_level = level,
                        .nested_cut_rounds = 5,
                        .defaults_share = share,
                        .parent_work = 400.0});
            const bool on = share > 0.0;
            CHECK(sub.getSubMipDefaultsShare() == share);
            CHECK(sub.getRootCutWorkLimit() == (on ? share * 400.0 : kInf));
            CHECK(sub.getRootCutRetryBackoff() == on);
            CHECK_FALSE(sub.getCutFamilyConfig().tableau);
            // #1108's switches, on in the whole solve, stay out at any share.
            CHECK_FALSE(sub.getNodeCuts());
            CHECK_FALSE(sub.getProbeUntilBestReliable());
            CHECK_FALSE(sub.getBoundConflictLearningEnabled());
            CHECK_FALSE(sub.getNodeCliquePropagation());
            CHECK(sub.getCliqueMaxBinaries() == 2000);
            CHECK(sub.getRootPresolveOptions().enable_probing == on);
            if (on) {
                CHECK(sub.getRootCutLimits().rounds == whole.getRootCutLimits().rounds);
                CHECK(sub.getRootCutOrthogonalSelection() == whole.getRootCutOrthogonalSelection());
                CHECK(sub.getCutFamilyConfig().path == whole.getCutFamilyConfig().path);
            }
        }
    }
    MipSolver nested;
    loadSubMip(nested, lp, {.lp_options = options, .defaults_share = 0.5, .parent_work = 1.0});
    CHECK(nested.getRootCutWorkLimit() == kSubMipCutWorkFloor);
    MipSolver solver;
    CHECK(solver.getSubMipDefaultsShare() == 0.01);
    CHECK(solver.getRootCutWorkLimit() == kInf);
    solver.setSubMipDefaultsShare(-1.0);
    CHECK(solver.getSubMipDefaultsShare() == 0.0);
}

TEST_CASE("Sub-MIP defaults: the same optimum, and the same solve twice", "[rootsubmip]") {
    std::mt19937 rng(10941);
    Int changed = 0;
    for (Int k = 0; k < 10; ++k) {
        const LpProblem lp = randomKnapsacks(rng, 40, 5);
        CAPTURE(k);
        const auto solveWith = [&](MipSolver& solver, bool sub_mips, double share) {
            useWeakRoot(solver);
            solver.setRootSubMipsEnabled(sub_mips);
            solver.setSubMipRinsEnabled(sub_mips);
            solver.setSubMipDefaultsShare(share);
            solver.load(lp);
            return solver.solve();
        };
        MipSolver none;
        const MipResult reference = solveWith(none, false, 0.0);
        REQUIRE(reference.status == Status::Optimal);
        std::array<Int, 4> iterations{};
        const std::array shares{0.0, 0.1, 1e6, 1e6};
        for (std::size_t i = 0; i < shares.size(); ++i) {
            CAPTURE(shares[i]);
            MipSolver solver;
            const MipResult result = solveWith(solver, true, shares[i]);
            REQUIRE(result.status == Status::Optimal);
            CHECK_THAT(result.objective, WithinAbs(reference.objective, kObjTol));
            REQUIRE(holds(lp, result.solution, 1e-6));
            iterations[i] = result.lp_iterations;
        }
        CHECK(iterations[2] == iterations[3]);
        changed += iterations[0] != iterations[2] ? 1 : 0;
    }
    CAPTURE(changed);
    CHECK(changed > 0);
}

TEST_CASE("Sub-MIP defaults: the parent's work moves the end of the root cuts", "[rootsubmip]") {
    // With the tiny share every sub-MIP has the floor of 20 units, with the huge
    // one no limit in effect: they differ only if the parent's work arrives.
    std::mt19937 rng(10943);
    const LpProblem lp = randomKnapsacks(rng, 200, 40);
    const auto iterations = [&](double share) {
        MipSolver solver;
        useWeakRoot(solver);
        solver.setRootSubMipsEnabled(true);
        solver.setNodeLimit(1);
        solver.setSubMipDefaultsShare(share);
        solver.load(lp);
        return solver.solve().lp_iterations;
    };
    CHECK(iterations(1e-9) != iterations(1e6));
}

TEST_CASE("Sub-MIP presolve: the aggregator's refusal limit reaches it", "[rootsubmip]") {
    std::mt19937 rng(1114);
    LpProblem lp = randomKnapsacks(rng, 40, 5);
    const DualSimplexOptions options = DualSimplexOptions::mip();
    for (const double share : {0.0, 0.5}) {
        CAPTURE(share);
        MipSolver sub;
        loadSubMip(sub, lp,
                   {.lp_options = options, .defaults_share = share, .aggregator_fill_refusals = 7});
        PresolveOptions expected = PresolveOptions::mip();
        expected.enable_probing = share > 0.0;
        expected.enable_aggregator_long_pass = false;
        expected.enable_covering_dominated_columns = false;
        expected.aggregator_fill_refusals = 7;
        CHECK(sub.getRootPresolveOptions() == expected);
        // Without integers it is an LP, with an LP's rules.
        LpProblem fixed = lp;
        fixed.col_type.assign(fixed.col_type.size(), VarType::Continuous);
        MipSolver plain;
        loadSubMip(plain, fixed,
                   {.lp_options = options, .defaults_share = share, .aggregator_fill_refusals = 7});
        CHECK(plain.getRootPresolveOptions() == PresolveOptions::dualSimplex());
    }

    // Beside the knapsacks, free columns x that an equation defines. The first
    // three would add too many entries, the last, in a longer equation, none.
    std::vector<Triplet> entries;
    for (Index i = 0; i < lp.num_rows; ++i) {
        const auto row = lp.matrix.row(i);
        for (Index k = 0; k < row.size(); ++k) {
            entries.push_back({i, row.indices[k], row.values[k]});
        }
    }
    const auto column = [&](Real lower, Real upper, Real cost) {
        lp.obj.push_back(cost);
        lp.col_lower.push_back(lower);
        lp.col_upper.push_back(upper);
        lp.col_type.push_back(VarType::Continuous);
        return lp.num_cols++;
    };
    const auto addRow = [&](Real lower, Real upper, const std::vector<Index>& columns, Real a) {
        for (const Index j : columns) {
            entries.push_back({lp.num_rows, j, a});
        }
        lp.row_lower.push_back(lower);
        lp.row_upper.push_back(upper);
        return lp.num_rows++;
    };
    for (Index block = 0; block < 4; ++block) {
        const bool last = block == 3;
        const Index x = column(-kInf, kInf, 0.0);
        std::vector<Index> ys;
        for (Index y = 0; y < (last ? 7 : 6); ++y) {
            ys.push_back(column(0.0, 10.0, 0.0));
        }
        entries.push_back({addRow(4.0, 4.0, ys, 1.0), x, 1.0});
        if (!last) {
            addRow(-kInf, 3.0, ys, 1.0);
        }
        for (Index k = 0; k < 4; ++k) {
            const Index row =
                addRow(-kInf, last ? 10.0 : 5.0, last ? ys : std::vector<Index>{}, 2.0);
            entries.push_back({row, x, 1.0});
            entries.push_back({row, column(0.0, 10.0, -1.0), 1.0});
        }
    }
    lp.matrix = SparseMatrix(lp.num_rows, lp.num_cols, entries);
    // The solve itself does not presolve, so only its sub-MIPs can differ.
    const auto solveWith = [&](Index refusals) {
        MipSolver solver;
        useWeakRoot(solver);
        solver.setPresolve(false);
        solver.setRootSubMipsEnabled(true);
        solver.setNodeLimit(1);
        solver.load(lp);
        PresolveOptions presolve = solver.getRootPresolveOptions();
        presolve.aggregator_fill_refusals = refusals;
        solver.setRootPresolveOptions(presolve);
        return solver.solve().lp_iterations;
    };
    const Int by_default = solveWith(3);
    CHECK(solveWith(3) == by_default);
    CHECK(solveWith(4) != by_default);
}

TEST_CASE("Root cut work limit: ends the loop after its first round", "[rootsubmip]") {
    std::mt19937 rng(10942);
    Int shorter = 0;
    for (Int k = 0; k < 10; ++k) {
        const LpProblem lp = randomKnapsacks(rng, 40, 5);
        CAPTURE(k);
        const auto rounds = [&](double limit) {
            MipSolver solver;
            solver.setVerbose(false);
            solver.setPresolve(false);
            solver.setRootRestart(false);
            solver.setRootCutWorkLimit(limit);
            solver.load(lp);
            const MipResult result = solver.solve();
            REQUIRE(result.status == Status::Optimal);
            return std::pair{solver.getCutStats().root_rounds, result.objective};
        };
        const auto [all, objective] = rounds(kInf);
        const auto [one, same] = rounds(0.0);
        CHECK(one <= 1);
        CHECK_THAT(same, WithinAbs(objective, kObjTol));
        shorter += one < all ? 1 : 0;
    }
    CHECK(shorter > 0);
}

TEST_CASE("Sub-MIP plunging: a sub-MIP takes the depth and passes it on", "[rootsubmip]") {
    std::mt19937 rng(9470);
    const LpProblem lp = randomModel(rng, 5);
    const DualSimplexOptions options = DualSimplexOptions::mip();
    for (const Int depth : {0, 7}) {
        CAPTURE(depth);
        MipSolver sub;
        loadSubMip(sub, lp, {.lp_options = options, .plunge_depth = depth});
        CHECK(sub.getPlungeMaxDepth() == depth);
        CHECK(sub.getPlungeBoundQuotient() == kSubMipPlungeBoundQuotient);
        CHECK(sub.getSubMipPlungeDepth() == depth);
    }
    MipSolver solver;
    CHECK(solver.getSubMipPlungeDepth() == 100);
    CHECK(solver.getPlungeMaxDepth() == 0);
    solver.setSubMipPlungeDepth(-1);
    CHECK(solver.getSubMipPlungeDepth() == 0);
}

TEST_CASE("Sub-MIP plunging: the sub-MIPs plunge and the solve's tree does not", "[rootsubmip]") {
    std::mt19937 rng(9471);
    Int root_plunged = 0;
    Int rins_plunged = 0;
    Int nested_plunged = 0;
    for (Int k = 0; k < 10; ++k) {
        const LpProblem lp = randomKnapsacks(rng, 40, 5);
        const auto solveWith = [&](MipSolver& solver, bool sub_mips, Int depth) {
            useWeakRoot(solver);
            solver.setRootSubMipsEnabled(sub_mips);
            solver.setSubMipRinsEnabled(sub_mips);
            solver.setSubMipPlungeDepth(depth);
            solver.load(lp);
            return solver.solve();
        };
        CAPTURE(k);
        MipSolver none;
        const MipResult reference = solveWith(none, false, 0);
        REQUIRE(reference.status == Status::Optimal);
        MipSolver off;
        MipSolver on;
        for (const auto& [solver, depth] : {std::pair{&off, 0}, std::pair{&on, 100}}) {
            CAPTURE(depth);
            const MipResult result = solveWith(*solver, true, depth);
            CHECK(solver->getSearchStats().plunge_nodes == 0);
            REQUIRE(result.status == Status::Optimal);
            CHECK_THAT(result.objective, WithinAbs(reference.objective, kObjTol));
            REQUIRE(holds(lp, result.solution, 1e-6));
        }
        const auto rootPlungeNodes = [](const MipSolver& solver) {
            return solver.getRootReducedCostStats().sub_mip_plunge_nodes +
                   solver.getSubMipRensStats().sub_mip_plunge_nodes;
        };
        CHECK(rootPlungeNodes(off) == 0);
        CHECK(off.getSubMipRinsStats().sub_mip_plunge_nodes == 0);
        root_plunged += rootPlungeNodes(on);
        rins_plunged += on.getSubMipRinsStats().sub_mip_plunge_nodes;

        const DualSimplexOptions options = DualSimplexOptions::mip();
        for (const Int depth : {0, 100}) {
            CAPTURE(depth);
            NestedSubMips nested;
            (void)solveSubMip(lp,
                              {.lp_options = options,
                               .node_limit = 200,
                               .root_submip_level = 1,
                               .submip_rins = true,
                               .plunge_depth = depth},
                              Deadline{}, &nested);
            if (depth == 0) {
                CHECK(nested.plunge_nodes + nested.nested_plunge_nodes == 0);
            }
            nested_plunged += nested.nested_plunge_nodes;
        }
    }
    CAPTURE(root_plunged, rins_plunged, nested_plunged);
    CHECK(root_plunged > 0);
    CHECK(rins_plunged > 0);
    CHECK(nested_plunged > 0);
}

TEST_CASE("Root sub-MIPs: they take central rounding while there is no incumbent", "[rootsubmip]") {
    std::mt19937 rng(10200);
    const DualSimplexOptions options = DualSimplexOptions::mip();
    Int without_point = 0;
    Int in_sub_mip = 0;
    for (Int k = 0; k < 10; ++k) {
        const LpProblem lp = randomEqualities(rng, 16 + k % 4, 2);
        CAPTURE(k);
        for (const bool enabled : {false, true}) {
            MipSolver sub;
            loadSubMip(sub, lp, {.lp_options = options, .central_rounding = enabled});
            CHECK(sub.getRootCentralRoundingEnabled() == enabled);
        }
        // Both runs reach the sub-MIPs alike when no point comes before them, so
        // only a centre inside the sub-MIPs can tell their work apart.
        std::array<double, 2> work{};
        std::array<std::string, 2> first;
        std::array<MipResult, 2> results;
        for (const bool enabled : {false, true}) {
            MipSolver solver;
            useWeakRoot(solver);
            solver.setPreRootFeasibilityJumpEnabled(false);
            solver.setPreRootLocalMipEnabled(false);
            solver.setRootCentralRoundingEnabled(enabled);
            solver.setIncumbentObserver([&](std::span<const Real>, const std::string& source) {
                if (first[enabled].empty()) {
                    first[enabled] = source;
                }
            });
            solver.load(lp);
            results[enabled] = solver.solve();
            work[enabled] = solver.getRootReducedCostStats().work_units +
                            solver.getSubMipRensStats().work_units;
        }
        REQUIRE(results[0].status == results[1].status);
        if (results[0].status == Status::Optimal) {
            CHECK_THAT(results[1].objective, WithinAbs(results[0].objective, kObjTol));
        }
        const auto notBeforeSubMips = [](const std::string& source) {
            return source == "root_reduced_cost" || source == "submip_rens" ||
                   source == "tree_integral";
        };
        if (notBeforeSubMips(first[0]) && notBeforeSubMips(first[1])) {
            ++without_point;
            in_sub_mip += work[0] != work[1] ? 1 : 0;
        }
    }
    CAPTURE(without_point);
    CHECK(in_sub_mip > 0);
}

TEST_CASE("Root sub-MIPs: the cutoff reaches the sub-MIP", "[rootsubmip]") {
    std::mt19937 rng(7651);
    Int solved = 0;
    for (Int k = 0; k < 20; ++k) {
        const LpProblem lp = randomModel(rng, 4 + k % 5);
        const std::optional<Real> optimum = enumerateOptimum(lp);
        if (!optimum) {
            continue;
        }
        ++solved;
        CAPTURE(k, *optimum);
        const DualSimplexOptions options = DualSimplexOptions::mip();
        SubMipSettings settings{.lp_options = options, .node_limit = 1000, .presolve = true};
        settings.cutoff = *optimum + 1.0;
        const MipResult found = solveSubMip(lp, settings, Deadline{});
        REQUIRE(found.status == Status::Optimal);
        CHECK_THAT(found.objective, WithinAbs(*optimum, kObjTol));
        settings.cutoff = *optimum;
        CHECK(solveSubMip(lp, settings, Deadline{}).status == Status::Infeasible);
    }
    CHECK(solved > 5);
}

TEST_CASE("Root sub-MIPs: they improve an incumbent and keep the optimum", "[rootsubmip]") {
    std::mt19937 rng(7652);
    Int reduced_cost_ran = 0;
    Int reduced_cost_improved = 0;
    Int rens_ran = 0;
    Int nothing_better = 0;
    Int same_tree = 0;
    // Steepest edge that keeps no weights starts each solve from unit ones.
    // Devex goes on from the root's, which the RENS dive's setBasis() resets,
    // and then the same tree can take other pivots.
    DualSimplexOptions no_kept_weights = DualSimplexOptions::mip();
    no_kept_weights.pricing = PricingStrategy::SteepestEdge;
    no_kept_weights.retain_dse_weights = false;
    no_kept_weights.warm_exact_dse_init = false;
    for (Int k = 0; k < 200; ++k) {
        LpProblem lp = randomModel(rng, 4 + k % 5);
        if (k % 4 == 3) {
            maximize(lp);
        }
        const std::optional<Real> optimum = enumerateOptimum(lp);
        CAPTURE(k, optimum.value_or(kInf));

        MipSolver plain;
        useWeakRoot(plain);
        plain.setLpOptions(no_kept_weights);
        plain.setRootSubMipsEnabled(false);
        plain.load(lp);
        const MipResult without = plain.solve();
        CHECK_FALSE(plain.getRootReducedCostStats().ran);
        CHECK_FALSE(plain.getSubMipRensStats().ran);

        MipSolver solver;
        useWeakRoot(solver);
        solver.setLpOptions(no_kept_weights);
        solver.setRootSubMipsEnabled(true);
        // The LP iterations of the sub-MIPs in the tree come on top of the tree's.
        solver.setSubMipRinsEnabled(false);
        solver.setSubMipRowsEnabled(false);
        solver.load(lp);
        const MipResult result = solver.solve();
        if (!optimum) {
            CHECK(result.status == Status::Infeasible);
            continue;
        }
        REQUIRE(result.status == Status::Optimal);
        CHECK_THAT(result.objective, WithinAbs(*optimum, kObjTol));
        REQUIRE(holds(lp, result.solution, 1e-6));

        const auto& reduced_cost = solver.getRootReducedCostStats();
        const auto& rens = solver.getSubMipRensStats();
        reduced_cost_ran += reduced_cost.ran ? 1 : 0;
        reduced_cost_improved += reduced_cost.incumbents;
        rens_ran += rens.ran ? 1 : 0;
        nothing_better += reduced_cost.sub_mips_infeasible + rens.sub_mips_infeasible;
        if (rens.ran && reduced_cost.incumbents + rens.incumbents == 0) {
            // With no new incumbent the tree starts from the LP the root
            // left, bounds and basis, so it goes as it does without them.
            CHECK(result.nodes == without.nodes);
            CHECK(result.lp_iterations - reduced_cost.lp_iterations - rens.lp_iterations ==
                  without.lp_iterations);
            ++same_tree;
        }
    }
    CAPTURE(reduced_cost_ran, reduced_cost_improved, rens_ran, nothing_better, same_tree);
    CHECK(reduced_cost_ran > 0);
    CHECK(reduced_cost_improved > 0);
    CHECK(rens_ran > 0);
    CHECK(nothing_better > 0);
    CHECK(same_tree > 0);
}

TEST_CASE("Root sub-MIPs: the RENS dive ends at the LP allowance", "[rootsubmip]") {
    // In a sub-MIP the allowance is 80% of the LP iterations so far, which
    // these small roots reach. At the top level it is over 10000 (#867).
    std::mt19937 rng(7655);
    Int stopped = 0;
    for (Int k = 0; k < 300; ++k) {
        const LpProblem lp = randomModel(rng, 4 + k % 5);
        const std::optional<Real> optimum = enumerateOptimum(lp);
        if (!optimum) {
            continue;
        }
        for (const Int level : {0, 1}) {
            CAPTURE(k, level, *optimum);
            MipSolver solver;
            useWeakRoot(solver);
            solver.setRootSubMipsEnabled(true);
            solver.setRootSubMipLevel(level);
            solver.load(lp);
            const MipResult result = solver.solve();
            REQUIRE(result.status == Status::Optimal);
            CHECK_THAT(result.objective, WithinAbs(*optimum, kObjTol));
            REQUIRE(holds(lp, result.solution, 1e-6));

            const auto& rens = solver.getSubMipRensStats();
            if (level == 0) {
                CHECK_FALSE(rens.stopped_at_lp_allowance);
            } else if (rens.stopped_at_lp_allowance) {
                ++stopped;
                // It stops at a pruned node.
                CHECK(rens.ran);
                CHECK(rens.backtracks > 0);
            }
        }
    }
    CAPTURE(stopped);
    CHECK(stopped > 0);
}

TEST_CASE("Root sub-MIPs: the RENS dive's point lies on the rows", "[rootsubmip]") {
    // min y with y >= 4x - 2 and y >= 1 - 2x: at x = 0 the row gives y = 1,
    // and the bound propagation derives for y is a margin below that.
    LpProblem lp;
    lp.num_cols = 2;
    lp.obj = {0.0, 1.0};
    lp.col_lower = {0.0, 0.0};
    lp.col_upper = {1.0, 4.0};
    lp.col_type = {VarType::Binary, VarType::Continuous};
    lp.num_rows = 2;
    lp.row_lower = {-2.0, 1.0};
    lp.row_upper = {kInf, kInf};
    lp.matrix = SparseMatrix(2, 2, {{0, 0, -4.0}, {0, 1, 1.0}, {1, 0, 2.0}, {1, 1, 1.0}});

    MipSolver solver;
    useWeakRoot(solver);
    solver.setPresolve(false);
    solver.setPreRootFeasibilityJumpEnabled(false);
    solver.setPreRootLocalMipEnabled(false);
    solver.setRootSubMipsEnabled(true);
    solver.load(lp);
    const MipResult result = solver.solve();
    REQUIRE(result.status == Status::Optimal);
    CHECK(solver.getSubMipRensStats().incumbents > 0);
    CHECK_THAT(result.objective, WithinAbs(1.0, 1e-9));
}

TEST_CASE("Root sub-MIPs: a sub-MIP takes propagated bounds on integer columns only",
          "[rootsubmip]") {
    // y + x1 + x2 >= 1 and x1 + x2 + x3 <= 1. With x3 = 1 propagation fixes x1
    // and x2 to 0 and gives y a lower bound just below 1, not 1 (#937).
    LpProblem lp;
    lp.num_cols = 4;
    lp.obj = {1.0, 1.0, 1.0, 0.0};
    lp.col_lower = {0.0, 0.0, 0.0, 0.0};
    lp.col_upper = {2.0, 1.0, 1.0, 1.0};
    lp.col_type = {VarType::Continuous, VarType::Binary, VarType::Binary, VarType::Binary};
    lp.num_rows = 2;
    lp.row_lower = {1.0, -kInf};
    lp.row_upper = {kInf, 1.0};
    lp.matrix = SparseMatrix(
        2, 4, {{0, 0, 1.0}, {0, 1, 1.0}, {0, 2, 1.0}, {1, 1, 1.0}, {1, 2, 1.0}, {1, 3, 1.0}});

    DomainPropagator domain;
    domain.load(lp);
    domain.setBound(3, 1.0, 1.0);
    REQUIRE(domain.propagate());
    REQUIRE(domain.getLower(0) > 0.9);
    REQUIRE(domain.getLower(0) < 1.0);

    const LpProblem sub = fixedSubMip(lp, domain);
    CHECK(sub.col_lower == std::vector<Real>{0.0, 0.0, 0.0, 1.0});
    CHECK(sub.col_upper == std::vector<Real>{2.0, 0.0, 0.0, 1.0});
}

TEST_CASE("Sub-MIP RINS: in a sub-MIP it only dives and keeps the optimum", "[rootsubmip]") {
    std::mt19937 rng(8701);
    Int ran = 0;
    Int reached = 0;  // Solves whose last RINS got to where a sub-MIP would start.
    Int same_tree = 0;
    Int stopped = 0;
    for (Int k = 0; k < 200; ++k) {
        LpProblem lp = randomModel(rng, 4 + k % 5);
        if (k % 4 == 3) {
            maximize(lp);
        }
        const std::optional<Real> optimum = enumerateOptimum(lp);
        CAPTURE(k, optimum.value_or(kInf));

        // One level above the last, RINS runs in this tree only: the root
        // sub-MIPs are of the last level and do the same with and without it.
        const auto solveWith = [&](MipSolver& solver, bool rins) {
            useWeakRoot(solver);
            solver.setRootSubMipLevel(MipSolver::kMaxRootSubMipLevel - 1);
            solver.setSubMipRinsEnabled(rins);
            solver.load(lp);
            return solver.solve();
        };
        MipSolver plain;
        const MipResult without = solveWith(plain, false);
        CHECK_FALSE(plain.getSubMipRinsStats().ran);
        MipSolver solver;
        const MipResult result = solveWith(solver, true);
        if (!optimum) {
            CHECK(result.status == Status::Infeasible);
            continue;
        }
        REQUIRE(result.status == Status::Optimal);
        CHECK_THAT(result.objective, WithinAbs(*optimum, kObjTol));
        REQUIRE(holds(lp, result.solution, 1e-6));

        const auto& rins = solver.getSubMipRinsStats();
        ran += rins.ran ? 1 : 0;
        stopped += rins.stopped_at_lp_allowance ? 1 : 0;
        // In a sub-MIP its incumbent is one it found, so RINS only dives
        // (HiGHS: numImprovingSols != 0).
        CHECK(rins.sub_mips == 0);
        // The last RINS sets its fixing rate only once its dive is past the
        // stops before a sub-MIP; from 0.1 on it would have solved one.
        reached += rins.ran && rins.fixing_rate >= 0.1 ? 1 : 0;
        if (rins.ran && rins.incumbents == 0) {
            // It works on a copy of the node LP, so the tree goes on unchanged.
            CHECK(result.nodes == without.nodes);
            CHECK(result.lp_iterations - rins.lp_iterations == without.lp_iterations);
            ++same_tree;
        }
    }
    CAPTURE(ran, same_tree, stopped, reached);
    CHECK(ran > 0);
    CHECK(stopped > 0);
    CHECK(same_tree > 0);
    CHECK(reached > 0);
}

TEST_CASE("Sub-MIP RINS: outside a sub-MIP it solves sub-MIPs and keeps the optimum",
          "[rootsubmip]") {
    std::mt19937 rng(8703);
    Int with_sub_mips = 0;  // Solves in which RINS solved a sub-MIP.
    Int improved = 0;       // Incumbents RINS found, by its dive or its sub-MIPs.
    for (Int k = 0; k < 200; ++k) {
        LpProblem lp = randomModel(rng, 4 + k % 5);
        if (k % 4 == 3) {
            maximize(lp);
        }
        const std::optional<Real> optimum = enumerateOptimum(lp);
        CAPTURE(k, optimum.value_or(kInf));
        MipSolver solver;
        useWeakRoot(solver);
        solver.setSubMipRinsEnabled(true);
        solver.load(lp);
        const MipResult result = solver.solve();
        if (!optimum) {
            CHECK(result.status == Status::Infeasible);
            continue;
        }
        REQUIRE(result.status == Status::Optimal);
        CHECK_THAT(result.objective, WithinAbs(*optimum, kObjTol));
        REQUIRE(holds(lp, result.solution, 1e-6));
        const auto& rins = solver.getSubMipRinsStats();
        with_sub_mips += rins.sub_mips > 0 ? 1 : 0;
        improved += rins.incumbents;
    }
    CAPTURE(with_sub_mips, improved);
    CHECK(with_sub_mips > 0);
    CHECK(improved > 0);
}

TEST_CASE("Sub-MIP RINS: after a root restart it runs on the point from before it",
          "[rootsubmip][rootrestart]") {
    std::mt19937 rng(9640);
    Int guided = 0;    // Restarted solves with RINS and no point of the last run's own.
    Int repeated = 0;  // Those with more than one restart.
    for (Int k = 0; k < 300; ++k) {
        LpProblem lp = randomModel(rng, 8 + k % 5);
        if (k % 4 == 3) {
            maximize(lp);
        }
        const std::optional<Real> optimum = enumerateOptimum(lp);
        if (!optimum) {
            continue;
        }
        CAPTURE(k, *optimum);
        MipSolver solver;
        useWeakRoot(solver);
        solver.setRootRestart(true);
        solver.setSubMipRinsEnabled(true);
        Int found_at = -1;  // The restarts before the last point.
        solver.setIncumbentObserver([&](const std::vector<Real>& x, const std::string&) {
            CHECK(holds(lp, x, 1e-6));
            found_at = solver.getRootRestartStats().restarts;
        });
        solver.load(lp);
        const MipResult result = solver.solve();
        REQUIRE(result.status == Status::Optimal);
        CHECK_THAT(result.objective, WithinAbs(*optimum, kObjTol));
        CHECK_THAT(result.best_bound, WithinAbs(*optimum, kObjTol));
        REQUIRE(holds(lp, result.solution, 1e-6));
        CHECK_THAT(objectiveOf(lp, result.solution), WithinAbs(*optimum, kObjTol));
        const Int restarts = solver.getRootRestartStats().restarts;
        const auto& rins = solver.getSubMipRinsStats();
        CHECK(rins.skipped_no_point == 0);
        if (restarts > 0 && rins.tree_calls > 0) {
            guided += found_at < restarts ? 1 : 0;
            repeated += found_at < restarts && restarts > 1 ? 1 : 0;
        }
    }
    CAPTURE(guided, repeated);
    CHECK(guided > 0);
    CHECK(repeated > 0);
}

TEST_CASE("Sub-MIP RINS: the first point after a root restart can be its own",
          "[rootsubmip][rootrestart]") {
    std::mt19937 rng(9642);
    Int first = 0;  // Solves whose last run got its first point from RINS.
    // About one solve in 27 is one, so it goes on until it has met one.
    for (Int k = 0; k < 40 || (k < 300 && first == 0); ++k) {
        LpProblem lp = randomKnapsacks(rng, 100, 5);
        if (k % 4 == 3) {
            maximize(lp);
        }
        CAPTURE(k);
        MipSolver plain;
        useWeakRoot(plain);
        plain.load(lp);
        const MipResult reference = plain.solve();
        REQUIRE(reference.status == Status::Optimal);

        MipSolver solver;
        useWeakRoot(solver);
        solver.setRootRestart(true);
        solver.setSubMipRinsEnabled(true);
        Int last_restarts = 0;
        solver.setIncumbentObserver([&](const std::vector<Real>& x, const std::string& source) {
            CHECK(holds(lp, x, 1e-6));
            const Int restarts = solver.getRootRestartStats().restarts;
            first += restarts > last_restarts && source == "submip_rins" ? 1 : 0;
            last_restarts = restarts;
        });
        solver.load(lp);
        const MipResult result = solver.solve();
        REQUIRE(result.status == Status::Optimal);
        CHECK_THAT(result.objective, WithinAbs(reference.objective, kObjTol));
        REQUIRE(holds(lp, result.solution, 1e-6));
    }
    CHECK(first > 0);
}

TEST_CASE("Sub-MIP RINS: without a point it says so and stays off", "[rootsubmip]") {
    std::mt19937 rng(9641);
    Int skipped = 0;
    for (Int k = 0; k < 60; ++k) {
        const LpProblem lp = randomModel(rng, 4 + k % 5);
        const std::optional<Real> optimum = enumerateOptimum(lp);
        if (!optimum) {
            continue;
        }
        CAPTURE(k, *optimum);
        MipSolver solver;
        useWeakRoot(solver);
        solver.setSubMipRinsEnabled(true);
        solver.setObjectiveCutoff(*optimum);  // Nothing is below it.
        solver.load(lp);
        const MipResult result = solver.solve();
        CHECK(result.solution.empty());
        CHECK_FALSE(solver.getSubMipRinsStats().ran);
        skipped += solver.getSubMipRinsStats().skipped_no_point > 0 ? 1 : 0;
    }
    CHECK(skipped > 0);
}

TEST_CASE("Sub-MIP RINS: its calls in a tree are a number of nodes apart", "[rootsubmip]") {
    std::mt19937 rng(8705);
    Int repeated = 0;  // Solves with RINS at least twice.
    // In a sub-MIP the effort rule alone allows RINS at nearly every node.
    for (const Int level : {0, MipSolver::kMaxRootSubMipLevel - 1}) {
        for (Int k = 0; k < 5; ++k) {
            const LpProblem lp = randomKnapsacks(rng, 60, 10);
            MipSolver solver;
            useWeakRoot(solver);
            solver.setRootSubMipLevel(level);
            solver.setSubMipRinsEnabled(true);
            solver.setNodeLimit(1000);
            solver.load(lp);
            const MipResult result = solver.solve();
            const auto& rins = solver.getSubMipRinsStats();
            CAPTURE(level, k, result.nodes, rins.tree_calls);
            CHECK(rins.tree_calls <= 1 + result.nodes / kSubMipRinsNodeSpacing);
            CHECK((rins.tree_calls > 0) == rins.ran);
            repeated += rins.tree_calls > 1 ? 1 : 0;
        }
    }
    CHECK(repeated > 0);
}

TEST_CASE("Sub-MIP RINS: calls without an incumbent come ever further apart", "[rootsubmip]") {
    CHECK(subMipRinsSpacing(0) == kSubMipRinsNodeSpacing);
    CHECK(subMipRinsSpacing(1) == 2 * kSubMipRinsNodeSpacing);
    CHECK(subMipRinsSpacing(3) == 8 * kSubMipRinsNodeSpacing);
    CHECK(subMipRinsSpacing(1000000) == subMipRinsSpacing(20));

    std::mt19937 rng(9401);
    Int repeated = 0;  // Solves with at least three calls, none with an incumbent.
    Int successes = 0;
    for (const Int level : {0, MipSolver::kMaxRootSubMipLevel - 1}) {
        for (Int k = 0; k < 10; ++k) {
            const LpProblem lp = randomKnapsacks(rng, 60, 20);
            MipSolver solver;
            useWeakRoot(solver);
            solver.setRootSubMipLevel(level);
            solver.setSubMipRinsEnabled(true);
            solver.setNodeLimit(2000);
            solver.load(lp);
            const MipResult result = solver.solve();
            const auto& rins = solver.getSubMipRinsStats();
            CAPTURE(level, k, result.nodes, rins.tree_calls, rins.incumbents);
            if (rins.incumbents > 0) {
                ++successes;
                continue;
            }
            Int fewest = 0;  // Nodes between the first call and the last.
            for (Int call = 1; call < rins.tree_calls; ++call) {
                fewest += subMipRinsSpacing(call);
            }
            CHECK(result.nodes >= fewest);
            repeated += rins.tree_calls > 2 ? 1 : 0;
        }
    }
    CAPTURE(repeated, successes);
    CHECK(repeated > 0);
}

TEST_CASE("Sub-MIP RINS: it needs the root sub-MIPs and a level below the last", "[rootsubmip]") {
    std::mt19937 rng(8702);
    Int ran = 0;
    for (Int k = 0; k < 60; ++k) {
        const LpProblem lp = randomModel(rng, 4 + k % 5);
        CAPTURE(k);
        // As a sub-MIP: RINS runs in its tree, down to the level before the last.
        const DualSimplexOptions options = DualSimplexOptions::mip();
        SubMipSettings settings{.lp_options = options, .node_limit = 1000, .submip_rins = true};
        for (const Int level :
             {0, 1, MipSolver::kMaxRootSubMipLevel - 1, MipSolver::kMaxRootSubMipLevel}) {
            settings.root_submip_level = level;
            NestedSubMips nested;
            (void)solveSubMip(lp, settings, Deadline{}, &nested);
            if (level == 0 || level == MipSolver::kMaxRootSubMipLevel) {
                CHECK_FALSE(nested.rins_ran);
            } else {
                ran += nested.rins_ran ? 1 : 0;
            }
        }

        MipSolver solver;
        useWeakRoot(solver);
        solver.setRootSubMipsEnabled(false);
        solver.setSubMipRinsEnabled(true);
        solver.load(lp);
        (void)solver.solve();
        CHECK_FALSE(solver.getSubMipRinsStats().ran);
    }
    CHECK(ran > 0);
}

/// Columns in a chain, a row over each two neighbours; every second one, from the
/// first, is binary, the others continuous.
static LpProblem chainModel(Index columns) {
    LpProblem lp;
    lp.num_cols = columns;
    lp.num_rows = columns - 1;
    lp.obj.assign(columns, 1.0);
    lp.col_lower.assign(columns, 0.0);
    lp.col_upper.assign(columns, 1.0);
    std::vector<Triplet> entries;
    for (Index j = 0; j < columns; ++j) {
        lp.col_type.push_back(j % 2 == 0 ? VarType::Binary : VarType::Continuous);
        if (j + 1 < columns) {
            entries.push_back({j, j, 1.0});
            entries.push_back({j, j + 1, 1.0});
        }
    }
    lp.row_lower.assign(lp.num_rows, 0.0);
    lp.row_upper.assign(lp.num_rows, 2.0);
    lp.matrix = SparseMatrix(lp.num_rows, columns, entries);
    return lp;
}

TEST_CASE("Sub-MIP rows: it frees the integer columns nearest to a drawn one", "[rootsubmip]") {
    const LpProblem lp = chainModel(41);  // Binaries 0, 2, ..., 40.
    DomainPropagator domain;
    domain.load(lp);
    std::vector<Index> firsts;
    for (std::uint64_t salt = 0; salt < 30; ++salt) {
        auto linked = linkedIntegerColumns(lp, domain, 7, salt);
        CHECK(linked == linkedIntegerColumns(lp, domain, 7, salt));
        REQUIRE(linked.size() == 7);
        firsts.push_back(linked.front());
        std::ranges::sort(linked);
        CAPTURE(salt, linked);
        // Through the continuous columns between them, and with no gap.
        CHECK(linked.front() % 2 == 0);
        CHECK(linked.back() - linked.front() == 12);
    }
    std::ranges::sort(firsts);
    firsts.erase(std::ranges::unique(firsts).begin(), firsts.end());
    CHECK(firsts.size() > 5);

    // A fixed column is neither taken nor passed: 0 to 18 and 22 to 40 are apart.
    domain.setBound(20, 1.0, 1.0);
    for (std::uint64_t salt = 0; salt < 30; ++salt) {
        CAPTURE(salt);
        const auto linked = linkedIntegerColumns(lp, domain, 10, salt);
        REQUIRE(linked.size() == 10);
        const bool left = linked.front() < 20;
        CHECK(std::ranges::all_of(linked, [&](Index j) { return j != 20 && (j < 20) == left; }));
        // It goes on in the other part, and ends with every open one.
        auto all = linkedIntegerColumns(lp, domain, 100, salt);
        CHECK(std::ranges::equal(linked, std::span(all).first(10)));
        std::ranges::sort(all);
        CHECK(all.size() == 20);
        CHECK(std::ranges::adjacent_find(all) == all.end());
    }
}

TEST_CASE("Sub-MIP rows: it keeps the optimum", "[rootsubmip]") {
    std::mt19937 rng(11781);
    Int solved = 0;  // Sub-MIPs.
    Int empty = 0;   // Those with nothing better than the incumbent.
    for (Int k = 0; k < 200; ++k) {
        LpProblem lp = randomModel(rng, 4 + k % 5);
        if (k % 4 == 3) {
            maximize(lp);
        }
        const std::optional<Real> optimum = enumerateOptimum(lp);
        CAPTURE(k, optimum.value_or(kInf));
        MipSolver solver;
        useWeakRoot(solver);
        solver.setSubMipRinsEnabled(false);
        solver.setSubMipRowsEnabled(true);
        solver.load(lp);
        const MipResult result = solver.solve();
        if (!optimum) {
            CHECK(result.status == Status::Infeasible);
            continue;
        }
        REQUIRE(result.status == Status::Optimal);
        CHECK_THAT(result.objective, WithinAbs(*optimum, kObjTol));
        REQUIRE(holds(lp, result.solution, 1e-6));
        const auto& rows = solver.getSubMipRowsStats();
        solved += rows.sub_mips;
        empty += rows.sub_mips_infeasible;
    }
    CAPTURE(solved, empty);
    CHECK(solved > 0);
    CHECK(empty > 0);
}

/// Lot sizing: each item's demand in every period from its lots and its stock, a
/// setup for each lot, and a capacity on the lots of a period.
static LpProblem randomLotSizing(std::mt19937& rng, Index items, Index periods) {
    LpProblem lp;
    lp.num_cols = 3 * items * periods;  // Setup, lot and closing stock.
    std::vector<Triplet> entries;
    const auto addRow = [&](Real lower, Real upper) {
        lp.row_lower.push_back(lower);
        lp.row_upper.push_back(upper);
        return lp.num_rows++;
    };
    const auto column = [&](Index item, Index period, Index kind) {
        return 3 * (item * periods + period) + kind;
    };
    constexpr Real kLargest = 60.0;  // Lot, three periods of the mean demand.
    for (Index i = 0; i < items; ++i) {
        const Real setup = test::drawInt(rng, 100, 300);
        for (Index t = 0; t < periods; ++t) {
            lp.obj.insert(lp.obj.end(), {setup, 0.0, static_cast<Real>(test::drawInt(rng, 1, 4))});
            lp.col_lower.insert(lp.col_lower.end(), 3, 0.0);
            lp.col_upper.insert(lp.col_upper.end(), {1.0, kInf, kInf});
            lp.col_type.insert(lp.col_type.end(),
                               {VarType::Binary, VarType::Continuous, VarType::Continuous});
            const Real demand = test::drawInt(rng, 0, 40);
            const Index balance = addRow(demand, demand);
            entries.push_back({balance, column(i, t, 1), 1.0});
            entries.push_back({balance, column(i, t, 2), -1.0});
            if (t > 0) {
                entries.push_back({balance, column(i, t - 1, 2), 1.0});
            }
            const Index link = addRow(-kInf, 0.0);
            entries.push_back({link, column(i, t, 1), 1.0});
            entries.push_back({link, column(i, t, 0), -kLargest});
        }
    }
    for (Index t = 0; t < periods; ++t) {
        const Index capacity = addRow(-kInf, 26.0 * items);
        for (Index i = 0; i < items; ++i) {
            entries.push_back({capacity, column(i, t, 1), 1.0});
            entries.push_back({capacity, column(i, t, 0), 5.0});
        }
    }
    // The first periods' demand can be more than the capacity: buy it at a price.
    for (Index i = 0; i < items; ++i) {
        lp.obj.push_back(1000.0);
        lp.col_lower.push_back(0.0);
        lp.col_upper.push_back(kInf);
        lp.col_type.push_back(VarType::Continuous);
        entries.push_back({2 * i * periods, lp.num_cols++, 1.0});
    }
    lp.matrix = SparseMatrix(lp.num_rows, lp.num_cols, entries);
    return lp;
}

TEST_CASE("Sub-MIP rows: it finds better points", "[rootsubmip]") {
    std::mt19937 rng(11783);
    Int improved = 0;
    for (Int k = 0; k < 6; ++k) {
        const LpProblem lp = randomLotSizing(rng, 6, 12);
        CAPTURE(k);
        MipSolver solver;
        useWeakRoot(solver);
        solver.setSubMipRinsEnabled(false);
        solver.setSubMipRowsEnabled(true);
        solver.setNodeLimit(500);
        solver.load(lp);
        const MipResult result = solver.solve();
        REQUIRE_FALSE(result.solution.empty());
        REQUIRE(holds(lp, result.solution, 1e-6));
        improved += solver.getSubMipRowsStats().incumbents;
    }
    CHECK(improved > 0);
}

TEST_CASE("Sub-MIP rows: on by default, off without the root sub-MIPs and on several threads",
          "[rootsubmip]") {
    CHECK(MipSolver{}.getSubMipRowsEnabled());
    std::mt19937 rng(11782);
    const LpProblem lp = randomKnapsacks(rng, 30, 5);
    const auto ran = [&](bool rows, bool root_submips, Int threads) {
        MipSolver solver;
        useWeakRoot(solver);
        solver.setSubMipRowsEnabled(rows);
        solver.setRootSubMipsEnabled(root_submips);
        solver.setNumThreads(threads);
        solver.load(lp);
        CHECK(solver.solve().status == Status::Optimal);
        return solver.getSubMipRowsStats().ran;
    };
    CHECK(ran(true, true, 1));
    CHECK_FALSE(ran(false, true, 1));
    CHECK_FALSE(ran(true, false, 1));
#ifdef MIPX_HAS_TBB  // Without it, the serial tree runs at any number of threads.
    CHECK_FALSE(ran(true, true, 2));
#endif
}

TEST_CASE("Sub-MIP RINS: its limit tells the tree's LP iterations from the heuristics'",
          "[rootsubmip]") {
    std::mt19937 rng(8703);
    Int trees = 0;
    Int scaled = 0;
    Int rows = 0;  // LP iterations of the sub-MIPs on linked columns, which share the limit.
    for (Int k = 0; k < 100; ++k) {
        const LpProblem lp = randomModel(rng, 8 + k % 5);
        CAPTURE(k);
        const auto solveWith = [&](MipSolver& solver, Int node_limit) {
            useWeakRoot(solver);
            solver.setSubMipRinsEnabled(true);
            solver.setSubMipRinsOwnAllowance(false);  // All the sub-MIPs in both counts.
            solver.setNodeLimit(node_limit);
            solver.load(lp);
            return solver.solve();
        };
        MipSolver root;
        const Int root_iterations = solveWith(root, 0).lp_iterations;
        REQUIRE(root.getSubMipRinsEffort().tree == 0.0);
        MipSolver solver;
        const MipResult result = solveWith(solver, 100000);
        const auto& effort = solver.getSubMipRinsEffort();
        if (effort.nodes == 0) {
            continue;  // Closed at the root.
        }

        // The sub-MIPs' iterations are scaled in both counts or in neither.
        const Int in_tree =
            solver.getSubMipRinsStats().lp_iterations + solver.getSubMipRowsStats().lp_iterations;
        rows += solver.getSubMipRowsStats().lp_iterations;
        const Int heuristics = in_tree + solver.getSubMipRensStats().lp_iterations +
                               solver.getRootReducedCostStats().lp_iterations;
        CHECK_THAT(effort.total - effort.heuristic,
                   WithinAbs(static_cast<Real>(result.lp_iterations - heuristics), 1e-6));
        scaled += effort.heuristic < static_cast<Real>(heuristics) - 1e-6 ? 1 : 0;

        // The nodes' are all the others after the root. The tree's LP-limited
        // RINS adds none here: it fixes columns where the node's LP has them.
        CHECK(effort.tree == static_cast<Real>(result.lp_iterations - root_iterations - in_tree));
        trees += effort.tree > 0.0 ? 1 : 0;
    }
    CAPTURE(trees, scaled, rows);
    CHECK(trees > 0);
    CHECK(scaled > 0);
    CHECK(rows > 0);
}

TEST_CASE("Sub-MIP RINS: with its own allowance the root sub-MIPs do not count in it",
          "[rootsubmip][rootrestart]") {
    std::mt19937 rng(9670);
    Int charged = 0;    // Trees where the root sub-MIPs count without the option.
    Int restarted = 0;  // Those after a root restart.
    Int nested = 0;     // Sub-MIPs' trees where they count with it too.
    for (Int k = 0; k < 150; ++k) {
        const LpProblem lp = randomModel(rng, 8 + k % 5);
        const std::optional<Real> optimum = enumerateOptimum(lp);
        for (const Int level : {0, 1}) {
            CAPTURE(k, level);
            const auto solveWith = [&](MipSolver& solver, bool own) {
                useWeakRoot(solver);
                solver.setRootRestart(level == 0);
                solver.setRootSubMipLevel(level);
                solver.setSubMipRinsEnabled(true);
                solver.setSubMipRinsOwnAllowance(own);
                solver.load(lp);
                return solver.solve();
            };
            MipSolver shared;
            (void)solveWith(shared, false);
            MipSolver own;
            const MipResult result = solveWith(own, true);
            if (optimum) {
                REQUIRE(result.status == Status::Optimal);
                CHECK_THAT(result.objective, WithinAbs(*optimum, kObjTol));
            }
            const auto& effort = own.getSubMipRinsEffort();
            if (effort.nodes == 0) {
                continue;  // Closed at the root.
            }
            // RINS and the sub-MIPs on linked columns share the allowance.
            const auto inTree = [](const MipSolver& solver) {
                return solver.getSubMipRinsStats().lp_iterations +
                       solver.getSubMipRowsStats().lp_iterations;
            };
            const Int in_tree = inTree(own);
            if (level > 0) {
                CHECK(effort.heuristic == shared.getSubMipRinsEffort().heuristic);
                CHECK(effort.total == shared.getSubMipRinsEffort().total);
                nested += effort.heuristic > static_cast<Real>(in_tree) ? 1 : 0;
                continue;
            }
            CHECK(effort.heuristic <= static_cast<Real>(in_tree) + 1e-6);
            CHECK((effort.heuristic > 0.0) == (in_tree > 0));
            // The rest of the total is what no heuristic took, with the option
            // or without: the trees are the same, as neither limit is reached.
            const auto& other = shared.getSubMipRinsEffort();
            const Real rest = effort.total - effort.heuristic;
            CHECK_THAT(rest, WithinAbs(other.total - other.heuristic, 1e-6));
            if (own.getRootRestartStats().restarts == 0) {
                // The stats are the last run's, the result's iterations all runs'.
                const Int heuristics = in_tree + own.getSubMipRensStats().lp_iterations +
                                       own.getRootReducedCostStats().lp_iterations;
                CHECK_THAT(rest,
                           WithinAbs(static_cast<Real>(result.lp_iterations - heuristics), 1e-6));
            }
            if (other.heuristic > static_cast<Real>(inTree(shared))) {
                ++charged;
                restarted += own.getRootRestartStats().restarts > 0 ? 1 : 0;
            }
        }
    }
    CAPTURE(charged, restarted, nested);
    CHECK(charged > 0);
    CHECK(restarted > 0);
    CHECK(nested > 0);
}

TEST_CASE("Sub-MIP RINS: it stays off on a model it cannot fix", "[rootsubmip]") {
    std::mt19937 rng(8704);
    Int trees = 0;
    for (Int k = 0; k < 40; ++k) {
        LpProblem lp = randomModel(rng, 6);
        lp.sos_constraints = {{LpProblem::SosConstraint::Type::Sos2, {0, 1, 2}, {}, "sos2"}};
        MipSolver solver;
        useWeakRoot(solver);
        solver.setSos2NativeBranching(true);
        solver.setSubMipRinsEnabled(true);
        solver.load(lp);
        const MipResult result = solver.solve();
        trees += result.nodes > 1 ? 1 : 0;
        CHECK_FALSE(solver.getSubMipRinsStats().ran);
        CHECK(solver.getSubMipRinsEffort().nodes == 0);
    }
    CHECK(trees > 0);
}

TEST_CASE("Sub-MIP RINS: its LP iteration limit grows as the tree closes", "[rootsubmip]") {
    // In a sub-MIP, 80% of the total, whatever the tree.
    CHECK(treeHeuristicAllowed({.heuristic = 799, .total = 1000, .sub_mip = true}));
    CHECK_FALSE(treeHeuristicAllowed({.heuristic = 800, .total = 1000, .sub_mip = true}));

    // As the tree starts, 5% and 10000.
    TreeHeuristicEffort effort{.heuristic = 14999, .total = 100000, .tree = 50000};
    CHECK(treeHeuristicAllowed(effort));
    effort.heuristic = 15000;
    CHECK_FALSE(treeHeuristicAllowed(effort));

    // Ten leaves in, the tree is taken to need 100 times its iterations, as
    // less than 1% of it is closed: 0.375 * 5% of 50000 + 5000000 is 94687.5.
    effort.leaves = 10;
    CHECK(treeHeuristicAllowed(effort));
    effort.total = 1e6;  // Keeps the half of the total out of the way.
    effort.tree = 50000;
    effort.heuristic = 111562;  // 0.01875 * (950000 + 5000000) = 111562.5
    CHECK(treeHeuristicAllowed(effort));
    effort.heuristic = 111563;
    CHECK_FALSE(treeHeuristicAllowed(effort));

    // With 80% closed the factor is 1: 5% of 950000 + 62500 is 50625.
    effort.open_weight = 0.2;
    effort.heuristic = 50624;
    CHECK(treeHeuristicAllowed(effort));
    effort.heuristic = 50626;
    CHECK_FALSE(treeHeuristicAllowed(effort));

    // Never past 100000 and half of the other iterations.
    effort = {.heuristic = 110000, .total = 120000, .tree = 119000, .leaves = 10};
    CHECK_FALSE(treeHeuristicAllowed(effort));
}

TEST_CASE("Sub-MIP RINS: its limit is where its rule starts to say no", "[rootsubmip]") {
    const auto check = [](TreeHeuristicEffort effort, Real limit) {
        CHECK_THAT(treeHeuristicLimit(effort), WithinAbs(limit, 1e-6));
        effort.heuristic = limit - 1.0;
        CHECK(treeHeuristicAllowed(effort));
        effort.heuristic = limit + 1.0;
        CHECK_FALSE(treeHeuristicAllowed(effort));
    };
    check({.heuristic = 10, .total = 1000, .sub_mip = true}, 800.0);
    check({.heuristic = 10, .total = 100000, .tree = 50000}, 15000.0);
    check({.heuristic = 10, .total = 1e6, .tree = 50000, .leaves = 10}, 111562.5);
    check({.heuristic = 10, .total = 1e6, .tree = 50000, .open_weight = 0.2, .leaves = 10},
          50625.0);
    // Past 100000 it is half of the other iterations, 20000 here, that count: the
    // limit holds for a heuristic whose iterations add to the total too.
    TreeHeuristicEffort effort{.heuristic = 100000, .total = 120000, .tree = 119000, .leaves = 10};
    CHECK(treeHeuristicLimit(effort) == 110000.0);
    effort.heuristic += 9999.0;
    effort.total += 9999.0;
    CHECK(treeHeuristicLimit(effort) == 110000.0);
    CHECK(treeHeuristicAllowed(effort));
    effort.heuristic += 1.0;
    effort.total += 1.0;
    CHECK_FALSE(treeHeuristicAllowed(effort));
}

TEST_CASE("LP iteration limit: it ends a solve and those nested in it", "[rootsubmip]") {
    std::mt19937 rng(9710);
    const DualSimplexOptions options = DualSimplexOptions::mip();
    Int limited = 0;
    Int nested_cut = 0;  // Solves whose sub-MIPs' trees ended at what was left.
    Int finished = 0;
    constexpr std::array<Int, 3> kDivisors = {2, 4, 8};
    std::array<Int, 3> allowed{};  // The limits' sum, for each divisor,
    std::array<Int, 3> used{};     // and that of the iterations used under them.
    for (Int k = 0; k < 40; ++k) {
        LpProblem lp = randomKnapsacks(rng, 30, 4);
        if (k % 2 == 1) {
            maximize(lp);
        }
        CAPTURE(k);
        const auto solveWith = [&](MipSolver& solver, std::optional<Int> limit) {
            loadSubMip(solver, lp,
                       {.lp_options = options,
                        .node_limit = 100000,
                        .cuts = true,
                        .root_submip_level = 1,
                        .submip_rins = true,
                        .lp_iterations = limit});
            return solver.solve();
        };
        MipSolver plain;
        const MipResult reference = solveWith(plain, std::nullopt);
        REQUIRE(reference.status == Status::Optimal);
        CHECK_FALSE(plain.getSearchStats().lp_iteration_limit_reached);

        // One it does not reach changes nothing.
        MipSolver loose;
        const MipResult same = solveWith(loose, reference.lp_iterations + 1);
        CHECK(same.status == Status::Optimal);
        CHECK(same.nodes == reference.nodes);
        CHECK(same.lp_iterations == reference.lp_iterations);

        for (std::size_t d = 0; d < kDivisors.size(); ++d) {
            const Int divisor = kDivisors[d];
            const Int limit = reference.lp_iterations / divisor;
            CAPTURE(divisor, limit);
            MipSolver solver;
            const MipResult result = solveWith(solver, limit);
            allowed[d] += limit;
            used[d] += result.lp_iterations;
            nested_cut += solver.getRootReducedCostStats().sub_mips_lp_limited +
                                      solver.getSubMipRensStats().sub_mips_lp_limited +
                                      solver.getSubMipRinsStats().sub_mips_lp_limited >
                                  0
                              ? 1
                              : 0;
            const Real sign = lp.sense == Sense::Minimize ? 1.0 : -1.0;
            if (!solver.getSearchStats().lp_iteration_limit_reached) {
                REQUIRE(result.status == Status::Optimal);
                CHECK_THAT(result.objective, WithinAbs(reference.objective, kObjTol));
                ++finished;
                continue;
            }
            ++limited;
            CHECK(result.status == Status::NodeLimit);
            CHECK(result.lp_iterations >= limit);
            CHECK(sign * result.best_bound <= sign * reference.objective + kObjTol);
            if (!result.solution.empty()) {
                REQUIRE(holds(lp, result.solution, 1e-6));
                CHECK(sign * result.objective >= sign * reference.objective - kObjTol);
            }
        }
    }
    CAPTURE(limited, nested_cut, finished);
    CHECK(limited > 0);
    CHECK(nested_cut > 0);
    // One solve can use more than without a limit: past it at its root LP, it
    // skips the cuts that would have closed the model, and the root heuristics,
    // which do not look at the limit, use more (29 against 25, #916). Over all
    // models the step that passes the limit is small.
    for (std::size_t d = 0; d < kDivisors.size(); ++d) {
        CAPTURE(kDivisors[d], allowed[d], used[d]);
        CHECK(used[d] <= allowed[d] + allowed[d] / 2);
    }
}

TEST_CASE("Sub-MIP RINS: the limit on a call leaves one below its floor alone", "[rootsubmip]") {
    std::mt19937 rng(9711);
    Int ran = 0;
    for (Int k = 0; k < 10; ++k) {
        const LpProblem lp = randomKnapsacks(rng, 40, 5);
        CAPTURE(k);
        const auto solveWith = [&](MipSolver& solver, bool limit) {
            useWeakRoot(solver);
            solver.setSubMipRinsEnabled(true);
            solver.setSubMipRinsIterationLimit(limit);
            solver.load(lp);
            return solver.solve();
        };
        MipSolver plain;
        const MipResult reference = solveWith(plain, false);
        MipSolver solver;
        const MipResult result = solveWith(solver, true);
        REQUIRE(result.status == Status::Optimal);
        CHECK_THAT(result.objective, WithinAbs(reference.objective, kObjTol));
        const auto& stats = plain.getSubMipRinsStats();
        if (static_cast<Real>(stats.lp_iterations) < kSubMipRinsCallFloor) {
            CHECK(solver.getSubMipRinsStats().sub_mips_lp_limited == 0);
            CHECK(result.nodes == reference.nodes);
            CHECK(result.lp_iterations == reference.lp_iterations);
            ran += stats.ran ? 1 : 0;
        }
    }
    CHECK(ran > 0);
}

TEST_CASE("Sub-MIP RINS: the limit on a call ends one past it", "[rootsubmip]") {
    std::mt19937 rng(9712);
    Int cut = 0;
    for (Int k = 0; k < 2; ++k) {
        const LpProblem lp = randomCover(rng, 100, 400);
        CAPTURE(k);
        MipSolver solver;
        useWeakRoot(solver);
        // RINS is due once in 100 nodes, so it makes one call.
        solver.setNodeLimit(60);
        solver.setSubMipStallNodes(0);
        solver.setSubMipRinsIterationLimit(true);
        solver.load(lp);
        const MipResult result = solver.solve();
        const auto& stats = solver.getSubMipRinsStats();
        if (stats.sub_mips_lp_limited == 0) {
            continue;
        }
        ++cut;
        REQUIRE(stats.sub_mips == 1);
        // Every column is integer, so the share left open is what is not fixed.
        // The dive's few iterations count in full, but here as the sub-MIP's.
        const Real charge = static_cast<Real>(stats.lp_iterations) * (1.0 - stats.fixing_rate);
        CAPTURE(stats.lp_iterations, stats.fixing_rate, charge);
        CHECK(charge >= 0.95 * kSubMipRinsCallFloor);
        // What its rule grants a tree that has just started, and a node's overrun.
        CHECK(charge <= 10000.0 + 0.05 * static_cast<Real>(result.lp_iterations) + 500.0);
    }
    CHECK(cut > 0);
}

TEST_CASE("Stall limit: it ends a tree that has an incumbent to stall against", "[rootsubmip]") {
    std::mt19937 rng(8810);
    Int stalled = 0;
    Int searched = 0;
    for (Int k = 0; k < 200; ++k) {
        LpProblem lp = randomModel(rng, 6 + k % 6);
        if (k % 2 == 1) {
            maximize(lp);
        }
        const std::optional<Real> optimum = enumerateOptimum(lp);
        CAPTURE(k, optimum.value_or(kInf));
        MipSolver solver;
        useWeakRoot(solver);
        solver.setRootSubMipsEnabled(false);
        solver.load(lp);
        const MipResult plain = solver.solve();
        CHECK_FALSE(solver.getSearchStats().stall_limit_reached);
        solver.setStallNodeLimit(1);
        const MipResult result = solver.solve();
        const bool stopped = solver.getSearchStats().stall_limit_reached;
        // The next solve starts clean.
        solver.setStallNodeLimit(0);
        const MipResult again = solver.solve();
        CHECK_FALSE(solver.getSearchStats().stall_limit_reached);
        CHECK(again.status == plain.status);
        CHECK(again.nodes == plain.nodes);
        if (!optimum) {
            CHECK(result.status == Status::Infeasible);
            continue;
        }
        CHECK(result.nodes <= plain.nodes);
        if (!stopped) {
            REQUIRE(result.status == Status::Optimal);
            CHECK_THAT(result.objective, WithinAbs(*optimum, kObjTol));
            ++searched;
            continue;
        }
        ++stalled;
        CHECK(result.status == Status::NodeLimit);
        REQUIRE(holds(lp, result.solution, 1e-6));
        // The bound still holds: the open nodes are in it.
        const Real sign = lp.sense == Sense::Minimize ? 1.0 : -1.0;
        CHECK(sign * result.best_bound <= sign * *optimum + kObjTol);
        CHECK(sign * result.objective >= sign * *optimum - kObjTol);
    }
    CAPTURE(stalled, searched);
    CHECK(stalled > 0);
    CHECK(searched > 0);
}

TEST_CASE("Stall limit: it never acts without an incumbent", "[rootsubmip]") {
    // An even sum cannot be 7, which only the tree finds out.
    constexpr Index n = 8;
    LpProblem lp;
    lp.num_cols = n;
    lp.obj.assign(n, 1.0);
    lp.col_lower.assign(n, 0.0);
    lp.col_upper.assign(n, 1.0);
    lp.col_type.assign(n, VarType::Binary);
    lp.num_rows = 1;
    lp.row_lower = {7.0};
    lp.row_upper = {7.0};
    std::vector<Triplet> entries;
    for (Index j = 0; j < n; ++j) {
        entries.push_back({0, j, 2.0});
    }
    lp.matrix = SparseMatrix(1, n, entries);

    MipSolver solver;
    useWeakRoot(solver);
    solver.setPresolve(false);
    solver.setRootSubMipsEnabled(false);
    solver.setStallNodeLimit(1);
    solver.load(lp);
    const MipResult result = solver.solve();
    CHECK(result.nodes > 2);
    CHECK(result.status == Status::Infeasible);
    CHECK_FALSE(solver.getSearchStats().stall_limit_reached);
}

TEST_CASE("Stall limit: the root sub-MIPs take it and the solve's tree does not", "[rootsubmip]") {
    std::mt19937 rng(8811);
    Int stalled = 0;
    Int rins_stalled = 0;
    for (Int k = 0; k < 200; ++k) {
        const LpProblem lp = randomModel(rng, 8 + k % 5);
        const std::optional<Real> optimum = enumerateOptimum(lp);
        for (const Int nodes : {0, 1}) {
            CAPTURE(k, optimum.value_or(kInf), nodes);
            MipSolver solver;
            useWeakRoot(solver);
            solver.setSubMipStallNodes(nodes);
            solver.setSubMipRinsEnabled(true);
            solver.load(lp);
            const MipResult result = solver.solve();
            CHECK_FALSE(solver.getSearchStats().stall_limit_reached);
            REQUIRE(result.status == (optimum ? Status::Optimal : Status::Infeasible));
            if (optimum) {
                CHECK_THAT(result.objective, WithinAbs(*optimum, kObjTol));
            }
            const Int stopped = solver.getRootReducedCostStats().sub_mips_stalled +
                                solver.getSubMipRensStats().sub_mips_stalled;
            const Int rins = solver.getSubMipRinsStats().sub_mips_stalled;
            if (nodes == 0) {
                CHECK(stopped + rins == 0);
            }
            rins_stalled += rins;
            stalled += stopped;
        }
    }
    // Few sub-MIPs of those small models have the nodes to stall.
    for (Int k = 0; k < 10; ++k) {
        const LpProblem lp = randomKnapsacks(rng, 40, 5);
        const auto solveWith = [&](MipSolver& solver, bool rins, Int nodes) {
            useWeakRoot(solver);
            solver.setSubMipStallNodes(nodes);
            solver.setSubMipRinsEnabled(rins);
            solver.load(lp);
            return solver.solve();
        };
        MipSolver plain;
        const MipResult reference = solveWith(plain, false, 0);
        REQUIRE(reference.status == Status::Optimal);
        for (const Int nodes : {0, 1}) {
            CAPTURE(k, nodes);
            MipSolver solver;
            const MipResult result = solveWith(solver, true, nodes);
            CHECK_FALSE(solver.getSearchStats().stall_limit_reached);
            REQUIRE(result.status == Status::Optimal);
            CHECK_THAT(result.objective, WithinAbs(reference.objective, kObjTol));
            REQUIRE(holds(lp, result.solution, 1e-6));
            const Int stopped = solver.getRootReducedCostStats().sub_mips_stalled +
                                solver.getSubMipRensStats().sub_mips_stalled;
            const Int rins = solver.getSubMipRinsStats().sub_mips_stalled;
            if (nodes == 0) {
                CHECK(stopped + rins == 0);
            }
            rins_stalled += rins;
            stalled += stopped;
        }
    }
    CAPTURE(stalled, rins_stalled);
    CHECK(stalled > 0);
    CHECK(rins_stalled > 0);
}

TEST_CASE("Stall limit: on by default, but not in nested sub-MIPs", "[rootsubmip]") {
    std::mt19937 rng(8813);
    const DualSimplexOptions options = DualSimplexOptions::mip();
    Int stalled = 0;
    Int nested_ran = 0;
    for (Int k = 0; k < 20; ++k) {
        const LpProblem lp = randomKnapsacks(rng, 40, 5);
        CAPTURE(k);
        // Close to what solveSubMip sets up below, but with the default limit: it
        // ends sub-MIPs here, so these models are hard enough for it to act.
        MipSolver solver;
        solver.setVerbose(false);
        solver.setGapTolerance(0.0);
        solver.setLpOptions(options);
        solver.setPresolve(false);
        solver.setCutsEnabled(false);
        solver.setRootRestart(false);
        solver.setPreRootFeasibilityJumpEnabled(false);
        solver.setPreRootLocalMipEnabled(false);
        solver.setRootSubMipLevel(1);
        solver.setSubMipRinsEnabled(true);
        solver.setNodeLimit(200);
        solver.load(lp);
        (void)solver.solve();
        stalled += solver.getRootReducedCostStats().sub_mips_stalled +
                   solver.getSubMipRensStats().sub_mips_stalled +
                   solver.getSubMipRinsStats().sub_mips_stalled;

        NestedSubMips nested;
        (void)solveSubMip(
            lp,
            {.lp_options = options, .node_limit = 200, .root_submip_level = 1, .submip_rins = true},
            Deadline{}, &nested);
        nested_ran += nested.deepest_level > 1 ? 1 : 0;
        CHECK_FALSE(nested.stalled);
        CHECK(nested.nested_stalled == 0);
    }
    CAPTURE(stalled, nested_ran);
    CHECK(stalled > 0);
    CHECK(nested_ran > 0);
}

TEST_CASE("Stall limit: the sub-MIPs nested in a sub-MIP do not take it", "[rootsubmip]") {
    std::mt19937 rng(8812);
    const DualSimplexOptions options = DualSimplexOptions::mip();
    Int stalled = 0;
    Int nested_ran = 0;
    for (Int k = 0; k < 200; ++k) {
        const LpProblem lp = randomModel(rng, 8 + k % 5);
        CAPTURE(k);
        NestedSubMips nested;
        (void)solveSubMip(lp,
                          {.lp_options = options,
                           .node_limit = 1000,
                           .root_submip_level = 1,
                           .submip_rins = true,
                           .stall_nodes = 1},
                          Deadline{}, &nested);
        stalled += nested.stalled ? 1 : 0;
        nested_ran += nested.deepest_level > 1 ? 1 : 0;
        CHECK(nested.nested_stalled == 0);
    }
    CAPTURE(stalled, nested_ran);
    CHECK(stalled > 0);
    CHECK(nested_ran > 0);
}
