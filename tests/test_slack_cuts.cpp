#include "../src/mip/slack_cuts.h"
#include "mipx/mip_solver.h"
#include "mipx/mip_stats.h"

#include <algorithm>
#include <catch2/catch_test_macros.hpp>
#include <catch2/generators/catch_generators.hpp>
#include <catch2/matchers/catch_matchers_floating_point.hpp>
#include <cmath>
#include <numeric>
#include <optional>
#include <random>
#include <vector>

using namespace mipx;
using Catch::Matchers::WithinAbs;

namespace {

/// min -x0 - x1 over [0, 4]^2 with x0 + x1 <= 6.
LpProblem smallModel() {
    LpProblem lp;
    lp.num_cols = 2;
    lp.num_rows = 1;
    lp.obj = {-1.0, -1.0};
    lp.col_lower = {0.0, 0.0};
    lp.col_upper = {4.0, 4.0};
    lp.col_type.assign(2, VarType::Continuous);
    lp.row_lower = {-kInf};
    lp.row_upper = {6.0};
    lp.row_names = {"r0"};
    lp.matrix = SparseMatrix(1, 2, {{0, 0, 1.0}, {0, 1, 1.0}});
    return lp;
}

Cut upperCut(std::vector<Index> indices, std::vector<Real> values, Real upper) {
    Cut cut;
    cut.indices = std::move(indices);
    cut.values = std::move(values);
    cut.upper = upper;
    cut.efficacy = 1.0;
    return cut;
}

/// Add a cut as the last row of the LP and of its mirror.
void addRow(DualSimplexSolver& lp, LpProblem& mirror, const Cut& cut) {
    const std::vector<Index> starts{0};
    lp.addRows(starts, cut.indices, cut.values, std::span(&cut.lower, 1), std::span(&cut.upper, 1));
    mirror.matrix.addRow(cut.indices, cut.values);
    mirror.row_lower.push_back(cut.lower);
    mirror.row_upper.push_back(cut.upper);
    mirror.row_names.emplace_back();
    ++mirror.num_rows;
}

constexpr Index kBinaries = 13;

/// Knapsack and covering rows over binaries. The first is a singleton row, so
/// presolve has a column to take out.
LpProblem randomModel(std::mt19937& rng, Index rows) {
    std::uniform_int_distribution<int> cost(10, 40);
    std::uniform_int_distribution<int> coefficient(5, 30);
    std::uniform_real_distribution<Real> unit(0.0, 1.0);
    LpProblem lp;
    lp.num_cols = kBinaries;
    lp.num_rows = rows + 1;
    for (Index j = 0; j < kBinaries; ++j) {
        lp.obj.push_back(-cost(rng));
    }
    lp.col_lower.assign(kBinaries, 0.0);
    lp.col_upper.assign(kBinaries, 1.0);
    lp.col_type.assign(kBinaries, VarType::Binary);
    std::vector<Triplet> entries{{0, 0, 1.0}};
    lp.row_lower.push_back(1.0);
    lp.row_upper.push_back(1.0);
    for (Index i = 1; i <= rows; ++i) {
        Real sum = 0.0;
        for (Index j = 0; j < kBinaries; ++j) {
            if (unit(rng) < 0.7) {
                const Real a = coefficient(rng);
                entries.push_back({i, j, a});
                sum += a;
            }
        }
        const bool cover = unit(rng) < 0.2;
        lp.row_lower.push_back(cover ? std::floor(0.3 * sum) : -kInf);
        lp.row_upper.push_back(cover ? kInf : std::ceil(0.5 * sum));
    }
    lp.matrix = SparseMatrix(lp.num_rows, kBinaries, std::move(entries));
    return lp;
}

bool holds(const LpProblem& lp, const std::vector<Real>& x, Real tol) {
    for (Index i = 0; i < lp.num_rows; ++i) {
        const auto row = lp.matrix.row(i);
        Real activity = 0.0;
        for (Index k = 0; k < row.size(); ++k) {
            activity += row.values[k] * x[row.indices[k]];
        }
        if (activity < lp.row_lower[i] - tol || activity > lp.row_upper[i] + tol) {
            return false;
        }
    }
    return std::ranges::all_of(x, [tol](Real v) {
        return v >= -tol && v <= 1.0 + tol && std::abs(v - std::round(v)) <= tol;
    });
}

Real objectiveOf(const LpProblem& lp, const std::vector<Real>& x) {
    return std::inner_product(x.begin(), x.end(), lp.obj.begin(), lp.obj_offset);
}

std::optional<Real> enumerateOptimum(const LpProblem& lp) {
    std::optional<Real> best;
    std::vector<Real> x(kBinaries);
    for (unsigned code = 0; code < (1U << kBinaries); ++code) {
        for (Index j = 0; j < kBinaries; ++j) {
            x[j] = (code >> j) & 1U;
        }
        const Real objective = objectiveOf(lp, x);
        if ((!best || objective < *best) && holds(lp, x, 0.0)) {
            best = objective;
        }
    }
    return best;
}

struct Counts {
    Int removed = 0;
    Int put_back = 0;
    Int restarted = 0;        // Solves that removed cuts from a restarted root's LP.
    Int perturbed = 0;        // Root cut re-solves with perturbed costs (#988).
    Int stall_perturbed = 0;  // Those perturbed after a stall (#991).
};

/// Solves random models with the removal on against their enumerated optimum.
/// A `stall_pivots` above 0 sets the LP's cost_perturbation_stall_pivots: the
/// default 8 zero dual steps never come in a row on models this small.
Counts checkRandomModels(unsigned seed, Int models, Int threads, bool restart, bool perturb = false,
                         bool stall_perturb = false, Int stall_pivots = 0) {
    std::mt19937 rng(seed);
    Counts counts;
    for (Int k = 0; k < models; ++k) {
        const LpProblem lp = randomModel(rng, 4 + k % 6);
        const std::optional<Real> optimum = enumerateOptimum(lp);
        CAPTURE(seed, k, optimum.value_or(kInf));
        MipSolver solver;
        solver.setVerbose(false);
        solver.setNumThreads(threads);
        solver.setGapTolerance(0.0);
        solver.setRootCutRemoval(true);
        solver.setRootCutCostPerturbation(perturb);
        solver.setRootCutStallCostPerturbation(stall_perturb);
        if (stall_pivots > 0) {
            DualSimplexOptions options = solver.getLpOptions();
            options.cost_perturbation_stall_pivots = stall_pivots;
            solver.setLpOptions(options);
        }
        solver.setRootRestart(restart);
        solver.setRootCutRecheck(true);
        solver.setMaxCutRounds(30);
        solver.setConflictLpProofsEnabled(true);
        // Only the start heuristic's point, so that the tree has work to do.
        solver.setRootHeuristicThresholds(0, 0);
        solver.load(lp);
        const MipResult result = solver.solve();
        if (!optimum) {
            CHECK(result.status == Status::Infeasible);
            continue;
        }
        REQUIRE(result.status == Status::Optimal);
        CHECK_THAT(result.objective, WithinAbs(*optimum, 1e-3));
        CHECK_THAT(result.best_bound, WithinAbs(*optimum, 1e-3));
        REQUIRE(static_cast<Index>(result.solution.size()) == lp.num_cols);
        CHECK(holds(lp, result.solution, 1e-6));
        CHECK_THAT(objectiveOf(lp, result.solution), WithinAbs(*optimum, 1e-3));
        const auto& cuts = solver.getCutStats();
        counts.removed += cuts.root_cuts_removed;
        counts.put_back += cuts.tree_cuts_put_back;
        counts.perturbed += cuts.root_solves_perturbed;
        counts.stall_perturbed += cuts.root_solves_stall_perturbed;
        counts.restarted +=
            cuts.root_cuts_removed > 0 && solver.getRootRestartStats().restarts > 0 ? 1 : 0;
    }
    return counts;
}

}  // namespace

TEST_CASE("Slack cuts: the LP and its mirror lose the same rows and keep the bound",
          "[slackcuts]") {
    const bool named = GENERATE(true, false);
    LpProblem mirror = smallModel();
    if (!named) {
        mirror.row_names.clear();  // As a model built through the API has it.
    }
    DualSimplexSolver lp;
    lp.setVerbose(false);
    lp.load(mirror);
    REQUIRE(lp.solve().status == Status::Optimal);

    CutPool pool;
    pool.setParallelismThreshold(2.0);
    REQUIRE(pool.addCut(upperCut({0}, {1.0}, 3.5)));          // Slack at the optimum below.
    REQUIRE(pool.addCut(upperCut({0, 1}, {1.0, 2.0}, 5.0)));  // Tight.
    REQUIRE(pool.addCut(upperCut({0, 1}, {3.0, 1.0}, 7.0)));  // Tight.
    std::vector<Index> all{0, 1, 2};
    for (const Index i : all) {
        addRow(lp, mirror, pool[i]);
    }
    RootCutRows rows(1);
    rows.append(pool, all);
    const LpResult with_cuts = lp.solve();
    REQUIRE(with_cuts.status == Status::Optimal);

    const LpResult result = rows.removeSlack(lp, &mirror, 10.0);
    CHECK(result.status == Status::Optimal);
    CHECK(result.iterations == 0);
    CHECK_THAT(result.objective, WithinAbs(with_cuts.objective, 1e-9));
    CHECK(rows.numRemoved() == 1);
    CHECK(rows.size() == 2);
    CHECK(lp.numRows() == 3);
    REQUIRE(mirror.num_rows == 3);
    REQUIRE(mirror.matrix.numRows() == 3);
    CHECK(mirror.row_upper == std::vector<Real>{6.0, 5.0, 7.0});
    REQUIRE(mirror.row_names.size() == 3);
    CHECK(mirror.row_names[0] == (named ? "r0" : ""));
    CHECK(mirror.matrix.row(2).values[0] == 3.0);
    REQUIRE(rows.removedCuts().size() == 1);
    CHECK(rows.removedCuts()[0].upper == 3.5);
}

TEST_CASE("Slack cuts: a row goes after more than ten slack rounds, every fifth round",
          "[slackcuts]") {
    LpProblem mirror = smallModel();
    DualSimplexSolver lp;
    lp.setVerbose(false);
    lp.load(mirror);
    REQUIRE(lp.solve().status == Status::Optimal);

    CutPool pool;
    pool.setParallelismThreshold(2.0);
    REQUIRE(pool.addCut(upperCut({0}, {1.0}, 3.9)));          // Slack.
    REQUIRE(pool.addCut(upperCut({0, 1}, {1.0, 2.0}, 5.0)));  // Tight.
    REQUIRE(pool.addCut(upperCut({0, 1}, {3.0, 1.0}, 7.0)));  // Tight.
    const std::vector<Index> all{0, 1, 2};
    for (const Index i : all) {
        addRow(lp, mirror, pool[i]);
    }
    pool.markInstalled(all);
    const std::uint64_t slack_id = pool.id(0);
    RootCutRows rows(1);
    rows.append(pool, all);
    REQUIRE(lp.solve().status == Status::Optimal);
    const Real bound = lp.getObjective();

    const bool purged = GENERATE(false, true);
    if (purged) {
        pool.ageAll(lp.getPrimalValues(), 1e-4);  // Only the slack cut ages.
        pool.purge(0);
        REQUIRE(pool.size() == 2);
    }
    for (Int round = 1; round <= 14; ++round) {
        rows.ageRows(lp, &mirror, pool, 10.0);
        REQUIRE(rows.size() == 3);
    }
    CHECK(pool.uninstalledByEfficacy().empty());
    rows.ageRows(lp, &mirror, pool, 10.0);
    CHECK(rows.size() == 2);
    CHECK(lp.numRows() == 3);
    CHECK(mirror.num_rows == 3);
    CHECK_THAT(lp.getObjective(), WithinAbs(bound, 1e-9));

    // The pool has the cut again, under its old id, whether or not it was purged.
    REQUIRE(pool.size() == 3);
    const auto back = pool.uninstalledByEfficacy();
    REQUIRE(back.size() == 1);
    CHECK(pool.id(back[0]) == slack_id);
    CHECK(pool[back[0]].age == 1);
    CHECK(pool[back[0]].upper == 3.9);

    // Once selected again it is a row, not a removed cut.
    CHECK(rows.removedCuts().size() == 1);
    rows.append(pool, back);
    CHECK(rows.removedCuts().empty());
}

TEST_CASE("Slack cuts: a cut whose other row stays is not a removed cut", "[slackcuts]") {
    LpProblem mirror = smallModel();
    DualSimplexSolver lp;
    lp.setVerbose(false);
    lp.load(mirror);
    REQUIRE(lp.solve().status == Status::Optimal);
    CutPool pool;
    REQUIRE(pool.addCut(upperCut({0, 1}, {1.0, 1.0}, 5.0)));
    const std::vector<Index> twice{0, 0};
    addRow(lp, mirror, pool[0]);
    addRow(lp, mirror, pool[0]);
    RootCutRows rows(1);
    rows.append(pool, twice);
    REQUIRE(lp.solve().status == Status::Optimal);

    rows.removeSlack(lp, &mirror, 10.0);
    CHECK(rows.size() == 1);
    CHECK(rows.numRemoved() == 1);
    CHECK(rows.removedCuts().empty());
    CHECK_THAT(lp.getObjective(), WithinAbs(-5.0, 1e-9));
}

TEST_CASE("Slack cuts: rows, LP and mirror agree when the re-solve has no time", "[slackcuts]") {
    LpProblem mirror = smallModel();
    DualSimplexSolver lp;
    lp.setVerbose(false);
    lp.load(mirror);
    REQUIRE(lp.solve().status == Status::Optimal);
    CutPool pool;
    REQUIRE(pool.addCut(upperCut({0}, {1.0}, 4.5)));
    addRow(lp, mirror, pool[0]);
    RootCutRows rows(1);
    rows.append(pool, std::vector<Index>{0});
    REQUIRE(lp.solve().status == Status::Optimal);

    const LpResult result = rows.removeSlack(lp, &mirror, 0.0);
    CHECK(result.status == Status::Optimal);
    CHECK(lp.numRows() == mirror.num_rows);
    CHECK(lp.numRows() == 1 + rows.size());
    CHECK(static_cast<Index>(rows.removedCuts().size()) == 1 - rows.size());
    CHECK(lp.getStatus() == Status::Optimal);
}

TEST_CASE("Slack cuts: separation takes violated cuts that are not parallel", "[slackcuts]") {
    const std::vector<Real> lower(3, 0.0);
    const std::vector<Real> upper(3, 1.0);
    Cut below = upperCut({2}, {1.0}, kInf);  // x2 >= 0.28, violated from below.
    below.lower = 0.28;
    SlackCutPool pool({upperCut({0, 1}, {1.0, 1.0}, 1.0), upperCut({0, 1}, {1.0, 1.1}, 1.1),
                       upperCut({0}, {1.0}, 2.0), below});
    const std::vector<Real> x{0.9, 0.9, 0.0};
    // Scores 0.283, 0.266 and 0.28 are all within 90% of the best. The second
    // cut is nearly parallel to the first, and the third is not violated, so
    // those two stay in the pool.
    const auto cuts = pool.separate(x, lower, upper);
    REQUIRE(cuts.size() == 2);
    CHECK(cuts[0]->upper == 1.0);
    CHECK(cuts[1]->lower == 0.28);
    CHECK(pool.size() == 2);

    const auto rest = pool.separate(x, lower, upper);
    REQUIRE(rest.size() == 1);
    CHECK(rest[0]->upper == 1.1);
    CHECK(pool.size() == 1);
}

TEST_CASE("Slack cuts: separation takes weak cuts once the stronger ones are gone", "[slackcuts]") {
    const std::vector<Real> lower(3, 0.0);
    const std::vector<Real> upper(3, 1.0);
    SlackCutPool pool({upperCut({0}, {1.0}, 0.4), upperCut({1}, {1.0}, 0.7)});
    const std::vector<Real> x{0.9, 0.9, 0.0};
    const auto strong = pool.separate(x, lower, upper);  // Scores 0.5 and 0.2.
    REQUIRE(strong.size() == 1);
    CHECK(strong[0]->upper == 0.4);
    // Below 90% of the best score seen, but the only one left.
    const auto weak = pool.separate(x, lower, upper);
    REQUIRE(weak.size() == 1);
    CHECK(weak[0]->upper == 0.7);
    CHECK(pool.empty());
}

TEST_CASE("Slack cuts: a cut is dropped after 29 checks without a violation", "[slackcuts]") {
    const std::vector<Real> lower{0.0};
    const std::vector<Real> upper{1.0};
    const std::vector<Real> inside{0.0};
    SlackCutPool pool({upperCut({0}, {1.0}, 0.5)});
    for (Int check = 1; check < 29; ++check) {
        REQUIRE(pool.separate(inside, lower, upper).empty());
        REQUIRE(pool.size() == 1);
    }
    CHECK(pool.separate(inside, lower, upper).empty());
    CHECK(pool.empty());
}

TEST_CASE("Slack cuts: optima match enumeration through the tree", "[slackcuts]") {
    const Counts counts = checkRandomModels(766, 150, 1, false);
    CHECK(counts.removed > 0);
    CHECK(counts.put_back > 0);
}

TEST_CASE("Slack cuts: optima match enumeration through a root restart", "[slackcuts]") {
    const Counts counts = checkRandomModels(767, 150, 1, true);
    CHECK(counts.restarted > 0);
}

TEST_CASE("Slack cuts: nothing is removed with more threads", "[slackcuts]") {
    const Counts counts = checkRandomModels(768, 30, 2, false);
    CHECK((counts.removed == 0) == (MipSolver::searchThreads(2) > 1));
}

TEST_CASE("Root cuts: re-solves with perturbed costs keep the optimum", "[slackcuts]") {
    const Counts on = checkRandomModels(988, 40, 1, false, true);
    CHECK(on.perturbed > 0);
    const Counts off = checkRandomModels(988, 40, 1, false);
    CHECK(off.perturbed == 0);
}

TEST_CASE("Root cuts: re-solves with costs perturbed after a stall keep the optimum",
          "[slackcuts]") {
    // One zero dual step is a stall here, so that the perturbation fires.
    const Counts on = checkRandomModels(991, 40, 1, false, false, true, 1);
    CHECK(on.stall_perturbed > 0);
    CHECK(on.perturbed == 0);
    // Without the option no stall that short perturbs, though the threshold is.
    const Counts off = checkRandomModels(991, 40, 1, false, false, false, 1);
    CHECK(off.stall_perturbed == 0);
}
