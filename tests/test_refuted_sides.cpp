// A strong-branch probe's refuted side tightens the node instead of branching
// (#921, MipSolver::setTightenRefutedSidesEnabled).

#include "mipx/branching.h"
#include "mipx/dual_simplex.h"
#include "mipx/mip_solver.h"

#include <algorithm>
#include <catch2/catch_test_macros.hpp>
#include <catch2/generators/catch_generators.hpp>
#include <catch2/matchers/catch_matchers_floating_point.hpp>
#include <cstdint>
#include <random>
#include <utility>
#include <vector>

using namespace mipx;
using Catch::Matchers::WithinAbs;

namespace {

/// Answers each solve with the next scripted result.
class ScriptedProbes : public DualSimplexSolver {
public:
    explicit ScriptedProbes(std::vector<LpResult> results) : results_(std::move(results)) {}
    LpResult solve() override { return results_.at(next_++); }
    [[nodiscard]] std::size_t solves() const { return next_; }

private:
    std::size_t next_ = 0;
    std::vector<LpResult> results_;
};

LpProblem binaries(Index cols) {
    LpProblem lp;
    lp.num_cols = cols;
    lp.obj.assign(cols, 0.0);
    lp.col_type.assign(cols, VarType::Binary);
    lp.col_lower.assign(cols, 0.0);
    lp.col_upper.assign(cols, 1.0);
    return lp;
}

void setRows(LpProblem& lp, std::vector<Triplet> entries, std::vector<Real> lower,
             std::vector<Real> upper) {
    lp.num_rows = static_cast<Index>(lower.size());
    lp.matrix = SparseMatrix(lp.num_rows, lp.num_cols, std::move(entries));
    lp.row_lower = std::move(lower);
    lp.row_upper = std::move(upper);
}

Int refutedSides(const MipSolver& solver) {
    const auto& stats = solver.getLpStats();
    return stats.sides_refuted_by_propagation + stats.sides_refuted_by_lp +
           stats.sides_refuted_by_cutoff;
}

struct TreeMode {
    Int threads;
    ParallelMode parallel;
    bool batch_branching;
};

void configure(MipSolver& solver, const TreeMode& mode, bool tighten) {
    solver.setVerbose(false);
    solver.setPresolve(false);
    solver.setCutsEnabled(false);
    solver.setProbingEnabled(false);
    solver.setGapTolerance(0.0);
    solver.setNumThreads(mode.threads);
    solver.setParallelMode(mode.parallel);
    solver.setDeterministicBatchBranching(mode.batch_branching);
    solver.setTightenRefutedSidesEnabled(tighten);
}

const std::vector<TreeMode> kTreeModes{{1, ParallelMode::Deterministic, false},
                                       {2, ParallelMode::Deterministic, false},
                                       {2, ParallelMode::Deterministic, true},
                                       {2, ParallelMode::Opportunistic, false}};

}  // namespace

TEST_CASE("A selection asked to stops at the first side a probe's LP refutes",
          "[branching][refuted]") {
    auto lp = binaries(2);
    setRows(lp, {{0, 0, 1.0}, {0, 1, 1.0}}, {-kInf}, {1.0});
    const auto mode =
        GENERATE(BranchScoreMode::LargerGain, BranchScoreMode::Product, BranchScoreMode::Hybrid);
    const Status closed = GENERATE(Status::Infeasible, Status::ObjectiveCutoff);
    const bool up = GENERATE(false, true);
    const bool asked = GENERATE(true, false);
    CAPTURE(static_cast<int>(mode), static_cast<int>(closed), up, asked);
    // Column 0's refuted side ends the selection before column 1, which gains
    // more on both sides, is probed.
    std::vector<LpResult> results{{Status::Optimal, 1.0}, {closed, 2.0}};
    if (!up) {
        std::swap(results[0], results[1]);
    }
    results.push_back({Status::Optimal, 50.0});
    results.push_back({Status::Optimal, 50.0});
    ScriptedProbes solver(results);
    solver.load(lp);
    const Int limit = solver.getIterationLimit();
    ReliabilityBranching branching;
    branching.reset(lp.num_cols);
    branching.setScoreMode(mode);
    BranchingTelemetry telemetry;
    const std::vector<Real> primals{0.5, 0.5};
    const BranchSideCheck never = [](Index, bool, Real) { return false; };
    const auto selection =
        branching.selectWithBranchTrace(solver, lp, primals, lp.col_lower, lp.col_upper, 0.0, false,
                                        telemetry, {}, {}, nullptr, asked ? &never : nullptr);
    CHECK(solver.getIterationLimit() == limit);
    if (!asked) {
        CHECK_FALSE(selection.refuted);
        CHECK(solver.solves() == 4);
        return;
    }
    REQUIRE(selection.refuted);
    CHECK(selection.variable == 0);
    CHECK(selection.refuted->variable == 0);
    CHECK(selection.refuted->up == up);
    CHECK(selection.refuted->by ==
          (closed == Status::Infeasible ? RefutedBy::Lp : RefutedBy::Cutoff));
    CHECK(solver.solves() == (up ? 2 : 1));
    // The samples taken on the way stand.
    CHECK(branching.downReliability(0) + branching.cutoffs(0, false) == 1);
    CHECK(branching.upReliability(0) + branching.cutoffs(0, true) == (up ? 1 : 0));
}

TEST_CASE("Both sides of a column are propagated before either is solved", "[branching][refuted]") {
    auto lp = binaries(2);
    setRows(lp, {{0, 0, 1.0}, {0, 1, 1.0}}, {-kInf}, {1.0});
    ScriptedProbes solver({{Status::Optimal, 1.0}, {Status::Optimal, 1.0}});
    solver.load(lp);
    ReliabilityBranching branching;
    branching.reset(lp.num_cols);
    BranchingTelemetry telemetry;
    std::vector<StrongBranchPseudocostSample> samples;
    const std::vector<Real> primals{0.5, 0.5};
    std::vector<std::pair<Index, Real>> checked;
    const BranchSideCheck refutes = [&](Index col, bool up, Real bound) {
        checked.push_back({col, bound});
        return col == 1 && up;
    };
    const auto selection = branching.selectDeferred(solver, lp, primals, lp.col_lower, lp.col_upper,
                                                    0.0, 8, telemetry, samples, 0, &refutes);
    REQUIRE(selection.refuted);
    CHECK(selection.variable == 1);
    CHECK(selection.refuted->up);
    CHECK(selection.refuted->by == RefutedBy::Propagation);
    CHECK(checked == std::vector<std::pair<Index, Real>>{{0, 0.0}, {0, 1.0}, {1, 0.0}, {1, 1.0}});
    CHECK(solver.solves() == 2);  // Column 0's.
    REQUIRE(samples.size() == 3);
    CHECK(samples.back().variable == 1);
    CHECK(samples.back().up_direction);
}

TEST_CASE("Planned probes stop at a refuted side alike at any thread count",
          "[branching][refuted]") {
    // Fractional at three columns, each of which its own row holds at a half.
    auto lp = binaries(6);
    lp.obj = {1.0, 1.0, 1.0, 0.0, 0.0, 0.0};
    std::vector<Triplet> entries;
    for (Index i = 0; i < 3; ++i) {
        entries.push_back({2 * i, i, 1.0});
        entries.push_back({2 * i, i + 3, 1.0});
        entries.push_back({2 * i + 1, i, 1.0});
        entries.push_back({2 * i + 1, i + 3, -1.0});
    }
    setRows(lp, entries, std::vector<Real>(6, 0.0), std::vector<Real>(6, kInf));
    for (Index i = 0; i < 3; ++i) {
        lp.row_lower[2 * i] = 1.0;
    }
    const bool by_lp = GENERATE(false, true);
    const bool until_best = GENERATE(false, true);
    CAPTURE(by_lp, until_best);
    const auto run = [&](Int threads) {
        DualSimplexSolver solver;
        solver.setVerbose(false);
        solver.load(lp);
        const auto result = solver.solve();
        REQUIRE(result.status == Status::Optimal);
        const auto primals = solver.getPrimalValues();
        ReliabilityBranching branching;
        branching.reset(lp.num_cols);
        branching.setStrongBranchLpBudgetEnabled(until_best);
        branching.setProbeUntilBestReliable(until_best);
        BranchingTelemetry telemetry;
        std::vector<StrongBranchPseudocostSample> samples;
        // Column 0's down side is empty, as its LP shows as well.
        const BranchSideCheck refutes = [&](Index col, bool up, Real) {
            return !by_lp && col == 0 && !up;
        };
        const auto selection =
            branching.selectDeferred(solver, lp, primals, lp.col_lower, lp.col_upper,
                                     result.objective, 16, telemetry, samples, threads, &refutes);
        REQUIRE(selection.refuted);
        CHECK(selection.refuted->by == (by_lp ? RefutedBy::Lp : RefutedBy::Propagation));
        return std::tuple{selection.refuted->variable, selection.refuted->up, samples.size(),
                          telemetry.strong_branch_probes};
    };
    const auto one = run(1);
    CHECK(run(4) == one);
    CHECK(std::get<0>(one) == 0);
    CHECK_FALSE(std::get<1>(one));
    if (!by_lp) {
        CHECK(std::get<3>(one) == 0);
    }
}

TEST_CASE("A chain of refuted sides tightens one node", "[mip][refuted]") {
    // Per gadget, min x with y1 + y2 + y3 >= 2 and each pair of the y at most
    // 1 + x: the LP takes x = 1/3, and x = 0 is infeasible. Only the sum of the
    // pairs shows that, so propagation does not. No gadget tells on another,
    // and the y are continuous, so the only branchings are on the x.
    constexpr Index kGadgets = 6;
    auto lp = binaries(4 * kGadgets);
    std::fill(lp.col_type.begin() + kGadgets, lp.col_type.end(), VarType::Continuous);
    std::vector<Triplet> entries;
    std::vector<Real> lower;
    std::vector<Real> upper;
    for (Index i = 0; i < kGadgets; ++i) {
        lp.obj[i] = 1.0 + 0.1 * static_cast<Real>(i);
        const Index y = kGadgets + 3 * i;
        for (Index k = 0; k < 3; ++k) {
            const auto row = static_cast<Index>(lower.size());
            entries.push_back({row, i, -1.0});
            entries.push_back({row, y + k, 1.0});
            entries.push_back({row, y + (k + 1) % 3, 1.0});
            lower.push_back(-kInf);
            upper.push_back(1.0);
        }
        const auto row = static_cast<Index>(lower.size());
        for (Index k = 0; k < 3; ++k) {
            entries.push_back({row, y + k, 1.0});
        }
        lower.push_back(2.0);
        upper.push_back(kInf);
    }
    setRows(lp, entries, lower, upper);
    for (const auto& mode : kTreeModes) {
        CAPTURE(mode.threads, static_cast<int>(mode.parallel), mode.batch_branching);
        MipSolver solver;
        configure(solver, mode, true);
        solver.load(lp);
        const auto result = solver.solve();
        REQUIRE(result.status == Status::Optimal);
        CHECK_THAT(result.objective, WithinAbs(7.5, 1e-5));
        // More refuted sides than nodes: some node took several of them.
        CHECK(refutedSides(solver) > result.nodes);
        CHECK(solver.getLpStats().sides_refuted_by_lp > 0);
    }
}

TEST_CASE("A node with both sides of a column refuted is pruned", "[mip][refuted]") {
    // An even left side is never 7. Propagation sees it only once a single
    // column is free, where both of its sides are refuted.
    constexpr Index kCols = 7;
    auto lp = binaries(kCols);
    std::vector<Triplet> entries;
    for (Index j = 0; j < kCols; ++j) {
        lp.obj[j] = 1.0 + static_cast<Real>(j % 3);
        entries.push_back({0, j, 2.0});
    }
    setRows(lp, entries, {7.0}, {7.0});
    for (const auto& mode : kTreeModes) {
        CAPTURE(mode.threads, static_cast<int>(mode.parallel), mode.batch_branching);
        Int nodes[2] = {0, 0};
        for (const bool tighten : {false, true}) {
            MipSolver solver;
            configure(solver, mode, tighten);
            solver.setSymmetryEnabled(false);
            solver.load(lp);
            const auto result = solver.solve();
            CHECK(result.status == Status::Infeasible);
            nodes[tighten] = result.nodes;
            CHECK((refutedSides(solver) > 0) == tighten);
            CHECK((solver.getLpStats().sides_refuted_by_propagation > 0) == tighten);
        }
        CHECK(nodes[true] < nodes[false]);
    }
}

TEST_CASE("Tightening refuted sides keeps the optimum", "[mip][refuted]") {
    const auto score = GENERATE(BranchScoreMode::LargerGain, BranchScoreMode::Hybrid);
    const bool lp_proofs = GENERATE(false, true);
    const bool until_best = GENERATE(false, true);
    CAPTURE(static_cast<int>(score), lp_proofs, until_best);
    constexpr Index kCols = 14;
    constexpr Index kRows = 5;
    Int refuted = 0;
    for (std::uint32_t seed = 1; seed <= 8; ++seed) {
        std::mt19937 rng(seed);
        auto lp = binaries(kCols);
        std::vector<std::vector<Real>> weight(kRows, std::vector<Real>(kCols));
        std::vector<Triplet> entries;
        std::vector<Real> lower;
        std::vector<Real> upper;
        for (auto& c : lp.obj) {
            c = -static_cast<Real>(5 + rng() % 30);
        }
        for (Index i = 0; i < kRows; ++i) {
            Real total = 0.0;
            for (Index j = 0; j < kCols; ++j) {
                weight[i][j] = static_cast<Real>(3 + rng() % 25);
                total += weight[i][j];
                entries.push_back({i, j, weight[i][j]});
            }
            // Narrow rows, so that a side can be infeasible.
            upper.push_back(std::floor(total / 2.2));
            lower.push_back(upper.back() - 40.0);
        }
        setRows(lp, entries, lower, upper);
        Real best = kInf;
        for (std::uint32_t x = 0; x < (1U << kCols); ++x) {
            bool feasible = true;
            for (Index i = 0; i < kRows && feasible; ++i) {
                Real activity = 0.0;
                for (Index j = 0; j < kCols; ++j) {
                    activity += (x >> j & 1U) != 0 ? weight[i][j] : 0.0;
                }
                feasible = activity >= lower[i] && activity <= upper[i];
            }
            if (feasible) {
                Real cost = 0.0;
                for (Index j = 0; j < kCols; ++j) {
                    cost += (x >> j & 1U) != 0 ? lp.obj[j] : 0.0;
                }
                best = std::min(best, cost);
            }
        }
        for (const auto& mode : kTreeModes) {
            for (const bool tighten : {false, true}) {
                CAPTURE(seed, mode.threads, static_cast<int>(mode.parallel), mode.batch_branching,
                        tighten);
                MipSolver solver;
                configure(solver, mode, tighten);
                solver.setBranchScoreMode(score);
                solver.setConflictLpProofsEnabled(lp_proofs);
                solver.setStrongBranchLpBudgetEnabled(until_best);
                solver.setProbeUntilBestReliable(until_best);
                solver.load(lp);
                const auto result = solver.solve();
                if (best == kInf) {
                    CHECK(result.status == Status::Infeasible);
                } else {
                    REQUIRE(result.status == Status::Optimal);
                    CHECK_THAT(result.objective, WithinAbs(best, 1e-5));
                }
                refuted += refutedSides(solver);
                CHECK((tighten || refutedSides(solver) == 0));
            }
        }
    }
    CHECK(refuted > 0);
}
