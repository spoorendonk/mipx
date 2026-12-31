// The objective cutoff of the dual simplex and the search's use of it (#889).

#include "mipx/branching.h"
#include "mipx/dual_simplex.h"
#include "mipx/mip_solver.h"
#include "mipx/mip_stats.h"

#include <algorithm>
#include <catch2/catch_test_macros.hpp>
#include <catch2/generators/catch_generators.hpp>
#include <catch2/matchers/catch_matchers_floating_point.hpp>
#include <cmath>
#include <optional>
#include <random>
#include <vector>

using namespace mipx;
using Catch::Matchers::WithinAbs;

namespace {

// min c'x, Ax >= b, 0 <= x <= u, with some columns unbounded above and rows
// badly enough scaled for the scaling to act. The slack basis is dual feasible
// and far from primal feasible, so the dual climbs to the optimum.
LpProblem coverLp(std::uint32_t seed, Index rows, Index cols) {
    std::mt19937 rng(seed);
    const auto draw = [&](std::uint32_t low, std::uint32_t range) {
        return static_cast<Real>(low + rng() % range);
    };
    LpProblem lp;
    lp.num_rows = rows;
    lp.num_cols = cols;
    lp.col_type.assign(cols, VarType::Continuous);
    lp.col_lower.assign(cols, 0.0);
    for (Index j = 0; j < cols; ++j) {
        lp.obj.push_back(draw(5, 40));
        lp.col_upper.push_back(j % 3 == 0 ? kInf : draw(1, 4));
    }
    std::vector<Triplet> entries;
    for (Index i = 0; i < rows; ++i) {
        const Real scale = i % 4 == 0 ? 250.0 : 1.0;
        // Column 3k is unbounded above, so every row can be met.
        const Index cover = 3 * (i % (cols / 3));
        entries.push_back({i, cover, scale * draw(1, 5)});
        for (Index j = 0; j < cols; ++j) {
            if (j != cover && rng() % 4 == 0) {
                entries.push_back({i, j, scale * draw(1, 9)});
            }
        }
        lp.row_lower.push_back(scale * draw(10, 30));
        lp.row_upper.push_back(kInf);
    }
    lp.matrix = SparseMatrix(rows, cols, std::move(entries));
    return lp;
}

// The bound that multipliers y prove by weak duality, in the model's sense.
Real lagrangianBound(const LpProblem& lp, const std::vector<Real>& y) {
    const bool maximize = lp.sense == Sense::Maximize;
    std::vector<Real> d = lp.obj;
    Real bound = lp.obj_offset;
    const auto add = [&](Real price, Real lower, Real upper) {
        if (std::abs(price) > 1e-9) {
            bound += price * ((price > 0.0) != maximize ? lower : upper);
        }
    };
    for (Index i = 0; i < lp.num_rows; ++i) {
        const auto row = lp.matrix.row(i);
        for (Index p = 0; p < row.size(); ++p) {
            d[row.indices[p]] -= y[i] * row.values[p];
        }
        add(y[i], lp.row_lower[i], lp.row_upper[i]);
    }
    for (Index j = 0; j < lp.num_cols; ++j) {
        add(d[j], lp.col_lower[j], lp.col_upper[j]);
    }
    return bound;
}

DualSimplexSolver makeSolver(const LpProblem& lp, bool legacy) {
    DualSimplexSolver solver;
    solver.setVerbose(false);
    if (legacy) {
        solver.setOptions(DualSimplexOptions::mip());  // the search's
    }
    solver.load(lp);
    return solver;
}

// Facility location with aggregated linking rows, which branches.
struct Facility {
    static constexpr Index sites = 8;
    static constexpr Index clients = 10;
    LpProblem model;
    Real optimum = kInf;

    explicit Facility(std::uint32_t seed) {
        std::mt19937 rng(seed);
        const auto draw = [&](std::uint32_t low, std::uint32_t range) {
            return static_cast<Real>(low + rng() % range);
        };
        model.num_cols = sites + sites * clients;
        model.num_rows = sites + clients;
        model.obj.resize(model.num_cols);
        model.col_lower.assign(model.num_cols, 0.0);
        model.col_upper.assign(model.num_cols, kInf);
        model.col_type.assign(model.num_cols, VarType::Continuous);
        model.row_lower.assign(model.num_rows, 1.0);
        model.row_upper.assign(model.num_rows, 1.0);
        std::vector<Triplet> entries;
        for (Index s = 0; s < sites; ++s) {
            model.obj[s] = draw(20, 20) + 0.37 * static_cast<Real>(s);
            model.col_upper[s] = 1.0;
            model.col_type[s] = VarType::Binary;
            model.row_lower[s] = -kInf;
            model.row_upper[s] = 0.0;
            entries.push_back({s, s, -static_cast<Real>(clients)});
            for (Index c = 0; c < clients; ++c) {
                const Index x = sites + s * clients + c;
                model.obj[x] = draw(1, 30);
                entries.push_back({s, x, 1.0});
                entries.push_back({sites + c, x, 1.0});
            }
        }
        model.matrix = SparseMatrix(model.num_rows, model.num_cols, std::move(entries));
        for (Int open = 1; open < (1 << sites); ++open) {
            Real cost = 0.0;
            for (Index s = 0; s < sites; ++s) {
                cost += (open >> s & 1) != 0 ? model.obj[s] : 0.0;
            }
            for (Index c = 0; c < clients; ++c) {
                Real nearest = kInf;
                for (Index s = 0; s < sites; ++s) {
                    if ((open >> s & 1) != 0) {
                        nearest = std::min(nearest, model.obj[sites + s * clients + c]);
                    }
                }
                cost += nearest;
            }
            optimum = std::min(optimum, cost);
        }
    }
};

class ScriptedProbes : public DualSimplexSolver {
public:
    explicit ScriptedProbes(std::vector<LpResult> results) : results_(std::move(results)) {}
    LpResult solve() override { return results_.at(next_++); }

private:
    std::size_t next_ = 0;
    std::vector<LpResult> results_;
};

}  // namespace

TEST_CASE("DualSimplex: an objective cutoff stops on a proven bound", "[dual_simplex][cutoff]") {
    const bool legacy = GENERATE(false, true);
    const bool maximize = GENERATE(false, true);
    const bool warm = GENERATE(false, true);
    const Real offset = GENERATE(0.0, -1234.5);
    CAPTURE(legacy, maximize, warm, offset);
    const Real sign = maximize ? -1.0 : 1.0;
    Int stopped = 0;
    Int fewer = 0;
    for (std::uint32_t seed = 1; seed <= 12; ++seed) {
        CAPTURE(seed);
        auto lp = coverLp(seed, 24, 30);
        if (maximize) {
            lp.sense = Sense::Maximize;
            for (auto& c : lp.obj) {
                c = -c;
            }
        }
        lp.obj_offset = offset;

        auto solver = makeSolver(lp, legacy);
        Real start = offset;
        if (warm) {
            // Solve, then ask for more on every other row, as a child does.
            const auto parent = solver.solve();
            REQUIRE(parent.status == Status::Optimal);
            start = parent.objective;
            for (Index i = 0; i < lp.num_rows; i += 2) {
                lp.row_lower[i] *= 1.5;
                solver.setRowBounds(i, lp.row_lower[i], lp.row_upper[i]);
            }
        }
        auto reference = solver;
        const auto full = reference.solve();
        REQUIRE(full.status == Status::Optimal);

        for (const Real fraction : {0.2, 0.5, 0.9}) {
            CAPTURE(fraction);
            const Real cutoff = start + fraction * (full.objective - start);
            auto probe = solver;
            probe.setObjectiveCutoff(cutoff);
            const auto result = probe.solve();
            if (result.status == Status::Optimal) {
                // Nothing obliges the dual to find its proof before the end.
                CHECK_THAT(result.objective, WithinAbs(full.objective, 1e-6));
                continue;
            }
            REQUIRE(result.status == Status::ObjectiveCutoff);
            ++stopped;
            fewer += result.iterations < full.iterations;
            CHECK(result.iterations <= full.iterations);
            CHECK(sign * result.objective >= sign * cutoff);
            CHECK(sign * result.objective <= sign * full.objective + 1e-6);
            CHECK_THAT(lagrangianBound(lp, probe.getDualValues()),
                       WithinAbs(result.objective, 1e-5));
            // The basis it leaves is good to go on from.
            probe.setObjectiveCutoff(std::nullopt);
            const auto rest = probe.solve();
            REQUIRE(rest.status == Status::Optimal);
            CHECK_THAT(rest.objective, WithinAbs(full.objective, 1e-6));
        }
    }
    CHECK(stopped > 0);
    CHECK(fewer > 0);
}

// #1022: a solve stopped at any iteration leaves a bound that holds, and one
// that has risen well above the column bounds' by the end.
TEST_CASE("DualSimplex: a stopped solve still proves a bound", "[dual_simplex][cutoff]") {
    const bool legacy = GENERATE(false, true);
    const bool maximize = GENERATE(false, true);
    CAPTURE(legacy, maximize);
    const Real sign = maximize ? -1.0 : 1.0;
    const Real offset = -1234.5;
    Int above_columns = 0;
    for (std::uint32_t seed = 1; seed <= 12; ++seed) {
        auto lp = coverLp(seed, 24, 30);
        if (maximize) {
            lp.sense = Sense::Maximize;
            for (auto& c : lp.obj) {
                c = -c;
            }
        }
        lp.obj_offset = offset;
        auto fresh = makeSolver(lp, legacy);
        CHECK(fresh.provenBound() == offset);  // the column bounds alone
        auto reference = fresh;
        const auto full = reference.solve();
        REQUIRE(full.status == Status::Optimal);
        CHECK_THAT(reference.provenBound(), WithinAbs(full.objective, 1e-5));
        for (Int limit = 1; limit < full.iterations; limit += 3) {
            CAPTURE(seed, limit);
            auto stopped = fresh;
            stopped.setIterationLimit(limit);
            const auto result = stopped.solve();
            if (result.status != Status::IterLimit) {
                continue;
            }
            const Real bound = stopped.provenBound();
            CHECK(std::isfinite(bound));
            // Every cost is positive, every column at least zero.
            CHECK(sign * bound >= sign * offset - 1e-9);
            CHECK(sign * bound <= sign * full.objective + 1e-6);
            above_columns += sign * bound > sign * offset + 1.0;
        }
    }
    CHECK(above_columns > 0);
}

TEST_CASE("DualSimplex: a cutoff out of reach leaves the solve as it was",
          "[dual_simplex][cutoff]") {
    const bool legacy = GENERATE(false, true);
    for (std::uint32_t seed = 1; seed <= 6; ++seed) {
        CAPTURE(legacy, seed);
        const auto lp = coverLp(seed, 24, 30);
        auto plain = makeSolver(lp, legacy);
        const auto full = plain.solve();
        REQUIRE(full.status == Status::Optimal);

        for (const Real cutoff : {full.objective + 1.0, kInf, -kInf, std::nan("")}) {
            CAPTURE(cutoff);
            auto solver = makeSolver(lp, legacy);
            solver.setObjectiveCutoff(cutoff);
            CHECK(solver.objectiveCutoff().has_value() == std::isfinite(cutoff));
            const auto result = solver.solve();
            REQUIRE(result.status == Status::Optimal);
            CHECK(result.objective == full.objective);
            CHECK(result.iterations == full.iterations);
        }
    }
}

TEST_CASE("DualSimplex: a proof charges a small price at how far its column can move",
          "[dual_simplex][cutoff]") {
    // min 50 z + 0.01 sum(w) - 9e-8 x, z >= 2, w >= 1, x + w_0 <= 1e7 + 1. The
    // price of x is under the dual tolerance, but x takes 0.9 off the optimum.
    // Also with -x for x, with the row negated, and with x free.
    const bool legacy = GENERATE(false, true);
    const Real mirror = GENERATE(1.0, -1.0);
    const Real negate = GENERATE(1.0, -1.0);
    const bool free = GENERATE(false, true);
    CAPTURE(mirror, negate, free);
    const Index small = 5;
    LpProblem lp;
    lp.num_rows = lp.num_cols = small + 2;
    lp.obj.assign(lp.num_cols, 0.01);
    lp.obj[0] = 50.0;
    lp.obj[1] = -9e-8 * mirror;
    lp.col_type.assign(lp.num_cols, VarType::Continuous);
    lp.col_lower.assign(lp.num_cols, 0.0);
    lp.col_upper.assign(lp.num_cols, kInf);
    lp.row_lower.assign(lp.num_rows, 1.0);
    lp.row_upper.assign(lp.num_rows, kInf);
    lp.row_lower[0] = 2.0;
    lp.row_lower[1] = negate > 0.0 ? -kInf : -1e7 - 1.0;
    lp.row_upper[1] = negate > 0.0 ? 1e7 + 1.0 : kInf;
    if (mirror < 0.0) {
        lp.col_lower[1] = -kInf;
        lp.col_upper[1] = 0.0;
    }
    if (free) {
        lp.col_lower[1] = -kInf;
        lp.col_upper[1] = kInf;
    }
    std::vector<Triplet> entries{{1, 1, mirror * negate}, {1, 2, negate}};
    for (Index k = 0; k < lp.num_cols; ++k) {
        if (k != 1) {
            entries.push_back({k, k, 1.0});
        }
    }
    lp.matrix = SparseMatrix(lp.num_rows, lp.num_cols, std::move(entries));
    const Real optimum = 100.0 + 0.01 * static_cast<Real>(small) - 0.9;

    for (const Real cutoff : {99.0, 99.5, 100.0}) {
        CAPTURE(legacy, cutoff);
        auto solver = makeSolver(lp, legacy);
        solver.setObjectiveCutoff(cutoff);
        const auto result = solver.solve();
        if (cutoff < optimum) {
            REQUIRE(result.status == Status::ObjectiveCutoff);
            CHECK(result.objective >= cutoff);
            CHECK(result.objective <= optimum + 1e-6);
        } else {
            CHECK(result.status == Status::Optimal);
        }
    }
}

TEST_CASE("DualSimplex: an infeasible LP ends infeasible or cut off under a cutoff",
          "[dual_simplex][cutoff]") {
    Int stopped = 0;
    for (std::uint32_t seed = 1; seed <= 12; ++seed) {
        CAPTURE(seed);
        auto lp = coverLp(seed, 24, 30);
        // Box every column and ask one row for more than the boxes give.
        std::ranges::fill(lp.col_upper, 3.0);
        lp.row_lower[1] = 1e5;
        auto plain = makeSolver(lp, true);
        REQUIRE(plain.solve().status == Status::Infeasible);
        auto solver = makeSolver(lp, true);
        solver.setObjectiveCutoff(100.0);
        const auto result = solver.solve();
        CHECK((result.status == Status::Infeasible || result.status == Status::ObjectiveCutoff));
        if (result.status == Status::ObjectiveCutoff) {
            ++stopped;
            CHECK_THAT(lagrangianBound(lp, solver.getDualValues()),
                       WithinAbs(result.objective, 1e-5 * std::abs(result.objective)));
        }
    }
    CHECK(stopped > 0);
}

TEST_CASE("Strong branching closes the side of a probe stopped at the cutoff",
          "[branching][cutoff]") {
    LpProblem lp;
    lp.num_cols = 2;
    lp.obj = {0.0, 0.0};
    lp.col_type = {VarType::Binary, VarType::Binary};
    lp.col_lower = {0.0, 0.0};
    lp.col_upper = {1.0, 1.0};
    lp.num_rows = 1;
    lp.row_lower = {-kInf};
    lp.row_upper = {1.0};
    lp.matrix = SparseMatrix(1, 2, std::vector<Triplet>{{0, 0, 1.0}, {0, 1, 1.0}});
    const auto mode = GENERATE(BranchScoreMode::LargerGain, BranchScoreMode::Product);

    // Column 0 gains more than column 1 proves, but column 1's up side is
    // closed, which outranks any gain.
    ScriptedProbes solver({{Status::Optimal, 20.0},
                           {Status::Optimal, 20.0},
                           {Status::Optimal, 3.0},
                           {Status::ObjectiveCutoff, 10.0}});
    solver.load(lp);
    ReliabilityBranching branching;
    branching.reset(lp.num_cols);
    branching.setScoreMode(mode);
    BranchingTelemetry telemetry;
    const std::vector<Real> primals = {0.5, 0.5};
    const auto selection =
        branching.select(solver, lp, primals, lp.col_lower, lp.col_upper, 0.0, true, telemetry);
    CHECK(selection.variable == 1);
    CHECK(telemetry.strong_branch_cutoffs == 1);
    REQUIRE(selection.closed_sides.size() == 1);
    CHECK(selection.closedBound(1, true) == 10.0);
    CHECK(selection.closedBound(1, false) == -kInf);
    CHECK(selection.closedBound(0, true) == -kInf);
    // The pseudocost learns the proven gain, 10 over half a unit.
    ReliabilityBranching expected;
    expected.reset(lp.num_cols);
    expected.setScoreMode(mode);
    expected.updatePseudoCost(1, true, 20.0);
    CHECK(branching.upReliability(1) == 1);
    CHECK(branching.upPseudoCost(1) == expected.upPseudoCost(1));
}

TEST_CASE("MipSolver finds the same optimum with the LP objective cutoff", "[mip][cutoff]") {
    const Int threads = GENERATE(1, 2);
    const bool lp_proofs = GENERATE(false, true);
    const bool strong_branching = GENERATE(true, false);
    const bool tighten = GENERATE(false, true);
    const bool serial = MipSolver::searchThreads(threads) == 1;
    CAPTURE(threads, lp_proofs, strong_branching, tighten);
    Int refuted = 0;
    Int node_cutoffs = 0;
    Int probe_cutoffs = 0;
    Int closed = 0;
    Int learned = 0;
    for (std::uint32_t seed = 1; seed <= 6; ++seed) {
        const Facility facility(seed);
        for (const bool cutoff : {false, true}) {
            CAPTURE(seed, cutoff);
            MipSolver solver;
            solver.setVerbose(false);
            solver.setPresolve(false);
            solver.setCutsEnabled(false);
            solver.setGapTolerance(0.0);
            solver.setNumThreads(threads);
            solver.setStrongBranchingEnabled(strong_branching);
            solver.setConflictLpProofsEnabled(lp_proofs);
            solver.setLpObjectiveCutoffEnabled(cutoff);
            solver.setTightenRefutedSidesEnabled(tighten);
            solver.load(facility.model);
            const auto result = solver.solve();
            REQUIRE(result.status == Status::Optimal);
            CHECK_THAT(result.objective, WithinAbs(facility.optimum, 1e-6));
            const auto& stats = solver.getLpStats();
            const auto& branching = solver.getBranchingStats();
            if (cutoff) {
                refuted += stats.sides_refuted_by_cutoff;
                node_cutoffs += stats.node_lp_cutoffs;
                probe_cutoffs += branching.strong_branch_cutoffs;
                closed += stats.probe_closed_children;
                learned += solver.getConflictStats().lp_cutoff_proofs_learned;
            } else {
                CHECK(stats.node_lp_cutoffs == 0);
                CHECK(branching.strong_branch_cutoffs == 0);
                CHECK(stats.probe_closed_children == 0);
                CHECK(stats.sides_refuted_by_cutoff == 0);
            }
        }
    }
    CHECK(node_cutoffs > 0);
    CHECK((refuted > 0) == (strong_branching && tighten));
    if (strong_branching) {
        CHECK(probe_cutoffs > 0);
        // With LP proofs a closed side is solved, to learn from it. Where it
        // tightens the node, only the root, which branches, closes a child.
        if (!tighten) {
            CHECK((closed > 0) == !(lp_proofs && serial));
        }
    } else {
        CHECK(probe_cutoffs == 0);
    }
    if (lp_proofs && serial) {
        CHECK(learned > 0);
    }
}

TEST_CASE("MipSolver finds the same optimum from every strong-branching probe start",
          "[mip][kept_basis]") {
    const auto start =
        GENERATE(ProbeStart::Basis, ProbeStart::Factors, ProbeStart::FactorsAndWeights);
    const Int threads = GENERATE(1, 2);
    const bool cutoff = GENERATE(false, true);
    CAPTURE(static_cast<int>(start), threads, cutoff);
    Int probes = 0;
    Int kept_starts = 0;
    for (std::uint32_t seed = 1; seed <= 6; ++seed) {
        CAPTURE(seed);
        const Facility facility(seed);
        MipSolver solver;
        solver.setVerbose(false);
        solver.setPresolve(false);
        solver.setCutsEnabled(false);
        solver.setGapTolerance(0.0);
        solver.setNumThreads(threads);
        solver.setLpObjectiveCutoffEnabled(cutoff);
        solver.setProbeStart(start);
        solver.load(facility.model);
        const auto result = solver.solve();
        REQUIRE(result.status == Status::Optimal);
        CHECK_THAT(result.objective, WithinAbs(facility.optimum, 1e-6));
        probes += solver.getBranchingStats().strong_branch_probes;
        kept_starts += solver.getBranchingStats().strong_branch_kept_starts;
    }
    CHECK(probes > 0);
    CHECK(kept_starts == (start == ProbeStart::Basis ? 0 : probes));
}

TEST_CASE("The LP objective cutoff repeats with threads and planned probes",
          "[mip][parallel][cutoff]") {
    const Int threads = GENERATE(2, 4);
    const bool planned = GENERATE(false, true);
    CAPTURE(threads, planned);
    Int cut_off = 0;
    for (std::uint32_t seed = 1; seed <= 4; ++seed) {
        CAPTURE(seed);
        const Facility facility(seed);
        struct Run {
            Int nodes, iterations, node_cutoffs, probe_cutoffs, closed;
            bool operator==(const Run&) const = default;
        };
        std::optional<Run> first;
        for (Int repeat = 0; repeat < 2; ++repeat) {
            MipSolver solver;
            solver.setVerbose(false);
            solver.setPresolve(false);
            solver.setGapTolerance(0.0);
            solver.setNumThreads(threads);
            solver.setParallelMode(ParallelMode::Deterministic);
            solver.setParallelStrongBranching(planned);
            solver.setLpObjectiveCutoffEnabled(true);
            solver.load(facility.model);
            const auto result = solver.solve();
            REQUIRE(result.status == Status::Optimal);
            // Loose: a point may be off an integer by the integrality tolerance.
            CHECK_THAT(result.objective, WithinAbs(facility.optimum, 1e-4));
            const auto& stats = solver.getLpStats();
            const auto& branching = solver.getBranchingStats();
            const Run run{result.nodes, result.lp_iterations, stats.node_lp_cutoffs,
                          branching.strong_branch_cutoffs, stats.probe_closed_children};
            cut_off += run.node_cutoffs + run.probe_cutoffs;
            CHECK(first.value_or(run) == run);
            first = run;
        }
    }
    CHECK(cut_off > 0);
}
