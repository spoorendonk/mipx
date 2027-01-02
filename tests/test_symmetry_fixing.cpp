#include "mipx/lp_problem.h"
#include "mipx/mip_solver.h"
#include "mipx/mip_stats.h"
#include "mipx/symmetry_fixing.h"
#include "symmetric_models.h"

#include <algorithm>
#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>
#include <cstddef>
#include <limits>
#include <random>
#include <string>
#include <utility>
#include <vector>

using namespace mipx;
using namespace mipx::symmetric_models;

namespace {

/// The most vertices of a graph with no edge between two of them.
LpProblem stableSet(Index vertices, const std::vector<std::pair<Index, Index>>& edges) {
    std::vector<Real> lo;
    std::vector<Real> up;
    std::vector<Triplet> trips;
    for (const auto& [u, v] : edges) {
        const auto r = static_cast<Index>(lo.size());
        lo.push_back(-kInf);
        up.push_back(1.0);
        trips.push_back({r, u, 1.0});
        trips.push_back({r, v, 1.0});
    }
    return binaryModel(vertices, std::vector<Real>(static_cast<std::size_t>(vertices), -1.0),
                       std::move(lo), std::move(up), std::move(trips));
}

/// The largest binary code of length `bits` with two words at least
/// `distance` apart: one orbit of all 2^bits columns.
LpProblem code(Index bits, Index distance) {
    std::vector<std::pair<Index, Index>> edges;
    for (Index u = 0; u < (Index{1} << bits); ++u) {
        for (Index v = u + 1; v < (Index{1} << bits); ++v) {
            if (__builtin_popcount(static_cast<unsigned>(u ^ v)) < distance) {
                edges.emplace_back(u, v);
            }
        }
    }
    return stableSet(Index{1} << bits, edges);
}

/// Rows of random coefficients on a cycle of `n` columns, every rotation of
/// each row with it: the rotations are symmetries, with orbits of all columns.
LpProblem randomCirculant(std::mt19937& rng, Index n) {
    const auto pick = [&](int lo, int hi) {
        return std::uniform_int_distribution<int>(lo, hi)(rng);
    };
    std::vector<Real> lo;
    std::vector<Real> up;
    std::vector<Triplet> trips;
    const int patterns = pick(1, 3);
    for (int p = 0; p < patterns; ++p) {
        std::vector<std::pair<Index, Real>> pattern;
        Real most = 0.0;
        for (Index k = 0; k < n; ++k) {
            if (pick(0, 2) == 0) {
                const Real a = pick(0, 3) == 0 ? -1.0 : pick(1, 3);
                pattern.emplace_back(k, a);
                most += std::max(a, 0.0);
            }
        }
        const bool cover = pick(0, 1) == 0;
        const Real side = pick(0, static_cast<int>(most));
        for (Index shift = 0; shift < n; ++shift) {
            const auto r = static_cast<Index>(lo.size());
            lo.push_back(cover ? side : -kInf);
            up.push_back(cover ? kInf : side);
            for (const auto& [k, a] : pattern) {
                trips.push_back({r, (k + shift) % n, a});
            }
        }
    }
    const Real cost = pick(0, 1) == 0 ? 1.0 : -1.0;
    return binaryModel(n, std::vector<Real>(static_cast<std::size_t>(n), cost), std::move(lo),
                       std::move(up), std::move(trips));
}

/// A random circulant model with a cycle of `n` more columns, continuous or
/// general integer and some of them free, that each row's rotations rotate too.
LpProblem mixedCirculant(std::mt19937& rng, Index n) {
    const auto pick = [&](int lo, int hi) {
        return std::uniform_int_distribution<int>(lo, hi)(rng);
    };
    LpProblem lp = randomCirculant(rng, n);
    std::vector<Triplet> trips;
    for (Index i = 0; i < lp.num_rows; ++i) {
        const auto row = lp.matrix.row(i);
        for (Index k = 0; k < row.size(); ++k) {
            trips.push_back({i, row.indices[k], row.values[k]});
        }
        // The rows are the rotations of a few patterns, n of each.
        const Index pattern = i / n;
        trips.push_back({i, n + (i % n + pattern) % n, pattern % 2 == 0 ? 1.0 : -1.5});
    }
    const VarType type = pick(0, 1) == 0 ? VarType::Continuous : VarType::Integer;
    const Real lower = pick(0, 3) == 0 ? -kInf : static_cast<Real>(-pick(0, 1));
    const Real cost = static_cast<Real>(pick(-1, 2));
    const Real binary_cost = static_cast<Real>(pick(-2, 2));
    for (Index j = 0; j < n; ++j) {
        lp.obj[j] = binary_cost;
        lp.obj.push_back(cost);
        lp.col_lower.push_back(lower);
        lp.col_upper.push_back(2.0);
        lp.col_type.push_back(type);
        lp.col_names.push_back("y" + std::to_string(j));
    }
    lp.num_cols += n;
    lp.matrix = SparseMatrix(lp.num_rows, lp.num_cols, std::move(trips));
    return lp;
}

/// A solve that knows nothing of symmetry.
MipResult plainSolve(const LpProblem& lp, bool presolve = false) {
    MipSolver solver;
    solver.setVerbose(false);
    solver.setSymmetryEnabled(false);
    solver.setPresolve(presolve);
    solver.load(lp);
    return solver.solve();
}

/// Two models side by side: their symmetries move no common column.
LpProblem sideBySide(const LpProblem& a, const LpProblem& b) {
    const auto join = [](std::vector<Real> x, const std::vector<Real>& y) {
        x.insert(x.end(), y.begin(), y.end());
        return x;
    };
    std::vector<Triplet> trips;
    const auto append = [&](const LpProblem& m, Index row, Index col) {
        for (Index i = 0; i < m.num_rows; ++i) {
            const auto entries = m.matrix.row(i);
            for (Index k = 0; k < entries.size(); ++k) {
                trips.push_back({row + i, col + entries.indices[k], entries.values[k]});
            }
        }
    };
    append(a, 0, 0);
    append(b, a.num_rows, a.num_cols);
    return binaryModel(a.num_cols + b.num_cols, join(a.obj, b.obj), join(a.row_lower, b.row_lower),
                       join(a.row_upper, b.row_upper), std::move(trips));
}

/// `lp` with each row `times` times: as few points to enumerate, but a longer
/// propagation.
LpProblem repeatRows(const LpProblem& lp, Index times) {
    std::vector<Real> lo;
    std::vector<Real> up;
    std::vector<Triplet> trips;
    for (Index copy = 0; copy < times; ++copy) {
        for (Index i = 0; i < lp.num_rows; ++i) {
            const auto row = lp.matrix.row(i);
            for (Index k = 0; k < row.size(); ++k) {
                trips.push_back({static_cast<Index>(lo.size()), row.indices[k], row.values[k]});
            }
            lo.push_back(lp.row_lower[i]);
            up.push_back(lp.row_upper[i]);
        }
    }
    return binaryModel(lp.num_cols, lp.obj, std::move(lo), std::move(up), std::move(trips));
}

/// `lp` and an orbit of four columns that no point has at one. To see that, a
/// propagation lowers two integer columns by one in turn, hundreds of times.
LpProblem besideSlowColumns(LpProblem lp) {
    constexpr Real kSteps = 500.0;
    constexpr Index kSlow = 4;
    std::vector<Triplet> trips;
    for (Index i = 0; i < lp.num_rows; ++i) {
        const auto row = lp.matrix.row(i);
        for (Index k = 0; k < row.size(); ++k) {
            trips.push_back({i, row.indices[k], row.values[k]});
        }
    }
    const auto add_column = [&](Real cost, Real upper, VarType type) {
        lp.obj.push_back(cost);
        lp.col_lower.push_back(0.0);
        lp.col_upper.push_back(upper);
        lp.col_type.push_back(type);
        lp.col_names.push_back("t" + std::to_string(lp.num_cols));
        return lp.num_cols++;
    };
    const auto add_row = [&](Real upper) {
        lp.row_lower.push_back(-kInf);
        lp.row_upper.push_back(upper);
        lp.row_names.push_back("r" + std::to_string(lp.num_rows));
        return lp.num_rows++;
    };
    const Index low = add_column(0.0, kSteps, VarType::Integer);
    const Index high = add_column(0.0, kSteps, VarType::Integer);
    const Index order = add_row(0.0);  // low <= high
    trips.push_back({order, low, 1.0});
    trips.push_back({order, high, -1.0});
    for (Index k = 0; k < kSlow; ++k) {
        // At one: high <= low - 1.
        const Index slow = add_column(-1.0, 1.0, VarType::Binary);
        const Index row = add_row(kSteps - 1.0);
        trips.push_back({row, high, 1.0});
        trips.push_back({row, low, -1.0});
        trips.push_back({row, slow, kSteps});
    }
    lp.matrix = SparseMatrix(lp.num_rows, lp.num_cols, std::move(trips));
    return lp;
}

/// The least objective over the points of the box of `fixed`, on `lp`'s
/// columns shifted to a lower bound of zero as bruteForce() wants them.
Real optimumOf(const LpProblem& fixed) {
    LpProblem lp = fixed;
    // A column fixed at one becomes a row, as bruteForce() starts at zero.
    std::vector<Triplet> trips;
    for (Index i = 0; i < lp.num_rows; ++i) {
        const auto row = lp.matrix.row(i);
        for (Index k = 0; k < row.size(); ++k) {
            trips.push_back({i, row.indices[k], row.values[k]});
        }
    }
    for (Index j = 0; j < lp.num_cols; ++j) {
        if (lp.col_lower[j] != 0.0) {
            trips.push_back({lp.num_rows, j, 1.0});
            lp.row_lower.push_back(lp.col_lower[j]);
            lp.row_upper.push_back(lp.col_upper[j]);
            ++lp.num_rows;
            lp.col_lower[j] = 0.0;
        }
    }
    lp.matrix = SparseMatrix(lp.num_rows, lp.num_cols, std::move(trips));
    return bruteForce(lp);
}

/// Fix `lp` by its symmetry and check that the optimum is still there.
SymmetryFixingResult checkFixing(const LpProblem& lp, SymmetryFixingOptions options = {}) {
    LpProblem fixed = lp;
    options.min_round_share = 0.0;
    const auto result = fixBySymmetry(fixed, options);
    const Real expected = bruteForce(lp);
    if (result.infeasible) {
        CHECK(expected == std::numeric_limits<Real>::infinity());
        return result;
    }
    CHECK(optimumOf(fixed) == expected);
    CHECK(fixed.num_rows == lp.num_rows);
    Index changed = 0;
    for (Index j = 0; j < lp.num_cols; ++j) {
        CHECK(fixed.col_lower[j] >= lp.col_lower[j]);
        CHECK(fixed.col_upper[j] <= lp.col_upper[j]);
        changed += fixed.col_lower[j] == fixed.col_upper[j] && lp.col_lower[j] < lp.col_upper[j];
    }
    CHECK(changed == result.columns_fixed);
    return result;
}

std::vector<Model> modelsToFix() {
    std::vector<Model> models = symmetricModels();
    models.push_back({"code of length 4, distance 2", code(4, 2)});
    models.push_back({"code of length 4, distance 3", code(4, 3)});
    models.push_back({"cover beside a code", sideBySide(circulantCover(9, 3), code(3, 2))});
    return models;
}

}  // namespace

TEST_CASE("Symmetry fixing keeps an enumerated optimum", "[symmetry-fixing]") {
    for (const auto& model : modelsToFix()) {
        INFO(model.name);
        checkFixing(model.lp);
    }
}

TEST_CASE("Symmetry fixing keeps an enumerated optimum of random models", "[symmetry-fixing]") {
    std::mt19937 rng(1135);
    Index fixed = 0;
    for (int trial = 0; trial < 300; ++trial) {
        INFO("trial " << trial);
        const Index n = 5 + trial % 6;
        LpProblem lp = randomCirculant(rng, n);
        if (trial % 3 == 0) {
            lp = sideBySide(lp, randomCirculant(rng, 5));
        }
        fixed += checkFixing(lp).columns_fixed;
    }
    CHECK(fixed > 300);
}

TEST_CASE("Symmetry fixing keeps the optimum of random mixed-integer models", "[symmetry-fixing]") {
    std::mt19937 rng(11350);
    Index fixed_columns = 0;
    int optimal = 0;
    int other = 0;
    for (int trial = 0; trial < 200; ++trial) {
        INFO("trial " << trial);
        const LpProblem lp = mixedCirculant(rng, 4 + trial % 3);
        LpProblem fixed = lp;
        SymmetryFixingOptions options;
        options.min_round_share = 0.0;
        const auto fixing = fixBySymmetry(fixed, options);
        fixed_columns += fixing.columns_fixed;
        for (Index j = 0; j < lp.num_cols; ++j) {
            if (lp.col_type[j] == VarType::Continuous) {
                CHECK(fixed.col_lower[j] == lp.col_lower[j]);
                CHECK(fixed.col_upper[j] == lp.col_upper[j]);
            }
        }
        const MipResult expected = plainSolve(lp);
        if (fixing.infeasible) {
            CHECK(expected.status == Status::Infeasible);
            ++other;
            continue;
        }
        const MipResult result = plainSolve(fixed);
        CHECK(result.status == expected.status);
        if (expected.status == Status::Optimal) {
            CHECK(result.objective == Catch::Approx(expected.objective).margin(1e-6));
            ++optimal;
        } else {
            ++other;
        }
    }
    CHECK(fixed_columns > 100);
    CHECK(optimal > 100);
    CHECK(other > 10);
}

TEST_CASE("Symmetry fixing leaves a model with SOS sets alone", "[symmetry-fixing]") {
    // The rows let the first two columns swap, the set does not: the optimum
    // has the second and the third at one.
    LpProblem lp = binaryModel(3, {-1.0, -1.0, -2.0}, {-kInf}, {1.0}, {{0, 0, 1.0}, {0, 1, 1.0}});
    LpProblem::SosConstraint set;
    set.type = LpProblem::SosConstraint::Type::Sos1;
    set.vars = {0, 2};
    set.weights = {1.0, 2.0};
    lp.sos_constraints.push_back(set);
    const auto result = fixBySymmetry(lp);
    CHECK(result.columns_fixed == 0);
    CHECK(std::ranges::all_of(lp.col_upper, [](Real u) { return u == 1.0; }));
}

TEST_CASE("Symmetry fixing before a root restart keeps the optimum", "[symmetry-fixing]") {
    std::mt19937 rng(11351);
    int restarted = 0;
    for (int trial = 0; trial < 150; ++trial) {
        INFO("trial " << trial);
        const LpProblem lp = mixedCirculant(rng, 8 + trial % 5);
        const MipResult expected = plainSolve(lp, true);
        MipSolver solver;
        solver.setVerbose(false);
        solver.setGapTolerance(0.0);
        // Only a start heuristic's point, so that the root leaves work.
        solver.setRootHeuristicThresholds(0, 0);
        solver.setCutsEnabled(false);
        solver.setRootRestart(true);
        solver.setSymmetryFixing(true);
        solver.load(lp);
        const MipResult result = solver.solve();
        restarted += solver.getRootRestartStats().restarts > 0;
        CHECK(result.status == expected.status);
        if (expected.status == Status::Optimal) {
            CHECK(result.objective == Catch::Approx(expected.objective).margin(1e-6));
        }
    }
    CHECK(restarted > 3);
}

TEST_CASE("Symmetry fixing takes a word of a code and drops its neighbours", "[symmetry-fixing]") {
    LpProblem lp = code(4, 3);
    const auto result = fixBySymmetry(lp);
    CHECK_FALSE(result.infeasible);
    CHECK(lp.col_lower[0] == 1.0);
    // The 4 words at distance one and the 6 at distance two.
    CHECK(result.columns_fixed >= 11);
}

TEST_CASE("Symmetry fixing leaves a model without symmetry alone", "[symmetry-fixing]") {
    LpProblem lp = code(3, 2);
    for (Index j = 0; j < lp.num_cols; ++j) {
        lp.obj[j] -= static_cast<Real>(j);
    }
    const auto result = fixBySymmetry(lp);
    CHECK(result.rounds == 0);
    CHECK(result.columns_fixed == 0);
    CHECK(std::ranges::all_of(lp.col_upper, [](Real u) { return u == 1.0; }));
}

TEST_CASE("Symmetry fixing stops at its work limit", "[symmetry-fixing]") {
    LpProblem lp = code(4, 2);
    SymmetryFixingOptions options;
    options.work_limit = 1;
    CHECK(fixBySymmetry(lp, options).work_limit_reached);
    CHECK(optimumOf(lp) == bruteForce(code(4, 2)));
}

TEST_CASE("Symmetry fixing keeps an enumerated optimum at any work limit", "[symmetry-fixing]") {
    // From limits that stop in the detection to one that a round never meets.
    int stopped_with_fixings = 0;
    for (std::uint64_t limit = 64; limit < 100'000; limit *= 2) {
        for (const auto& model : modelsToFix()) {
            INFO(model.name << ", limit " << limit);
            SymmetryFixingOptions options;
            options.round_work_limit = limit;
            const auto result = checkFixing(model.lp, options);
            stopped_with_fixings += result.work_limit_reached && result.columns_fixed > 0;
        }
    }
    CHECK(stopped_with_fixings > 0);
}

TEST_CASE("Symmetry fixing keeps the optimum when a propagation is cut short",
          "[symmetry-fixing]") {
    std::vector<LpProblem> models = {besideSlowColumns(code(3, 2))};
    std::mt19937 rng(1155);
    for (int trial = 0; trial < 12; ++trial) {
        models.push_back(besideSlowColumns(randomCirculant(rng, 5 + trial % 3)));
    }
    int cut_short = 0;
    int cut_short_with_fixings = 0;
    for (std::size_t m = 0; m < models.size(); ++m) {
        const MipResult expected = plainSolve(models[m]);
        for (std::uint64_t limit = 1'000; limit < 100'000; limit += limit / 4) {
            for (const bool in_all : {false, true}) {
                INFO("model " << m << ", limit " << limit << (in_all ? " in all" : " a round"));
                SymmetryFixingOptions options;
                options.min_round_share = 0.0;
                (in_all ? options.work_limit : options.round_work_limit) = limit;
                LpProblem fixed = models[m];
                const auto fixing = fixBySymmetry(fixed, options);
                cut_short += fixing.propagations_cut_short > 0;
                if (fixing.infeasible) {
                    CHECK(expected.status == Status::Infeasible);
                    continue;
                }
                if (fixing.columns_fixed == 0) {
                    continue;
                }
                cut_short_with_fixings += fixing.propagations_cut_short > 0;
                const MipResult result = plainSolve(fixed);
                CHECK(result.status == expected.status);
                if (expected.status == Status::Optimal) {
                    CHECK(result.objective == Catch::Approx(expected.objective));
                }
            }
        }
    }
    CHECK(cut_short > 0);
    CHECK(cut_short_with_fixings > 0);
}

TEST_CASE("Symmetry fixing visits the rows of a multiple of 64 once", "[symmetry-fixing]") {
    // 192 rows and 204: a propagation that ends on its 64th row ends there.
    LpProblem even = repeatRows(code(3, 2), 16);
    LpProblem odd = repeatRows(code(3, 2), 17);
    REQUIRE(even.num_rows % 64 == 0);
    REQUIRE(odd.num_rows % 64 != 0);
    CHECK(fixBySymmetry(even).work < fixBySymmetry(odd).work);
}

TEST_CASE("Symmetry fixing leaves semi-continuous columns alone", "[symmetry-fixing]") {
    LpProblem lp = code(4, 2);
    const Index codewords = lp.num_cols;
    for (Index k = 0; k < 2; ++k) {
        lp.col_names.push_back("s" + std::to_string(k));
        lp.obj.push_back(1.0);
        lp.col_lower.push_back(0.0);
        lp.col_upper.push_back(3.0);
        lp.col_type.push_back(VarType::SemiInteger);
    }
    lp.num_cols += 2;
    lp.col_semi_lower.assign(static_cast<std::size_t>(lp.num_cols), 0.0);
    lp.col_semi_lower[codewords] = lp.col_semi_lower[codewords + 1] = 2.0;
    std::vector<Triplet> entries;
    for (Index i = 0; i < lp.num_rows; ++i) {
        const auto row = lp.matrix.row(i);
        for (Index k = 0; k < row.size(); ++k) {
            entries.push_back({i, row.indices[k], row.values[k]});
        }
    }
    // The first codeword of an orbit at one forces both to one: in their gap.
    for (Index k = 0; k < 2; ++k) {
        for (Index j = 0; j < codewords; ++j) {
            entries.push_back({lp.num_rows, j, -1.0});
        }
        entries.push_back({lp.num_rows, codewords + k, 1.0});
        lp.row_names.push_back("link" + std::to_string(k));
        lp.row_lower.push_back(0.0);
        lp.row_upper.push_back(kInf);
        ++lp.num_rows;
    }
    lp.matrix = SparseMatrix(lp.num_rows, lp.num_cols, std::move(entries));
    const auto result = fixBySymmetry(lp);
    CHECK_FALSE(result.infeasible);
    for (Index j = codewords; j < lp.num_cols; ++j) {
        CHECK(lp.col_lower[j] == 0.0);
        CHECK(lp.col_upper[j] == 3.0);
    }
}

TEST_CASE("Symmetry fixing: solves match the enumerated optimum", "[symmetry-fixing]") {
    for (const auto& model : modelsToFix()) {
        const Real expected = bruteForce(model.lp);
        for (const auto& settings : treeSettings()) {
            for (const std::string handling : {"default", "orbital", "orbitopal", "none"}) {
                INFO(model.name << ", " << settings.name << ", " << handling);
                MipSolver solver;
                solver.setVerbose(false);
                solver.setPresolve(settings.presolve);
                solver.setCutsEnabled(settings.presolve);
                solver.setNumThreads(settings.threads);
                if (settings.conflict_options) {
                    solver.setConflictRestartThreshold(1);
                    solver.setRestartControls(1 << 20, 2);
                    solver.setBoundConflictLearningEnabled(true);
                }
                solver.setParallelConflicts(settings.shared_conflicts);
                solver.setSymmetryEnabled(handling != "none");
                solver.setOrbitalFixing(handling == "orbital");
                solver.setOrbitopalFixing(handling == "orbitopal");
                solver.setSymmetryFixing(true);
                solver.load(model.lp);
                const MipResult result = solver.solve();
                if (expected == std::numeric_limits<Real>::infinity()) {
                    CHECK(result.status == Status::Infeasible);
                    continue;
                }
                REQUIRE(result.status == Status::Optimal);
                CHECK(result.objective == Catch::Approx(expected));
                CHECK(result.solution.size() == static_cast<std::size_t>(model.lp.num_cols));
            }
        }
    }
}
