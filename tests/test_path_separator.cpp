// Cuts from rows aggregated along paths (src/cuts/path_separator.cpp), their
// mixing cuts (src/cuts/path_mixing.h) and the transforms those share bounds
// in, #761.

#include "cut_models.h"
#include "cuts/path_mixing.h"
#include "cuts/transformed_lp.h"
#include "mipx/dual_simplex.h"
#include "mipx/mip_solver.h"
#include "mipx/mip_stats.h"
#include "mipx/separators.h"
#include "mipx/variable_bounds.h"

#include <algorithm>
#include <catch2/catch_test_macros.hpp>
#include <catch2/generators/catch_generators.hpp>
#include <catch2/matchers/catch_matchers_floating_point.hpp>
#include <cmath>
#include <cstddef>
#include <random>
#include <string>
#include <utility>
#include <vector>

using namespace mipx;
using namespace mipx::cut_models;
using Catch::Matchers::WithinAbs;

namespace {

CutFamilyConfig onlyPath(bool covers = false) {
    CutFamilyConfig config;
    config.gomory = false;
    config.mir = false;
    config.cover = false;
    config.implied_bound = false;
    config.clique = false;
    config.zero_half = false;
    config.mixing = false;
    config.cmir = false;
    config.strong_cg = false;
    config.lifted_cover = false;
    config.mod_k = false;
    config.path = true;
    config.cut_generation_covers = covers;
    return config;
}

/// s + 10 y0 >= 4 and s + 10 y1 >= 8, at the LP point s = 0, y = (0.4, 0.8).
Model mixingModel() {
    Model m;
    const Index s = m.addColumn(50.0, 0.0, kInf, VarType::Continuous);
    const Index y0 = m.addColumn(1.0, 0.0, 3.0, VarType::Integer);
    const Index y1 = m.addColumn(1.0, 0.0, 3.0, VarType::Integer);
    m.addRow({{s, 1.0}, {y0, 10.0}}, 4.0, kInf);
    m.addRow({{s, 1.0}, {y1, 10.0}}, 8.0, kInf);
    m.finish();
    return m;
}

TransformedLp transformed(const DualSimplexSolver& lp, const Model& m,
                          const std::vector<Real>& primals, bool variable_bounds) {
    return {lp, m.problem, primals, variable_bounds ? &m.bounds : nullptr,
            tableau_detail::makeRowProvenance(lp, m.problem, lp.numRows(), {})};
}

}  // namespace

TEST_CASE("Path mixing: two rows give the mixing inequality", "[cuts][path]") {
    const Model m = mixingModel();
    DualSimplexSolver lp;
    lp.setVerbose(false);
    lp.load(m.problem);
    REQUIRE(lp.solve().status == Status::Optimal);
    const std::vector<Real> primals = lp.getPrimalValues();
    REQUIRE_THAT(primals[1], WithinAbs(0.4, 1e-9));
    REQUIRE_THAT(primals[2], WithinAbs(0.8, 1e-9));

    TransformedLp trans_lp = transformed(lp, m, primals, false);
    std::vector<PathRow> path(3);
    for (std::size_t k = 1; k < 3; ++k) {
        const TransformedLp::RowWeight weight{static_cast<Index>(k - 1), -1.0};
        trans_lp.aggregate({&weight, 1}, false, path[k].inds, path[k].vals, path[k].rhs);
    }
    SECTION("rows in order") {
        // s + 4 y0 + 4 y1 >= 8.
        PathRow cut;
        REQUIRE(pathMixingCut(trans_lp, std::span(path).subspan(1), cut));
        std::vector<Real> dense(3, 0.0);
        for (std::size_t p = 0; p < cut.inds.size(); ++p) {
            dense[cut.inds[p]] = cut.vals[p];
        }
        REQUIRE(dense[0] < 0.0);
        CHECK_THAT(dense[1] / dense[0], WithinAbs(4.0, 1e-6));
        CHECK_THAT(dense[2] / dense[0], WithinAbs(4.0, 1e-6));
        CHECK_THAT(cut.rhs / dense[0], WithinAbs(8.0, 1e-6));
    }
    SECTION("the right-hand sides must decrease") {
        PathRow cut;
        std::swap(path[1], path[2]);
        CHECK_FALSE(pathMixingCut(trans_lp, std::span(path).subspan(1), cut));
    }
    SECTION("one row is not enough") {
        PathRow cut;
        CHECK_FALSE(pathMixingCut(trans_lp, std::span(path).subspan(1, 1), cut));
    }
}

TEST_CASE("Path mixing: random aggregations give valid cuts", "[cuts][path]") {
    std::mt19937 rng(761);
    Draw draw{rng};
    int cuts = 0;
    int shared = 0;
    for (int trial = 0; trial < 400; ++trial) {
        const Model m = trial % 2 == 0 ? lotSizing(rng) : fixedChargeFlow(rng);
        DualSimplexSolver lp;
        lp.setVerbose(false);
        lp.load(m.problem);
        if (lp.solve().status != Status::Optimal) {
            continue;
        }
        const std::vector<Real> primals = lp.getPrimalValues();
        TransformedLp trans_lp = transformed(lp, m, primals, trial % 4 < 2);
        FeasibleSet feasible(m.problem);
        for (int walk = 0; walk < 12; ++walk) {
            // Longer and longer sums of rows.
            std::vector<TransformedLp::RowWeight> weights;
            std::vector<PathRow> path(static_cast<std::size_t>(draw(2, 4)));
            for (PathRow& row : path) {
                const Real size = draw(1, 2);
                const Real weight = draw(0, 3) == 0.0 ? size : -size;
                weights.push_back({static_cast<Index>(draw(0, m.problem.num_rows - 1)), weight});
                trans_lp.aggregate(weights, false, row.inds, row.vals, row.rhs);
            }

            // With kept bounds a column has one value at the point throughout.
            std::vector<PathRow> copy = path;
            std::vector<Real> value(
                static_cast<std::size_t>(trans_lp.numCols() + trans_lp.numRows()), -1.0);
            trans_lp.resetBounds();
            for (PathRow& row : copy) {
                std::vector<Real> upper;
                std::vector<Real> solval;
                bool ints_positive = false;
                if (!trans_lp.transform(row.inds, row.vals, row.rhs, upper, solval, ints_positive,
                                        false, true)) {
                    break;
                }
                for (std::size_t p = 0; p < row.inds.size(); ++p) {
                    Real& seen = value[row.inds[p]];
                    shared += seen >= 0.0 ? 1 : 0;
                    REQUIRE((seen < 0.0 || seen == solval[p]));
                    seen = solval[p];
                }
            }

            PathRow cut;
            if (!pathMixingCut(trans_lp, path, cut)) {
                continue;
            }
            ++cuts;
            const Real most = feasible.maxActivity(cut.inds, cut.vals);
            INFO("trial " << trial << " walk " << walk << " reaches " << most << " of " << cut.rhs);
            REQUIRE(most <= cut.rhs + 1e-6 * std::max(1.0, std::abs(cut.rhs)));
            CHECK(activityAt(cut.inds, cut.vals, primals) > cut.rhs);
        }
    }
    INFO("cuts " << cuts << ", shared columns " << shared);
    CHECK(cuts > 50);
    CHECK(shared > 500);
}

TEST_CASE("Path separator: cuts keep every feasible point", "[cuts][path]") {
    const bool covers = GENERATE(false, true);
    const bool flow = GENERATE(false, true);
    std::mt19937 rng(flow ? 7611 : 7612);
    int cuts = 0;
    int later_cuts = 0;
    int tight_cuts = 0;
    int improved = 0;
    for (int trial = 0; trial < 200; ++trial) {
        const Model m = flow ? fixedChargeFlow(rng) : lotSizing(rng);
        DualSimplexSolver lp;
        lp.setVerbose(false);
        lp.load(m.problem);
        if (lp.solve().status != Status::Optimal) {
            continue;
        }
        FeasibleSet feasible(m.problem);
        const Real first_bound = lp.getObjective();
        SeparatorManager manager;
        manager.setConfig(onlyPath(covers));
        if (trial % 4 != 0) {
            manager.setVariableBoundStore(&m.bounds);
        }
        // Later rounds aggregate the earlier rounds' cuts as well.
        for (int round = 0; round < 3; ++round) {
            CutPool pool;
            CutSeparationStats stats;
            manager.setGlobalRowCount(lp.numRows());
            const std::vector<Real> primals = lp.getPrimalValues();
            manager.separate(lp, m.problem, primals, pool, stats);
            if (pool.size() == 0) {
                break;
            }
            for (Index c = 0; c < pool.size(); ++c) {
                const Cut& cut = pool[c];
                const Real most = feasible.maxActivity(cut.indices, cut.values);
                INFO("covers " << covers << " flow " << flow << " trial " << trial << " round "
                               << round << " cut " << c << " reaches " << most << " of "
                               << cut.upper);
                REQUIRE(cut.family == CutFamily::Path);
                REQUIRE(cut.lower == -kInf);
                REQUIRE(most <= cut.upper + 1e-6 * std::max(1.0, std::abs(cut.upper)));
                REQUIRE(activityAt(cut.indices, cut.values, primals) > cut.upper);
                ++cuts;
                later_cuts += round > 0 ? 1 : 0;
                tight_cuts += most >= cut.upper - 1e-6 ? 1 : 0;
            }
            addCuts(lp, pool);
            if (lp.solve().status != Status::Optimal) {
                // The cuts are valid, so only an infeasible model gets here.
                CHECK(feasible.empty());
                break;
            }
        }
        improved += lp.getObjective() > first_bound + 1e-6 ? 1 : 0;
    }
    INFO("covers " << covers << " flow " << flow << ": " << cuts << " cuts, " << later_cuts
                   << " later, " << tight_cuts << " tight, " << improved << " bounds improved");
    CHECK(cuts > 500);
    CHECK(later_cuts > 200);
    CHECK(tight_cuts > 100);
    CHECK(improved > 100);
}

TEST_CASE("Path separator: rows a cut may not use are left out", "[cuts][path]") {
    std::mt19937 rng(7613);
    int local_free = 0;
    for (int trial = 0; trial < 40; ++trial) {
        const Model m = lotSizing(rng);
        DualSimplexSolver lp;
        lp.setVerbose(false);
        lp.load(m.problem);
        if (lp.solve().status != Status::Optimal) {
            continue;
        }
        SeparatorManager manager;
        manager.setConfig(onlyPath());
        CutPool pool;
        CutSeparationStats stats;
        local_free += manager.separate(lp, m.problem, lp.getPrimalValues(), pool, stats) > 0;

        std::vector<Index> rows;
        for (Index i = 0; i < m.problem.num_rows; ++i) {
            rows.push_back(i);
        }
        manager.setLocalRows(rows);
        CutPool local_pool;
        CHECK(manager.separate(lp, m.problem, lp.getPrimalValues(), local_pool, stats) == 0);
    }
    CHECK(local_free > 20);
}

TEST_CASE("Path separator: the pool's >= cuts are compared as <= cuts", "[cuts][path]") {
    std::mt19937 rng(7615);
    int compared = 0;
    for (int trial = 0; trial < 40; ++trial) {
        const Model m = lotSizing(rng);
        DualSimplexSolver lp;
        lp.setVerbose(false);
        lp.load(m.problem);
        if (lp.solve().status != Status::Optimal) {
            continue;
        }
        SeparatorManager manager;
        manager.setConfig(onlyPath());
        CutSeparationStats stats;
        auto separateInto = [&](CutPool& pool) {
            manager.separate(lp, m.problem, lp.getPrimalValues(), pool, stats);
        };
        CutPool found;
        separateInto(found);
        if (found.size() == 0) {
            continue;
        }
        const Cut first = found[0];
        // Whether the pool, which starts with one cut, gets the first one too.
        auto findsFirst = [&](Cut start) {
            start.efficacy = first.efficacy / 2;  // the pool takes a better parallel cut
            CutPool pool;
            REQUIRE(pool.addCut(std::move(start)));
            separateInto(pool);
            for (Index c = 1; c < pool.size(); ++c) {
                if (pool[c].indices == first.indices && pool[c].values == first.values) {
                    return true;
                }
            }
            return false;
        };

        INFO("trial " << trial);
        Cut opposite = first;
        opposite.lower = first.upper - 1e3;
        opposite.upper = kInf;
        CHECK(findsFirst(opposite));

        Cut same = first;
        for (Real& v : same.values) {
            v = -v;
        }
        same.lower = -first.upper;
        same.upper = kInf;
        CHECK_FALSE(findsFirst(same));
        ++compared;
    }
    CHECK(compared > 20);
}

TEST_CASE("MipSolver: path cuts keep the optimum", "[cuts][path]") {
    CHECK(MipSolver{}.getCutFamilyConfig().path);  // on by default since #778
    const bool covers = GENERATE(false, true);
    std::mt19937 rng(7614);
    int accepted = 0;
    for (int trial = 0; trial < 30; ++trial) {
        const Model m = trial % 2 == 0 ? lotSizing(rng) : fixedChargeFlow(rng);
        MipSolver plain;
        plain.setVerbose(false);
        plain.setCutsEnabled(false);
        plain.load(m.problem);
        const auto expected = plain.solve();

        MipSolver solver;
        solver.setVerbose(false);
        solver.setPresolve(false);
        solver.setPathCuts(true);
        solver.setCutGenerationCovers(covers);
        solver.load(m.problem);
        const auto result = solver.solve();
        INFO("covers " << covers << " trial " << trial);
        REQUIRE(result.status == expected.status);
        if (expected.status == Status::Optimal) {
            CHECK_THAT(result.objective, WithinAbs(expected.objective, 1e-5));
        }
        accepted += solver.getRootCutFamilyStats().at(CutFamily::Path).accepted;
    }
    CHECK(accepted > 10);
}
