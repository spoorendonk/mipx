// Cuts from rows aggregated by the basis inverse
// (src/cuts/tableau_separator.cpp), #882.

#include "cut_models.h"
#include "mipx/dual_simplex.h"
#include "mipx/mip_solver.h"
#include "mipx/mip_stats.h"
#include "mipx/separators.h"

#include <algorithm>
#include <catch2/catch_test_macros.hpp>
#include <catch2/generators/catch_generators.hpp>
#include <catch2/matchers/catch_matchers_floating_point.hpp>
#include <cmath>
#include <cstddef>
#include <random>
#include <utility>
#include <vector>

using namespace mipx;
using namespace mipx::cut_models;
using Catch::Matchers::WithinAbs;

namespace {

CutFamilyConfig onlyTableau() {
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
    config.path = false;
    config.tableau = true;
    return config;
}

/// Covering rows with mixed coefficients over binaries, some of them tied
/// together by rows of 1 and -1, as in neos-860300.
Model covering(std::mt19937& rng) {
    Draw draw{rng};
    Model m;
    constexpr int kColumns = 9;
    for (int j = 0; j < kColumns; ++j) {
        m.addColumn(draw(3, 12), 0.0, 1.0, VarType::Binary);
    }
    for (int i = 0; i < 4; ++i) {
        std::vector<std::pair<Index, Real>> row;
        Real sum = 0.0;
        for (Index j = 0; j < kColumns; ++j) {
            if (draw(0, 2) != 0.0) {
                row.emplace_back(j, draw(2, 15));
                sum += row.back().second;
            }
        }
        m.addRow(row, std::floor(0.55 * sum), kInf);
    }
    for (int i = 0; i < 2; ++i) {
        const auto j = static_cast<Index>(draw(0, kColumns - 3));
        m.addRow({{j, 1.0}, {j + 1, 1.0}, {j + 2, -1.0}}, 0.0, kInf);
    }
    m.finish();
    return m;
}

Model drawModel(int kind, std::mt19937& rng) {
    return kind == 0 ? covering(rng) : kind == 1 ? lotSizing(rng) : fixedChargeFlow(rng);
}

}  // namespace

TEST_CASE("DualSimplex: a basis inverse row cancels the other basic variables", "[cuts][tableau]") {
    std::mt19937 rng(8821);
    int checked = 0;
    int scaled = 0;
    for (int trial = 0; trial < 60; ++trial) {
        Model m = drawModel(trial % 3, rng);
        // Coefficients far apart, so that the LP is scaled.
        for (Triplet& t : m.entries) {
            t.val *= t.row % 2 == 0 ? 1000.0 : 1.0;
        }
        for (Index i = 0; i < m.problem.num_rows; i += 2) {
            m.problem.row_lower[i] *= 1000.0;
            m.problem.row_upper[i] *= 1000.0;
        }
        m.finish();
        DualSimplexSolver lp;
        lp.setVerbose(false);
        lp.load(m.problem);
        if (lp.solve().status != Status::Optimal) {
            continue;
        }
        scaled += lp.isScaled() ? 1 : 0;
        const Index num_cols = m.problem.num_cols;
        const Index num_vars = num_cols + m.problem.num_rows;
        std::vector<Index> rows;
        std::vector<Real> weights;
        for (Index k = 0; k < num_vars; ++k) {
            const Index pos = lp.basisPosition(k);
            if (pos < 0) {
                continue;
            }
            lp.getBasisInverseRow(pos, rows, weights);
            REQUIRE(rows.size() == weights.size());
            CHECK(std::ranges::is_sorted(rows));
            // sum_i w_i (a_i x - s_i), over the columns and the slacks.
            std::vector<Real> sum(static_cast<std::size_t>(num_vars), 0.0);
            for (std::size_t p = 0; p < rows.size(); ++p) {
                sum[num_cols + rows[p]] -= weights[p];
                for (const Triplet& t : m.entries) {
                    if (t.row == rows[p]) {
                        sum[t.col] += weights[p] * t.val;
                    }
                }
            }
            for (Index other = 0; other < num_vars; ++other) {
                if (lp.basisPosition(other) >= 0) {
                    INFO("trial " << trial << " basic " << k << " other " << other);
                    CHECK_THAT(sum[other], WithinAbs(other == k ? 1.0 : 0.0, 1e-7));
                }
            }
            ++checked;
        }
    }
    CHECK(checked > 200);
    CHECK(scaled > 20);
}

TEST_CASE("Tableau separator: cuts keep every feasible point", "[cuts][tableau]") {
    const int kind = GENERATE(0, 1, 2);
    std::mt19937 rng(static_cast<unsigned>(8822 + kind));
    int cuts = 0;
    int later_cuts = 0;
    int tight_cuts = 0;
    int improved = 0;
    for (int trial = 0; trial < 150; ++trial) {
        const Model m = drawModel(kind, rng);
        DualSimplexSolver lp;
        lp.setVerbose(false);
        lp.load(m.problem);
        if (lp.solve().status != Status::Optimal) {
            continue;
        }
        FeasibleSet feasible(m.problem);
        const Real first_bound = lp.getObjective();
        SeparatorManager manager;
        manager.setConfig(onlyTableau());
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
                INFO("kind " << kind << " trial " << trial << " round " << round << " cut " << c
                             << " reaches " << most << " of " << cut.upper);
                REQUIRE(cut.family == CutFamily::Tableau);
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
    INFO("kind " << kind << ": " << cuts << " cuts, " << later_cuts << " later, " << tight_cuts
                 << " tight, " << improved << " bounds improved");
    CHECK(cuts > 100);
    CHECK(later_cuts > 30);
    CHECK(tight_cuts > 30);
    CHECK(improved > 30);
}

TEST_CASE("Tableau separator: rows a cut may not use are left out", "[cuts][tableau]") {
    std::mt19937 rng(8826);
    int local_free = 0;
    for (int trial = 0; trial < 40; ++trial) {
        const Model m = covering(rng);
        DualSimplexSolver lp;
        lp.setVerbose(false);
        lp.load(m.problem);
        if (lp.solve().status != Status::Optimal) {
            continue;
        }
        SeparatorManager manager;
        manager.setConfig(onlyTableau());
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
    CHECK(local_free > 10);
}

TEST_CASE("MipSolver: tableau cuts keep the optimum", "[cuts][tableau]") {
    std::mt19937 rng(8827);
    int accepted = 0;
    for (int trial = 0; trial < 45; ++trial) {
        const Model m = drawModel(trial % 3, rng);
        MipSolver plain;
        plain.setVerbose(false);
        plain.setCutsEnabled(false);
        plain.load(m.problem);
        const auto expected = plain.solve();

        MipSolver solver;
        solver.setVerbose(false);
        solver.setPresolve(false);
        solver.setTableauCuts(true);
        solver.load(m.problem);
        const auto result = solver.solve();
        INFO("trial " << trial);
        REQUIRE(result.status == expected.status);
        if (expected.status == Status::Optimal) {
            CHECK_THAT(result.objective, WithinAbs(expected.objective, 1e-5));
        }
        accepted += solver.getRootCutFamilyStats().at(CutFamily::Tableau).accepted;
    }
    CHECK(accepted > 10);
}
