// Variable bounds read from single rows for the root's separators (#910).

#include "cut_models.h"
#include "mipx/deadline.h"
#include "mipx/dual_simplex.h"
#include "mipx/mip_solver.h"
#include "mipx/mip_stats.h"
#include "mipx/separators.h"
#include "mipx/variable_bounds.h"

#include <algorithm>
#include <catch2/catch_test_macros.hpp>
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

VariableBoundStore boundsFromRows(const LpProblem& problem) {
    VariableBoundStore store;
    store.init(problem.num_cols);
    store.addFromRows(problem);
    return store;
}

/// A column x in [lower, upper] and a binary y under one row a x + b y.
Model oneRow(VarType type, Real x_lower, Real x_upper, Real a, Real b, Real lower, Real upper) {
    Model m;
    const Index x = m.addColumn(1.0, x_lower, x_upper, type);
    const Index y = m.addColumn(1.0, 0.0, 1.0, VarType::Binary);
    m.addRow({{x, a}, {y, b}}, lower, upper);
    m.finish();
    return m;
}

/// The store holds just x <= coeff y + constant for x, the first column.
void checkUpper(const VariableBoundStore& store, Real coeff, Real constant) {
    REQUIRE(store.vubs(0).size() == 1);
    CHECK(store.vubs(0)[0].binary_var == 1);
    CHECK_THAT(store.vubs(0)[0].coeff, WithinAbs(coeff, 1e-9));
    CHECK_THAT(store.vubs(0)[0].constant, WithinAbs(constant, 1e-9));
}

void checkLower(const VariableBoundStore& store, Real coeff, Real constant) {
    REQUIRE(store.vlbs(0).size() == 1);
    CHECK(store.vlbs(0)[0].binary_var == 1);
    CHECK_THAT(store.vlbs(0)[0].coeff, WithinAbs(coeff, 1e-9));
    CHECK_THAT(store.vlbs(0)[0].constant, WithinAbs(constant, 1e-9));
}

/// Binaries, an integer and continuous columns, some without an upper bound,
/// under random inequalities, ranges and equations of both signs.
Model randomMixedModel(std::mt19937& rng) {
    Draw draw{rng};
    Model m;
    for (int j = 0; j < 4; ++j) {
        m.addColumn(draw(-5, 5), 0.0, 1.0, VarType::Binary);
    }
    m.addColumn(draw(-3, 3), -1.0, 2.0, VarType::Integer);
    for (int j = 0; j < 3; ++j) {
        const Real lower = draw(-3, 1);
        const Real upper = draw(0, 2) == 0.0 ? kInf : lower + draw(2, 8);
        m.addColumn(draw(0, 4), lower, upper, VarType::Continuous);
    }
    for (int i = 0; i < 6; ++i) {
        std::vector<std::pair<Index, Real>> terms;
        for (Index j = 0; j < m.problem.num_cols; ++j) {
            if (draw(0, 9) < 4) {
                terms.emplace_back(j, draw(0, 1) == 0.0 ? -draw(1, 4) : draw(1, 4));
            }
        }
        if (terms.size() < 2) {
            continue;
        }
        const Real side = draw(-2, 5);
        switch (static_cast<int>(draw(0, 3))) {
            case 0:
                m.addRow(terms, side, kInf);
                break;
            case 1:
                m.addRow(terms, side - draw(0, 4), side);
                break;
            default:
                m.addRow(terms, -kInf, side);
                break;
        }
    }
    m.finish();
    return m;
}

/// The arcs into a node of demand 7 with one arc open, where presolve has
/// substituted out the last arc's binary: x_k + 384 sum(y) <= 384. At the LP
/// point arc 0 is open without flow, x_k = 7 - 0.1 * kOthers, and every other
/// arc carries 0.1 at its variable bound.
struct InDegreeModel {
    static constexpr int kOthers = 6;
    Model m;
    Index flow = -1;
    Index open = -1;

    InDegreeModel() {
        std::vector<std::pair<Index, Real>> balance;
        std::vector<std::pair<Index, Real>> degree;
        const Index last = m.addColumn(0.0, 0.0, 384.0, VarType::Continuous);
        balance.emplace_back(last, 1.0);
        degree.emplace_back(last, 1.0);
        for (int j = 0; j <= kOthers; ++j) {
            const Index x = m.addColumn(j == 0 ? 5.0 : 1.0, 0.0, 384.0, VarType::Continuous);
            const Index y = m.addColumn(j == 0 ? -1.0 : 1.0, 0.0, 1.0, VarType::Binary);
            balance.emplace_back(x, 1.0);
            degree.emplace_back(y, 384.0);
            m.addRow({{x, 1.0}, {y, -384.0}}, -kInf, 0.0);
            if (j == 0) {
                flow = x;
                open = y;
            } else {
                const Index w = m.addColumn(50.0, 0.0, kInf, VarType::Continuous);
                m.addRow({{x, 1.0}, {w, 1.0}}, 0.1, kInf);
            }
        }
        m.addRow(balance, 7.0, 7.0);
        m.addRow(degree, -kInf, 384.0);
        m.finish();
    }
};

}  // namespace

TEST_CASE("Row variable bounds: one row, each sign and side", "[variable_bounds][cuts]") {
    const auto continuous = VarType::Continuous;
    SECTION("x - 4 y <= 0") {
        const auto store = boundsFromRows(oneRow(continuous, 0, 10, 1, -4, -kInf, 0).problem);
        checkUpper(store, 4.0, 0.0);
        CHECK(store.numVUBs() == 1);
        CHECK(store.numVLBs() == 0);
    }
    SECTION("2 x + 8 y <= 18, shifted by a lower bound") {
        const auto store = boundsFromRows(oneRow(continuous, 1, 10, 2, 8, -kInf, 18).problem);
        checkUpper(store, -4.0, 9.0);
        CHECK(store.numVLBs() == 0);
    }
    SECTION("x - 4 y >= 1") {
        const auto store = boundsFromRows(oneRow(continuous, 0, 10, 1, -4, 1, kInf).problem);
        checkLower(store, 4.0, 1.0);
        CHECK(store.numVUBs() == 0);
        CHECK(store.numVLBs() == 1);
    }
    SECTION("x + 4 y >= 4") {
        const auto store = boundsFromRows(oneRow(continuous, 0, 10, 1, 4, 4, kInf).problem);
        checkLower(store, -4.0, 4.0);
    }
    SECTION("-x + 4 y <= 0 is a lower bound") {
        checkLower(boundsFromRows(oneRow(continuous, 0, 10, -1, 4, -kInf, 0).problem), 4.0, 0.0);
    }
    SECTION("an equation gives both") {
        const auto store = boundsFromRows(oneRow(continuous, 0, 10, 1, -4, 0, 0).problem);
        checkUpper(store, 4.0, 0.0);
        checkLower(store, 4.0, 0.0);
    }
    SECTION("a bound looser than the row's counts as the row's") {
        checkUpper(boundsFromRows(oneRow(continuous, 0, 100, 1, 4, -kInf, 9).problem), -4.0, 9.0);
    }
    SECTION("a bound tighter than the row's stays") {
        checkUpper(boundsFromRows(oneRow(continuous, 0, 7, 1, 4, -kInf, 9).problem), -2.0, 7.0);
    }
    SECTION("a row that never beats the column's bound gives none") {
        const auto store = boundsFromRows(oneRow(continuous, 0, 5, 1, 4, -kInf, 9).problem);
        CHECK(store.numVUBs() == 0);
        CHECK(store.numVLBs() == 0);
    }
    SECTION("a fixed column gets none") {
        CHECK(boundsFromRows(oneRow(continuous, 3, 3, 1, 4, -kInf, 5).problem).numVUBs() == 0);
    }
}

TEST_CASE("Row variable bounds: infinite column bounds", "[variable_bounds][cuts]") {
    // Only the bound that minimises the activity must be finite.
    const auto continuous = VarType::Continuous;
    checkUpper(boundsFromRows(oneRow(continuous, 0, kInf, 1, -4, -kInf, 0).problem), 4.0, 0.0);
    checkLower(boundsFromRows(oneRow(continuous, -kInf, 10, 1, -4, 1, kInf).problem), 4.0, 1.0);
    CHECK(boundsFromRows(oneRow(continuous, 0, kInf, 1, -4, 1, kInf).problem).numVLBs() == 0);
    CHECK(boundsFromRows(oneRow(continuous, -kInf, 10, 1, -4, -kInf, 0).problem).numVUBs() == 0);
}

TEST_CASE("Row variable bounds: integer columns are rounded", "[variable_bounds][cuts]") {
    // 2 x <= 5 y, so x <= 2 y.
    checkUpper(boundsFromRows(oneRow(VarType::Integer, 0, 10, 2, -5, -kInf, 0).problem), 2.0, 0.0);
    // x = 4 is feasible; x - 0.5 may not be rounded.
    checkUpper(boundsFromRows(oneRow(VarType::Integer, 0.5, 10, 1, -4, -kInf, 0).problem), 4.0,
               0.0);
    // Binaries get no bounds of their own.
    CHECK(boundsFromRows(oneRow(VarType::Binary, 0, 1, 1, 1, -kInf, 1).problem).numVUBs() == 0);
}

TEST_CASE("Row variable bounds: rows with semicontinuous columns are left out",
          "[variable_bounds][cuts]") {
    CHECK(
        boundsFromRows(oneRow(VarType::SemiContinuous, 2, 10, 1, -4, -kInf, 0).problem).numVUBs() ==
        0);
    CHECK(boundsFromRows(oneRow(VarType::SemiInteger, 2, 10, 1, -4, -kInf, 0).problem).numVUBs() ==
          0);
}

TEST_CASE("Row variable bounds: a tiny coefficient still counts", "[variable_bounds][cuts]") {
    // x + 1e-10 z - 4 y <= 0 with z down to -1e11 lets x reach 10 + 4 y.
    Model m;
    const Index x = m.addColumn(1.0, 0.0, 20.0, VarType::Continuous);
    const Index y = m.addColumn(1.0, 0.0, 1.0, VarType::Binary);
    const Index z = m.addColumn(1.0, -1e11, 0.0, VarType::Continuous);
    m.addRow({{x, 1.0}, {y, -4.0}, {z, 1e-10}}, -kInf, 0.0);
    m.finish();
    const auto store = boundsFromRows(m.problem);
    checkUpper(store, 4.0, 10.0);
    CHECK(store.vubs(z).empty());
}

TEST_CASE("Row variable bounds: the tighter bound of a pair stays", "[variable_bounds][cuts]") {
    Model m;
    const Index x = m.addColumn(1.0, 0.0, 9.0, VarType::Continuous);
    const Index y = m.addColumn(1.0, 0.0, 1.0, VarType::Binary);
    const Index y2 = m.addColumn(1.0, 0.0, 1.0, VarType::Binary);
    m.addRow({{x, 1.0}, {y, 2.0}}, -kInf, 9.0);
    m.addRow({{x, 1.0}, {y, 6.0}}, -kInf, 9.0);
    m.addRow({{x, 1.0}, {y, 3.0}}, -kInf, 9.0);
    m.finish();

    SECTION("of several rows") {
        const auto store = boundsFromRows(m.problem);
        checkUpper(store, -6.0, 9.0);
        CHECK(store.vubs(x)[0].source_row == 1);
        CHECK(store.numVUBs() == 1);
    }
    SECTION("over a looser one of probing, beside one by another binary") {
        VariableBoundStore store;
        store.init(m.problem.num_cols);
        store.addVUB(x, y, -1.0, 9.0);
        store.addVUB(x, y2, -5.0, 9.0);
        store.addFromRows(m.problem);
        REQUIRE(store.vubs(x).size() == 2);
        CHECK(store.numVUBs() == 2);
        for (const auto& bound : store.vubs(x)) {
            CHECK(bound.coeff + bound.constant == (bound.binary_var == y ? 3.0 : 4.0));
        }
        CHECK(store.vubs(x)[0].binary_var != store.vubs(x)[1].binary_var);
    }
    SECTION("but not over a tighter one of probing") {
        VariableBoundStore store;
        store.init(m.problem.num_cols);
        store.addVUB(x, y, -8.0, 9.0);
        store.addFromRows(m.problem);
        checkUpper(store, -8.0, 9.0);
        CHECK(store.vubs(x)[0].source_row == -1);
        CHECK(store.numVUBs() == 1);
    }
}

TEST_CASE("Row variable bounds: a long slack row costs its entries only",
          "[variable_bounds][cuts]") {
    // Binary 0 alone bounds the columns; a smaller coefficient ends the scan.
    constexpr Index kEach = 500;
    Model m;
    std::vector<std::pair<Index, Real>> terms;
    for (Index j = 0; j < kEach; ++j) {
        terms.emplace_back(m.addColumn(1.0, 0.0, 1.0, VarType::Binary), j == 0 ? 10.0 : 1.0);
    }
    for (Index j = 0; j < kEach; ++j) {
        terms.emplace_back(m.addColumn(1.0, 0.0, 2.0, VarType::Continuous), 1.0);
    }
    m.addRow(terms, -kInf, 11.0);
    m.finish();
    VariableBoundStore store;
    store.init(m.problem.num_cols);
    CHECK(store.addFromRows(m.problem) < 10 * kEach);
    CHECK(store.numVUBs() == kEach);
    REQUIRE(store.vubs(kEach).size() == 1);
    CHECK(store.vubs(kEach)[0].binary_var == 0);
    CHECK(store.vubs(kEach)[0].coeff + store.vubs(kEach)[0].constant == 1.0);

    VariableBoundStore late;
    late.init(m.problem.num_cols);
    CHECK(late.addFromRows(m.problem, Deadline::after(0.0)) == 0);
    CHECK(late.numVUBs() == 0);
}

TEST_CASE("Row variable bounds: every feasible point satisfies them", "[variable_bounds][cuts]") {
    std::mt19937 rng(910);
    int uppers = 0;
    int lowers = 0;
    int tight = 0;
    for (int trial = 0; trial < 80; ++trial) {
        const Model m = randomMixedModel(rng);
        FeasibleSet feasible(m.problem);
        if (feasible.empty()) {
            continue;
        }
        const auto store = boundsFromRows(m.problem);
        const auto check = [&](Index j, Index y, Real sign, Real coeff, Real constant) {
            const Real most = feasible.maxActivity({j, y}, {sign, -sign * coeff});
            INFO("trial " << trial << " column " << j << " binary " << y << " sign " << sign);
            CHECK(most <= sign * constant + 1e-6);
            tight += most >= sign * constant - 1e-6 ? 1 : 0;
        };
        for (Index j = 0; j < m.problem.num_cols; ++j) {
            for (const auto& b : store.vubs(j)) {
                check(j, b.binary_var, 1.0, b.coeff, b.constant);
                ++uppers;
            }
            for (const auto& b : store.vlbs(j)) {
                check(j, b.binary_var, -1.0, b.coeff, b.constant);
                ++lowers;
            }
        }
    }
    INFO(uppers << " upper, " << lowers << " lower, " << tight << " tight");
    CHECK(uppers > 50);
    CHECK(lowers > 50);
    CHECK(tight > 20);
}

TEST_CASE("Row variable bounds: the path separator finds the short cut of an in-degree row",
          "[variable_bounds][cuts][path]") {
    const InDegreeModel model;
    const LpProblem& problem = model.m.problem;
    DualSimplexSolver lp;
    lp.setVerbose(false);
    lp.load(problem);
    REQUIRE(lp.solve().status == Status::Optimal);
    const auto primals = lp.getPrimalValues();
    REQUIRE_THAT(primals[model.flow], WithinAbs(0.0, 1e-9));
    REQUIRE(primals[model.open] > 0.9);

    // Whether 7 y <= x is among the path cuts.
    const auto store = boundsFromRows(problem);
    FeasibleSet feasible(problem);
    const auto separate = [&](const VariableBoundStore* bounds) {
        SeparatorManager manager;
        CutFamilyConfig config;
        config.gomory = config.mir = config.cover = config.implied_bound = false;
        config.clique = config.zero_half = config.mixing = config.cmir = false;
        config.strong_cg = config.lifted_cover = config.mod_k = false;
        config.path = true;
        manager.setConfig(config);
        manager.setVariableBoundStore(bounds);
        CutPool pool;
        CutSeparationStats stats;
        manager.separate(lp, problem, primals, pool, stats);
        REQUIRE(pool.size() > 0);
        bool found = false;
        for (Index c = 0; c < pool.size(); ++c) {
            const Cut& cut = pool[c];
            CHECK(feasible.maxActivity(cut.indices, cut.values) <= cut.upper + 1e-6);
            if (cut.indices == std::vector<Index>{model.flow, model.open}) {
                found |= std::abs(cut.values[1] + 7.0 * cut.values[0]) < 1e-6 * cut.values[1] &&
                         std::abs(cut.upper) < 1e-6;
            }
        }
        return found;
    };
    CHECK(separate(&store));
    CHECK_FALSE(separate(nullptr));
}

TEST_CASE("MipSolver: row variable bounds keep the optimum", "[variable_bounds][cuts]") {
    CHECK(MipSolver{}.getRowVariableBounds());  // on by default since #874
    std::mt19937 rng(9101);
    int solved = 0;
    Int accepted_off = 0;
    Int accepted_on = 0;
    for (int trial = 0; trial < 45; ++trial) {
        const Model m = trial % 3 == 0   ? lotSizing(rng)
                        : trial % 3 == 1 ? fixedChargeFlow(rng)
                                         : randomMixedModel(rng);
        MipSolver plain;
        plain.setVerbose(false);
        plain.setCutsEnabled(false);
        plain.load(m.problem);
        const auto expected = plain.solve();
        for (const bool enabled : {false, true}) {
            MipSolver solver;
            solver.setVerbose(false);
            solver.setPresolve(false);
            solver.setRowVariableBounds(enabled);
            solver.load(m.problem);
            const auto result = solver.solve();
            INFO("trial " << trial << " enabled " << enabled);
            REQUIRE(result.status == expected.status);
            if (expected.status == Status::Optimal) {
                CHECK_THAT(result.objective, WithinAbs(expected.objective, 1e-5));
                ++solved;
            }
            (enabled ? accepted_on : accepted_off) +=
                solver.getRootCutFamilyStats().at(CutFamily::Path).accepted;
        }
    }
    CHECK(solved > 40);
    CHECK(accepted_on > 10);
    // The bounds reach the path separator.
    CHECK(accepted_on != accepted_off);
}
