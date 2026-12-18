// The clique search over a whole clique table and the probing that fills it
// (HiGHS's separateCliques, #903).

#include "cut_models.h"
#include "mipx/dual_simplex.h"
#include "mipx/mip_solver.h"
#include "mipx/separators.h"
#include "presolve/presolve_clique_table.h"

#include <algorithm>
#include <catch2/catch_test_macros.hpp>
#include <catch2/generators/catch_generators.hpp>
#include <catch2/generators/catch_generators_range.hpp>
#include <catch2/matchers/catch_matchers_floating_point.hpp>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <random>
#include <utility>
#include <vector>

using namespace mipx;
using namespace mipx::cut_models;
using Catch::Matchers::WithinAbs;
using CV = PresolveCliqueTable::CliqueVar;

namespace {

/// Free binaries: adding a clique fixes nothing in these tests.
class FreeDomain final : public CliqueDomain {
public:
    [[nodiscard]] Real lower(Index /*col*/) const override { return 0.0; }
    [[nodiscard]] Real upper(Index /*col*/) const override { return 1.0; }
    void changeLower(Index /*col*/, Real /*value*/) override { FAIL("bound change"); }
    void changeUpper(Index /*col*/, Real /*value*/) override { FAIL("bound change"); }
    void fixCol(Index /*col*/, Real /*value*/) override { FAIL("bound change"); }
    [[nodiscard]] bool infeasible() const override { return false; }
    void markInfeasible() override { FAIL("infeasible"); }
    void propagate(std::vector<Index>& /*changed*/) override {}
};

Real weight(CV v, const std::vector<Real>& sol) {
    return v.val != 0 ? sol[static_cast<std::size_t>(v.col)]
                      : 1.0 - sol[static_cast<std::size_t>(v.col)];
}

CutFamilyConfig cliqueConfig(bool search) {
    CutFamilyConfig config;
    config.gomory = config.mir = config.cover = config.implied_bound = false;
    config.zero_half = config.mixing = config.cmir = config.strong_cg = false;
    config.lifted_cover = config.mod_k = false;
    config.clique_search = search;
    return config;
}

/// Binaries x_0..x_{n-1} that exclude each other pairwise, each pair through
/// a continuous z of its own: x_i <= z and x_j + z <= 1. No row holds a
/// conflict, and x = z = 1/2 is feasible for the LP.
Model pairsThroughContinuous(Index n) {
    Model m;
    for (Index j = 0; j < n; ++j) {
        m.addColumn(-1.0, 0.0, 1.0, VarType::Binary);
    }
    for (Index i = 0; i < n; ++i) {
        for (Index j = i + 1; j < n; ++j) {
            const Index z = m.addColumn(0.0, 0.0, 1.0, VarType::Continuous);
            m.addRow({{i, 1.0}, {z, -1.0}}, -kInf, 0.0);
            m.addRow({{j, 1.0}, {z, 1.0}}, -kInf, 1.0);
        }
    }
    m.finish();
    return m;
}

/// Binaries and two integers in [0, 2] under random rows of small
/// coefficients of both signs.
Model randomIntegerModel(std::mt19937& rng) {
    Draw draw{rng};
    Model m;
    constexpr Index kBinaries = 9;
    for (Index j = 0; j < kBinaries; ++j) {
        m.addColumn(-draw(1, 9), 0.0, 1.0, VarType::Binary);
    }
    for (Index j = 0; j < 2; ++j) {
        m.addColumn(draw(-3, 3), 0.0, 2.0, VarType::Integer);
    }
    const auto rows = static_cast<Index>(draw(8, 14));
    for (Index i = 0; i < rows; ++i) {
        std::vector<std::pair<Index, Real>> terms;
        Real positive = 0.0;
        for (Index j = 0; j < m.problem.num_cols; ++j) {
            if (draw(0, 9) < 3) {
                const Real coef = draw(0, 3) == 0 ? -draw(1, 3) : draw(1, 3);
                positive += std::max(coef, 0.0);
                terms.emplace_back(j, coef);
            }
        }
        if (terms.size() >= 2) {
            m.addRow(terms, -kInf, std::floor(positive / 2.0));
        }
    }
    m.finish();
    return m;
}

/// Every integer point of the problem that satisfies its rows.
std::vector<std::vector<Real>> integerPoints(const LpProblem& problem) {
    std::vector<std::vector<Real>> points;
    std::vector<Real> point = problem.col_lower;
    while (true) {
        bool feasible = true;
        for (Index i = 0; i < problem.num_rows && feasible; ++i) {
            const auto row = problem.matrix.row(i);
            Real activity = 0.0;
            for (Index p = 0; p < row.size(); ++p) {
                activity += row.values[p] * point[static_cast<std::size_t>(row.indices[p])];
            }
            feasible = activity <= problem.row_upper[i] + 1e-9;
        }
        if (feasible) {
            points.push_back(point);
        }
        std::size_t j = 0;
        while (j < point.size() && point[j] >= problem.col_upper[j]) {
            point[j] = problem.col_lower[j];
            ++j;
        }
        if (j == point.size()) {
            return points;
        }
        point[j] += 1.0;
    }
}

}  // namespace

TEST_CASE("Clique search: finds the heaviest cliques of random graphs", "[cuts][clique]") {
    const auto seed = GENERATE(Catch::Generators::range(0U, 60U));
    INFO("seed " << seed);
    std::mt19937 rng(seed);
    Draw draw{rng};
    constexpr Index kCols = 11;

    // One literal per column, so that no two edges imply a fixing.
    std::vector<CV> literals;
    std::vector<Index> cols;
    std::vector<Real> sol;
    for (Index j = 0; j < kCols; ++j) {
        literals.push_back({j, static_cast<Index>(draw(0, 1))});
        cols.push_back(j);
        sol.push_back(draw(0, 4) / 4.0);
    }
    PresolveCliqueTable table(kCols);
    FreeDomain domain;
    std::vector<std::uint32_t> adjacent(kCols, 0);
    for (Index i = 0; i < kCols; ++i) {
        for (Index j = i + 1; j < kCols; ++j) {
            if (draw(0, 9) < 6) {
                table.addClique(domain, {literals[i], literals[j]});
                adjacent[i] |= 1U << j;
                adjacent[j] |= 1U << i;
            }
        }
    }

    Real heaviest = 0.0;
    for (std::uint32_t set = 1; set < (1U << kCols); ++set) {
        Real w = 0.0;
        bool clique = true;
        for (Index j = 0; j < kCols && clique; ++j) {
            if ((set >> j & 1U) != 0) {
                clique = (set & ~adjacent[j]) == (1U << j);
                w += weight(literals[j], sol);
            }
        }
        if (clique) {
            heaviest = std::max(heaviest, w);
        }
    }

    std::int64_t queries = 0;
    const auto cliques = table.separateCliques(domain, sol, cols, 1e-6, 1000000, queries);
    CHECK(queries > 0);
    CHECK(cliques.empty() == (heaviest < 1.05));
    for (const auto& clique : cliques) {
        Real w = 0.0;
        std::uint32_t common = (1U << kCols) - 1;
        std::uint32_t members = 0;
        for (const CV v : clique) {
            CHECK(v == literals[static_cast<std::size_t>(v.col)]);
            w += weight(v, sol);
            common &= adjacent[static_cast<std::size_t>(v.col)] | (1U << v.col);
            members |= 1U << v.col;
        }
        CHECK_THAT(w, WithinAbs(heaviest, 1e-9));
        // A clique, and one that no literal extends, those of value zero
        // included.
        CHECK(common == members);
    }
}

TEST_CASE("Clique search: stops at its query limit", "[cuts][clique]") {
    constexpr Index kCols = 12;
    PresolveCliqueTable table(kCols);
    FreeDomain domain;
    std::vector<Index> cols;
    for (Index i = 0; i < kCols; ++i) {
        cols.push_back(i);
        for (Index j = i + 1; j < kCols; ++j) {
            table.addClique(domain, {CV{i, 1}, CV{j, 1}});
        }
    }
    const std::vector<Real> sol(kCols, 0.5);
    std::int64_t queries = 0;
    CHECK(table.separateCliques(domain, sol, cols, 1e-6, 5, queries).empty());
    // The limit is read between neighbourhoods, each of up to kCols lookups.
    CHECK(queries <= 5 + 3 * kCols);
    const auto cliques = table.separateCliques(domain, sol, cols, 1e-6, 100000, queries);
    REQUIRE(cliques.size() == 1);
    CHECK(cliques[0].size() == static_cast<std::size_t>(kCols));
}

TEST_CASE("Clique search: probing finds conflicts that no row holds", "[cuts][clique]") {
    const Model m = pairsThroughContinuous(5);
    DualSimplexSolver lp;
    lp.setVerbose(false);
    lp.load(m.problem);
    REQUIRE(lp.solve().status == Status::Optimal);
    const std::vector<Real> point(static_cast<std::size_t>(m.problem.num_cols), 0.5);

    for (const bool search : {false, true}) {
        INFO("search " << search);
        SeparatorManager manager;
        manager.setConfig(cliqueConfig(search));
        CutPool pool;
        CutSeparationStats stats;
        manager.separate(lp, m.problem, point, pool, stats);
        if (!search) {
            CHECK(pool.size() == 0);
            continue;
        }
        REQUIRE(pool.size() == 1);
        CHECK(pool[0].family == CutFamily::Clique);
        CHECK(pool[0].indices == std::vector<Index>{0, 1, 2, 3, 4});
        CHECK(pool[0].values == std::vector<Real>(5, 1.0));
        CHECK(pool[0].upper == 1.0);
        // The edges stay for the next call, which probes nothing.
        CutPool again;
        manager.separate(lp, m.problem, point, again, stats);
        CHECK(again.size() == 1);
    }
}

TEST_CASE("Clique search: a column that probing fixes gives a cut of one column",
          "[cuts][clique]") {
    // x0 = 1 forces z >= 1 and z <= 0 at once.
    Model m;
    const Index x = m.addColumn(-1.0, 0.0, 1.0, VarType::Binary);
    const Index y = m.addColumn(-1.0, 0.0, 1.0, VarType::Binary);
    const Index z = m.addColumn(0.0, 0.0, 1.0, VarType::Continuous);
    m.addRow({{x, 1.0}, {z, -1.0}}, -kInf, 0.0);
    m.addRow({{x, 1.0}, {z, 1.0}}, -kInf, 1.0);
    m.addRow({{x, 1.0}, {y, 1.0}}, -kInf, 1.0);
    m.finish();
    DualSimplexSolver lp;
    lp.setVerbose(false);
    lp.load(m.problem);
    REQUIRE(lp.solve().status == Status::Optimal);

    SeparatorManager manager;
    manager.setConfig(cliqueConfig(true));
    CutPool pool;
    CutSeparationStats stats;
    manager.separate(lp, m.problem, std::vector<Real>{0.5, 0.5, 0.5}, pool, stats);
    REQUIRE(pool.size() == 1);
    CHECK(pool[0].indices == std::vector<Index>{x});
    CHECK(pool[0].values == std::vector<Real>{1.0});
    CHECK(pool[0].upper == 0.0);
}

TEST_CASE("Clique search: the family's cut budget caps a call", "[cuts][clique]") {
    // Every pair of x0, x1, x2 and of x3, x4, x5 conflicts: two equal cliques.
    Model m;
    for (Index j = 0; j < 6; ++j) {
        m.addColumn(-1.0, 0.0, 1.0, VarType::Binary);
    }
    for (const Index first : {0, 3}) {
        m.addRow({{first, 1.0}, {first + 1, 1.0}}, -kInf, 1.0);
        m.addRow({{first, 1.0}, {first + 2, 1.0}}, -kInf, 1.0);
        m.addRow({{first + 1, 1.0}, {first + 2, 1.0}}, -kInf, 1.0);
    }
    m.finish();
    DualSimplexSolver lp;
    lp.setVerbose(false);
    lp.load(m.problem);
    REQUIRE(lp.solve().status == Status::Optimal);

    for (const Int cap : {1, 50}) {
        SeparatorManager manager;
        manager.setConfig(cliqueConfig(true));
        manager.setMaxCutsPerFamily(cap);
        CutPool pool;
        CutSeparationStats stats;
        manager.separate(lp, m.problem, std::vector<Real>(6, 0.5), pool, stats);
        CHECK(pool.size() == std::min<Index>(cap, 2));
    }
}

TEST_CASE("Clique search: stops at its deadline", "[cuts][clique]") {
    PresolveCliqueTable table(3);
    FreeDomain domain;
    table.addClique(domain, {CV{0, 1}, CV{1, 1}, CV{2, 1}});
    const std::vector<Real> sol(3, 0.5);
    std::int64_t queries = 0;
    CHECK(table.separateCliques(domain, sol, {0, 1, 2}, 1e-6, 1000, queries, [] { return true; })
              .empty());
    CHECK(table.separateCliques(domain, sol, {0, 1, 2}, 1e-6, 1000, queries, [] { return false; })
              .size() == 1);
}

TEST_CASE("Clique search: bounds that cross by round-off do not end the search", "[cuts][clique]") {
    // The first call keeps z >= 0.3, and the next call's model has z's upper
    // bound a little below that. Only a real crossing proves infeasibility.
    for (const Real gap : {1e-12, 1e-3}) {
        INFO("gap " << gap);
        Model m = pairsThroughContinuous(4);
        const Index z = m.addColumn(0.0, 0.0, 1.0, VarType::Continuous);  // in no row
        m.finish();
        LpProblem tightened = m.problem;
        tightened.col_lower[z] = 0.3;
        DualSimplexSolver lp;
        lp.setVerbose(false);
        lp.load(m.problem);
        REQUIRE(lp.solve().status == Status::Optimal);
        const std::vector<Real> point(static_cast<std::size_t>(m.problem.num_cols), 0.5);

        SeparatorManager manager;
        manager.setConfig(cliqueConfig(true));
        CutSeparationStats stats;
        CutPool first;
        manager.separate(lp, tightened, point, first, stats);
        REQUIRE(first.size() == 1);
        m.problem.col_upper[z] = 0.3 - gap;
        CutPool second;
        manager.separate(lp, m.problem, point, second, stats);
        CHECK(second.size() == (gap < 1e-6 ? 1 : 0));
    }
}

TEST_CASE("Clique search: a manager starts afresh on a model of another size", "[cuts][clique]") {
    SeparatorManager manager;
    auto config = cliqueConfig(true);
    // This family runs first and resizes the probing record they share.
    config.implied_bound = config.implied_bound_probing = true;
    manager.setConfig(config);
    for (const Index n : {3, 6}) {
        const Model m = pairsThroughContinuous(n);
        DualSimplexSolver lp;
        lp.setVerbose(false);
        lp.load(m.problem);
        REQUIRE(lp.solve().status == Status::Optimal);
        CutPool pool;
        CutSeparationStats stats;
        const std::vector<Real> point(static_cast<std::size_t>(m.problem.num_cols), 0.5);
        manager.separate(lp, m.problem, point, pool, stats);
        Index cliques = 0;
        for (Index k = 0; k < pool.size(); ++k) {
            if (pool[k].family == CutFamily::Clique) {
                ++cliques;
                CHECK(pool[k].indices.size() == static_cast<std::size_t>(n));
            }
        }
        CHECK(cliques == 1);
    }
}

TEST_CASE("Clique search: cuts keep every integer point", "[cuts][clique]") {
    const bool implied_bounds = GENERATE(false, true);
    Index cuts = 0;
    Index long_cuts = 0;
    Index complemented = 0;
    for (unsigned seed = 0; seed < 150; ++seed) {
        INFO("seed " << seed << " implied bounds " << implied_bounds);
        std::mt19937 rng(seed);
        const Model m = randomIntegerModel(rng);
        const auto points = integerPoints(m.problem);
        DualSimplexSolver lp;
        lp.setVerbose(false);
        lp.load(m.problem);
        SeparatorManager manager;
        auto config = cliqueConfig(true);
        config.implied_bound = config.implied_bound_probing = implied_bounds;
        manager.setConfig(config);
        for (int round = 0; round < 5; ++round) {
            if (lp.solve().status != Status::Optimal) {
                CHECK(points.empty());
                break;
            }
            CutPool pool;
            CutSeparationStats stats;
            const auto primals = lp.getPrimalValues();
            manager.separate(lp, m.problem, primals, pool, stats);
            if (pool.size() == 0) {
                break;
            }
            for (Index k = 0; k < pool.size(); ++k) {
                const Cut& cut = pool[k];
                ++cuts;
                long_cuts += cut.indices.size() > 2 ? 1 : 0;
                complemented += std::ranges::any_of(cut.values, [](Real v) { return v < 0.0; });
                Real most = -kInf;
                for (const auto& point : points) {
                    most = std::max(most, activityAt(cut.indices, cut.values, point));
                }
                CHECK(most <= cut.upper + 1e-9);
            }
            addCuts(lp, pool);
        }
    }
    // The models must exercise the search.
    CHECK(cuts > 100);
    CHECK(long_cuts > 20);
    CHECK(complemented > 10);
}

TEST_CASE("MipSolver: the clique search keeps the optimum", "[cuts][clique]") {
    for (unsigned seed = 0; seed < 25; ++seed) {
        std::mt19937 rng(seed);
        const Model m = randomIntegerModel(rng);
        Real best = kInf;
        for (const auto& point : integerPoints(m.problem)) {
            Real value = 0.0;
            for (std::size_t j = 0; j < point.size(); ++j) {
                value += m.problem.obj[j] * point[j];
            }
            best = std::min(best, value);
        }
        INFO("seed " << seed);
        MipSolver solver;
        solver.setVerbose(false);
        solver.setPresolve(false);
        solver.setCliqueSearch(true);
        solver.load(m.problem);
        const auto result = solver.solve();
        if (best == kInf) {
            CHECK(result.status == Status::Infeasible);
            continue;
        }
        REQUIRE(result.status == Status::Optimal);
        // Loose: a point may be off an integer by the integrality tolerance.
        CHECK_THAT(result.objective, WithinAbs(best, 1e-4));
    }
}

TEST_CASE("The clique search is on in MipSolver only", "[cuts][clique]") {
    CHECK_FALSE(CutFamilyConfig{}.clique_search);
    CHECK(MipSolver{}.getCutFamilyConfig().clique_search);  // on by default since #874
}
