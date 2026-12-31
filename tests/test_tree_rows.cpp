#include "../src/mip/slack_cuts.h"
#include "../src/mip/tree_rows.h"
#include "mipx/dual_simplex.h"

#include <algorithm>
#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_floating_point.hpp>
#include <memory>
#include <random>
#include <vector>

using namespace mipx;
using Catch::Matchers::WithinAbs;

namespace {

constexpr Index kCols = 8;
constexpr Index kRootRows = 4;

using SharedCut = std::shared_ptr<const Cut>;

/// A row a^T x <= b that the all-ones point satisfies.
SharedCut randomRow(std::mt19937& rng) {
    std::uniform_int_distribution<int> coefficient(0, 5);
    std::uniform_int_distribution<int> room(0, 6);
    Cut cut;
    Real activity = 0.0;
    for (Index j = 0; j < kCols; ++j) {
        if (const Real value = coefficient(rng); value != 0.0) {
            cut.indices.push_back(j);
            cut.values.push_back(value);
            activity += value;
        }
    }
    cut.upper = activity + room(rng);
    return std::make_shared<const Cut>(std::move(cut));
}

void appendTo(LpProblem& model, const Cut& cut) {
    model.matrix.addRow(cut.indices, cut.values);
    model.row_lower.push_back(cut.lower);
    model.row_upper.push_back(cut.upper);
    model.row_names.emplace_back();
    model.num_rows = model.matrix.numRows();
}

void appendTo(DualSimplexSolver& lp, const Cut& cut) {
    const std::vector<Index> starts{0};
    const std::vector<Real> lower{cut.lower};
    const std::vector<Real> upper{cut.upper};
    lp.addRows(starts, cut.indices, cut.values, lower, upper);
}

/// Maximize a random objective over [0, 10]^n and a few rows.
LpProblem rootModel(std::mt19937& rng) {
    std::uniform_int_distribution<int> cost(1, 9);
    LpProblem model;
    model.num_cols = kCols;
    for (Index j = 0; j < kCols; ++j) {
        model.obj.push_back(-cost(rng));
    }
    model.col_lower.assign(kCols, 0.0);
    model.col_upper.assign(kCols, 10.0);
    model.col_type.assign(kCols, VarType::Continuous);
    model.matrix = SparseMatrix(0, kCols, std::vector<Triplet>{});
    for (Index i = 0; i < kRootRows; ++i) {
        appendTo(model, *randomRow(rng));
    }
    return model;
}

Real freshOptimum(const LpProblem& model) {
    DualSimplexSolver lp;
    lp.setVerbose(false);
    lp.load(model);
    const LpResult result = lp.solve();
    REQUIRE(result.status == Status::Optimal);
    return result.objective;
}

bool satisfies(const LpProblem& model, const std::vector<Real>& x) {
    for (Index i = 0; i < model.num_rows; ++i) {
        const auto row = model.matrix.row(i);
        Real activity = 0.0;
        for (Index k = 0; k < row.size(); ++k) {
            activity += row.values[k] * x[row.indices[k]];
        }
        if (activity > model.row_upper[i] + 1e-9) {
            return false;
        }
    }
    return true;
}

}  // namespace

TEST_CASE("Tree rows: an unused row leaves the LP, and a node that needs it gets it back",
          "[treerows]") {
    // Maximize x0 + x1 over [0, 10]^2. The root row never binds.
    LpProblem model;
    model.num_cols = 2;
    model.obj = {-1.0, -1.0};
    model.col_lower.assign(2, 0.0);
    model.col_upper.assign(2, 10.0);
    model.col_type.assign(2, VarType::Continuous);
    model.matrix = SparseMatrix(0, 2, std::vector<Triplet>{});
    const std::vector<Index> both{0, 1};
    const std::vector<Real> ones{1.0, 1.0};
    Cut root;
    root.indices = both;
    root.values = ones;
    root.upper = 100.0;
    appendTo(model, root);
    Cut tight = root;
    tight.upper = 5.0;
    const auto cut = std::make_shared<const Cut>(tight);

    DualSimplexSolver lp;
    lp.setVerbose(false);
    lp.load(model);
    REQUIRE(lp.solve().status == Status::Optimal);
    TreeRows rows(lp.numRows());
    SlackCutPool pool;
    BnbNode without;
    rows.store(lp, without);
    CHECK(without.tree_rows.empty());

    appendTo(lp, *cut);
    appendTo(model, *cut);
    rows.append(std::vector<SharedCut>{cut});
    REQUIRE(lp.solve().status == Status::Optimal);
    BnbNode with;
    rows.store(lp, with);
    REQUIRE(with.tree_rows.size() == 1);
    CHECK(with.tree_rows[0].cut == cut);
    CHECK(with.basis.size() == 3);

    // Where x0 = x1 = 0 the row is slack: it ages, and goes at the limit.
    for (const Index j : both) {
        lp.setColBounds(j, 0.0, 0.0);
    }
    REQUIRE(lp.solve().status == Status::Optimal);
    for (Int k = 0; k + 1 < TreeRows::kAgeLimit; ++k) {
        rows.age(lp);
    }
    CHECK(rows.install(lp, without, pool, &model).removed == 0);
    REQUIRE(lp.solve().status == Status::Optimal);
    rows.age(lp);
    // A node that needs the row keeps it there, whatever its age.
    CHECK(rows.install(lp, with, pool, &model).removed == 0);
    CHECK(rows.install(lp, without, pool, &model).removed == 1);
    CHECK(rows.size() == 0);
    CHECK(lp.numRows() == 1);
    CHECK(model.num_rows == 1);
    CHECK(pool.size() == 1);

    for (const Index j : both) {
        lp.setColBounds(j, 0.0, 10.0);
    }
    CHECK_THAT(lp.solve().objective, WithinAbs(-20.0, 1e-9));

    const auto installed = rows.install(lp, with, pool, &model);
    REQUIRE(installed.added.size() == 1);
    CHECK(installed.added[0] == cut);
    CHECK(pool.empty());
    CHECK(rows.size() == 1);
    const LpResult again = lp.solve();
    CHECK_THAT(again.objective, WithinAbs(-5.0, 1e-9));
    CHECK(again.iterations == 0);
}

TEST_CASE("Tree rows: of a cut listed twice the first status counts", "[treerows]") {
    std::mt19937 rng(1171);
    const LpProblem model = rootModel(rng);
    DualSimplexSolver lp;
    lp.setVerbose(false);
    lp.load(model);
    REQUIRE(lp.solve().status == Status::Optimal);
    TreeRows rows(lp.numRows());
    SlackCutPool pool;
    BnbNode node;
    rows.store(lp, node);
    const std::vector<SharedCut> cuts{randomRow(rng), randomRow(rng), randomRow(rng)};
    node.tree_rows = {{cuts[2], BasisStatus::Basic},
                      {cuts[0], BasisStatus::Basic},
                      {cuts[2], BasisStatus::AtUpper},
                      {cuts[1], BasisStatus::Basic}};

    // Missing, it comes in as often as it is listed, in the node's order.
    const auto first = rows.install(lp, node, pool, nullptr);
    CHECK(first.added == std::vector<SharedCut>{cuts[2], cuts[0], cuts[2], cuts[1]});
    CHECK(rows.size() == 4);
    CHECK(std::ranges::count(lp.getBasis(), BasisStatus::Basic) == lp.numRows());

    // There already, nothing comes in.
    CHECK(rows.install(lp, node, pool, nullptr).added.empty());
    CHECK(rows.size() == 4);
    CHECK(std::ranges::count(lp.getBasis(), BasisStatus::Basic) == lp.numRows());
}

TEST_CASE("Tree rows: every stored basis starts the LP, whatever rows left since", "[treerows]") {
    std::mt19937 rng(952);
    Int removed = 0;
    Int restored = 0;
    Int same_vertex = 0;
    for (Int trial = 0; trial < 20; ++trial) {
        CAPTURE(trial);
        LpProblem model = rootModel(rng);
        DualSimplexSolver lp;
        lp.setVerbose(false);
        lp.load(model);
        REQUIRE(lp.solve().status == Status::Optimal);
        TreeRows rows(lp.numRows());
        SlackCutPool pool;

        struct Open {
            BnbNode node;
            std::vector<Real> upper;
            std::vector<Real> x;
        };
        std::vector<Open> open(1);
        rows.store(lp, open[0].node);
        open[0].upper = model.col_upper;
        open[0].x = lp.getPrimalValues();
        for (Int step = 0; step < 80; ++step) {
            CAPTURE(step);
            // Any node solved so far.
            Open next = open[std::uniform_int_distribution<std::size_t>(0, open.size() - 1)(rng)];
            // As the solver does, the bounds first: setBasis() reads them.
            for (Index col = 0; col < kCols; ++col) {
                lp.setColBounds(col, 0.0, next.upper[col]);
            }
            const auto installed = rows.install(lp, next.node, pool, &model);
            for (const auto& cut : installed.added) {
                appendTo(model, *cut);
            }
            removed += installed.removed;
            restored += static_cast<Int>(installed.added.size());
            REQUIRE(lp.numRows() == kRootRows + rows.size());
            REQUIRE(model.num_rows == lp.numRows());
            const auto basis = lp.getBasis();
            CHECK(std::ranges::count(basis, BasisStatus::Basic) == lp.numRows());
            CHECK(std::ranges::equal(next.node.basis, std::span(basis).first(kCols + kRootRows)));
            CHECK(std::ranges::count_if(std::span(basis).subspan(kCols + kRootRows),
                                        [](BasisStatus s) { return s != BasisStatus::Basic; }) ==
                  static_cast<std::ptrdiff_t>(next.node.tree_rows.size()));
            LpResult result = lp.solve();
            REQUIRE(result.status == Status::Optimal);
            // The basis is the node's vertex, so only a row that cuts it off
            // leaves anything to do.
            if (satisfies(model, next.x)) {
                CHECK(result.iterations == 0);
                ++same_vertex;
            }

            // Then a child: one more column bound.
            const auto j = std::uniform_int_distribution<Index>(0, kCols - 1)(rng);
            next.upper[j] = std::uniform_int_distribution<int>(0, 10)(rng);
            lp.setColBounds(j, 0.0, next.upper[j]);
            model.col_upper = next.upper;
            result = lp.solve();
            REQUIRE(result.status == Status::Optimal);
            CHECK_THAT(result.objective, WithinAbs(freshOptimum(model), 1e-6));

            if (step % 3 == 0) {
                const SharedCut cut = randomRow(rng);
                appendTo(lp, *cut);
                appendTo(model, *cut);
                rows.append(std::vector<SharedCut>{cut});
                result = lp.solve();
                REQUIRE(result.status == Status::Optimal);
                CHECK_THAT(result.objective, WithinAbs(freshOptimum(model), 1e-6));
            }
            rows.age(lp);
            rows.store(lp, next.node);
            next.x = lp.getPrimalValues();
            open.push_back(std::move(next));
        }
    }
    CHECK(removed > 20);
    CHECK(restored > 20);
    CHECK(same_vertex > 100);
}
