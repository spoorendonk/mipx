#include "mipx/lp_problem.h"
#include "mipx/sparse_matrix.h"
#include "presolve/integral_scale.h"
#include "presolve/presolve_clique_table.h"

#include <algorithm>
#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>
#include <catch2/generators/catch_generators.hpp>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <numeric>
#include <random>
#include <set>
#include <utility>
#include <vector>

using mipx::Index;
using mipx::PresolveCliqueTable;
using mipx::Real;
using CV = PresolveCliqueTable::CliqueVar;

namespace {

/// A domain of binaries with no rows. Its propagate() applies the table's
/// implications of the binaries fixed since the last call, to a fixpoint,
/// and reports the columns that changed during the call, as a HighsDomain
/// with the table attached would.
class TestDomain final : public mipx::CliqueDomain {
public:
    TestDomain(Index n, const PresolveCliqueTable& table)
        : lower_(static_cast<std::size_t>(n), 0.0),
          upper_(static_cast<std::size_t>(n), 1.0),
          table_(table) {}

    [[nodiscard]] Real lower(Index col) const override { return lower_[at(col)]; }
    [[nodiscard]] Real upper(Index col) const override { return upper_[at(col)]; }
    void changeLower(Index col, Real value) override {
        lower_[at(col)] = value;
        touched(col);
    }
    void changeUpper(Index col, Real value) override {
        upper_[at(col)] = value;
        touched(col);
    }
    void fixCol(Index col, Real value) override {
        if (lower_[at(col)] < value) {
            changeLower(col, value);
        }
        if (!infeasible_ && upper_[at(col)] > value) {
            changeUpper(col, value);
        }
    }
    [[nodiscard]] bool infeasible() const override { return infeasible_; }
    void markInfeasible() override { infeasible_ = true; }
    void propagate(std::vector<Index>& changed) override {
        recording_ = &changed;
        while (!infeasible_ && !pending_.empty()) {
            const std::vector<Index> batch = std::exchange(pending_, {});
            for (const Index col : batch) {
                if (infeasible_) {
                    break;
                }
                if (isFixed(col)) {
                    table_.addImplications(*this, col, static_cast<Index>(lower_[at(col)]));
                }
            }
        }
        recording_ = nullptr;
    }

    std::vector<Index> pending_;

private:
    static std::size_t at(Index i) { return static_cast<std::size_t>(i); }
    void touched(Index col) {
        if (lower_[at(col)] > upper_[at(col)]) {
            infeasible_ = true;
        }
        pending_.push_back(col);
        if (recording_ != nullptr) {
            recording_->push_back(col);
        }
    }

    std::vector<Real> lower_;
    std::vector<Real> upper_;
    const PresolveCliqueTable& table_;
    bool infeasible_ = false;
    std::vector<Index>* recording_ = nullptr;
};

}  // namespace

TEST_CASE("PresolveCliqueTable: a literal at 1 fixes its cliques' other literals to 0",
          "[presolve][clique_table]") {
    PresolveCliqueTable table(4);
    TestDomain dom(4, table);
    table.addClique(dom, {CV{0, 1}, CV{1, 1}, CV{2, 0}});
    REQUIRE(table.numCliques() == 1);
    REQUIRE(table.numCliques(CV{0, 1}) == 1);
    REQUIRE(table.haveCommonClique(CV{0, 1}, CV{2, 0}));
    REQUIRE_FALSE(table.haveCommonClique(CV{0, 1}, CV{3, 1}));

    dom.fixCol(0, 1.0);
    std::vector<Index> changed;
    dom.propagate(changed);
    REQUIRE_FALSE(dom.infeasible());
    CHECK(dom.upper(1) == 0.0);
    CHECK(dom.lower(2) == 1.0);
    CHECK(dom.upper(3) == 1.0);
}

TEST_CASE("PresolveCliqueTable: adding a clique with a literal at 1 fixes the rest",
          "[presolve][clique_table]") {
    PresolveCliqueTable table(3);
    TestDomain dom(3, table);
    dom.fixCol(1, 1.0);
    table.addClique(dom, {CV{0, 1}, CV{1, 1}, CV{2, 1}});
    REQUIRE_FALSE(dom.infeasible());
    CHECK(dom.upper(0) == 0.0);
    CHECK(dom.upper(2) == 0.0);
    CHECK(table.numCliques() == 0);
}

TEST_CASE("PresolveCliqueTable: a literal set to 1 by a clique's own edge fixes the rest (#995)",
          "[presolve][clique_table]") {
    // x0 <= x1 and x2 = 1 - x1. In the equation over (1 - x0), (1 - x1),
    // (1 - x3) and (1 - x2) = x1, the first edge gives x1 = 1, the one
    // literal at 1, so x0 = x3 = 1.
    for (const bool equality : {false, true}) {
        CAPTURE(equality);
        PresolveCliqueTable table(4);
        TestDomain dom(4, table);
        table.addClique(dom, {CV{1, 0}, CV{0, 1}});
        table.addClique(dom, {CV{1, 1}, CV{2, 1}});
        table.addClique(dom, {CV{1, 0}, CV{2, 0}});
        REQUIRE(table.getSubstitutions().size() == 1);
        table.addClique(dom, {CV{0, 0}, CV{1, 0}, CV{3, 0}, CV{2, 0}}, equality);
        REQUIRE_FALSE(dom.infeasible());
        CHECK(dom.lower(0) == 1.0);
        CHECK(dom.lower(1) == 1.0);
        CHECK(dom.lower(3) == 1.0);
        CHECK(table.numCliques() == 0);
    }
}

TEST_CASE("PresolveCliqueTable: two literals at 1 in a clique are infeasible",
          "[presolve][clique_table]") {
    PresolveCliqueTable table(3);
    TestDomain dom(3, table);
    dom.fixCol(0, 1.0);
    dom.fixCol(2, 1.0);
    table.addClique(dom, {CV{0, 1}, CV{1, 1}, CV{2, 1}});
    CHECK(dom.infeasible());
}

TEST_CASE("PresolveCliqueTable: a new edge whose complement conflicts fixes a column",
          "[presolve][clique_table]") {
    // x1 <= x0 ((1 - x0) + x1 <= 1), then x0 + x1 <= 1: x1 = 0.
    PresolveCliqueTable table(2);
    TestDomain dom(2, table);
    table.addClique(dom, {CV{0, 0}, CV{1, 1}});
    REQUIRE(dom.upper(1) == 1.0);
    table.addClique(dom, {CV{0, 1}, CV{1, 1}});
    REQUIRE_FALSE(dom.infeasible());
    CHECK(dom.upper(1) == 0.0);
    CHECK(dom.upper(0) == 1.0);
    CHECK(dom.lower(0) == 0.0);
}

TEST_CASE("PresolveCliqueTable: an edge and its complement record a substitution",
          "[presolve][clique_table]") {
    // x1 + x2 <= 1, then x0 + x1 <= 1 and (1 - x0) + (1 - x1) <= 1, so
    // x1 = 1 - x0.
    PresolveCliqueTable table(3);
    TestDomain dom(3, table);
    table.addClique(dom, {CV{1, 1}, CV{2, 1}});
    table.addClique(dom, {CV{0, 1}, CV{1, 1}});
    REQUIRE(table.getSubstitutions().empty());
    table.addClique(dom, {CV{0, 0}, CV{1, 0}});
    REQUIRE_FALSE(dom.infeasible());
    REQUIRE(table.getSubstitutions().size() == 1);
    const auto& s = table.getSubstitutions()[0];
    CHECK(s.substcol == 1);
    CHECK(s.replace == CV{0, 0});
    REQUIRE(table.getSubstitution(1) != nullptr);
    CHECK(table.getSubstitution(0) == nullptr);

    // x1 + x2 <= 1 now reads (1 - x0) + x2 <= 1.
    CHECK(table.numCliques(CV{1, 1}) == 0);
    CHECK(table.numCliques(CV{0, 0}) == 1);
    CHECK(table.haveCommonClique(CV{0, 0}, CV{2, 1}));
    CV v{1, 1};
    table.resolveSubstitution(v);
    CHECK(v == CV{0, 0});
    Index col = 1;
    Real val = 3.0;
    Real offset = 0.0;
    table.resolveSubstitution(col, val, offset);
    CHECK(col == 0);
    CHECK(val == -3.0);
    CHECK(offset == 3.0);

    // A literal and its complement in one clique fix the clique's others.
    table.addClique(dom, {CV{0, 1}, CV{1, 1}, CV{2, 0}});
    REQUIRE_FALSE(dom.infeasible());
    CHECK(dom.lower(2) == 1.0);
}

TEST_CASE("PresolveCliqueTable: an equation of two found twice substitutes equal columns",
          "[presolve][clique_table]") {
    // (1 - x0) + x1 = 1, i.e. x1 = x0, as enumeration adds it. The first
    // time it is a clique; the second, its complemented edge meets it.
    PresolveCliqueTable table(2);
    TestDomain dom(2, table);
    table.addClique(dom, {CV{0, 0}, CV{1, 1}}, true);
    CHECK(table.getSubstitutions().empty());
    CHECK(table.numCliques() == 1);
    table.addClique(dom, {CV{0, 0}, CV{1, 1}}, true);
    REQUIRE_FALSE(dom.infeasible());
    REQUIRE(table.getSubstitutions().size() == 1);
    CHECK(table.getSubstitutions()[0].substcol == 1);
    CHECK(table.getSubstitutions()[0].replace == CV{0, 1});
    CHECK(table.numCliques() == 0);

    // A fixing of the kept column reaches the substituted one.
    dom.fixCol(0, 1.0);
    table.fixSubstitutedCols(dom);
    REQUIRE_FALSE(dom.infeasible());
    CHECK(dom.lower(1) == 1.0);

    table.clearSubstitutions();
    CHECK(table.getSubstitutions().empty());
    CHECK(table.getSubstitution(1) == nullptr);
}

TEST_CASE("PresolveCliqueTable: complementary columns substitute with a complement",
          "[presolve][clique_table]") {
    // (1 - x0) + (1 - x1) = 1, i.e. x1 = 1 - x0.
    PresolveCliqueTable table(2);
    TestDomain dom(2, table);
    table.addClique(dom, {CV{0, 0}, CV{1, 0}}, true);
    table.addClique(dom, {CV{0, 0}, CV{1, 0}}, true);
    REQUIRE(table.getSubstitutions().size() == 1);
    CHECK(table.getSubstitutions()[0].substcol == 1);
    CHECK(table.getSubstitutions()[0].replace == CV{0, 0});

    // Fixing x1 = 1 implies x0 = 0 through the substitution.
    TestDomain dom2(2, table);
    table.addImplications(dom2, 1, 1);
    CHECK(dom2.upper(0) == 0.0);

    dom.fixCol(1, 0.0);
    table.fixSubstitutedCols(dom);
    CHECK(dom.lower(0) == 1.0);
}

TEST_CASE("PresolveCliqueTable: cleanupFixed removes the cliques of fixed columns",
          "[presolve][clique_table]") {
    PresolveCliqueTable table(4);
    TestDomain dom(4, table);
    table.addClique(dom, {CV{0, 1}, CV{1, 1}, CV{2, 1}});
    table.addClique(dom, {CV{2, 0}, CV{3, 1}});
    REQUIRE(table.numCliques() == 2);
    dom.fixCol(0, 1.0);
    dom.pending_.clear();  // as if fixed outside the table's reach
    table.cleanupFixed(dom);
    REQUIRE_FALSE(dom.infeasible());
    CHECK(dom.upper(1) == 0.0);
    CHECK(dom.upper(2) == 0.0);
    // x2 = 0 makes (1 - x2) + x3 <= 1 force x3 = 0.
    CHECK(dom.upper(3) == 0.0);
    CHECK(table.numCliques() == 0);
    CHECK(table.colDeleted(0));
    CHECK(table.getNumFixings() >= 3);
}

TEST_CASE("PresolveCliqueTable: an equation with one literal left fixes it",
          "[presolve][clique_table]") {
    PresolveCliqueTable table(3);
    TestDomain dom(3, table);
    table.setinPresolveProbingFlag(true);
    table.addClique(dom, {CV{0, 1}, CV{1, 1}, CV{2, 1}}, true);
    dom.fixCol(0, 0.0);
    dom.fixCol(1, 0.0);
    dom.pending_.clear();
    table.cleanupFixed(dom);
    REQUIRE_FALSE(dom.infeasible());
    CHECK(dom.lower(2) == 1.0);
}

TEST_CASE("PresolveCliqueTable: counts implications as HiGHS's probing score does",
          "[presolve][clique_table]") {
    PresolveCliqueTable table(5);
    TestDomain dom(5, table);
    table.addClique(dom, {CV{0, 1}, CV{1, 1}, CV{2, 1}});
    CHECK(table.getNumImplications(0, true) == 2);
    CHECK(table.getNumImplications(0, false) == 0);
    CHECK(table.getNumImplications(0) == 2);
    table.addClique(dom, {CV{0, 0}, CV{3, 1}, CV{4, 1}}, true);
    // One for the clique, then (3 - 1) * 2 - 1 more for the equation.
    CHECK(table.getNumImplications(0, false) == 4);
    CHECK(table.getNumImplications(0) == 6);
    // {x0 = 0, x4 = 1} lies in the equation clique, so the new edge is a
    // cover: x3 is fixed to 0, the equation clique removed and x4 := x0
    // recorded; the edge itself is not stored.
    table.addClique(dom, {CV{0, 1}, CV{4, 0}});
    REQUIRE_FALSE(dom.infeasible());
    CHECK(dom.upper(3) == 0.0);
    const auto* s = table.getSubstitution(4);
    REQUIRE(s != nullptr);
    CHECK(s->replace.col == 0);
    CHECK(s->replace.val == 1);
    CHECK(table.getNumImplications(0, true) == 2);
    CHECK(table.getNumImplications(0, false) == 0);
}

TEST_CASE("PresolveCliqueTable: removed cliques free their slots and spaces",
          "[presolve][clique_table]") {
    PresolveCliqueTable table(6);
    TestDomain dom(6, table);
    table.addClique(dom, {CV{0, 1}, CV{1, 1}, CV{2, 1}}, false, 7);
    table.addClique(dom, {CV{3, 1}, CV{4, 1}, CV{5, 1}}, false, 8);
    REQUIRE(table.getNumEntries() == 6);
    table.removeClique(0);
    CHECK(table.numCliques() == 1);
    CHECK(table.getNumEntries() == 3);
    REQUIRE(table.getDeletedRows().size() == 1);
    CHECK(table.getDeletedRows()[0] == 7);
    CHECK_FALSE(table.haveCommonClique(CV{0, 1}, CV{1, 1}));
    // The new clique reuses the slot and the space.
    table.addClique(dom, {CV{0, 0}, CV{1, 0}, CV{2, 0}});
    CHECK(table.numCliques() == 2);
    CHECK(table.clique(0).start == 0);
    CHECK(table.entry(0) == CV{0, 0});
    CHECK(table.haveCommonClique(CV{1, 0}, CV{2, 0}));
}

namespace {

/// The id of the table's clique whose literals are exactly `lits`, or -1.
Index findClique(const PresolveCliqueTable& table, std::vector<CV> lits) {
    const auto by_index = [](CV a, CV b) { return a.index() < b.index(); };
    std::sort(lits.begin(), lits.end(), by_index);
    for (Index id = 0; id < table.numCliqueSlots(); ++id) {
        const auto& c = table.clique(id);
        if (c.start == -1) {
            continue;
        }
        std::vector<CV> have;
        for (Index pos = c.start; pos < c.end; ++pos) {
            have.push_back(table.entry(pos));
        }
        std::sort(have.begin(), have.end(), by_index);
        if (have == lits) {
            return id;
        }
    }
    return -1;
}

/// Binaries x0..x11 and an integer z (12), fixed at 1 in the domain:
///   r0: x0 + x1 + x2 <= 1             set packing
///   r1: x3 + x4 + x5 = 1              set partitioning
///   r2: x0 - x6 - x7 <= -1            x0 + (1 - x6) + (1 - x7) <= 1
///   r3: 3 x8 + 3 x9 + 2 x0 <= 4       clique {x8, x9, x0} once transformed
///   r4: 2 x6 + 2 x7 + 2 x8 >= 4       at most one of them at 0
///   r5: x10 + x11 + z <= 2            set packing once z moves to the side
mipx::LpProblem buildExtractionProblem() {
    mipx::LpProblem lp;
    lp.num_cols = 13;
    lp.obj.assign(13, 0.0);
    lp.col_lower.assign(13, 0.0);
    lp.col_upper.assign(13, 1.0);
    lp.col_upper[12] = 5.0;
    lp.col_type.assign(13, mipx::VarType::Binary);
    lp.col_type[12] = mipx::VarType::Integer;
    lp.num_rows = 6;
    lp.row_lower = {-mipx::kInf, 1.0, -mipx::kInf, -mipx::kInf, 4.0, -mipx::kInf};
    lp.row_upper = {1.0, 1.0, -1.0, 4.0, mipx::kInf, 2.0};
    std::vector<mipx::Triplet> trips = {
        {0, 0, 1.0}, {0, 1, 1.0},  {0, 2, 1.0},  {1, 3, 1.0},  {1, 4, 1.0},  {1, 5, 1.0},
        {2, 0, 1.0}, {2, 6, -1.0}, {2, 7, -1.0}, {3, 8, 3.0},  {3, 9, 3.0},  {3, 0, 2.0},
        {4, 6, 2.0}, {4, 7, 2.0},  {4, 8, 2.0},  {5, 10, 1.0}, {5, 11, 1.0}, {5, 12, 1.0},
    };
    lp.matrix = mipx::SparseMatrix(6, 13, std::move(trips));
    return lp;
}

}  // namespace

TEST_CASE("PresolveCliqueTable: extractCliques reads set packing rows with their origin",
          "[presolve][clique_table]") {
    const mipx::LpProblem lp = buildExtractionProblem();
    PresolveCliqueTable table(lp.num_cols);
    TestDomain dom(lp.num_cols, table);
    dom.fixCol(12, 1.0);
    table.extractCliques(dom, lp, false);
    REQUIRE_FALSE(dom.infeasible());
    CHECK(table.numCliques() == 4);

    const Index c0 = findClique(table, {CV{0, 1}, CV{1, 1}, CV{2, 1}});
    REQUIRE(c0 >= 0);
    CHECK(table.clique(c0).origin == 0);
    CHECK_FALSE(table.clique(c0).equality);

    const Index c1 = findClique(table, {CV{3, 1}, CV{4, 1}, CV{5, 1}});
    REQUIRE(c1 >= 0);
    CHECK(table.clique(c1).origin == 1);
    CHECK(table.clique(c1).equality);

    const Index c2 = findClique(table, {CV{0, 1}, CV{6, 0}, CV{7, 0}});
    REQUIRE(c2 >= 0);
    CHECK(table.clique(c2).origin == 2);
    CHECK_FALSE(table.clique(c2).equality);

    const Index c5 = findClique(table, {CV{10, 1}, CV{11, 1}});
    REQUIRE(c5 >= 0);
    CHECK(table.clique(c5).origin == 5);

    // Without transforming, the knapsack rows give nothing.
    CHECK_FALSE(table.haveCommonClique(CV{8, 1}, CV{9, 1}));
    CHECK_FALSE(table.haveCommonClique(CV{6, 0}, CV{8, 0}));
}

TEST_CASE("PresolveCliqueTable: extractCliques transforms the other rows' sides",
          "[presolve][clique_table]") {
    const mipx::LpProblem lp = buildExtractionProblem();
    PresolveCliqueTable table(lp.num_cols);
    TestDomain dom(lp.num_cols, table);
    dom.fixCol(12, 1.0);
    table.extractCliques(dom, lp);
    REQUIRE_FALSE(dom.infeasible());
    CHECK(table.numCliques() == 6);

    // 3 x8 + 3 x9 + 2 x0 <= 4: every pair exceeds the side.
    const Index c3 = findClique(table, {CV{8, 1}, CV{9, 1}, CV{0, 1}});
    REQUIRE(c3 >= 0);
    CHECK(table.clique(c3).origin == PresolveCliqueTable::kNoOrigin);
    // 2 x6 + 2 x7 + 2 x8 >= 4, complemented: (1 - x6) + (1 - x7) + (1 - x8)
    // <= 1, a set packing row once divided by 2.
    const Index c4 = findClique(table, {CV{6, 0}, CV{7, 0}, CV{8, 0}});
    REQUIRE(c4 >= 0);
    CHECK(table.clique(c4).origin == PresolveCliqueTable::kNoOrigin);
    // No column fixed.
    for (Index j = 0; j < 12; ++j) {
        CHECK(dom.lower(j) == 0.0);
        CHECK(dom.upper(j) == 1.0);
    }
}

TEST_CASE("PresolveCliqueTable: extractCliques adds each nested clique of a knapsack row",
          "[presolve][clique_table]") {
    // 5 x0 + 4 x1 + 3 x2 + x3 <= 6: x0 pairs with x1 and x2, x3 with none,
    // and x1 + x2 > 6 too, so one clique {x0, x1, x2}.
    // 5 x4 + 3 x5 + 2 x6 <= 6: {x4, x5} and {x4, x6}, nested by size.
    mipx::LpProblem lp;
    lp.num_cols = 7;
    lp.obj.assign(7, 0.0);
    lp.col_lower.assign(7, 0.0);
    lp.col_upper.assign(7, 1.0);
    lp.col_type.assign(7, mipx::VarType::Binary);
    lp.num_rows = 2;
    lp.row_lower = {-mipx::kInf, -mipx::kInf};
    lp.row_upper = {6.0, 6.0};
    std::vector<mipx::Triplet> trips = {
        {0, 0, 5.0}, {0, 1, 4.0}, {0, 2, 3.0}, {0, 3, 1.0}, {1, 4, 5.0}, {1, 5, 3.0}, {1, 6, 2.0},
    };
    lp.matrix = mipx::SparseMatrix(2, 7, std::move(trips));

    PresolveCliqueTable table(lp.num_cols);
    TestDomain dom(lp.num_cols, table);
    table.extractCliques(dom, lp);
    REQUIRE_FALSE(dom.infeasible());
    CHECK(findClique(table, {CV{0, 1}, CV{1, 1}, CV{2, 1}}) >= 0);
    CHECK_FALSE(table.haveCommonClique(CV{0, 1}, CV{3, 1}));
    CHECK(table.haveCommonClique(CV{4, 1}, CV{5, 1}));
    CHECK(table.haveCommonClique(CV{4, 1}, CV{6, 1}));
    CHECK_FALSE(table.haveCommonClique(CV{5, 1}, CV{6, 1}));
}

TEST_CASE("integralScale: scales values to integers as HiGHS's does", "[presolve][clique_table]") {
    using mipx::integral_scale_detail::integralScale;
    constexpr Real kDelta = 1e-9;
    const std::vector<Real> halves = {0.5, 1.5, 2.0};
    CHECK(integralScale(halves, kDelta, kDelta) == 2.0);
    const std::vector<Real> thirds = {1.0 / 3.0, 2.0 / 3.0};
    CHECK(integralScale(thirds, kDelta, kDelta) == Catch::Approx(3.0));
    // The scale also divides out the integers' common divisor.
    const std::vector<Real> multiples = {3.0, 6.0, -9.0};
    CHECK(integralScale(multiples, kDelta, kDelta) == Catch::Approx(1.0 / 3.0));
    const std::vector<Real> irrational = {1.0, std::sqrt(2.0)};
    CHECK(integralScale(irrational, kDelta, kDelta) == 0.0);
}

TEST_CASE("PresolveCliqueTable: merging extends a row's clique and records the lifted entry",
          "[presolve][clique_table]") {
    PresolveCliqueTable table(3);
    TestDomain dom(3, table);
    table.addClique(dom, {CV{0, 1}, CV{1, 1}}, false, 0);
    table.addClique(dom, {CV{0, 1}, CV{2, 1}});
    table.addClique(dom, {CV{1, 1}, CV{2, 1}}, false, 5);
    table.runCliqueMerging(dom, 100);
    REQUIRE_FALSE(dom.infeasible());

    // x2 extends row 0's clique, which then contains the other two.
    CHECK(table.numCliques() == 1);
    const Index merged = findClique(table, {CV{0, 1}, CV{1, 1}, CV{2, 1}});
    REQUIRE(merged >= 0);
    CHECK(table.clique(merged).origin == 0);
    CHECK_FALSE(table.clique(merged).equality);
    const auto& extensions = table.getCliqueExtensions();
    REQUIRE(extensions.size() == 1);
    CHECK(extensions[0].first == 0);
    CHECK(extensions[0].second == CV{2, 1});
    // Row 5's clique is contained in the extension: its row goes. The
    // clique of no row goes without a record.
    REQUIRE(table.getDeletedRows().size() == 1);
    CHECK(table.getDeletedRows()[0] == 5);
}

TEST_CASE("PresolveCliqueTable: merging deletes a row another row's clique dominates",
          "[presolve][clique_table]") {
    PresolveCliqueTable table(3);
    TestDomain dom(3, table);
    table.addClique(dom, {CV{0, 1}, CV{1, 1}}, false, 0);
    table.addClique(dom, {CV{0, 1}, CV{1, 1}, CV{2, 1}}, false, 1);
    table.runCliqueMerging(dom, 100);
    REQUIRE_FALSE(dom.infeasible());

    REQUIRE(table.getDeletedRows().size() == 1);
    CHECK(table.getDeletedRows()[0] == 0);
    CHECK(table.getCliqueExtensions().empty());
    CHECK(table.numCliques() == 1);
    const Index kept = findClique(table, {CV{0, 1}, CV{1, 1}, CV{2, 1}});
    REQUIRE(kept >= 0);
    CHECK(table.clique(kept).origin == 1);
}

TEST_CASE("PresolveCliqueTable: merging sets an equation's extension literals to 0",
          "[presolve][clique_table]") {
    PresolveCliqueTable table(4);
    TestDomain dom(4, table);
    table.addClique(dom, {CV{0, 1}, CV{1, 1}, CV{2, 1}}, true, 0);
    table.addClique(dom, {CV{0, 1}, CV{3, 1}});
    table.addClique(dom, {CV{1, 1}, CV{3, 1}});
    table.addClique(dom, {CV{2, 1}, CV{3, 1}});
    REQUIRE(dom.upper(3) == 1.0);
    table.runCliqueMerging(dom, 100);
    REQUIRE_FALSE(dom.infeasible());

    // One of x0, x1, x2 is 1, and x3 shares a clique with each.
    CHECK(dom.upper(3) == 0.0);
    CHECK(dom.lower(3) == 0.0);
    CHECK(table.getDeletedRows().empty());
    CHECK(table.getCliqueExtensions().empty());
}

TEST_CASE("PresolveCliqueTable: merging extends a rebuilt row's clique without a row",
          "[presolve][clique_table]") {
    PresolveCliqueTable table(3);
    TestDomain dom(3, table);
    table.addClique(dom, {CV{0, 1}, CV{1, 1}}, false, 3);
    table.addClique(dom, {CV{0, 1}, CV{2, 1}});
    table.addClique(dom, {CV{1, 1}, CV{2, 1}});
    // After a rebuild the row is no longer tracked: origin -1.
    table.rebuild(std::vector<std::uint8_t>(3, 1));
    REQUIRE(table.clique(findClique(table, {CV{0, 1}, CV{1, 1}})).origin == -1);
    table.runCliqueMerging(dom, 100);
    REQUIRE_FALSE(dom.infeasible());

    CHECK(table.numCliques() == 1);
    const Index merged = findClique(table, {CV{0, 1}, CV{1, 1}, CV{2, 1}});
    REQUIRE(merged >= 0);
    CHECK(table.clique(merged).origin == PresolveCliqueTable::kNoOrigin);
    CHECK(table.getDeletedRows().empty());
    CHECK(table.getCliqueExtensions().empty());
}

TEST_CASE("PresolveCliqueTable: merging stops between cliques at its deadline",
          "[presolve][clique_table]") {
    // Two triangles of edges: a row's clique and an untracked row's (origin
    // -1), each extended by the third column once it is merged.
    for (const Index origin : {0, -1}) {
        INFO("origin " << origin);
        PresolveCliqueTable table(6);
        TestDomain dom(6, table);
        for (const Index first : {0, 3}) {
            table.addClique(dom, {CV{first, 1}, CV{first + 1, 1}}, false, origin);
            table.addClique(dom, {CV{first, 1}, CV{first + 2, 1}});
            table.addClique(dom, {CV{first + 1, 1}, CV{first + 2, 1}});
        }
        table.runCliqueMerging(dom, 100, [] { return true; });
        CHECK(table.numCliques() == 6);
        int polls = 0;
        table.runCliqueMerging(dom, 100, [&polls] { return polls++ == 1; });
        CHECK(table.numCliques() == 4);
        CHECK(findClique(table, {CV{0, 1}, CV{1, 1}, CV{2, 1}}) >= 0);
        CHECK(table.haveCommonClique(CV{3, 1}, CV{4, 1}));
        // A later call merges what was left.
        table.runCliqueMerging(dom, 100);
        CHECK(table.numCliques() == 2);
        CHECK_FALSE(dom.infeasible());
    }
}

TEST_CASE("PresolveCliqueTable: merging stops between cliques once it has lifted enough (#985)",
          "[presolve][clique_table]") {
    // Two rows' cliques, each extended by one literal.
    const auto extensions = [](std::int64_t max_extensions) {
        PresolveCliqueTable table(6);
        TestDomain dom(6, table);
        for (const Index first : {0, 3}) {
            table.addClique(dom, {CV{first, 1}, CV{first + 1, 1}}, false, first);
            table.addClique(dom, {CV{first, 1}, CV{first + 2, 1}});
            table.addClique(dom, {CV{first + 1, 1}, CV{first + 2, 1}});
        }
        table.runCliqueMerging(dom, 100, {}, max_extensions);
        CHECK_FALSE(dom.infeasible());
        CHECK(table.haveCommonClique(CV{3, 1}, CV{4, 1}));
        return table.getCliqueExtensions().size();
    };
    CHECK(extensions(0) == 0);
    CHECK(extensions(1) == 1);
    CHECK(extensions(2) == 2);
    CHECK(extensions(100) == 2);
}

TEST_CASE("PresolveCliqueTable: merging adds one of two candidates that share no clique",
          "[presolve][clique_table]") {
    PresolveCliqueTable table(4);
    TestDomain dom(4, table);
    table.addClique(dom, {CV{0, 1}, CV{1, 1}}, false, 0);
    for (const Index cand : {2, 3}) {
        table.addClique(dom, {CV{0, 1}, CV{cand, 1}});
        table.addClique(dom, {CV{1, 1}, CV{cand, 1}});
    }
    table.runCliqueMerging(dom, 100);
    REQUIRE_FALSE(dom.infeasible());

    const auto& extensions = table.getCliqueExtensions();
    REQUIRE(extensions.size() == 1);
    CHECK(extensions[0].first == 0);
    const CV lifted = extensions[0].second;
    CHECK((lifted == CV{2, 1} || lifted == CV{3, 1}));
    const Index other = lifted.col == 2 ? 3 : 2;
    // The merged clique, and the two cliques of the candidate left out.
    CHECK(table.numCliques() == 3);
    const Index merged = findClique(table, {CV{0, 1}, CV{1, 1}, lifted});
    REQUIRE(merged >= 0);
    CHECK(table.clique(merged).origin == 0);
    CHECK(findClique(table, {CV{0, 1}, CV{other, 1}}) >= 0);
    CHECK(findClique(table, {CV{1, 1}, CV{other, 1}}) >= 0);
    CHECK(table.getDeletedRows().empty());
}

TEST_CASE("PresolveCliqueTable: each literal's list holds the cliques it is in",
          "[presolve][clique_table]") {
    // Issue #901. Random changes to a table, each followed by a recount of
    // every unfixed literal's cliques from the cliques' own entries. The
    // cliques all hold at a random point, so the domain stays feasible.
    Index lifted = 0;    // Literals that merging added to rows' cliques.
    Index compared = 0;  // Lists that held a clique when compared.
    for (std::uint32_t seed = 1; seed <= 40; ++seed) {
        CAPTURE(seed);
        constexpr Index kCols = 24;
        std::mt19937 rng(seed);
        const auto draw = [&](Index n) {
            return static_cast<Index>(rng() % static_cast<std::uint32_t>(n));
        };
        std::vector<Index> point(static_cast<std::size_t>(kCols));
        std::ranges::generate(point, [&] { return draw(2); });

        PresolveCliqueTable table(kCols);
        TestDomain dom(kCols, table);
        const auto check_lists = [&] {
            std::vector<std::vector<std::pair<Index, Index>>> want(2 *
                                                                   static_cast<std::size_t>(kCols));
            // The cliques of two come last, and each list is by clique id.
            for (const bool two : {false, true}) {
                for (Index id = 0; id < table.numCliqueSlots(); ++id) {
                    if ((table.clique(id).end - table.clique(id).start == 2) != two) {
                        continue;
                    }
                    for (Index pos = table.clique(id).start; pos < table.clique(id).end; ++pos) {
                        want[static_cast<std::size_t>(table.entry(pos).index())].emplace_back(id,
                                                                                              pos);
                    }
                }
            }
            for (Index j = 0; j < kCols; ++j) {
                if (dom.isFixed(j)) {
                    continue;  // Its lists go when it is fixed, before its entries.
                }
                for (const Index val : {0, 1}) {
                    const CV v{j, val};
                    CAPTURE(j, val);
                    CHECK(table.literalCliques(v) == want[static_cast<std::size_t>(v.index())]);
                    compared += table.literalCliques(v).empty() ? 0 : 1;
                    CHECK(table.numCliques(v) ==
                          static_cast<Index>(table.literalCliques(v).size()));
                }
            }
        };

        for (Index step = 0; step < 120; ++step) {
            const Index op = draw(20);
            CAPTURE(step, op);
            if (op < 14) {
                // At most one literal that holds at the point, the rest do not.
                std::vector<Index> cols(static_cast<std::size_t>(kCols));
                std::iota(cols.begin(), cols.end(), 0);
                std::ranges::shuffle(cols, rng);
                cols.resize(2 + static_cast<std::size_t>(draw(5)));
                const bool holds = draw(2) == 0;
                std::vector<CV> clique;
                for (const Index j : cols) {
                    const Index at_point = point[static_cast<std::size_t>(j)];
                    clique.push_back({j, clique.empty() && holds ? at_point : 1 - at_point});
                }
                table.addClique(dom, clique, holds && draw(4) == 0, draw(2) == 0 ? step : -1);
            } else if (op < 18) {
                const Index id = table.numCliqueSlots() == 0 ? 0 : draw(table.numCliqueSlots());
                if (id < table.numCliqueSlots() && table.clique(id).start != -1) {
                    table.removeClique(id);
                }
            } else if (op == 18) {
                // Three pairs that merging makes one clique of.
                std::vector<CV> free;
                for (Index j = 0; j < kCols && free.size() < 3; ++j) {
                    if (!dom.isFixed(j) && table.getSubstitution(j) == nullptr) {
                        free.push_back({j, 1 - point[static_cast<std::size_t>(j)]});
                    }
                }
                if (free.size() == 3) {
                    table.addClique(dom, {free[0], free[1]}, false, step);
                    table.addClique(dom, {free[0], free[2]}, false, step);
                    table.addClique(dom, {free[1], free[2]}, false, step);
                }
                const std::size_t before = table.getCliqueExtensions().size();
                table.runCliqueMerging(dom, 100);
                lifted += static_cast<Index>(table.getCliqueExtensions().size() - before);
            } else {
                std::vector<std::uint8_t> keep(static_cast<std::size_t>(kCols));
                for (Index j = 0; j < kCols; ++j) {
                    keep[static_cast<std::size_t>(j)] =
                        !dom.isFixed(j) && table.getSubstitution(j) == nullptr ? 1 : 0;
                }
                table.rebuild(keep);
            }
            table.cleanupFixed(dom);
            REQUIRE_FALSE(dom.infeasible());
            check_lists();
        }
    }
    CHECK(lifted > 20);
    CHECK(compared > 10000);
}

TEST_CASE("PresolveCliqueTable: merging lifts a neighbour however many cliques it is in",
          "[presolve][clique_table]") {
    // Issue #878. The row x0 + x1 <= 1 and a clique of x0 and x2, with x1 and
    // x2 in wide cliques of their own besides. Whether x2 joins the row turns
    // on one lookup of x1 and x2: with few wide cliques x1's are marked, and
    // x2's read for a mark; with many for x2 they are searched instead, and
    // with many for x1 none is marked.
    const auto [own1, own2] =
        GENERATE(std::pair<Index, Index>{2, 2}, std::pair<Index, Index>{2, 60},
                 std::pair<Index, Index>{40, 2}, std::pair<Index, Index>{40, 60});
    const Index joint = GENERATE(0, 2, 3);  // The size of x1 and x2's clique, 0 for none.
    CAPTURE(own1, own2, joint);
    constexpr Index kWidth = 20;
    const Index n = 4 + kWidth * (own1 + own2);
    PresolveCliqueTable table(n);
    TestDomain dom(n, table);
    Index next = 4;
    for (const auto& [col, own] : {std::pair{Index{1}, own1}, std::pair{Index{2}, own2}}) {
        for (Index c = 0; c < own; ++c) {
            std::vector<CV> clique{CV{col, 1}};
            for (Index k = 0; k < kWidth; ++k) {
                clique.push_back(CV{next++, 1});
            }
            table.addClique(dom, clique);
        }
    }
    table.addClique(dom, {CV{0, 1}, CV{1, 1}}, false, 0);
    table.addClique(dom, {CV{0, 1}, CV{2, 1}});
    if (joint == 2) {
        table.addClique(dom, {CV{1, 1}, CV{2, 1}});
    } else if (joint == 3) {
        table.addClique(dom, {CV{1, 1}, CV{2, 1}, CV{3, 1}});
    }
    table.runCliqueMerging(dom, 100);
    REQUIRE_FALSE(dom.infeasible());

    const auto& extensions = table.getCliqueExtensions();
    REQUIRE(extensions.size() == (joint == 0 ? 0 : 1));
    if (joint != 0) {
        CHECK(extensions[0].first == 0);
        CHECK(extensions[0].second == CV{2, 1});
    }
}

TEST_CASE("PresolveCliqueTable: separateCliques finds a random graph's largest cliques",
          "[presolve][clique_table]") {
    // Issue #917. Columns 0-19 have the value 0.4 and 20-39 zero. With `wide`,
    // a clique of 1500 more columns holds two of them, so that their
    // neighbours are looked up one by one, not marked.
    const bool wide = GENERATE(false, true);
    const auto seed = GENERATE(1U, 2U, 3U, 4U, 5U);
    CAPTURE(wide, seed);
    constexpr Index kSearched = 40;
    constexpr Index kPositive = 20;
    const Index n = wide ? kSearched + 1500 : kSearched;
    PresolveCliqueTable table(n);
    TestDomain dom(n, table);
    std::vector<std::vector<bool>> edge(static_cast<std::size_t>(n),
                                        std::vector<bool>(static_cast<std::size_t>(n)));
    const auto adjacent = [&](Index a, Index b) {
        return edge[static_cast<std::size_t>(a)][static_cast<std::size_t>(b)];
    };
    const auto add = [&](const std::vector<Index>& cols) {
        std::vector<CV> clique;
        for (const Index a : cols) {
            clique.push_back(CV{a, 1});
            for (const Index b : cols) {
                edge[static_cast<std::size_t>(a)][static_cast<std::size_t>(b)] = a != b;
            }
        }
        table.addClique(dom, clique);
    };
    std::mt19937 rng(seed);
    for (Index c = 0; c < 90; ++c) {
        std::set<Index> cols;
        while (cols.size() < 2 + static_cast<std::size_t>(c % 4)) {
            cols.insert(static_cast<Index>(rng() % kSearched));
        }
        add({cols.begin(), cols.end()});
    }
    if (wide) {
        std::vector<Index> cols{0, 1};
        for (Index j = kSearched; j < n; ++j) {
            cols.push_back(j);
        }
        add(cols);
    }
    REQUIRE_FALSE(dom.infeasible());

    // The most positive columns in one clique, over every clique of them.
    std::size_t largest = 0;
    const auto grow = [&](const auto& self, std::size_t size,
                          const std::vector<Index>& rest) -> void {
        largest = std::max(largest, size);
        for (std::size_t i = 0; i < rest.size(); ++i) {
            std::vector<Index> next;
            for (std::size_t k = i + 1; k < rest.size(); ++k) {
                if (adjacent(rest[i], rest[k])) {
                    next.push_back(rest[k]);
                }
            }
            self(self, size + 1, next);
        }
    };
    std::vector<Index> cols(static_cast<std::size_t>(kSearched));
    std::iota(cols.begin(), cols.end(), 0);
    grow(grow, 0, {cols.begin(), cols.begin() + kPositive});
    REQUIRE(largest >= 3);

    std::vector<Real> sol(static_cast<std::size_t>(n), 0.0);
    std::fill_n(sol.begin(), kPositive, 0.4);
    std::int64_t queries = 0;
    const auto cliques = table.separateCliques(dom, sol, cols, 1e-6, 1000000, queries);
    CHECK(queries > 0);
    REQUIRE_FALSE(cliques.empty());
    for (const std::vector<CV>& clique : cliques) {
        const auto joins = [&](Index j) {
            return std::ranges::all_of(clique, [&](CV v) { return adjacent(v.col, j); });
        };
        CHECK(static_cast<std::size_t>(std::ranges::count_if(
                  clique, [](CV v) { return v.col < kPositive; })) == largest);
        for (const CV a : clique) {
            for (const CV b : clique) {
                CHECK((a == b || adjacent(a.col, b.col)));
            }
        }
        CHECK(std::ranges::none_of(cols, joins));  // Nothing is left to extend it by.
    }
}
