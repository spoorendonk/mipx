#include "presolve/presolve_clique_table.h"

#include <catch2/catch_test_macros.hpp>
#include <cstddef>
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
