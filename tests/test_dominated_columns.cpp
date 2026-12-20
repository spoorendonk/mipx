#include "mipx/lp_problem.h"
#include "presolve/dominated_columns.h"

#include <algorithm>
#include <catch2/catch_test_macros.hpp>
#include <cmath>
#include <cstdint>
#include <limits>
#include <optional>
#include <random>
#include <utility>
#include <vector>

using namespace mipx;

namespace {

constexpr std::int64_t kNoLimit = std::numeric_limits<std::int64_t>::max() / 2;
constexpr VarType kB = VarType::Binary;
constexpr VarType kI = VarType::Integer;
constexpr VarType kC = VarType::Continuous;

using Fixings = std::vector<std::pair<Index, Real>>;

/// A minimization over a dense row matrix.
struct Model {
    std::vector<Real> cost;
    std::vector<Real> lower;
    std::vector<Real> upper;
    std::vector<VarType> type;
    std::vector<std::vector<Real>> rows;
    std::vector<Real> row_lower;
    std::vector<Real> row_upper;
};

DominatedColumns find(const Model& m, std::int64_t work_limit = kNoLimit) {
    LpProblem lp;
    lp.num_cols = static_cast<Index>(m.cost.size());
    lp.num_rows = static_cast<Index>(m.rows.size());
    lp.obj.assign(m.cost.size(), 0.0);
    lp.col_lower = m.lower;
    lp.col_upper = m.upper;
    lp.col_type = m.type;
    lp.row_lower = m.row_lower;
    lp.row_upper = m.row_upper;
    std::vector<Triplet> entries;
    for (Index i = 0; i < lp.num_rows; ++i) {
        for (Index j = 0; j < lp.num_cols; ++j) {
            if (m.rows[i][j] != 0.0) {
                entries.push_back({i, j, m.rows[i][j]});
            }
        }
    }
    lp.matrix = SparseMatrix(lp.num_rows, lp.num_cols, std::move(entries));
    return findDominatedColumns(lp, m.cost, work_limit, {});
}

/// The least cost over the continuous columns (at most two, `free`), the
/// others at their values in `x`: at a vertex, as the bounds are finite.
std::optional<Real> bestVertex(const Model& m, std::vector<Real>& x,
                               const std::vector<Index>& free) {
    constexpr Real kTol = 1e-9;
    struct Line {
        Real a, b, c;  // a u + b v = c
    };
    std::vector<Line> lines;
    const auto at = [&](const std::vector<Real>& row, std::size_t f) {
        return f < free.size() ? row[free[f]] : 0.0;
    };
    const auto addLines = [&](Real a, Real b, Real lo, Real up) {
        for (const Real side : {lo, up}) {
            if (std::isfinite(side) && (a != 0.0 || b != 0.0)) {
                lines.push_back({a, b, side});
            }
        }
    };
    for (std::size_t i = 0; i < m.rows.size(); ++i) {
        Real rest = 0.0;
        for (std::size_t j = 0; j < x.size(); ++j) {
            rest += std::find(free.begin(), free.end(), static_cast<Index>(j)) == free.end()
                        ? m.rows[i][j] * x[j]
                        : 0.0;
        }
        addLines(at(m.rows[i], 0), at(m.rows[i], 1), m.row_lower[i] - rest, m.row_upper[i] - rest);
    }
    for (std::size_t f = 0; f < 2; ++f) {
        const bool real = f < free.size();
        addLines(f == 0 ? 1.0 : 0.0, f == 1 ? 1.0 : 0.0, real ? m.lower[free[f]] : 0.0,
                 real ? m.upper[free[f]] : 0.0);
    }
    std::optional<Real> best;
    for (std::size_t p = 0; p < lines.size(); ++p) {
        for (std::size_t q = p + 1; q < lines.size(); ++q) {
            const Real det = lines[p].a * lines[q].b - lines[q].a * lines[p].b;
            if (det == 0.0) {
                continue;
            }
            const Real u = (lines[p].c * lines[q].b - lines[q].c * lines[p].b) / det;
            const Real v = (lines[p].a * lines[q].c - lines[q].a * lines[p].c) / det;
            for (std::size_t f = 0; f < free.size(); ++f) {
                x[free[f]] = f == 0 ? u : v;
            }
            bool feasible =
                (!free.empty() || std::abs(u) <= kTol) && (free.size() > 1 || std::abs(v) <= kTol);
            Real cost = 0.0;
            for (std::size_t j = 0; j < x.size(); ++j) {
                feasible = feasible && x[j] >= m.lower[j] - kTol && x[j] <= m.upper[j] + kTol;
                cost += m.cost[j] * x[j];
            }
            for (std::size_t i = 0; feasible && i < m.rows.size(); ++i) {
                Real activity = 0.0;
                for (std::size_t j = 0; j < x.size(); ++j) {
                    activity += m.rows[i][j] * x[j];
                }
                feasible = activity >= m.row_lower[i] - kTol && activity <= m.row_upper[i] + kTol;
            }
            if (feasible && (!best || cost < *best)) {
                best = cost;
            }
        }
    }
    return best;
}

/// The optimal cost, by trying every integer point; nothing if infeasible.
std::optional<Real> optimum(const Model& m) {
    std::vector<Index> free;
    std::vector<Index> whole;
    for (std::size_t j = 0; j < m.cost.size(); ++j) {
        (m.type[j] == kC ? free : whole).push_back(static_cast<Index>(j));
    }
    REQUIRE(free.size() <= 2);
    std::vector<Real> x = m.lower;
    std::optional<Real> best;
    while (true) {
        if (const std::optional<Real> cost = bestVertex(m, x, free);
            cost && (!best || *cost < *best)) {
            best = cost;
        }
        std::size_t d = 0;
        for (; d < whole.size(); ++d) {
            const Index j = whole[d];
            if (x[j] + 1.0 <= m.upper[j]) {
                x[j] += 1.0;
                break;
            }
            x[j] = m.lower[j];
        }
        if (d == whole.size()) {
            return best;
        }
    }
}

/// Fix what is found and check that the optimum stays. Returns the number of
/// columns fixed.
std::size_t checkOptimumKept(const Model& m) {
    const DominatedColumns found = find(m);
    Model fixed = m;
    std::vector<int> times(m.cost.size(), 0);
    for (const auto& [j, value] : found.fixed) {
        CHECK(++times[j] == 1);
        CHECK((value == m.lower[j] || value == m.upper[j]));
        fixed.lower[j] = value;
        fixed.upper[j] = value;
    }
    if (!found.fixed.empty()) {
        const std::optional<Real> before = optimum(m);
        const std::optional<Real> after = optimum(fixed);
        CHECK(before.has_value() == after.has_value());
        if (before && after) {
            CHECK(std::abs(*before - *after) <= 1e-7);
        }
    }
    return found.fixed.size();
}

/// x0 + x1 + x2 <= 2 with costs -2, -1 and -1 and bounds [0, 2]: the row
/// implies x0 <= 2, and x0 dominates the other two.
Model capacityModel() {
    return {{-2, -1, -1}, {0, 0, 0}, {2, 2, 2}, {kI, kI, kI}, {{1, 1, 1}}, {-kInf}, {2}};
}

}  // namespace

TEST_CASE("Dominated columns: an implied bound fixes the dominated columns", "[presolve]") {
    Model m = capacityModel();
    CHECK(find(m).fixed == Fixings{{1, 0.0}, {2, 0.0}});
    SECTION("not once the row no longer implies the bound") {
        // x1 and x2 are still fixed if x0 has no bound at all.
        m.row_upper = {3};
        CHECK(find(m).fixed.empty());
        m.upper[0] = kInf;
        CHECK(find(m).fixed == Fixings{{1, 0.0}, {2, 0.0}});
    }
    SECTION("the column of least cost stays") {
        // The row implies x1 <= 2 too, so x1 fixes x0 and its equal x2.
        m.cost = {-1, -2, -2};
        CHECK(find(m).fixed == Fixings{{0, 0.0}, {2, 0.0}});
    }
    SECTION("a column without the bound lets the other go to its own") {
        // x1 can always make room for x0. Its bound 2 is implied too, so it
        // fixes its equal x2.
        m.lower[1] = -kInf;
        CHECK(find(m).fixed == Fixings{{0, 2.0}, {2, 0.0}});
        m.upper[0] = kInf;  // Neither of the two has a bound to go to.
        CHECK(find(m).fixed == Fixings{{2, 0.0}});
    }
}

TEST_CASE("Dominated columns: of equal columns one stays", "[presolve]") {
    Model m = capacityModel();
    m.cost = {-1, -1, -1};
    CHECK(find(m).fixed == Fixings{{1, 0.0}, {2, 0.0}});
    CHECK(checkOptimumKept(m) == 2);
}

TEST_CASE("Dominated columns: a chain keeps its head", "[presolve]") {
    // x2 dominates x1, which dominates x0. x1 is gone before it can fix x2.
    Model m = capacityModel();
    m.cost = {-1, -2, -3};
    const Fixings fixed = find(m).fixed;
    CHECK(fixed.size() == 2);
    CHECK(std::none_of(fixed.begin(), fixed.end(), [](const auto& f) { return f.first == 2; }));
    CHECK(checkOptimumKept(m) == 2);
}

TEST_CASE("Dominated columns: a negated column goes to its other bound", "[presolve]") {
    // x0 - x1 <= 1 and x1 <= 1 imply x0 <= 2. Raising both by the same amount
    // keeps the row and costs -1 + 0.5.
    const Model m = {{-1, 0.5}, {0, 0}, {2, 1}, {kI, kB}, {{1, -1}}, {-kInf}, {1}};
    CHECK(find(m).fixed == Fixings{{1, 1.0}});
    CHECK(checkOptimumKept(m) == 1);
    // The mirror image: both signs of every column turned round.
    const Model mirror = {{1, -0.5}, {-2, -1}, {0, 0}, {kI, kI}, {{-1, 1}}, {-kInf}, {1}};
    CHECK(find(mirror).fixed == Fixings{{1, -1.0}});
    CHECK(checkOptimumKept(mirror) == 1);
}

TEST_CASE("Dominated columns: a covering column at 1 sends those it covers to 0", "[presolve]") {
    // x0 is in both covering rows, x1 and x2 in one each. x3 and x4 keep the
    // rows from implying x1 >= 0 and x2 >= 0, and the last row keeps them out
    // of the comparison.
    Model m = {{2, 2, 2, 0, 0},
               {0, 0, 0, 0, 0},
               {1, 1, 1, 1, 1},
               {kB, kB, kB, kB, kB},
               {{1, 1, 0, 1, 0}, {1, 0, 1, 0, 1}, {0, 0, 0, 1, 1}},
               {1, 1, -kInf},
               {kInf, kInf, 1}};
    SECTION("at no greater cost") {
        CHECK(find(m).fixed == Fixings{{1, 0.0}, {2, 0.0}});
        CHECK(checkOptimumKept(m) == 2);
    }
    SECTION("not if it is the dearer one") {
        m.cost[1] = 1;
        CHECK(find(m).fixed == Fixings{{2, 0.0}});
        CHECK(checkOptimumKept(m) == 1);
    }
    SECTION("not if a row needs more: it goes to 1 itself") {
        // Without x1, the first row needs both x0 and x3.
        m.row_lower[0] = 2;
        CHECK(find(m).fixed == Fixings{{0, 1.0}});
        CHECK(checkOptimumKept(m) == 1);
    }
}

TEST_CASE("Dominated columns: of equal covering columns one stays", "[presolve]") {
    // Each could go for another. The last two are a pair whose rows imply
    // their bounds, so one goes to 1.
    const Model m = {{1, 1, 1, 1},   {0, 0, 0, 0}, {1, 1, 1, 1}, {kB, kB, kB, kB},
                     {{1, 1, 1, 1}}, {1},          {kInf}};
    const Fixings fixed = find(m).fixed;
    CHECK(fixed.size() == 3);
    CHECK(std::count_if(fixed.begin(), fixed.end(),
                        [](const auto& f) { return f.second == 1.0; }) == 1);
    CHECK(checkOptimumKept(m) == 3);
}

TEST_CASE("Dominated columns: one of the two is at its bound either way", "[presolve]") {
    // x0 + 3 x1 <= 3: x0 is 1 if x1 is 0, as nothing holds it back.
    Model m = {{-1, -1}, {0, 0}, {1, 1}, {kB, kB}, {{1, 3}}, {-kInf}, {3}};
    CHECK(find(m).fixed == Fixings{{0, 1.0}});
    CHECK(checkOptimumKept(m) == 1);
    SECTION("the dominated one, by a row") {
        // x2 may hold x0 back, but x0 at 1 leaves no room for x1. Without x1
        // and with x2 at 0, x0 goes to 1.
        m = {{-1, -1, -1}, {0, 0, 0}, {1, 1, 1}, {kB, kB, kB}, {{1, 3, 3}}, {-kInf}, {3}};
        CHECK(find(m).fixed == Fixings{{1, 0.0}, {0, 1.0}});
        CHECK(checkOptimumKept(m) == 2);
    }
    SECTION("the dominated one, as nothing holds it up") {
        // x0 at 1 meets the second row, and x1 costs something.
        m = {{1, 1, 0},  {0, 0, 0}, {1, 1, 1}, {kB, kB, kB}, {{1, 2, 3}, {1, 1, 1}},
             {-kInf, 1}, {5, kInf}};
        CHECK(find(m).fixed == Fixings{{1, 0.0}});
        CHECK(checkOptimumKept(m) == 1);
    }
    SECTION("not between an integer and a continuous column") {
        // x0 = 1 and x1 = 2/3 is the optimum.
        m.type = {kB, kC};
        CHECK(find(m).fixed.empty());
        m.type = {kC, kB};
        CHECK(find(m).fixed.empty());
    }
}

TEST_CASE("Dominated columns: equations need equal coefficients", "[presolve]") {
    Model m = {{-2, -1, 0}, {0, 0, 0}, {2, 2, 2}, {kI, kI, kI}, {{1, 1, 1}}, {2}, {2}};
    CHECK(find(m).fixed == Fixings{{1, 0.0}, {2, 0.0}});
    m.rows = {{1, 2, 2}};
    CHECK(find(m).fixed == Fixings{{2, 0.0}});  // by x1, whose bound 1 the row implies
    CHECK(checkOptimumKept(m) == 1);
    m.row_lower = {-kInf};
    CHECK(find(m).fixed == Fixings{{1, 0.0}, {2, 0.0}});
    CHECK(checkOptimumKept(m) == 2);
}

TEST_CASE("Dominated columns: an integer column does not dominate a continuous one", "[presolve]") {
    // 2 x0 + 2 x1 <= 3 has the optimum x0 = 1, x1 = 0.5.
    Model m = {{-2, -1}, {0, 0}, {1, 2}, {kI, kC}, {{2, 2}}, {-kInf}, {3}};
    CHECK(find(m).fixed.empty());
    m.type = {kC, kI};
    m.upper[0] = 1.5;
    CHECK(find(m).fixed == Fixings{{1, 0.0}});
    CHECK(checkOptimumKept(m) == 1);
}

TEST_CASE("Dominated columns: a pair is found whichever way its row is written", "[presolve]") {
    // With the row as 2 x0 + 2 x1 = 3 x0 rises in it, else it falls.
    Model m = {{-2, -1}, {0, 0}, {1.5, 2}, {kC, kI}, {{2, 2}}, {3}, {3}};
    CHECK(find(m).fixed == Fixings{{1, 0.0}});
    m.rows = {{-2, -2}};
    m.row_lower = {-3};
    m.row_upper = {-3};
    CHECK(find(m).fixed == Fixings{{1, 0.0}});
    CHECK(checkOptimumKept(m) == 1);
}

TEST_CASE("Dominated columns: a covering column without an upper bound", "[presolve]") {
    // x0 can always take over from the dearer x1.
    Model m = {{1, 2}, {0, 0}, {kInf, 1}, {kI, kI}, {{1, 1}}, {1}, {kInf}};
    CHECK(find(m).fixed == Fixings{{1, 0.0}});
    m.type = {kC, kI};
    CHECK(find(m).fixed == Fixings{{1, 0.0}});
    // Not x1 at 0.5, where x0 would have to rise by a half.
    m.type = {kI, kC};
    CHECK(find(m).fixed.empty());
}

TEST_CASE("Dominated columns: an integer column is fixed at a whole bound only", "[presolve]") {
    Model m = capacityModel();
    m.lower = {0, 0.5, 0.0};
    CHECK(find(m).fixed == Fixings{{2, 0.0}});
}

TEST_CASE("Dominated columns: the work limit stops the search", "[presolve]") {
    const DominatedColumns none = find(capacityModel(), 0);
    CHECK(none.stopped);
    CHECK(none.fixed.empty());
    CHECK_FALSE(find(capacityModel()).stopped);
}

TEST_CASE("Dominated columns: the optimum stays on random models", "[presolve]") {
    // Six columns of up to three values, at most two of them continuous, in
    // rows of every sense. Half of the columns are another column with some
    // entries moved, or none, so that domination, chains and equal columns
    // are common.
    std::mt19937 rng(966);
    const auto pick = [&](int lo, int up) {
        return std::uniform_int_distribution<int>(lo, up)(rng);
    };
    std::size_t fixed = 0;
    std::size_t models = 0;
    for (int t = 0; t < 4000; ++t) {
        const int num_rows = pick(1, 4);
        Model m;
        m.rows.assign(static_cast<std::size_t>(num_rows), std::vector<Real>(6, 0.0));
        int continuous = 0;
        // Whole models of covering or packing rows at times.
        const int shape = pick(0, 3);
        for (int j = 0; j < 6; ++j) {
            const int copy = j > 0 && pick(0, 1) == 1 ? pick(0, j - 1) : -1;
            const bool real = continuous < 2 && pick(0, 3) == 0;
            continuous += real ? 1 : 0;
            m.type.push_back(real ? kC : kI);
            const int lower = shape < 2 ? 0 : pick(-1, 1);
            m.lower.push_back(lower);
            m.upper.push_back(lower + (shape < 2 ? 1 : pick(1, 2)));
            m.cost.push_back(copy >= 0 ? m.cost[copy] + pick(0, 1) : pick(shape == 0 ? 0 : -3, 3));
            for (auto& row : m.rows) {
                row[j] = copy >= 0 ? row[copy] : shape < 2 ? pick(0, 1) : pick(-2, 2);
                row[j] += copy >= 0 && pick(0, 5) == 0 ? pick(-1, 1) : 0;
            }
        }
        for (int i = 0; i < num_rows; ++i) {
            const int sense = shape < 2 ? shape : pick(0, 3);
            const Real side = shape < 2 ? 1.0 : pick(-2, 4);
            m.row_lower.push_back(sense == 1 ? -kInf : side);
            m.row_upper.push_back(sense == 0 ? kInf : sense == 3 ? side + 1.0 : side);
        }
        INFO("model " << t);
        const std::size_t n = checkOptimumKept(m);
        fixed += n;
        models += n > 0 ? 1 : 0;
    }
    CAPTURE(fixed, models);
    CHECK(models > 200);
}
