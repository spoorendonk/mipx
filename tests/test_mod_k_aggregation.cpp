// Mod-k cuts from aggregated LP rows (src/cuts/mod_k_aggregation.cpp) and the
// transformed LP they are built in (src/cuts/transformed_lp.h), #755.

#include "cuts/transformed_lp.h"
#include "mipx/dual_simplex.h"
#include "mipx/mip_solver.h"
#include "mipx/separators.h"
#include "mipx/variable_bounds.h"
#include "portable_random.h"

#include <algorithm>
#include <array>
#include <catch2/catch_test_macros.hpp>
#include <catch2/generators/catch_generators.hpp>
#include <catch2/matchers/catch_matchers_floating_point.hpp>
#include <cmath>
#include <cstddef>
#include <random>
#include <span>
#include <string>
#include <utility>
#include <vector>

using namespace mipx;
using Catch::Matchers::WithinAbs;

namespace {

using Point = std::vector<Real>;

CutFamilyConfig onlyModKAggregation() {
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
    config.intersection_cut = false;
    config.multi_row = false;
    config.flow_cover = false;
    config.mod_k = true;
    config.mod_k_aggregation = true;
    return config;
}

struct RowSpec {
    std::vector<Real> coefs;  // dense
    Real lower = -kInf;
    Real upper = kInf;
};

LpProblem makeProblem(std::vector<Real> obj, std::vector<Real> lower, std::vector<Real> upper,
                      std::vector<VarType> types, const std::vector<RowSpec>& rows) {
    LpProblem problem;
    problem.name = "mod_k_aggregation";
    problem.sense = Sense::Minimize;
    problem.num_cols = static_cast<Index>(obj.size());
    problem.num_rows = static_cast<Index>(rows.size());
    problem.obj = std::move(obj);
    problem.col_lower = std::move(lower);
    problem.col_upper = std::move(upper);
    problem.col_type = std::move(types);
    std::vector<Triplet> entries;
    for (Index j = 0; j < problem.num_cols; ++j) {
        problem.col_names.push_back("x" + std::to_string(j));
    }
    for (Index i = 0; i < problem.num_rows; ++i) {
        const RowSpec& row = rows[i];
        problem.row_lower.push_back(row.lower);
        problem.row_upper.push_back(row.upper);
        problem.row_names.push_back("r" + std::to_string(i));
        for (Index j = 0; j < problem.num_cols; ++j) {
            if (row.coefs[j] != 0.0) {
                entries.push_back({i, j, row.coefs[j]});
            }
        }
    }
    problem.matrix = SparseMatrix(problem.num_rows, problem.num_cols, std::move(entries));
    return problem;
}

Real dot(std::span<const Index> inds, std::span<const Real> vals, std::span<const Real> x) {
    Real sum = 0.0;
    for (std::size_t p = 0; p < inds.size(); ++p) {
        sum += vals[p] * x[inds[p]];
    }
    return sum;
}

// Columns of the random models: binaries 0 and 1, general integers 2 and 3,
// continuous 4 and 5.
constexpr std::size_t kCols = 6;
constexpr std::size_t kInts = 4;

struct RandomModel {
    LpProblem problem;
    std::vector<RowSpec> rows;
    VariableBoundStore bounds;
};

/// Rows of every sense that hold at a random point, and variable bounds, each
/// also a row of the model: x4 <= u x0, and x5 >= x1 or x3 <= u x1.
RandomModel randomModel(std::mt19937& rng) {
    auto draw = [&](int lo, int hi) { return static_cast<Real>(test::drawInt(rng, lo, hi)); };
    const std::vector<Real> lower = {0.0, 0.0, draw(-2, 0), 0.0, 0.0, draw(-1, 0)};
    const std::vector<Real> upper = {1.0, 1.0, draw(1, 3), draw(2, 4), draw(2, 3), 2.5};

    RandomModel model;
    model.bounds.init(static_cast<Index>(kCols));
    model.rows.push_back({{-upper[4], 0.0, 0.0, 0.0, 1.0, 0.0}, -kInf, 0.0});
    model.bounds.addVUB(4, 0, upper[4], 0.0);
    if (draw(0, 1) == 0.0) {
        model.rows.push_back({{0.0, -1.0, 0.0, 0.0, 0.0, 1.0}, 0.0, kInf});
        model.bounds.addVLB(5, 1, 1.0, 0.0);
    } else {
        model.rows.push_back({{0.0, -upper[3], 0.0, 1.0, 0.0, 0.0}, -kInf, 0.0});
        model.bounds.addVUB(3, 1, upper[3], 0.0);
    }

    // The point the rows hold at; it meets the variable bounds too.
    const Point witness = {1.0,
                           1.0,
                           draw(static_cast<int>(lower[2]), static_cast<int>(upper[2])),
                           draw(0, static_cast<int>(upper[3])),
                           1.0,
                           1.0};
    const int num_rows = static_cast<int>(draw(2, 4));
    for (int i = 0; i < num_rows; ++i) {
        RowSpec row;
        row.coefs.resize(kCols);
        Real activity = 0.0;
        for (std::size_t j = 0; j < kCols; ++j) {
            if (j < kInts) {
                row.coefs[j] = draw(-3, 7);
            } else {
                const Real coef = draw(-1, 1);
                row.coefs[j] = draw(0, 2) == 0.0 ? coef : 0.0;
            }
            activity += row.coefs[j] * witness[j];
        }
        const int sense = static_cast<int>(draw(0, 4));
        if (sense <= 2) {
            row.upper = activity + draw(0, 1);
        } else if (sense == 3) {
            row.lower = activity - draw(0, 1);
        } else {
            row.lower = activity;
            row.upper = activity;
        }
        model.rows.push_back(std::move(row));
    }

    std::vector<Real> obj(kCols);
    for (Real& c : obj) {
        c = draw(-9, 4);
    }
    model.problem = makeProblem(std::move(obj), lower, upper,
                                {VarType::Binary, VarType::Binary, VarType::Integer,
                                 VarType::Integer, VarType::Continuous, VarType::Continuous},
                                model.rows);
    return model;
}

/// Every integer assignment with every vertex of the polygon it leaves the two
/// continuous columns: a linear inequality holds on the feasible set exactly
/// when it holds at these.
std::vector<Point> extremePoints(const RandomModel& model) {
    struct Line {  // a x4 + b x5 <= c
        Real a, b, c;
    };
    const LpProblem& p = model.problem;
    std::vector<Point> points;
    Point x(kCols);
    std::vector<Line> lines;
    auto addVertices = [&] {
        lines = {{1.0, 0.0, p.col_upper[4]},
                 {-1.0, 0.0, -p.col_lower[4]},
                 {0.0, 1.0, p.col_upper[5]},
                 {0.0, -1.0, -p.col_lower[5]}};
        for (const RowSpec& row : model.rows) {
            Real activity = 0.0;
            for (std::size_t j = 0; j < kInts; ++j) {
                activity += row.coefs[j] * x[j];
            }
            if (row.upper < kInf) {
                lines.push_back({row.coefs[4], row.coefs[5], row.upper - activity});
            }
            if (row.lower > -kInf) {
                lines.push_back({-row.coefs[4], -row.coefs[5], activity - row.lower});
            }
        }
        for (std::size_t s = 0; s < lines.size(); ++s) {
            for (std::size_t t = s + 1; t < lines.size(); ++t) {
                const Real det = lines[s].a * lines[t].b - lines[t].a * lines[s].b;
                if (det == 0.0) {
                    continue;
                }
                x[4] = (lines[s].c * lines[t].b - lines[t].c * lines[s].b) / det;
                x[5] = (lines[s].a * lines[t].c - lines[t].a * lines[s].c) / det;
                if (std::ranges::all_of(lines, [&](const Line& l) {
                        return l.a * x[4] + l.b * x[5] <= l.c + 1e-9;
                    })) {
                    points.push_back(x);
                }
            }
        }
    };
    for (x[0] = 0.0; x[0] <= 1.0; ++x[0]) {
        for (x[1] = 0.0; x[1] <= 1.0; ++x[1]) {
            for (x[2] = p.col_lower[2]; x[2] <= p.col_upper[2]; ++x[2]) {
                for (x[3] = p.col_lower[3]; x[3] <= p.col_upper[3]; ++x[3]) {
                    addVertices();
                }
            }
        }
    }
    return points;
}

Real maxActivity(const Cut& cut, const std::vector<Point>& points) {
    Real best = -kInf;
    for (const Point& x : points) {
        best = std::max(best, dot(cut.indices, cut.values, x));
    }
    return best;
}

/// x0 + x1 <= 1, x1 + x2 <= 1, x0 + x2 <= 1, maximising the sum: the LP
/// optimum is 1/2 everywhere, and only all three rows together give the cut
/// x0 + x1 + x2 <= 1.
LpProblem triangle() {
    return makeProblem({-1.0, -1.0, -1.0}, {0.0, 0.0, 0.0}, {1.0, 1.0, 1.0},
                       {VarType::Binary, VarType::Binary, VarType::Binary},
                       {{{1.0, 1.0, 0.0}, -kInf, 1.0},
                        {{0.0, 1.0, 1.0}, -kInf, 1.0},
                        {{1.0, 0.0, 1.0}, -kInf, 1.0}});
}

Int separateAt(const LpProblem& problem, SeparatorManager& manager, CutPool& pool) {
    DualSimplexSolver lp;
    lp.setVerbose(false);
    lp.load(problem);
    REQUIRE(lp.solve().status == Status::Optimal);
    manager.setConfig(onlyModKAggregation());
    CutSeparationStats stats;
    return manager.separate(lp, problem, lp.getPrimalValues(), pool, stats);
}

}  // namespace

TEST_CASE("Mod-k aggregation: three edges of a triangle give its clique cut", "[cuts][modk]") {
    CutPool pool;
    SeparatorManager manager;
    REQUIRE(separateAt(triangle(), manager, pool) >= 1);
    const Cut& cut = pool[0];
    CHECK(cut.family == CutFamily::ModK);
    CHECK(cut.indices == std::vector<Index>{0, 1, 2});
    CHECK(cut.lower == -kInf);
    for (Real v : cut.values) {
        CHECK_THAT(v / cut.values[0], WithinAbs(1.0, 1e-12));
    }
    CHECK_THAT(cut.upper / cut.values[0], WithinAbs(1.0, 1e-12));

    // The single-row mod-k it replaces finds nothing in these rows.
    DualSimplexSolver lp;
    lp.setVerbose(false);
    lp.load(triangle());
    REQUIRE(lp.solve().status == Status::Optimal);
    CutFamilyConfig single_row = onlyModKAggregation();
    single_row.mod_k_aggregation = false;
    SeparatorManager old_manager;
    old_manager.setConfig(single_row);
    CutPool old_pool;
    CutSeparationStats stats;
    CHECK(old_manager.separate(lp, triangle(), lp.getPrimalValues(), old_pool, stats) == 0);
}

TEST_CASE("Mod-k aggregation: a single row is divided by a larger k", "[cuts][modk]") {
    // 3 x0 + 3 x1 <= 4: no combination mod 2 has an odd right-hand side, and
    // mod 3 the row itself gives x0 + x1 <= 1. As a >= row it is the same cut.
    for (const Real sign : {1.0, -1.0}) {
        RowSpec row{{3.0 * sign, 3.0 * sign}, -kInf, kInf};
        (sign > 0.0 ? row.upper : row.lower) = 4.0 * sign;
        const LpProblem problem = makeProblem({-1.0, -1.0}, {0.0, 0.0}, {3.0, 3.0},
                                              {VarType::Integer, VarType::Integer}, {row});
        CutPool pool;
        SeparatorManager manager;
        INFO("sign " << sign);
        REQUIRE(separateAt(problem, manager, pool) >= 1);
        const Cut& cut = pool[0];
        REQUIRE(cut.indices == std::vector<Index>{0, 1});
        CHECK_THAT(cut.values[1] / cut.values[0], WithinAbs(1.0, 1e-12));
        CHECK_THAT(cut.upper / cut.values[0], WithinAbs(1.0, 1e-12));
    }
}

TEST_CASE("Mod-k aggregation: rows a cut may not use are left out", "[cuts][modk]") {
    SECTION("a row local to a subtree") {
        CutPool pool;
        SeparatorManager manager;
        manager.setLocalRows({1});
        CHECK(separateAt(triangle(), manager, pool) == 0);
    }

    // The first edge gains a fourth column at 1/2 and a right-hand side of 3/2.
    auto with_column = [](VarType type, Real lower, Real upper, Real cost) {
        return makeProblem({-1.0, -1.0, -1.0, cost}, {0.0, 0.0, 0.0, lower}, {1.0, 1.0, 1.0, upper},
                           {VarType::Binary, VarType::Binary, VarType::Binary, type},
                           {{{1.0, 1.0, 0.0, 1.0}, -kInf, 1.0 + lower},
                            {{0.0, 1.0, 1.0, 0.0}, -kInf, 1.0},
                            {{1.0, 0.0, 1.0, 0.0}, -kInf, 1.0}});
    };
    SECTION("a continuous column at its bound is shifted away") {
        CutPool pool;
        SeparatorManager manager;
        CHECK(separateAt(with_column(VarType::Continuous, 0.5, 2.0, 1.0), manager, pool) >= 1);
    }
    SECTION("a semicontinuous column") {
        CutPool pool;
        SeparatorManager manager;
        CHECK(separateAt(with_column(VarType::SemiContinuous, 0.5, 2.0, 1.0), manager, pool) == 0);
    }
}

TEST_CASE("Mod-k aggregation: cuts keep every feasible point", "[cuts][modk]") {
    const bool covers = GENERATE(false, true);  // lifted covers (#757)
    CutFamilyConfig config = onlyModKAggregation();
    config.cut_generation_covers = covers;
    std::mt19937 rng(755);
    Int cuts_checked = 0;
    Int later_cuts = 0;
    Int cuts_on_continuous = 0;
    Int tight_cuts = 0;
    for (int trial = 0; trial < 1500; ++trial) {
        const RandomModel model = randomModel(rng);
        DualSimplexSolver lp;
        lp.setVerbose(false);
        lp.load(model.problem);
        if (lp.solve().status != Status::Optimal) {
            continue;
        }
        const std::vector<Point> points = extremePoints(model);
        REQUIRE(!points.empty());

        SeparatorManager manager;
        manager.setConfig(config);
        if (trial % 4 != 0) {
            manager.setVariableBoundStore(&model.bounds);
        }
        // Later rounds aggregate the earlier rounds' cuts as well.
        for (int round = 0; round < 3; ++round) {
            CutPool pool;
            CutSeparationStats stats;
            manager.setGlobalRowCount(lp.numRows());
            const std::vector<Real> primals = lp.getPrimalValues();
            manager.separate(lp, model.problem, primals, pool, stats);
            if (pool.size() == 0) {
                break;
            }
            std::vector<Index> starts;
            std::vector<Index> indices;
            std::vector<Real> values;
            std::vector<Real> lower;
            std::vector<Real> upper;
            for (Index c = 0; c < pool.size(); ++c) {
                const Cut& cut = pool[c];
                const Real most = maxActivity(cut, points);
                INFO("covers " << covers << " trial " << trial << " round " << round << " cut " << c
                               << " reaches " << most << " of " << cut.upper);
                REQUIRE(cut.lower == -kInf);
                REQUIRE(most <= cut.upper + 1e-6 * std::max(1.0, std::abs(cut.upper)));
                REQUIRE(dot(cut.indices, cut.values, primals) > cut.upper);
                ++cuts_checked;
                later_cuts += round > 0 ? 1 : 0;
                tight_cuts += most >= cut.upper - 1e-6 ? 1 : 0;
                cuts_on_continuous +=
                    std::ranges::any_of(cut.indices, [](Index j) { return j >= 4; }) ? 1 : 0;

                starts.push_back(static_cast<Index>(indices.size()));
                indices.insert(indices.end(), cut.indices.begin(), cut.indices.end());
                values.insert(values.end(), cut.values.begin(), cut.values.end());
                lower.push_back(cut.lower);
                upper.push_back(cut.upper);
            }
            lp.addRows(starts, indices, values, lower, upper);
            if (lp.solve().status != Status::Optimal) {
                break;
            }
        }
    }
    INFO("covers " << covers << ", checked " << cuts_checked << ", from later rounds " << later_cuts
                   << ", on continuous " << cuts_on_continuous << ", tight " << tight_cuts);
    CHECK(cuts_checked > 500);
    CHECK(later_cuts > 100);
    CHECK(cuts_on_continuous > 50);
    CHECK(tight_cuts > 100);
}

TEST_CASE("CMIR delta search: lifted covers reach the separator", "[cuts][cmir][cover]") {
    CutFamilyConfig config = onlyModKAggregation();
    config.mod_k = false;
    config.mod_k_aggregation = false;
    config.cmir = true;
    config.cmir_delta_search = true;
    CutFamilyConfig with_covers = config;
    with_covers.cut_generation_covers = true;

    SECTION("an integral cover is not rescaled") {
        // The row's cover {x0, x1, x2}, lifted: x0 + x1 + x2 + x3 + 2 x4 <= 2.
        const LpProblem problem = makeProblem(
            {-5.0, -5.0, -4.0, -1.0, -1.0}, {0.0, 0.0, 0.0, 0.0, 0.0}, {1.0, 1.0, 1.0, 1.0, 1.0},
            std::vector<VarType>(5, VarType::Binary), {{{5.0, 5.0, 5.0, 8.0, 10.0}, -kInf, 14.0}});
        DualSimplexSolver lp;
        lp.setVerbose(false);
        lp.load(problem);
        REQUIRE(lp.solve().status == Status::Optimal);
        SeparatorManager manager;
        manager.setConfig(with_covers);
        CutPool pool;
        CutSeparationStats stats;
        REQUIRE(manager.separate(lp, problem, lp.getPrimalValues(), pool, stats) == 1);
        CHECK(pool[0].values == std::vector<Real>{1.0, 1.0, 1.0, 1.0, 2.0});
        CHECK(pool[0].upper == 2.0);
    }
    SECTION("cuts keep every feasible point") {
        std::mt19937 rng(757);
        Int cuts_checked = 0;
        Int changed = 0;
        for (int trial = 0; trial < 1500; ++trial) {
            const RandomModel model = randomModel(rng);
            DualSimplexSolver lp;
            lp.setVerbose(false);
            lp.load(model.problem);
            if (lp.solve().status != Status::Optimal) {
                continue;
            }
            const std::vector<Point> points = extremePoints(model);
            const std::vector<Real> primals = lp.getPrimalValues();
            CutPool pool;
            CutPool pool_without;
            CutSeparationStats stats;
            SeparatorManager manager;
            manager.setConfig(with_covers);
            manager.separate(lp, model.problem, primals, pool, stats);
            SeparatorManager manager_without;
            manager_without.setConfig(config);
            manager_without.separate(lp, model.problem, primals, pool_without, stats);
            bool same = pool.size() == pool_without.size();
            for (Index c = 0; c < pool.size(); ++c) {
                const Cut& cut = pool[c];
                INFO("trial " << trial << " cut " << c);
                REQUIRE(maxActivity(cut, points) <=
                        cut.upper + 1e-6 * std::max(1.0, std::abs(cut.upper)));
                ++cuts_checked;
                same = same && cut.values == pool_without[c].values;
            }
            changed += same ? 0 : 1;
        }
        INFO("checked " << cuts_checked << ", models changed " << changed);
        CHECK(cuts_checked > 500);
        CHECK(changed > 50);
    }
}

TEST_CASE("TransformedLp: transforming there and back only relaxes", "[cuts][modk]") {
    // Any inequality over the columns and slacks, transformed and written back
    // in the structural columns, must hold wherever it held before.
    std::mt19937 rng(7551);
    auto draw = [&](int lo, int hi) { return static_cast<Real>(test::drawInt(rng, lo, hi)); };
    Int checked = 0;
    Int binding = 0;
    for (int trial = 0; trial < 400; ++trial) {
        const RandomModel model = randomModel(rng);
        DualSimplexSolver lp;
        lp.setVerbose(false);
        lp.load(model.problem);
        if (lp.solve().status != Status::Optimal) {
            continue;
        }
        const std::vector<Point> points = extremePoints(model);
        const std::vector<Real> primals = lp.getPrimalValues();
        TransformedLp trans_lp(lp, model.problem, primals, &model.bounds,
                               tableau_detail::makeRowProvenance(lp, model.problem, -1, {}));
        const Index total = trans_lp.numCols() + trans_lp.numRows();

        // The columns and slacks at a point.
        auto extend = [&](const Point& x) {
            std::vector<Real> z(x.begin(), x.end());
            for (Index i = 0; i < trans_lp.numRows(); ++i) {
                const TransformedLp::Row row = trans_lp.row(i);
                z.push_back(dot(row.indices, row.values, x));
            }
            return z;
        };
        const std::vector<Real> z_lp = extend(primals);

        // One object for all: it keeps each column's last bound.
        for (int repeat = 0; repeat < 8; ++repeat) {
            std::vector<Index> base_inds;
            std::vector<Real> base_vals;
            for (Index j = 0; j < total; ++j) {
                const Real v = draw(-4, 4) / 2.0;
                if (v != 0.0 && draw(0, 1) == 0.0) {
                    base_inds.push_back(j);
                    base_vals.push_back(v);
                }
            }
            const Real base_rhs = dot(base_inds, base_vals, extend(points[trial % points.size()]));

            std::vector<Index> inds = base_inds;
            std::vector<Real> vals = base_vals;
            Real rhs = base_rhs;
            std::vector<Real> upper;
            std::vector<Real> solval;
            const bool want_positive = repeat % 2 == 0;
            bool ints_positive = want_positive;
            if (!trans_lp.transform(inds, vals, rhs, upper, solval, ints_positive,
                                    repeat % 4 < 2)) {
                continue;
            }
            REQUIRE(upper.size() == inds.size());
            Real activity = 0.0;
            for (std::size_t p = 0; p < inds.size(); ++p) {
                REQUIRE(solval[p] >= 0.0);
                REQUIRE(solval[p] <= upper[p] + 1e-6);
                if (ints_positive && trans_lp.isIntegral(inds[p])) {
                    REQUIRE(vals[p] > 0.0);
                }
                activity += vals[p] * solval[p];
            }
            INFO("trial " << trial << " repeat " << repeat);
            // At the LP point the slack can only have grown.
            REQUIRE(activity - rhs <= dot(base_inds, base_vals, z_lp) - base_rhs + 1e-5);

            if (!trans_lp.untransform(inds, vals, rhs)) {
                continue;
            }
            REQUIRE(std::ranges::all_of(inds, [&](Index j) { return j < trans_lp.numCols(); }));
            ++checked;
            for (const Point& x : points) {
                const Real before = dot(base_inds, base_vals, extend(x)) - base_rhs;
                const Real after = dot(inds, vals, x) - rhs;
                REQUIRE(after <= before + 1e-6);
                binding += after >= before - 1e-9 ? 1 : 0;
            }
        }
    }
    CHECK(checked > 1000);
    CHECK(binding > 1000);
}

TEST_CASE("TransformedLp: a column on its simple bound has its distance from that bound",
          "[cuts][modk]") {
    // x3 = 1 in [0, 2] has the variable bound x3 <= 2 x1 = 16/13, which is
    // closer than either simple bound. An integer column that no bound is
    // tight on is still measured from a simple one, so its value there is 1,
    // not the 3/13 to the variable bound (#810; HiGHS 1.16.1 reports 3/13).
    // Without an upper bound of its own it is measured from the lower one.
    const Real x3_upper = GENERATE(2.0, kInf);
    CAPTURE(x3_upper);
    const LpProblem problem =
        makeProblem({4.0, 2.0, -2.0, 0.0, -6.0, 1.0}, {0.0, 0.0, -1.0, 0.0, 0.0, 0.0},
                    {1.0, 1.0, 3.0, x3_upper, 3.0, 2.5},
                    {VarType::Binary, VarType::Binary, VarType::Integer, VarType::Integer,
                     VarType::Continuous, VarType::Continuous},
                    {{{-3.0, 0.0, 0.0, 0.0, 1.0, 0.0}, -kInf, 0.0},
                     {{0.0, -2.0, 0.0, 1.0, 0.0, 0.0}, -kInf, 0.0},
                     {{-2.0, 7.0, -3.0, 5.0, 0.0, -1.0}, 2.0, kInf},
                     {{2.0, 0.0, 0.0, 1.0, 0.0, 0.0}, -kInf, 3.0},
                     {{4.0, 6.0, 6.0, 4.0, 0.0, 0.0}, -kInf, 27.0},
                     {{3.0, -3.0, 5.0, 2.0, 0.0, 0.0}, 12.0, 12.0}});
    VariableBoundStore bounds;
    bounds.init(problem.num_cols);
    bounds.addVUB(4, 0, 3.0, 0.0);
    bounds.addVUB(3, 1, 2.0, 0.0);
    DualSimplexSolver lp;
    lp.setVerbose(false);
    lp.load(problem);
    REQUIRE(lp.solve().status == Status::Optimal);
    const std::vector<Real> primals = {1.0, 8.0 / 13.0, 23.0 / 13.0, 1.0, 3.0, 0.0};
    TransformedLp trans_lp(lp, problem, primals, &bounds,
                           tableau_detail::makeRowProvenance(lp, problem, -1, {}));

    // x2 + 2 x3 - 1.5 x5 + 0.5 s0 + s3 + 1.5 s5 <= 23.5, which the point
    // violates by 33/26.
    std::vector<Index> inds = {2, 3, 5, 6, 9, 11};
    std::vector<Real> vals = {1.0, 2.0, -1.5, 0.5, 1.0, 1.5};
    Real rhs = 23.5;
    std::vector<Real> upper;
    std::vector<Real> solval;
    bool ints_positive = false;
    REQUIRE(trans_lp.transform(inds, vals, rhs, upper, solval, ints_positive, false));

    Real activity = 0.0;
    bool found = false;
    for (std::size_t p = 0; p < inds.size(); ++p) {
        activity += vals[p] * solval[p];
        if (inds[p] == 3) {
            found = true;
            CHECK_THAT(solval[p], WithinAbs(1.0, 1e-9));
            CHECK(upper[p] == x3_upper);
        }
    }
    CHECK(found);
    CHECK_THAT(activity - rhs, WithinAbs(33.0 / 26.0, 1e-9));
}

TEST_CASE("MipSolver: mod-k aggregation keeps the optimum", "[cuts][modk]") {
    CHECK_FALSE(CutFamilyConfig{}.mod_k_aggregation);
    CHECK_FALSE(MipSolver{}.getCutFamilyConfig().mod_k_aggregation);

    const bool covers = GENERATE(false, true);  // lifted covers (#757)
    std::mt19937 rng(7552);
    for (int trial = 0; trial < 60; ++trial) {
        const RandomModel model = randomModel(rng);
        Real best = kInf;
        for (const Point& x : extremePoints(model)) {
            Real value = 0.0;
            for (std::size_t j = 0; j < kCols; ++j) {
                value += model.problem.obj[j] * x[j];
            }
            best = std::min(best, value);
        }
        MipSolver solver;
        solver.setVerbose(false);
        solver.setModKAggregation(true);
        solver.setCutGenerationCovers(covers);
        solver.load(model.problem);
        const auto result = solver.solve();
        INFO("covers " << covers << " trial " << trial);
        REQUIRE(result.status == Status::Optimal);
        CHECK_THAT(result.objective, WithinAbs(best, 1e-5));
    }
}
