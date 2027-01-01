// Validity audit by integer-point enumeration (#227).
//
// Every presolve reduction and node propagator is run on small random and
// hand-built models whose feasible sets can be listed in full. A reduction
// passes when no feasible point of the original is lost (or, for a dual
// reduction, when postsolve maps the reduced model's points back to feasible
// points of equal objective and the optimum is unchanged); a propagator passes
// when every feasible point inside the node's box stays inside the box it
// tightens to.
//
// A model has integral columns plus at most one continuous column. For each
// integral assignment the continuous column's feasible values form a union of
// intervals, computed exactly from the rows, so mixed models are enumerated
// too: free, half-bounded and semi-continuous columns included.

#include "../src/mip/conflict_ray.h"
#include "mipx/bound_conflict.h"
#include "mipx/clique_table.h"
#include "mipx/conflict_graph.h"
#include "mipx/domain.h"
#include "mipx/dual_simplex.h"
#include "mipx/implication_graph.h"
#include "mipx/mip_solver.h"
#include "mipx/mip_stats.h"
#include "mipx/objective_propagator.h"
#include "mipx/presolve.h"
#include "mipx/probing.h"
#include "mipx/reduced_cost_fixer.h"
#include "mipx/symmetry.h"
#include "mipx/variable_bounds.h"
#include "validity_rng.hpp"

#include <algorithm>
#include <array>
#include <catch2/catch_test_macros.hpp>
#include <catch2/generators/catch_generators.hpp>
#include <catch2/matchers/catch_matchers_floating_point.hpp>
#include <cmath>
#include <cstdlib>
#include <functional>
#include <random>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

using namespace mipx;
using Catch::Matchers::WithinAbs;

namespace {

constexpr Real kFeasTol = 1e-6;
constexpr Real kObjTol = 1e-6;
// Slack the enumeration gives a row, for the rounding of its activity.
constexpr Real kEnumRowTol = 1e-9;

struct Interval {
    Real lo;
    Real hi;
};

bool isIntegral(VarType t) {
    return t == VarType::Integer || t == VarType::Binary || t == VarType::SemiInteger;
}

bool isSemi(VarType t) {
    return t == VarType::SemiContinuous || t == VarType::SemiInteger;
}

// The values column j may take, ignoring integrality: one interval, or
// {0} and [L, U] for a semi-continuous or semi-integer column.
std::vector<Interval> columnDomain(const LpProblem& lp, Index j) {
    if (isSemi(lp.col_type[j])) {
        const Real semi_lower = !lp.col_semi_lower.empty() && lp.col_semi_lower[j] > 0.0
                                    ? lp.col_semi_lower[j]
                                    : std::max<Real>(0.0, lp.col_lower[j]);
        return {{0.0, 0.0}, {semi_lower, lp.col_upper[j]}};
    }
    return {{lp.col_lower[j], lp.col_upper[j]}};
}

std::vector<Real> integerValues(const std::vector<Interval>& domain) {
    std::vector<Real> values;
    for (const auto& iv : domain) {
        for (Real v = std::ceil(iv.lo - 1e-9); v <= iv.hi + 1e-9; v += 1.0) {
            values.push_back(v);
        }
    }
    std::sort(values.begin(), values.end());
    values.erase(std::unique(values.begin(), values.end()), values.end());
    return values;
}

Real objective(const LpProblem& lp, const std::vector<Real>& x) {
    Real value = lp.obj_offset;
    for (Index j = 0; j < lp.num_cols; ++j) {
        value += lp.obj[j] * x[j];
    }
    return value;
}

// Objective in minimization terms, so smaller is always better.
Real minTerms(const LpProblem& lp, Real value) {
    return lp.sense == Sense::Maximize ? -value : value;
}

bool pointFeasible(const LpProblem& lp, const std::vector<Real>& x, Real tol) {
    for (Index j = 0; j < lp.num_cols; ++j) {
        bool in_domain = false;
        for (const auto& iv : columnDomain(lp, j)) {
            in_domain = in_domain || (x[j] >= iv.lo - tol && x[j] <= iv.hi + tol);
        }
        if (!in_domain) {
            return false;
        }
        if (isIntegral(lp.col_type[j]) && std::abs(x[j] - std::round(x[j])) > tol) {
            return false;
        }
    }
    for (Index i = 0; i < lp.num_rows; ++i) {
        auto rv = lp.matrix.row(i);
        Real act = 0.0;
        for (Index k = 0; k < rv.size(); ++k) {
            act += rv.values[k] * x[rv.indices[k]];
        }
        if (act < lp.row_lower[i] - tol || act > lp.row_upper[i] + tol) {
            return false;
        }
    }
    return true;
}

std::string describe(const std::vector<Real>& x) {
    std::ostringstream os;
    for (Real v : x) {
        os << " " << v;
    }
    return os.str();
}

std::string describe(const LpProblem& lp) {
    std::ostringstream os;
    os.precision(std::numeric_limits<Real>::max_digits10);
    os << (lp.sense == Sense::Maximize ? "max" : "min");
    for (Index j = 0; j < lp.num_cols; ++j) {
        os << " " << lp.obj[j] << "*x" << j;
    }
    os << " + " << lp.obj_offset << "\n";
    for (Index i = 0; i < lp.num_rows; ++i) {
        auto rv = lp.matrix.row(i);
        os << "  " << lp.row_lower[i] << " <=";
        for (Index k = 0; k < rv.size(); ++k) {
            os << " " << rv.values[k] << "*x" << rv.indices[k];
        }
        os << " <= " << lp.row_upper[i] << "\n";
    }
    for (Index j = 0; j < lp.num_cols; ++j) {
        const char* type = "C";
        switch (lp.col_type[j]) {
            case VarType::Integer:
                type = "I";
                break;
            case VarType::Binary:
                type = "B";
                break;
            case VarType::SemiContinuous:
                type = "SC";
                break;
            case VarType::SemiInteger:
                type = "SI";
                break;
            default:
                break;
        }
        os << "  x" << j << " " << type << " [" << lp.col_lower[j] << ", " << lp.col_upper[j]
           << "]\n";
    }
    return os.str();
}

// Values (u, v) of the two continuous columns of a 2-D slice.
using Point2 = std::array<Real, 2>;

// A 2-D slice stands in for an infinite bound by this one, far past any
// vertex the audit's small models have, so its region is a polygon.
constexpr Real kSliceBox = 1e4;

// One integral assignment with the feasible values of the continuous column
// (`cont` < 0 when there is none, and then `cont_set` is empty). With two
// continuous columns, `cont2` is the second and `poly` the vertices, in
// order, of the convex region the pair may take (cut to kSliceBox);
// cont_set is then unused. Only the presolve audit builds models with two
// (doubleton aggregation needs them, #258): every other audit's models have
// at most one, so its slices are 1-D.
struct Slice {
    std::vector<Real> x;
    Index cont = -1;
    std::vector<Interval> cont_set;
    Index cont2 = -1;
    std::vector<Point2> poly;
};

// Keeps the part of the convex polygon where a*u + b*v >= r (within
// kEnumRowTol), one Sutherland-Hodgman step. A polygon an equality cut down
// to a segment or a point stays a list of points on it.
std::vector<Point2> clipHalfPlane(const std::vector<Point2>& poly, Real a, Real b, Real r) {
    std::vector<Point2> out;
    auto inside = [&](const Point2& p) { return a * p[0] + b * p[1] - r >= -kEnumRowTol; };
    for (std::size_t k = 0; k < poly.size(); ++k) {
        const Point2& p = poly[k];
        const Point2& q = poly[(k + 1) % poly.size()];
        if (inside(p)) {
            out.push_back(p);
        }
        if (inside(p) != inside(q)) {
            const Real sp = a * p[0] + b * p[1] - r;
            const Real sq = a * q[0] + b * q[1] - r;
            const Real t = sp / (sp - sq);
            out.push_back({p[0] + t * (q[0] - p[0]), p[1] + t * (q[1] - p[1])});
        }
    }
    return out;
}

// The region of (x[cont], x[cont2]) that keeps every row with the integral
// columns at x, inside the columns' bounds with each infinite one at `box`.
std::vector<Point2> slicePolygon(const LpProblem& lp, const std::vector<Real>& x, Index cont,
                                 Index cont2, Real box) {
    auto finite = [box](Real b) { return std::clamp(b, -box, box); };
    const Real ulo = finite(lp.col_lower[cont]);
    const Real uhi = finite(lp.col_upper[cont]);
    const Real vlo = finite(lp.col_lower[cont2]);
    const Real vhi = finite(lp.col_upper[cont2]);
    std::vector<Point2> poly = {{ulo, vlo}, {uhi, vlo}, {uhi, vhi}, {ulo, vhi}};
    for (Index i = 0; i < lp.num_rows && !poly.empty(); ++i) {
        auto rv = lp.matrix.row(i);
        Real act = 0.0;
        Real a = 0.0;
        Real b = 0.0;
        for (Index k = 0; k < rv.size(); ++k) {
            if (rv.indices[k] == cont) {
                a += rv.values[k];
            } else if (rv.indices[k] == cont2) {
                b += rv.values[k];
            } else {
                act += rv.values[k] * x[rv.indices[k]];
            }
        }
        if (a == 0.0 && b == 0.0) {
            if (act < lp.row_lower[i] - kEnumRowTol || act > lp.row_upper[i] + kEnumRowTol) {
                poly.clear();
            }
            continue;
        }
        if (std::isfinite(lp.row_lower[i])) {
            poly = clipHalfPlane(poly, a, b, lp.row_lower[i] - act);
        }
        if (std::isfinite(lp.row_upper[i]) && !poly.empty()) {
            poly = clipHalfPlane(poly, -a, -b, act - lp.row_upper[i]);
        }
    }
    return poly;
}

// Calls `fn` for every integral assignment that has a feasible completion.
// A model with two continuous columns needs `two_continuous`: the audits
// that read a slice's `cont_set` assume a 1-D slice, and refuse one.
void forEachFeasible(const LpProblem& lp, const std::function<void(const Slice&)>& fn,
                     bool two_continuous = false) {
    Index cont = -1;
    Index cont2 = -1;
    std::vector<std::vector<Real>> values(lp.num_cols);
    for (Index j = 0; j < lp.num_cols; ++j) {
        if (isIntegral(lp.col_type[j])) {
            values[j] = integerValues(columnDomain(lp, j));
            if (values[j].empty()) {
                return;
            }
        } else {
            // The enumeration handles two continuous columns, and two only
            // when neither is semi-continuous.
            REQUIRE(cont2 < 0);
            REQUIRE((cont < 0 || two_continuous));
            (cont < 0 ? cont : cont2) = j;
            values[j] = {0.0};
        }
    }
    if (cont2 >= 0) {
        REQUIRE(!isSemi(lp.col_type[cont]));
        REQUIRE(!isSemi(lp.col_type[cont2]));
    }

    Slice slice;
    slice.cont = cont;
    slice.cont2 = cont2;
    slice.x.assign(lp.num_cols, 0.0);
    std::vector<std::size_t> pos(lp.num_cols, 0);
    while (true) {
        for (Index j = 0; j < lp.num_cols; ++j) {
            slice.x[j] = values[j][pos[j]];
        }
        bool feasible = true;
        slice.cont_set = cont >= 0 && cont2 < 0 ? columnDomain(lp, cont) : std::vector<Interval>{};
        if (cont2 >= 0) {
            slice.poly = slicePolygon(lp, slice.x, cont, cont2, kSliceBox);
            feasible = !slice.poly.empty();
        }
        for (Index i = 0; i < lp.num_rows && feasible && cont2 < 0; ++i) {
            auto rv = lp.matrix.row(i);
            Real act = 0.0;
            Real c = 0.0;
            for (Index k = 0; k < rv.size(); ++k) {
                if (rv.indices[k] == cont) {
                    c += rv.values[k];
                } else {
                    act += rv.values[k] * slice.x[rv.indices[k]];
                }
            }
            if (c == 0.0) {
                feasible =
                    act >= lp.row_lower[i] - kEnumRowTol && act <= lp.row_upper[i] + kEnumRowTol;
                continue;
            }
            Real lo = (lp.row_lower[i] - act) / c;
            Real hi = (lp.row_upper[i] - act) / c;
            if (c < 0.0) {
                std::swap(lo, hi);
            }
            std::vector<Interval> kept;
            for (const auto& iv : slice.cont_set) {
                const Interval cut{std::max(iv.lo, lo), std::min(iv.hi, hi)};
                if (cut.lo <= cut.hi + 1e-9) {
                    kept.push_back({cut.lo, std::max(cut.lo, cut.hi)});
                }
            }
            slice.cont_set = std::move(kept);
            feasible = !slice.cont_set.empty();
        }
        if (feasible) {
            fn(slice);
        }

        Index j = 0;
        while (j < lp.num_cols && pos[j] + 1 == values[j].size()) {
            pos[j] = 0;
            ++j;
        }
        if (j == lp.num_cols) {
            break;
        }
        ++pos[j];
    }
}

// Concrete points of a slice: its endpoints, midpoints and a value near zero
// in each interval, so that checks see interior and boundary values alike.
// A 2-D slice gives its vertices, the midpoints of its edges and the mean
// of its vertices.
std::vector<std::vector<Real>> slicePoints(const Slice& s) {
    if (s.cont < 0) {
        return {s.x};
    }
    std::vector<std::vector<Real>> points;
    if (s.cont2 >= 0) {
        auto add2 = [&](const Point2& p) {
            auto x = s.x;
            x[s.cont] = p[0];
            x[s.cont2] = p[1];
            points.push_back(std::move(x));
        };
        Point2 mean = {0.0, 0.0};
        for (std::size_t k = 0; k < s.poly.size(); ++k) {
            const Point2& p = s.poly[k];
            const Point2& q = s.poly[(k + 1) % s.poly.size()];
            add2(p);
            add2({0.5 * (p[0] + q[0]), 0.5 * (p[1] + q[1])});
            mean[0] += p[0] / static_cast<Real>(s.poly.size());
            mean[1] += p[1] / static_cast<Real>(s.poly.size());
        }
        add2(mean);
        return points;
    }
    auto add = [&](Real v) {
        auto x = s.x;
        x[s.cont] = v;
        points.push_back(std::move(x));
    };
    for (const auto& iv : s.cont_set) {
        if (std::isfinite(iv.lo)) {
            add(iv.lo);
        }
        if (std::isfinite(iv.hi)) {
            add(iv.hi);
        }
        if (std::isfinite(iv.lo) && std::isfinite(iv.hi)) {
            add(0.5 * (iv.lo + iv.hi));
        }
        add(std::clamp<Real>(0.0, iv.lo, iv.hi));
    }
    return points;
}

// The best point of a slice; false when the continuous column is unbounded
// in the improving direction.
bool bestOfSlice(const LpProblem& lp, const Slice& s, std::vector<Real>& best) {
    best = s.x;
    if (s.cont < 0) {
        return true;
    }
    if (s.cont2 >= 0) {
        // A linear objective is best at a vertex; among the best, the one
        // nearest the origin. Bounded, the region's best vertex lies inside
        // kSliceBox, so a box twice as large finds the same value; unbounded,
        // it finds a better one.
        const Real cu = minTerms(lp, lp.obj[s.cont]);
        const Real cv = minTerms(lp, lp.obj[s.cont2]);
        auto bestVertex = [&](const std::vector<Point2>& poly) {
            Point2 arg = poly.front();
            for (const Point2& p : poly) {
                const Real d = cu * p[0] + cv * p[1] - (cu * arg[0] + cv * arg[1]);
                if (d < -1e-9 || (d <= 1e-9 && std::max(std::abs(p[0]), std::abs(p[1])) <
                                                   std::max(std::abs(arg[0]), std::abs(arg[1])))) {
                    arg = p;
                }
            }
            return arg;
        };
        const Point2 near = bestVertex(s.poly);
        const Point2 far = bestVertex(slicePolygon(lp, s.x, s.cont, s.cont2, 2.0 * kSliceBox));
        const Real near_value = cu * near[0] + cv * near[1];
        if (cu * far[0] + cv * far[1] < near_value - 1e-6 * (1.0 + std::abs(near_value))) {
            return false;
        }
        best[s.cont] = near[0];
        best[s.cont2] = near[1];
        return true;
    }
    const Real c = minTerms(lp, lp.obj[s.cont]);
    Real value = c > 0.0 ? kInf : -kInf;
    for (const auto& iv : s.cont_set) {
        if (c > 0.0) {
            value = std::min(value, iv.lo);
        } else if (c < 0.0) {
            value = std::max(value, iv.hi);
        } else {
            value = std::clamp<Real>(0.0, iv.lo, iv.hi);
        }
    }
    if (!std::isfinite(value)) {
        return false;
    }
    best[s.cont] = value;
    return true;
}

struct Enumeration {
    bool feasible = false;
    bool unbounded = false;
    Real best = kInf;  // Objective, in the model's own sense.
    std::vector<Real> argbest;
};

Enumeration enumerate(const LpProblem& lp, bool two_continuous = false) {
    Enumeration e;
    forEachFeasible(
        lp,
        [&](const Slice& s) {
            std::vector<Real> x;
            if (!bestOfSlice(lp, s, x)) {
                e.unbounded = true;
                return;
            }
            const Real value = objective(lp, x);
            if (!e.feasible || minTerms(lp, value) < minTerms(lp, e.best)) {
                e.best = value;
                e.argbest = x;
            }
            e.feasible = true;
        },
        two_continuous);
    return e;
}

// Whether x keeps every row but for the rounding of its activity (kExactTol,
// relative to its largest term).
bool keepsRowsExactly(const LpProblem& lp, const std::vector<Real>& x) {
    constexpr Real kExactTol = 1e-13;
    for (Index i = 0; i < lp.num_rows; ++i) {
        auto rv = lp.matrix.row(i);
        Real act = 0.0;
        Real size = 1.0;
        for (Index k = 0; k < rv.size(); ++k) {
            act += rv.values[k] * x[rv.indices[k]];
            size = std::max(size, std::abs(rv.values[k] * x[rv.indices[k]]));
        }
        if (act < lp.row_lower[i] - kExactTol * size || act > lp.row_upper[i] + kExactTol * size) {
            return false;
        }
    }
    return true;
}

// The best of the enumerated points that keep every row exactly: enumerate()
// also admits those up to kEnumRowTol past one.
Enumeration enumerateExact(const LpProblem& lp) {
    Enumeration e;
    forEachFeasible(
        lp,
        [&](const Slice& s) {
            std::vector<Real> x;
            if (!bestOfSlice(lp, s, x) || !keepsRowsExactly(lp, x)) {
                return;
            }
            const Real value = objective(lp, x);
            if (!e.feasible || minTerms(lp, value) < minTerms(lp, e.best)) {
                e.best = value;
                e.argbest = x;
            }
            e.feasible = true;
        },
        true);
    return e;
}

// `lp` with every row side moved out by `tol`.
LpProblem withRowSlack(LpProblem lp, Real tol) {
    for (Index i = 0; i < lp.num_rows; ++i) {
        lp.row_lower[i] -= tol;
        lp.row_upper[i] += tol;
    }
    return lp;
}

// `lp` with every row side moved out by what integer columns, each within the
// integrality tolerance of its value, can move the row. Each row takes moves of
// its own, so this allows more than feasibleWithinIntegrality.
LpProblem withIntegralitySlack(LpProblem lp) {
    constexpr Real kIntegralityTol = 1e-6;
    for (Index i = 0; i < lp.num_rows; ++i) {
        auto rv = lp.matrix.row(i);
        Real slack = 0.0;
        for (Index k = 0; k < rv.size(); ++k) {
            if (isIntegral(lp.col_type[rv.indices[k]])) {
                slack += kIntegralityTol * std::abs(rv.values[k]);
            }
        }
        lp.row_lower[i] -= slack;
        lp.row_upper[i] += slack;
    }
    return lp;
}

// ---- Models -----------------------------------------------------------------

struct ModelSpec {
    int min_int = 2;
    int max_int = 4;
    bool continuous = false;  // One continuous column: bounded, free, half-free or semi.
    bool semi_integer = false;
    bool objective = true;
    bool symmetric = false;   // Duplicate a column, so the model has a symmetry.
    int int_width = 3;        // General integer columns span up to this many units.
    bool equalities = false;  // Half the rows are equalities.
    bool tiny_coefs = false;  // Rows may carry one coefficient of 1e-9 to 1e-6.
    // Two continuous columns (bounded, free or half-free; no semi) instead of
    // the one above, and the first row an equality over that pair only: a
    // doubleton equation (#258). Only the presolve audit enumerates these.
    bool continuous_pair = false;
    // With continuous_pair, the pair's second column is a scaled copy of the
    // first in every row, half the time at the same cost ratio: parallel
    // columns (#308).
    bool parallel_pair = false;
};

/// A random model; `anchor_out`, when given, receives the point its rows
/// were drawn around (feasible unless a row's offset excludes it).
LpProblem randomModel(std::mt19937& rng, const ModelSpec& spec,
                      std::vector<Real>* anchor_out = nullptr) {
    auto uniform = [&](int lo, int hi) { return test::validityInt(rng, lo, hi); };
    auto chance = [&](double p) { return test::validityReal(rng, 0, 1) < p; };
    const std::vector<Real> int_coefs = {1, 2, 3, 5, 7, -1, -2, -3, -4, -7};
    const std::vector<Real> cont_coefs = {1, 2, 0.5, 1.5, -1, -2, -0.5, -3};

    LpProblem lp;
    lp.name = "validity";
    lp.sense = chance(0.5) ? Sense::Minimize : Sense::Maximize;
    const int n_int = uniform(spec.min_int, spec.max_int);
    auto addCol = [&](Real lb, Real ub, VarType type) {
        lp.col_lower.push_back(lb);
        lp.col_upper.push_back(ub);
        lp.col_type.push_back(type);
        lp.obj.push_back(spec.objective ? uniform(-4, 4) : 0.0);
        lp.col_names.push_back("x" + std::to_string(lp.num_cols));
        ++lp.num_cols;
    };
    for (int j = 0; j < n_int; ++j) {
        const int kind = uniform(0, 9);
        if (kind <= 2) {
            addCol(0.0, 1.0, VarType::Binary);
        } else if (kind == 3) {
            addCol(0.0, 1.0, VarType::Integer);
        } else if (kind == 4 && spec.semi_integer) {
            const Real semi_lower = uniform(1, 2);
            addCol(semi_lower, semi_lower + uniform(1, 2), VarType::SemiInteger);
        } else {
            Real lb = uniform(-2, 1);
            Real ub = lb + uniform(1, spec.int_width);
            // Fractional bounds on integer columns, which every reduction
            // must round in before it reasons from them.
            if (chance(0.2)) {
                lb -= 0.5;
            }
            if (chance(0.2)) {
                ub += 0.3;
            }
            addCol(lb, ub, VarType::Integer);
        }
    }
    const Index pair = spec.continuous_pair ? lp.num_cols : -1;
    for (int k = 0; spec.continuous_pair && k < 2; ++k) {
        switch (uniform(0, 2)) {
            case 0:
                addCol(-2.5, 3.5, VarType::Continuous);
                break;
            case 1:
                addCol(-kInf, kInf, VarType::Continuous);
                break;
            default:
                addCol(0.0, kInf, VarType::Continuous);
                break;
        }
    }
    if (spec.continuous && !spec.continuous_pair) {
        switch (uniform(0, 3)) {
            case 0:
                addCol(-2.5, 3.5, VarType::Continuous);
                break;
            case 1:
                addCol(-kInf, kInf, VarType::Continuous);
                break;
            case 2:
                addCol(0.0, kInf, VarType::Continuous);
                break;
            default:
                addCol(1.5, 4.0, VarType::SemiContinuous);
                break;
        }
    }
    // Draws only for parallel_pair, so the other specs' models stay as they were.
    const bool parallel = spec.parallel_pair && pair >= 0;
    Real pair_scale = 0.0;
    if (parallel) {
        const std::vector<Real> pair_scales = {2, -1, 0.5, -3};
        pair_scale = pair_scales[uniform(0, static_cast<int>(pair_scales.size()) - 1)];
        if (chance(0.5)) {
            lp.obj[pair + 1] = pair_scale * lp.obj[pair];
        }
    }
    Index sym_src = -1;
    if (spec.symmetric) {
        sym_src = uniform(0, n_int - 1);
        addCol(lp.col_lower[sym_src], lp.col_upper[sym_src], lp.col_type[sym_src]);
        lp.obj.back() = lp.obj[sym_src];
    }

    // A random point of the box: rows are drawn around its activity, so most
    // models are feasible but not trivially so.
    std::vector<Real> anchor(lp.num_cols);
    for (Index j = 0; j < lp.num_cols; ++j) {
        const auto domain = columnDomain(lp, j);
        const auto& iv = domain[uniform(0, static_cast<int>(domain.size()) - 1)];
        if (isIntegral(lp.col_type[j])) {
            const auto values = integerValues({iv});
            anchor[j] = values.empty() ? integerValues(domain)[0]
                                       : values[uniform(0, static_cast<int>(values.size()) - 1)];
        } else {
            const Real lo = std::isfinite(iv.lo) ? iv.lo : -3.0;
            const Real hi = std::isfinite(iv.hi) ? iv.hi : 3.0;
            anchor[j] = lo + (hi - lo) * uniform(0, 4) / 4.0;
        }
    }

    const int m = uniform(1, 3);
    std::vector<Triplet> trips;
    for (int i = 0; i < m; ++i) {
        std::vector<std::pair<Index, Real>> row;
        const bool doubleton = pair >= 0 && i == 0;
        for (Index j = 0; j < lp.num_cols; ++j) {
            if (doubleton && (j == pair || j == pair + 1)) {
                row.push_back({j, cont_coefs[uniform(0, static_cast<int>(cont_coefs.size()) - 1)]});
            } else if (!doubleton && chance(0.75)) {
                const auto& pool = isIntegral(lp.col_type[j]) ? int_coefs : cont_coefs;
                row.push_back({j, pool[uniform(0, static_cast<int>(pool.size()) - 1)]});
            }
        }
        if (row.empty()) {
            row.push_back({uniform(0, lp.num_cols - 1), 1.0});
        }
        if (parallel) {
            std::erase_if(row, [&](const auto& t) { return t.first == pair + 1; });
            for (const auto& [j, a] : std::vector(row)) {
                if (j == pair) {
                    row.push_back({pair + 1, pair_scale * a});
                }
            }
        }
        if (sym_src >= 0) {
            // The copy gets the source's coefficient in every row.
            const Index copy = lp.num_cols - 1;
            std::erase_if(row, [&](const auto& t) { return t.first == copy; });
            for (const auto& [j, a] : std::vector(row)) {
                if (j == sym_src) {
                    row.push_back({copy, a});
                }
            }
        }
        if (spec.tiny_coefs && sym_src < 0 && chance(0.5)) {
            // A near-tolerance coefficient, on a column of the row or a new one.
            const Index j = uniform(0, lp.num_cols - 1);
            const Real magnitude = std::pow(10.0, -uniform(6, 9));
            const Real a = chance(0.5) ? magnitude : -magnitude;
            std::erase_if(row, [&](const auto& t) { return t.first == j; });
            row.push_back({j, a});
        }
        Real act = 0.0;
        for (const auto& [j, a] : row) {
            act += a * anchor[j];
            trips.push_back({static_cast<Index>(i), j, a});
        }
        switch (doubleton || (spec.equalities && chance(0.5)) ? 0 : uniform(0, 4)) {
            case 0:
                lp.row_lower.push_back(act);
                lp.row_upper.push_back(act);
                break;
            case 1:
                lp.row_lower.push_back(act - uniform(0, 2));
                lp.row_upper.push_back(lp.row_lower.back() + uniform(1, 3));
                break;
            case 2:
                lp.row_lower.push_back(act - uniform(-1, 2));
                lp.row_upper.push_back(kInf);
                break;
            default:
                lp.row_lower.push_back(-kInf);
                lp.row_upper.push_back(act + uniform(-1, 2));
                break;
        }
        lp.row_names.push_back("r" + std::to_string(i));
    }
    lp.num_rows = m;
    lp.matrix = SparseMatrix(lp.num_rows, lp.num_cols, std::move(trips));
    if (chance(0.3)) {
        lp.obj_offset = 1.5;
    }
    if (anchor_out != nullptr) {
        *anchor_out = std::move(anchor);
    }
    return lp;
}

LpProblem makeModel(Sense sense, std::vector<Real> obj, std::vector<Real> lb, std::vector<Real> ub,
                    std::vector<VarType> type, std::vector<std::vector<Real>> rows,
                    std::vector<Real> row_lb, std::vector<Real> row_ub) {
    LpProblem lp;
    lp.name = "validity_fixture";
    lp.sense = sense;
    lp.num_cols = static_cast<Index>(obj.size());
    lp.obj = std::move(obj);
    lp.col_lower = std::move(lb);
    lp.col_upper = std::move(ub);
    lp.col_type = std::move(type);
    for (Index j = 0; j < lp.num_cols; ++j) {
        lp.col_names.push_back("x" + std::to_string(j));
    }
    lp.num_rows = static_cast<Index>(rows.size());
    std::vector<Triplet> trips;
    for (Index i = 0; i < lp.num_rows; ++i) {
        for (Index j = 0; j < lp.num_cols; ++j) {
            if (rows[i][j] != 0.0) {
                trips.push_back({i, j, rows[i][j]});
            }
        }
        lp.row_names.push_back("r" + std::to_string(i));
    }
    lp.row_lower = std::move(row_lb);
    lp.row_upper = std::move(row_ub);
    lp.matrix = SparseMatrix(lp.num_rows, lp.num_cols, std::move(trips));
    return lp;
}

// Hand-built models, each aimed at a reduction's edge case.
std::vector<LpProblem> fixtures() {
    constexpr auto I = VarType::Integer;
    constexpr auto B = VarType::Binary;
    constexpr auto C = VarType::Continuous;
    std::vector<LpProblem> models;
    // #226: coefficient tightening against a continuous column.
    models.push_back(
        makeModel(Sense::Maximize, {100, 1}, {0, -100}, {1, 2}, {I, C}, {{7, 1}}, {-kInf}, {8}));
    // Doubleton equality between integers whose ratio is not integral:
    // 2x - 3y = 1 admits only x = 2, 5 over the box.
    models.push_back(
        makeModel(Sense::Minimize, {1, 1}, {0, 0}, {6, 4}, {I, I}, {{2, -3}}, {1}, {1}));
    // Doubleton equality between an integer and a continuous column.
    models.push_back(makeModel(Sense::Maximize, {1, 2}, {0, 0}, {3, 10}, {I, C}, {{3, -2}, {1, 1}},
                               {1, -kInf}, {1, 4.5}));
    // Free continuous column in a single row (implied free singleton column).
    models.push_back(makeModel(Sense::Minimize, {2, -1, 1}, {0, 0, -kInf}, {3, 2, kInf}, {I, I, C},
                               {{1, 1, -1}, {1, -1, 0}}, {0, -kInf}, {kInf, 1}));
    // Set packing with a knapsack: cliques, implications and forcing rows.
    models.push_back(makeModel(Sense::Maximize, {3, 2, 2, 1}, {0, 0, 0, 0}, {1, 1, 1, 1},
                               {B, B, B, B}, {{1, 1, 1, 0}, {3, 0, 2, 4}, {0, 1, 0, -1}},
                               {-kInf, -kInf, 0}, {1, 5, kInf}));
    // Fractional bounds on integers with negative coefficients and a ranged row.
    models.push_back(makeModel(Sense::Minimize, {-1, -2, 1}, {-1.5, -0.7, 0}, {2.5, 1.2, 3},
                               {I, I, I}, {{-2, 3, 1}, {1, 1, -1}}, {-4, -1}, {3, 1}));
    // Parallel rows that differ by scale and range.
    models.push_back(makeModel(Sense::Maximize, {1, 1, 1}, {0, 0, 0}, {3, 3, 3}, {I, I, I},
                               {{1, 2, 0}, {2, 4, 0}, {0, 1, 1}}, {-kInf, 1, 1}, {4, 7, 1}));
    // A forcing row: max activity equals the rhs lower bound.
    models.push_back(makeModel(Sense::Minimize, {1, 1, 1}, {0, 0, -1}, {2, 1, 1}, {I, I, I},
                               {{1, 2, -1}, {1, 1, 1}}, {5, -kInf}, {kInf, 3}));
    // Dual fixing: x2 appears only in >= rows with positive coefficients and
    // has a positive cost; x0 has zero cost.
    models.push_back(makeModel(Sense::Minimize, {0, 1, 2}, {0, 0, 0}, {2, 3, 2}, {I, I, I},
                               {{1, 1, 1}, {-1, 2, 1}}, {2, 1}, {kInf, kInf}));
    // Semi-continuous column bounded by an integer.
    LpProblem semi = makeModel(Sense::Maximize, {1, 1}, {0, 2}, {3, 5},
                               {I, VarType::SemiContinuous}, {{-2, 1}}, {-kInf}, {0.5});
    models.push_back(semi);
    // Semi-integer column next to a binary.
    models.push_back(makeModel(Sense::Minimize, {-1, 3}, {2, 0}, {4, 1}, {VarType::SemiInteger, B},
                               {{1, -4}}, {-kInf}, {0}));
    return models;
}

// MipSolver solves the linearized model, so the components behind it are
// audited on that form: semi columns become a column and a binary.
LpProblem linearized(const LpProblem& lp) {
    return hasAdvancedModelFeatures(lp) ? linearizeModelFeatures(lp) : lp;
}

std::vector<LpProblem> auditModels(int seed, int count, bool allow_continuous) {
    std::mt19937 rng(seed);
    std::vector<LpProblem> models = fixtures();
    for (int t = 0; t < count; ++t) {
        ModelSpec spec;
        spec.continuous = allow_continuous && t % 2 == 1;
        spec.semi_integer = t % 5 == 2;
        spec.symmetric = t % 7 == 3;
        models.push_back(randomModel(rng, spec));
    }
    return models;
}

// ---- Presolve ---------------------------------------------------------------

struct PresolveCase {
    const char* name;
    PresolveOptions options;
    // Whether each feasible point of a model without an objective projects
    // onto one of the reduced model. Parallel columns do not keep that
    // (#308): a merge replaces two columns by their sum, and with no
    // objective every dominated column is fixed. Nor does single-equation
    // dual fixing (#367): fixing a side of an equation moves its activity,
    // which its other columns make up. Only the optimum and the postsolve of
    // each reduced point are checked for them. The aggregator does not either
    // once it has pivoted in a MIP, which auditPresolve sees for itself: it
    // may hold an inequality at its side, where some optimum meets it (#725).
    bool projects = true;
    // Presolver's own cap. The audit's models stop before it, so a case with
    // late rounds (#982) lowers it.
    Index max_rounds = 20;
};

std::vector<PresolveCase> presolveCases() {
    std::vector<PresolveCase> cases;
    PresolveOptions o;
    cases.push_back({"default", o});
    PresolveOptions barrier = o;
    barrier.enable_activity_bound_tightening = false;
    cases.push_back({"barrier LP presolve options", barrier});
    PresolveOptions core = o;
    core.enable_forcing_rows = false;
    core.enable_dual_fixing = false;
    core.enable_doubleton_aggregation = false;
    core.enable_parallel_rows = false;
    cases.push_back({"always-on reductions only", core});
    PresolveOptions coeff = o;
    coeff.enable_coefficient_tightening = true;
    cases.push_back({"coefficient tightening (opt-in)", coeff});
    PresolveOptions integer_rows = o;
    integer_rows.enable_integer_row_strengthening = true;
    cases.push_back({"integer-row strengthening (opt-in)", integer_rows});
    PresolveOptions probing = o;
    probing.enable_probing = true;
    cases.push_back({"probing (opt-in)", probing});
    PresolveOptions parallel_cols = o;
    parallel_cols.enable_parallel_cols = true;
    cases.push_back({"parallel columns (opt-in)", parallel_cols, false});
    // Drops no point of the sums, but the audit asks for each column's own
    // value, and postsolve returns one split of a sum.
    PresolveOptions parallel_integer_cols = o;
    parallel_integer_cols.enable_parallel_integer_cols = true;
    cases.push_back({"parallel integer columns (opt-in)", parallel_integer_cols, false});
    PresolveOptions parallel_integer_mip = PresolveOptions::mip();
    parallel_integer_mip.enable_parallel_integer_cols = true;
    cases.push_back(
        {"parallel integer columns (opt-in), MIP defaults", parallel_integer_mip, false});
    PresolveOptions free_cols = o;
    free_cols.enable_free_col_substitution = true;
    cases.push_back({"free column substitution (opt-in)", free_cols});
    PresolveOptions doubleton_fill = o;
    doubleton_fill.enable_doubleton_fill_in = true;
    cases.push_back({"doubleton fill-in (opt-in)", doubleton_fill});
    PresolveOptions aggregator = o;
    aggregator.enable_aggregator = true;
    cases.push_back({"aggregator (opt-in)", aggregator});
    PresolveOptions sparsify = o;
    sparsify.enable_sparsify = true;
    cases.push_back({"sparsify (opt-in)", sparsify});
    PresolveOptions zero_cost = o;
    zero_cost.enable_zero_cost_singletons = true;
    cases.push_back({"zero-cost singletons (opt-in)", zero_cost});
    PresolveOptions stuffing = o;
    stuffing.enable_mip_singleton_stuffing = true;
    cases.push_back({"MIP singleton stuffing (opt-in)", stuffing});
    PresolveOptions exchange = o;
    exchange.enable_mip_singleton_exchange = true;
    cases.push_back({"MIP singleton exchange (opt-in)", exchange});
    PresolveOptions opposing_rows = o;
    opposing_rows.enable_mip_opposing_rows = true;
    cases.push_back({"MIP opposing rows (opt-in)", opposing_rows});
    PresolveOptions zero_cost_dual = o;
    zero_cost_dual.enable_zero_cost_dual_fixing = true;
    cases.push_back({"zero-cost dual fixing (opt-in)", zero_cost_dual});
    PresolveOptions extended_dual = o;
    extended_dual.enable_extended_dual_fixing = true;
    cases.push_back({"extended dual fixing (opt-in)", extended_dual});
    PresolveOptions single_equation = o;
    single_equation.enable_single_equation_dual_fixing = true;
    cases.push_back({"single-equation dual fixing (opt-in)", single_equation, false});
    // Projects: z keeps its value, and a point with z = 0 moves x to the
    // bound none of its rows but the redundant one keeps it from.
    PresolveOptions dual_substitution = o;
    dual_substitution.enable_dual_fixing_substitution = true;
    cases.push_back({"dual-fixing substitution (opt-in)", dual_substitution});
    // Projects as the substitution does, with 1 - z for z.
    PresolveOptions dual_complement = o;
    dual_complement.enable_dual_fixing_complement = true;
    cases.push_back({"dual-fixing complement", dual_complement});
    // Projects: the equation forces every substituted column to the value
    // its substitution gives it.
    PresolveOptions equation_probing = o;
    equation_probing.enable_equation_probing = true;
    cases.push_back({"equation probing (opt-in)", equation_probing});
    PresolveOptions continuous_equation_probing = o;
    continuous_equation_probing.enable_continuous_equation_probing = true;
    cases.push_back({"continuous equation probing (opt-in)", continuous_equation_probing});
    // Projects: every integer point of the equations has the parities.
    PresolveOptions parity = o;
    parity.enable_parity_fixing = true;
    cases.push_back({"parity fixing (opt-in)", parity});
    // A dual rule: with no objective it drops feasible points, as the next.
    PresolveOptions pairwise = o;
    pairwise.enable_pairwise_dominated_columns = true;
    cases.push_back({"pairwise dominated columns (opt-in)", pairwise, false});
    PresolveOptions covering = o;
    covering.enable_covering_dominated_columns = true;
    cases.push_back({"covering dominated columns (MIP default)", covering, false});
    // Weak domination fixes a column with a zero reduced cost, so with no
    // objective it drops feasible points, as dual fixing does.
    PresolveOptions dominated = o;
    dominated.enable_dominated_columns = true;
    cases.push_back({"dominated columns (opt-in)", dominated, false});
    // A conversion needs a cost, so with no objective it drops nothing.
    PresolveOptions dual_implied = o;
    dual_implied.enable_dual_implied_equations = true;
    cases.push_back({"dual implied equations (dual simplex default)", dual_implied});
    // A dependent equation holds wherever the others do, so dropping it
    // keeps every feasible point. On the audit's LPs the pass runs but finds
    // no equation left (see presolveReductions()); the case checks that
    // enabling it does no harm to them.
    PresolveOptions dependent = o;
    dependent.enable_dependent_equations = true;
    cases.push_back({"dependent equations (LP default)", dependent});
    PresolveOptions no_implied = o;
    no_implied.enable_implied_equations = false;
    cases.push_back({"implied equations off", no_implied});
    PresolveOptions proven_implied = o;
    proven_implied.enable_proven_implied_equations = true;
    proven_implied.enable_column_gap_implied_equations = false;
    cases.push_back({"proven implied equations alone (opt-in)", proven_implied});
    PresolveOptions proven_column_gap = proven_implied;
    proven_column_gap.enable_column_gap_implied_equations = true;
    cases.push_back({"proven and column-gap implied equations", proven_column_gap});
    // The column-gap test is on by default (#677); off leaves the kTol rule.
    PresolveOptions ktol_implied = o;
    ktol_implied.enable_column_gap_implied_equations = false;
    cases.push_back({"kTol-only implied equations (column gap off)", ktol_implied});
    cases.push_back({"dual simplex LP defaults", PresolveOptions::dualSimplex()});
    PresolveOptions all = o;
    all.enable_coefficient_tightening = true;
    all.enable_integer_row_strengthening = true;
    all.enable_probing = true;
    all.enable_free_col_substitution = true;
    all.enable_doubleton_fill_in = true;
    all.enable_aggregator = true;
    all.enable_sparsify = true;
    all.enable_size_gate = true;
    all.enable_zero_cost_singletons = true;
    all.enable_mip_singleton_stuffing = true;
    all.enable_mip_singleton_exchange = true;
    all.enable_mip_opposing_rows = true;
    all.enable_zero_cost_dual_fixing = true;
    all.enable_extended_dual_fixing = true;
    all.enable_dual_fixing_substitution = true;
    all.enable_dual_fixing_complement = true;
    all.enable_dependent_equations = true;
    all.enable_dual_implied_equations = true;
    all.enable_equation_probing = true;
    all.enable_parity_fixing = true;
    cases.push_back({"all opt-in that projects", all});
    // Late rounds (#982) from the second round on, so nearly every reduction
    // runs in one.
    PresolveOptions late = PresolveOptions::mip();
    late.enable_late_rounds = true;
    cases.push_back({"late rounds (opt-in), MIP defaults", late, true, 1});
    PresolveOptions all_late = all;
    all_late.enable_late_rounds = true;
    cases.push_back({"late rounds (opt-in), all that projects", all_late, true, 1});
    all.enable_parallel_cols = true;
    all.enable_parallel_integer_cols = true;
    all.enable_single_equation_dual_fixing = true;
    all.enable_dominated_columns = true;
    all.enable_pairwise_dominated_columns = true;
    cases.push_back({"all opt-in", all, false});
    all.enable_late_rounds = true;
    cases.push_back({"all opt-in, late rounds from the second", all, false, 1});
    return cases;
}

// One reduction's change counter and whether an option set runs it, so the
// audit can show that each reduction a case enables fired on its models
// (#258): one that stopped firing would otherwise pass the audit unseen.
struct PresolveReduction {
    const char* name;
    Index PresolveStats::* count;
    bool (*enabled)(const PresolveOptions&);
};

std::vector<PresolveReduction> presolveReductions() {
    const auto always = [](const PresolveOptions&) { return true; };
    return {
        {"fixed variables", &PresolveStats::fixed_var_changes, always},
        {"singleton rows", &PresolveStats::singleton_row_changes, always},
        {"singleton columns", &PresolveStats::singleton_col_changes, always},
        {"doubleton equations", &PresolveStats::doubleton_eq_changes,
         [](const PresolveOptions& o) { return o.enable_doubleton_aggregation; }},
        {"doubleton fill-in", &PresolveStats::doubleton_fill_in,
         [](const PresolveOptions& o) {
             return o.enable_doubleton_aggregation && o.enable_doubleton_fill_in;
         }},
        {"equation probing", &PresolveStats::equation_probing_changes,
         [](const PresolveOptions& o) {
             return o.enable_equation_probing || o.enable_continuous_equation_probing;
         }},
        {"parity fixing", &PresolveStats::parity_fixing_changes,
         [](const PresolveOptions& o) { return o.enable_parity_fixing; }},
        {"pairwise dominated columns", &PresolveStats::pairwise_dominated_col_changes,
         [](const PresolveOptions& o) {
             return o.enable_pairwise_dominated_columns || o.enable_covering_dominated_columns;
         }},
        {"forcing rows", &PresolveStats::forcing_row_changes,
         [](const PresolveOptions& o) { return o.enable_forcing_rows; }},
        {"dominated rows", &PresolveStats::dominated_row_changes, always},
        {"duplicate rows", &PresolveStats::duplicate_row_changes, always},
        {"parallel rows", &PresolveStats::parallel_row_changes,
         [](const PresolveOptions& o) { return o.enable_parallel_rows; }},
        {"MIP opposing rows", &PresolveStats::mip_opposing_row_changes,
         [](const PresolveOptions& o) { return o.enable_mip_opposing_rows; }},
        {"parallel columns", &PresolveStats::parallel_col_changes,
         [](const PresolveOptions& o) { return o.enable_parallel_cols; }},
        {"parallel integer columns", &PresolveStats::parallel_integer_col_changes,
         [](const PresolveOptions& o) { return o.enable_parallel_integer_cols; }},
        {"free column substitution", &PresolveStats::free_col_substitution_changes,
         [](const PresolveOptions& o) { return o.enable_free_col_substitution; }},
        {"aggregator", &PresolveStats::aggregator_changes,
         [](const PresolveOptions& o) { return o.enable_aggregator; }},
        {"sparsify", &PresolveStats::sparsify_changes,
         [](const PresolveOptions& o) { return o.enable_sparsify; }},
        {"zero-cost singletons", &PresolveStats::zero_cost_singleton_changes,
         [](const PresolveOptions& o) { return o.enable_zero_cost_singletons; }},
        {"MIP singleton stuffing", &PresolveStats::mip_singleton_stuffing_changes,
         [](const PresolveOptions& o) {
             return o.enable_mip_singleton_stuffing && o.enable_dual_fixing;
         }},
        {"MIP singleton exchange", &PresolveStats::mip_singleton_exchange_changes,
         [](const PresolveOptions& o) { return o.enable_mip_singleton_exchange; }},
        {"implied equations", &PresolveStats::implied_equation_changes,
         [](const PresolveOptions& o) { return o.enable_implied_equations; }},
        {"activity bound tightening", &PresolveStats::activity_bound_tightening_changes,
         [](const PresolveOptions& o) { return o.enable_activity_bound_tightening; }},
        {"dual fixing", &PresolveStats::dual_fixing_changes,
         [](const PresolveOptions& o) { return o.enable_dual_fixing; }},
        {"zero-cost dual fixing", &PresolveStats::zero_cost_dual_fixing_changes,
         [](const PresolveOptions& o) {
             return o.enable_dual_fixing && o.enable_zero_cost_dual_fixing;
         }},
        {"extended dual fixing", &PresolveStats::extended_dual_fixing_changes,
         [](const PresolveOptions& o) {
             return o.enable_dual_fixing && o.enable_extended_dual_fixing;
         }},
        {"single-equation dual fixing", &PresolveStats::single_equation_dual_fixing_changes,
         [](const PresolveOptions& o) {
             return o.enable_dual_fixing && o.enable_single_equation_dual_fixing;
         }},
        {"dual-fixing substitution", &PresolveStats::dual_fixing_substitution_changes,
         [](const PresolveOptions& o) {
             return o.enable_dual_fixing && o.enable_dual_fixing_substitution;
         }},
        {"dual-fixing complement", &PresolveStats::dual_fixing_complement_changes,
         [](const PresolveOptions& o) {
             return o.enable_dual_fixing && o.enable_dual_fixing_complement;
         }},
        // Runs on LPs only, as the put-back below.
        {"dominated columns", &PresolveStats::dominated_col_changes,
         [](const PresolveOptions& o) { return o.enable_dominated_columns; }},
        {"forcing columns", &PresolveStats::forcing_col_changes,
         [](const PresolveOptions& o) { return o.enable_dominated_columns; }},
        {"dual implied equations", &PresolveStats::dual_implied_equation_changes,
         [](const PresolveOptions& o) { return o.enable_dual_implied_equations; }},
        // Dependent equations (#393) have no entry: they run on LPs only, the
        // enumeration takes two continuous columns at most, and with two
        // columns doubleton equations and parallel rows take every equation
        // before them. The unit tests in test_presolve.cpp check them.
        {"empty columns", &PresolveStats::empty_col_changes, always},
        // Integer-row strengthening runs first and makes the same reductions
        // without the margin, leaving it none on the audit's models.
        {"coefficient tightening", &PresolveStats::coeff_tightening_changes,
         [](const PresolveOptions& o) {
             return o.enable_coefficient_tightening && !o.enable_integer_row_strengthening;
         }},
        {"integer-row strengthening", &PresolveStats::integer_row_strengthening_changes,
         [](const PresolveOptions& o) { return o.enable_integer_row_strengthening; }},
        {"probing fixings", &PresolveStats::probing_fixings,
         [](const PresolveOptions& o) { return o.enable_probing; }},
        // Runs on LPs only; presolveAuditModels() carries pure LPs for it.
        {"implied bounds relaxed", &PresolveStats::implied_bounds_relaxed, always},
    };
}

// Whether `x` meets `lp` with its rows at kFeasTol once each integer column is
// moved by at most the integrality tolerance, one move per column for all rows.
// The continuous columns stay where they are. An LP in the moves, in units of
// the tolerance, finds the least row violation.
bool feasibleWithinIntegrality(const LpProblem& lp, const std::vector<Real>& x) {
    constexpr Real kIntegralityTol = 1e-6;
    if (!pointFeasible(withRowSlack(lp, kInf), x, kFeasTol)) {
        return false;
    }
    std::vector<Real> at = x;
    const auto n = static_cast<std::size_t>(lp.num_cols);
    std::vector<Real> lb(n + 1, 0.0);
    std::vector<Real> ub(n + 1, 0.0);
    for (std::size_t j = 0; j < n; ++j) {
        if (isIntegral(lp.col_type[j])) {
            at[j] = std::round(x[j]);
            lb[j] = -1.0;
            ub[j] = 1.0;
        }
    }
    ub[n] = kInf;
    std::vector<Real> obj(n + 1, 0.0);
    obj[n] = 1.0;
    std::vector<std::vector<Real>> rows;
    std::vector<Real> row_lb;
    std::vector<Real> row_ub;
    for (Index i = 0; i < lp.num_rows; ++i) {
        std::vector<Real> row(n + 1, 0.0);
        Real act = 0.0;
        auto rv = lp.matrix.row(i);
        for (Index k = 0; k < rv.size(); ++k) {
            row[rv.indices[k]] = rv.values[k];
            act += rv.values[k] * at[rv.indices[k]];
        }
        row[n] = 1.0;
        rows.push_back(row);
        row_lb.push_back((lp.row_lower[i] - act) / kIntegralityTol);
        row_ub.push_back(kInf);
        row[n] = -1.0;
        rows.push_back(row);
        row_lb.push_back(-kInf);
        row_ub.push_back((lp.row_upper[i] - act) / kIntegralityTol);
    }
    DualSimplexSolver solver;
    solver.setVerbose(false);
    solver.load(makeModel(Sense::Minimize, obj, lb, ub,
                          std::vector<VarType>(n + 1, VarType::Continuous), rows, row_lb, row_ub));
    // 1e-3 of the row tolerance for the rounding of terms of 1e6.
    return solver.solve().status == Status::Optimal &&
           solver.getObjective() <= kFeasTol / kIntegralityTol + 1e-3;
}

// Checks one model under one option set. With a zero objective every
// reduction must keep the projection of each feasible point; with an
// objective, dual reductions may drop points but never the optimum.
// With `fired`, adds each reduction's change count to its entry, in the
// order of presolveReductions(), when presolve keeps the model feasible:
// on one it reads as infeasible, only that verdict is checked.
//
// Presolve may move a row by its tolerance, so the reduced model may admit a
// point that the original's rows, held to kEnumRowTol, do not: with a
// coefficient of 1e-9 to 1e-6 an integer step past a side is that small
// (#984). The reduced optimum may then be better than the enumerated one, but
// never than that of the original with its rows at kFeasTol, the slack the
// solver's own points get. Nor may it be worse, the other way round: presolve
// may drop a point up to kEnumRowTol past a row, and move a row over an exact
// one by less than the solver's tolerance. So the reduced optimum with its
// rows at kFeasTol must reach that of the original's exact points.
//
// A model with no point even with its rows at kFeasTol may still have one
// within the integrality tolerance, such as 1e5 x = 100000.00005, and presolve
// may solve it as the solver does. Each of that model's points is held to
// feasibleWithinIntegrality instead of to the rows alone, and its optimum to
// the rows with that slack (withIntegralitySlack), which is looser.
void auditPresolve(const LpProblem& lp, const PresolveCase& pc,
                   std::vector<Index>* fired = nullptr) {
    const Enumeration orig = enumerate(lp, true);
    if (orig.unbounded) {
        return;
    }
    Presolver presolver;
    presolver.setOptions(pc.options);
    presolver.setMaxRounds(pc.max_rounds);
    const LpProblem reduced = presolver.presolve(lp);
    INFO("presolve case: " << pc.name << "\nmodel:\n" << describe(lp));
    if (presolver.isInfeasible()) {
        CHECK((!orig.feasible || !enumerateExact(lp).feasible));
        return;
    }
    if (fired != nullptr) {
        const auto reductions = presolveReductions();
        fired->resize(reductions.size(), 0);
        for (std::size_t r = 0; r < reductions.size(); ++r) {
            (*fired)[r] += presolver.stats().*reductions[r].count;
        }
    }
    const auto& mapping = presolver.colMapping();
    INFO("reduced:\n" << describe(reduced));

    const Enumeration red = enumerate(reduced, true);
    INFO("optimum " << orig.best << ", reduced optimum " << red.best);
    // kObjTol, relative to a large optimum: 3.3e10 is exact to 4e-6 only.
    const Real obj_tol = kObjTol * std::max(1.0, orig.feasible ? 1e-3 * std::abs(orig.best) : 0.0);
    const bool lost = orig.feasible &&
                      (!red.feasible || minTerms(lp, red.best) > minTerms(lp, orig.best) + obj_tol);
    if (lost) {
        const Enumeration exact = enumerateExact(lp);
        const Enumeration loose = enumerate(withRowSlack(reduced, kFeasTol), true);
        INFO("exact optimum " << exact.best << ", reduced optimum with the rows at " << kFeasTol
                              << " " << loose.best);
        if (exact.feasible) {
            CHECK(loose.feasible);
            CHECK(minTerms(lp, loose.best) <= minTerms(lp, exact.best) + obj_tol);
        }
    }
    const bool gained =
        red.unbounded || (red.feasible && !orig.feasible) ||
        (red.feasible && minTerms(lp, red.best) < minTerms(lp, orig.best) - obj_tol);
    LpProblem held = lp;
    bool excused = false;
    if (gained && !orig.feasible) {
        const Enumeration at_tol = enumerate(withRowSlack(lp, kFeasTol), true);
        if (!at_tol.feasible && !at_tol.unbounded) {
            held = withIntegralitySlack(lp);
            excused = true;
        }
    }
    if (gained) {
        const Enumeration loose = enumerate(withRowSlack(held, kFeasTol), true);
        INFO("optimum with the rows at " << kFeasTol << " " << loose.best);
        if (!loose.unbounded) {
            CHECK(!red.unbounded);
            CHECK(loose.feasible);
            CHECK(minTerms(lp, red.best) >= minTerms(lp, loose.best) - obj_tol);
        }
    }

    // Every point the reduced model admits postsolves to a feasible point of
    // the original with the same objective.
    forEachFeasible(
        reduced,
        [&](const Slice& s) {
            for (const auto& xr : slicePoints(s)) {
                const auto full = presolver.postsolve(xr);
                if (full.size() != static_cast<std::size_t>(lp.num_cols)) {
                    CHECK(false);
                    continue;
                }
                INFO("reduced point" << describe(xr) << " -> postsolved" << describe(full)
                                     << ", objective " << objective(reduced, xr) << " -> "
                                     << objective(lp, full));
                CHECK((excused ? feasibleWithinIntegrality(lp, full)
                               : pointFeasible(lp, full, kFeasTol)));
                CHECK(std::abs(objective(lp, full) - objective(reduced, xr)) <=
                      kObjTol * std::max(1.0, 1e-3 * std::abs(objective(lp, full))));
            }
        },
        true);

    const bool primal = std::all_of(lp.obj.begin(), lp.obj.end(), [](Real c) { return c == 0.0; });
    const bool held_rows = lp.hasIntegers() && presolver.stats().aggregator_changes > 0;
    if (!primal || !pc.projects || held_rows) {
        return;
    }
    forEachFeasible(
        lp,
        [&](const Slice& s) {
            for (const auto& x : slicePoints(s)) {
                // Presolve may drop a point up to kEnumRowTol past a row.
                if (!keepsRowsExactly(lp, x)) {
                    continue;
                }
                std::vector<Real> xr(reduced.num_cols);
                for (Index jj = 0; jj < reduced.num_cols; ++jj) {
                    xr[jj] = x[mapping[jj]];
                }
                INFO("original point" << describe(x));
                CHECK(pointFeasible(reduced, xr, kFeasTol));
            }
        },
        true);
}

// The presolve audit's models: the shared ones, plus models that reach the
// reductions those never trigger (#258). Doubleton aggregation needs an
// equality over two continuous columns; implied equations, in a case with
// forcing rows on, a row forcing rows declines, which one with a column it
// cannot pin (a coefficient at or below presolve's 1e-8) is. Putting back an
// LP's implied bounds (#279) needs a model with no integer column, and
// parallel columns (#308) a continuous pair with scaled coefficients, and
// free column substitution (#324) a continuous singleton its row bounds.
std::vector<LpProblem> presolveAuditModels() {
    constexpr auto I = VarType::Integer;
    constexpr auto B = VarType::Binary;
    constexpr auto C = VarType::Continuous;
    std::vector<LpProblem> models = auditModels(227, 300, true);
    // x0 + x1 + 1e-10 x2 <= 0 at its minimum activity: an implied equation.
    models.push_back(makeModel(Sense::Maximize, {1, 2, 1}, {0, 0, 0}, {1, 2, 3}, {B, I, I},
                               {{1, 1, 1e-10}, {1, 0, 1}}, {-kInf, 1}, {0, 3}));
    // -x0 - x1 + 1e-10 x2 >= 0 at its maximum activity, within 1e-8.
    models.push_back(makeModel(Sense::Minimize, {-1, 1, -2}, {0, 0, 0}, {2, 1, 3}, {I, B, I},
                               {{-1, -1, 1e-10}, {0, 1, 1}}, {0, 1}, {kInf, 4}));
    // 2x0 - x1 = 1 over continuous columns, both in a second row.
    models.push_back(makeModel(Sense::Minimize, {1, -1, 2}, {0, -kInf, 0}, {3, kInf, 2}, {C, C, I},
                               {{2, -1, 0}, {1, 1, 1}}, {1, -kInf}, {1, 4}));
    std::mt19937 rng(258);
    for (int t = 0; t < 100; ++t) {
        ModelSpec spec;
        spec.continuous_pair = true;
        spec.max_int = 3;
        models.push_back(randomModel(rng, spec));
    }
    // An LP: x0 + x1 <= 4 still implies both upper bounds. The singleton row
    // supplies x0 <= 4 even when activity tightening is disabled (#444).
    models.push_back(makeModel(Sense::Minimize, {-1, -2}, {0, 0}, {kInf, kInf}, {C, C},
                               {{1, 1}, {1, -1}, {1, 0}}, {-kInf, -1, -kInf}, {4, kInf, 4}));
    // Dual implied equations (#594): x0's cost and x0 + x1 <= 6 give
    // x0 - x1 >= -1 a positive dual, and it implies x0's lower bound; then
    // the mirror image, at the upper side of a row x0 enters negatively.
    models.push_back(makeModel(Sense::Minimize, {1, -3}, {-5, 0}, {10, 3}, {C, C},
                               {{1, -1}, {1, 1}}, {-1, -kInf}, {kInf, 6}));
    models.push_back(makeModel(Sense::Maximize, {-1, 3}, {-5, 0}, {10, 3}, {C, C},
                               {{-1, 1}, {1, 1}}, {-kInf, -kInf}, {1, 6}));
    // Two ranged rows, so neither column can move without meeting a side and
    // no row converts: x0 + x1 <= 4 implies both upper bounds, which are
    // relaxed again at the end.
    models.push_back(makeModel(Sense::Minimize, {-1, -2}, {0, 0}, {kInf, kInf}, {C, C},
                               {{1, 1}, {1, -1}}, {0.5, -1}, {4, 2}));
    // Parity fixing (#871): row i sums every x_j but x_i, less 2 y_i; modulo
    // 2 the x_j have one solution. Without x0 in the last row, that row adds
    // nothing to the second and third, so only x3 is known, or with an odd
    // side contradicts them.
    for (const auto& [x0_last, last_side] :
         {std::pair<Real, Real>{1, 0}, std::pair<Real, Real>{0, 0}, std::pair<Real, Real>{0, 1}}) {
        models.push_back(makeModel(Sense::Minimize, {1, 2, -1, 3, 1, -1, 2, 1},
                                   std::vector<Real>(8, 0.0), {1, 1, 1, 1, 1, 1, 1, 1},
                                   {B, B, B, B, I, I, I, I},
                                   {{0, 1, 1, 1, -2, 0, 0, 0},
                                    {1, 0, 1, 1, 0, -2, 0, 0},
                                    {1, 1, 0, 1, 0, 0, -2, 0},
                                    {x0_last, 1, 1, 0, 0, 0, 0, -2}},
                                   {1, 0, 0, last_side}, {1, 0, 0, last_side}));
    }
    std::mt19937 lp_rng(279);
    for (int t = 0; t < 50; ++t) {
        ModelSpec spec;
        spec.continuous_pair = true;
        spec.min_int = 0;
        spec.max_int = 0;
        models.push_back(randomModel(lp_rng, spec));
    }
    // Parallel continuous columns (#308): x1 = 2 x0's column, x0 free above,
    // so x1 is dominated at its lower bound; then both bounded at the same
    // cost ratio, which merges them.
    models.push_back(makeModel(Sense::Minimize, {1, 3, -1}, {0, 0, 0}, {kInf, 5, 2}, {C, C, I},
                               {{1, 2, 1}, {1, 2, -1}}, {-kInf, -2}, {4, kInf}));
    models.push_back(makeModel(Sense::Maximize, {-1, 2, 1}, {0, -1, 0}, {2, 1, 2}, {C, C, I},
                               {{1, -2, 1}, {1, -2, -1}}, {-kInf, -2}, {3, kInf}));
    std::mt19937 par_rng(308);
    for (int t = 0; t < 80; ++t) {
        ModelSpec spec;
        spec.continuous_pair = true;
        spec.parallel_pair = true;
        spec.min_int = t % 2 == 0 ? 0 : 1;
        spec.max_int = t % 2 == 0 ? 0 : 3;
        models.push_back(randomModel(par_rng, spec));
    }
    // Implied-free continuous column singletons (#324): x0 in an equation
    // that keeps it in [0, 4]; x0 free with cost in a >= row; zero-cost x0
    // in [-5, 5] in a ranged row that keeps it in [-2, 5].
    models.push_back(makeModel(Sense::Minimize, {2, -1, 1}, {0, 0, 0}, {kInf, 2, 2}, {C, I, I},
                               {{1, 1, 1}, {0, 1, -1}}, {4, -kInf}, {4, 1}));
    models.push_back(makeModel(Sense::Minimize, {1, 1, -1}, {-kInf, 0, 0}, {kInf, 3, 2}, {C, I, I},
                               {{1, 1, 1}, {0, 1, 1}}, {1, -kInf}, {kInf, 3}));
    models.push_back(makeModel(Sense::Maximize, {0, 1, -1}, {-5, 0, 0}, {5, 2, 2}, {C, I, I},
                               {{1, 1, -1}, {0, 1, 1}}, {0, -kInf}, {3, 3}));
    // The aggregator (#348): x0 = 4 - x1 - x2 is implied in [0, 4] by its
    // equation and substituted into its two other rows, filling one with x2;
    // then x0 free with x0 = 1 - 2 x1 + x2 and a continuous x1.
    models.push_back(makeModel(Sense::Minimize, {1, -1, 1}, {0, 0, 0}, {10, 2, 2}, {C, I, I},
                               {{1, 1, 1}, {1, -1, 0}, {1, 0, 1}}, {4, -kInf, 1}, {4, 3, kInf}));
    models.push_back(makeModel(Sense::Maximize, {1, 0, 1}, {-kInf, 0, 0}, {kInf, 3, 2}, {C, C, I},
                               {{1, 2, -1}, {1, 0, 1}, {-1, 1, 0}}, {1, -kInf, -kInf}, {1, 4, 2}));
    // Zero-cost continuous singletons (#359), no implied-free column: x0 in
    // [0, 3] in an equation that keeps it in [-2, 4]; x0 in [0, 1] with
    // coefficient -2 in a ranged row that keeps it in [-1.5, 1.5]; x0 >= 0
    // with no upper bound in a ranged row.
    models.push_back(makeModel(Sense::Minimize, {0, -1, -1}, {0, 0, 0}, {3, 3, 3}, {C, I, I},
                               {{1, 1, 1}, {0, 1, -1}}, {4, -kInf}, {4, 1}));
    models.push_back(makeModel(Sense::Maximize, {0, 1, -1}, {0, 0, 0}, {1, 2, 2}, {C, I, I},
                               {{-2, 1, 1}, {0, 1, 1}}, {1, -kInf}, {3, 3}));
    models.push_back(makeModel(Sense::Minimize, {0, 1, 2}, {0, 0, 0}, {kInf, 3, 2}, {C, I, I},
                               {{1, 1, 1}, {0, 1, -1}}, {2, -kInf}, {5, 1}));
    // MIP singleton stuffing (#450): x0 reaches its upper bound while x1
    // trades its remaining activity against the value of the binary x2.
    models.push_back(makeModel(Sense::Minimize, {-2, -1, -5, 1}, {0, 0, 0, 0}, {1, 8, 1, 1},
                               {C, C, B, B}, {{1, 1, 4, 0}, {0, 0, 1, 1}}, {-kInf, 1}, {10, kInf}));
    // MIP singleton exchange (#465): x1 covers x0's activity in the lower
    // row, allowing x0 to reach its lower bound and help the upper row.
    models.push_back(makeModel(Sense::Minimize, {3, 1, 1, 5}, {1, 0, 0, 0}, {5, 6, 1, 1},
                               {C, C, B, B}, {{1, 1, 1, 0}, {1, 0, 0, 4}, {0, 0, 1, 1}},
                               {6, -kInf, 1}, {kInf, 6, kInf}));
    // The same with a third binary in the cover row, so that the dual-fixing
    // complement (#873) does not take x3 for 1 - x2 first.
    models.push_back(makeModel(Sense::Minimize, {3, 1, 1, 5, 4}, {1, 0, 0, 0, 0}, {5, 6, 1, 1, 1},
                               {C, C, B, B, B}, {{1, 1, 1, 0, 0}, {1, 0, 0, 4, 0}, {0, 0, 1, 1, 1}},
                               {6, -kInf, 1}, {kInf, 6, kInf}));
    // Opposing MIP rows (#468): the two inequalities enforce the same
    // cardinality equation without changing which binary points are feasible.
    models.push_back(makeModel(Sense::Minimize, {1, 2, 3}, {0, 0, 0}, {1, 1, 1}, {B, B, B},
                               {{1, 1, 1}, {-1, -1, -1}}, {-kInf, -kInf}, {1, -1}));
    // Simple probing on a single equation (#752): 2 x0 + x1 + x2 = 2 over
    // binaries gives x1 = x2 = 1 - x0; then -4 x0 + x1 - x2 = -1 with an
    // integer x1 in [0, 3] in a second row, so x1 = 3 x0 and x2 = 1 - x0.
    models.push_back(makeModel(Sense::Minimize, {1, -2, 1, -1}, {0, 0, 0, 0}, {1, 1, 1, 1},
                               {B, B, B, B}, {{2, 1, 1, 0}, {0, 1, 0, 1}}, {2, -kInf}, {2, 1}));
    models.push_back(makeModel(Sense::Maximize, {1, 1, -1}, {0, 0, 0}, {1, 3, 1}, {B, I, B},
                               {{-4, 1, -1}, {0, 1, 1}}, {-1, -kInf}, {-1, 3}));
    // Extended dual fixing (#366): x0 at zero cost with two down locks and
    // no up lock; x0 whose one down lock, a ranged row's lower side, holds at
    // x0 = 0 for any x1 >= 1; the same upward, maximizing.
    models.push_back(makeModel(Sense::Minimize, {0, 1, 1}, {0, 0, 0}, {5, 3, 3}, {C, I, C},
                               {{1, 1, 1}, {1, -1, 2}}, {2, 1}, {kInf, kInf}));
    models.push_back(makeModel(Sense::Minimize, {1, 1, 1}, {0, 1, 0}, {3, 4, 3}, {C, I, C},
                               {{1, 1, 0}, {1, 0, -1}}, {1, -kInf}, {6, 2}));
    models.push_back(makeModel(Sense::Maximize, {1, -1, -1}, {0, 0, 0}, {3, 3, 3}, {C, I, C},
                               {{1, 1, 0}, {1, 0, 1}}, {2, 1}, {6, kInf}));
    // Forcing columns (#383), LPs: a free zero-cost x0 that going up meets
    // both its rows, then one that going down does.
    models.push_back(makeModel(Sense::Minimize, {0, 1}, {-kInf, 0}, {kInf, 3}, {C, C},
                               {{1, 1}, {-1, 1}}, {1, -kInf}, {kInf, 1}));
    models.push_back(makeModel(Sense::Minimize, {0, 1}, {-kInf, 0}, {kInf, 3}, {C, C},
                               {{1, -1}, {-1, -1}}, {-kInf, -4}, {2, kInf}));
    return models;
}

LpProblem withoutObjective(LpProblem lp) {
    std::fill(lp.obj.begin(), lp.obj.end(), 0.0);
    return lp;
}

// ---- Node box ---------------------------------------------------------------

// A random node: each integral column narrowed to a random sub-range of its
// values, each bounded continuous column to a random sub-interval.
void randomBox(const LpProblem& lp, std::mt19937& rng, std::vector<Real>& lower,
               std::vector<Real>& upper) {
    lower = lp.col_lower;
    upper = lp.col_upper;
    for (Index j = 0; j < lp.num_cols; ++j) {
        if (test::validityInt(rng, 0, 2) == 0) {
            continue;  // Some columns stay at their global bounds.
        }
        if (isIntegral(lp.col_type[j])) {
            const auto values = integerValues({{lp.col_lower[j], lp.col_upper[j]}});
            if (values.empty()) {
                continue;
            }
            const int last = static_cast<int>(values.size()) - 1;
            const int a = test::validityInt(rng, 0, last);
            const int b = test::validityInt(rng, 0, last);
            lower[j] = values[std::min(a, b)];
            upper[j] = values[std::max(a, b)];
        } else if (std::isfinite(lp.col_lower[j]) && std::isfinite(lp.col_upper[j])) {
            const Real width = lp.col_upper[j] - lp.col_lower[j];
            lower[j] = lp.col_lower[j] + test::validityReal(rng, 0.0, 0.5) * width;
            upper[j] = lp.col_upper[j] - test::validityReal(rng, 0.0, 0.5) * width;
        }
    }
}

LpProblem withBox(LpProblem lp, const std::vector<Real>& lower, const std::vector<Real>& upper) {
    lp.col_lower = lower;
    lp.col_upper = upper;
    return lp;
}

// Every feasible point of `lp` (the node) lies inside [lower, upper].
void checkInside(const LpProblem& lp, const std::vector<Real>& lower,
                 const std::vector<Real>& upper) {
    forEachFeasible(lp, [&](const Slice& s) {
        INFO("feasible point" << describe(s.x));
        for (Index j = 0; j < lp.num_cols; ++j) {
            INFO("column " << j << " bounds [" << lower[j] << ", " << upper[j] << "]");
            if (j == s.cont) {
                for (const auto& iv : s.cont_set) {
                    CHECK(iv.lo >= lower[j] - kFeasTol);
                    CHECK(iv.hi <= upper[j] + kFeasTol);
                }
            } else {
                CHECK(s.x[j] >= lower[j] - kFeasTol);
                CHECK(s.x[j] <= upper[j] + kFeasTol);
            }
        }
    });
}

bool anyFeasible(const LpProblem& lp) {
    bool found = false;
    forEachFeasible(lp, [&](const Slice&) { found = true; });
    return found;
}

// Value of literal `lit` at the integral assignment x.
bool literalTrue(const std::vector<Real>& x, Literal lit) {
    const bool one = x[lit.var] > 0.5;
    return lit.complemented ? !one : one;
}

}  // namespace

// =============================================================================
// Presolve
// =============================================================================

TEST_CASE("Validity: every presolve reduction keeps the feasible set and optimum", "[validity]") {
    const auto models = presolveAuditModels();
    const auto reductions = presolveReductions();
    for (const auto& pc : presolveCases()) {
        std::vector<Index> fired(reductions.size(), 0);
        for (std::size_t t = 0; t < models.size(); ++t) {
            INFO("model " << t);
            const LpProblem lp = linearized(models[t]);
            auditPresolve(lp, pc, &fired);
            auditPresolve(withoutObjective(lp), pc, &fired);
        }
        // A reduction the case enables but never exercises is not audited.
        INFO("presolve case: " << pc.name);
        for (std::size_t r = 0; r < reductions.size(); ++r) {
            if (reductions[r].enabled(pc.options)) {
                INFO("reduction: " << reductions[r].name << ", changes " << fired[r]);
                CHECK(fired[r] > 0);
            }
        }
    }
}

// The rule's fixings shorten partitioning rows to two columns, so a later
// pass substitutes or fixes the column that dominated (#966).
TEST_CASE("Validity: dominated columns keep the optimum of covering and partitioning models",
          "[validity]") {
    const bool covering_only = GENERATE(false, true);
    CAPTURE(covering_only);
    PresolveOptions options = PresolveOptions::mip();
    options.enable_pairwise_dominated_columns = !covering_only;
    options.enable_covering_dominated_columns = covering_only;
    const PresolveCase pc{"pairwise dominated columns", options, false};
    const auto reductions = presolveReductions();
    std::vector<Index> fired(reductions.size(), 0);
    Index substituted = 0;
    std::mt19937 rng(966);
    const auto pick = [&](int lo, int up) {
        return std::uniform_int_distribution<int>(lo, up)(rng);
    };
    for (int t = 0; t < 400; ++t) {
        constexpr int kCols = 8;
        const int num_rows = pick(2, 5);
        std::vector<std::vector<Real>> rows(static_cast<std::size_t>(num_rows),
                                            std::vector<Real>(kCols, 0.0));
        std::vector<Real> cost(kCols);
        for (int j = 0; j < kCols; ++j) {
            // Half of the columns cover part of what an earlier one covers.
            const int above = j > 0 && pick(0, 1) == 1 ? pick(0, j - 1) : -1;
            cost[j] = above >= 0 ? cost[above] + pick(0, 1) : pick(1, 4);
            for (auto& row : rows) {
                row[j] = above >= 0 && pick(0, 3) > 0 ? row[above] : pick(0, 1);
            }
        }
        std::vector<Real> row_upper;
        for (int i = 0; i < num_rows; ++i) {
            row_upper.push_back(pick(0, 1) == 0 ? 1.0 : kInf);
        }
        const LpProblem lp =
            makeModel(Sense::Minimize, cost, std::vector<Real>(kCols, 0.0),
                      std::vector<Real>(kCols, 1.0), std::vector<VarType>(kCols, VarType::Binary),
                      rows, std::vector<Real>(rows.size(), 1.0), row_upper);
        INFO("model " << t);
        auditPresolve(lp, pc, &fired);
        Presolver presolver;
        presolver.setOptions(options);
        (void)presolver.presolve(lp);
        if (presolver.stats().pairwise_dominated_col_changes > 0) {
            substituted += presolver.stats().aggregator_changes;
        }
    }
    for (std::size_t r = 0; r < reductions.size(); ++r) {
        if (reductions[r].count == &PresolveStats::pairwise_dominated_col_changes) {
            CHECK(fired[r] > 100);
        }
    }
    CHECK(substituted > 0);
}

namespace {

// The option sets the random presolve check runs (#984): the MIP defaults and
// the audit's two sets of everything at once.
std::vector<PresolveCase> randomCheckCases() {
    std::vector<PresolveCase> cases;
    cases.push_back({"MIP defaults", PresolveOptions::mip()});
    for (const PresolveCase& pc : presolveCases()) {
        const std::string name = pc.name;
        if (name == "all opt-in that projects" || name == "all opt-in") {
            cases.push_back(pc);
        }
    }
    REQUIRE(cases.size() == 3);
    return cases;
}

// Audits models [first, first + count) of the draw `seed` gives under every
// option set of randomCheckCases(), with and without their objective. With
// `exact` every model has equalities and none has tiny coefficients.
void checkRandomPresolve(int seed, int first, int count, bool exact = false) {
    const auto cases = randomCheckCases();
    std::mt19937 rng(static_cast<unsigned>(seed));
    for (int t = 0; t < first + count; ++t) {
        ModelSpec spec;
        spec.min_int = 3;
        spec.max_int = 6;
        spec.continuous = t % 2 == 1;
        spec.semi_integer = t % 5 == 2;
        spec.symmetric = t % 7 == 3;
        spec.equalities = exact || t % 3 == 0;
        spec.tiny_coefs = !exact && t % 11 == 4;
        const LpProblem lp = linearized(randomModel(rng, spec));
        if (t < first) {
            continue;
        }
        INFO("seed " << seed << ", model " << t);
        for (const PresolveCase& pc : cases) {
            auditPresolve(lp, pc);
            auditPresolve(withoutObjective(lp), pc);
        }
    }
}

// `a` a few ulps off, half the time.
Real nudged(std::mt19937& rng, Real a) {
    const int ulps = test::validityInt(rng, 0, 1) == 0 ? 0 : test::validityInt(rng, -8, 8);
    return a * (1 + ulps * std::numeric_limits<Real>::epsilon());
}

// A small model whose rows are multiples of a unit of up to 1e6, with sides at
// or just off a multiple of it (#992). Half of them are over binaries only.
// Sides off by less than the feasibility tolerance come in models of one row
// only: of two parallel rows presolve keeps one, and a miss of 5e-7 allowed
// there is 5e-4 in the other when that has a unit 1000 times as large.
LpProblem largeUnitModel(std::mt19937& rng) {
    auto uniform = [&](int lo, int hi) { return test::validityInt(rng, lo, hi); };
    const std::vector<Real> multiples = {1, 1, 1, 2, 3, -1, -1, -2};
    const std::vector<Real> units = {1, 1, 1000, 1000, 7000, 1e5, 1e6};
    const bool binaries = uniform(0, 1) == 0;
    const int n = uniform(3, 5);
    std::vector<Real> cost;
    std::vector<Real> lower;
    std::vector<Real> upper;
    std::vector<VarType> type;
    std::vector<Real> anchor;
    for (int j = 0; j < n; ++j) {
        const bool binary = binaries || uniform(0, 2) == 0;
        lower.push_back(binary ? 0 : uniform(-1, 1));
        upper.push_back(lower.back() + (binary ? 1 : uniform(1, 4)));
        type.push_back(binary ? VarType::Binary : VarType::Integer);
        cost.push_back(uniform(-5, 10));
        anchor.push_back(uniform(static_cast<int>(lower.back()), static_cast<int>(upper.back())));
    }
    std::vector<std::vector<Real>> rows(uniform(1, 3), std::vector<Real>(n, 0.0));
    std::vector<Real> row_lower;
    std::vector<Real> row_upper;
    for (std::vector<Real>& row : rows) {
        const Real unit = units[uniform(0, static_cast<int>(units.size()) - 1)];
        std::vector<Real> offs = {0, 5e-6, 5e-5};
        if (unit >= 1000) {
            offs.push_back(5e-8 * unit);
        }
        if (rows.size() == 1) {
            offs.insert(offs.end(), {1e-8, 5e-7});
        }
        Real count = 0.0;  // the row's activity at the anchor, in units
        for (int j = 0; j < n; ++j) {
            if (uniform(0, 3) > 0) {
                const Real multiple = multiples[uniform(0, static_cast<int>(multiples.size()) - 1)];
                row[j] = nudged(rng, multiple * unit);
                count += multiple * anchor[j];
            }
        }
        const Real off = offs[uniform(0, static_cast<int>(offs.size()) - 1)];
        const Real side = count * unit + (uniform(0, 1) == 0 ? off : -off);
        const int kind = uniform(0, 5);
        row_lower.push_back(kind <= 2 ? -kInf : side);
        row_upper.push_back(kind <= 2 || kind == 4 ? side : kInf);
        if (kind == 5) {
            row_upper.back() = side + unit;
        }
    }
    return makeModel(uniform(0, 1) == 0 ? Sense::Minimize : Sense::Maximize, cost, lower, upper,
                     type, rows, row_lower, row_upper);
}

// Integer columns x_j of up to 3e7 in a row of nudged multiples of a unit,
// whose side leaves them room for their upper bounds. Each x_j has a y_j >= x_j
// that costs less than x_j earns and a binary v_j <= x_j, so `best`, with every
// x_j at its upper bound, is the one optimum. `past` is `best` with the last
// column, z, one up, which goes past the row (#992).
LpProblem wideModel(std::mt19937& rng, std::vector<Real>& best, std::vector<Real>& past) {
    constexpr auto I = VarType::Integer;
    constexpr auto B = VarType::Binary;
    auto uniform = [&](int lo, int hi) { return test::validityInt(rng, lo, hi); };
    const int pairs = uniform(1, 2);
    const Real unit = uniform(0, 1) == 0 ? 1 : 1000;
    const int n = 3 * pairs + 1;
    std::vector<Real> cost(n, 1.0);
    std::vector<Real> upper(n, 1.0);
    std::vector<VarType> type(n, B);
    std::vector<std::vector<Real>> rows(1, std::vector<Real>(n, 0.0));
    std::vector<Real> row_lower = {-kInf};
    std::vector<Real> row_upper = {0.0};
    Real side = 0.0;
    for (int p = 0; p < pairs; ++p) {
        const int x = 3 * p;
        const Real wide = uniform(1000000, unit == 1 ? 30000000 : 2000000);
        cost[x] = 3;
        cost[x + 1] = -1;
        upper[x] = upper[x + 1] = wide;
        type[x] = type[x + 1] = I;
        rows[0][x] = nudged(rng, unit);
        side += wide;
        std::vector<Real> at_most(n, 0.0);
        at_most[x] = 1;
        at_most[x + 1] = -1;
        std::vector<Real> at_least(n, 0.0);
        at_least[x] = 1;
        at_least[x + 2] = -1;
        rows.push_back(at_most);
        row_lower.push_back(-kInf);
        row_upper.push_back(0);
        rows.push_back(at_least);
        row_lower.push_back(0);
        row_upper.push_back(kInf);
    }
    rows[0][n - 1] = nudged(rng, unit);
    upper[n - 1] = 3;
    type[n - 1] = I;
    best = upper;
    best[n - 1] = 0;
    past = best;
    past[n - 1] = 1;
    // Half a unit of room, or with a unit of 1000 all of one but for 5e-5.
    const Real room = unit == 1 || uniform(0, 1) == 0 ? 0.5 : 1 - 5e-8;
    row_upper[0] = (side + room) * unit;
    return makeModel(Sense::Maximize, cost, std::vector<Real>(n, 0.0), upper, type, rows, row_lower,
                     row_upper);
}

// Audits models [first, first + count) of the draw `seed` gives of the two
// above. The wide ones are past enumerating: presolve must keep the optimum,
// and not let in a point that postsolves past the row.
void checkRandomLargeCoefs(int seed, int first, int count) {
    const auto cases = randomCheckCases();
    std::mt19937 rng(static_cast<unsigned>(seed));
    for (int t = 0; t < first + count; ++t) {
        std::vector<Real> best;
        std::vector<Real> past;
        const bool wide = t % 4 == 3;
        const LpProblem lp = wide ? wideModel(rng, best, past) : largeUnitModel(rng);
        if (t < first) {
            continue;
        }
        INFO("seed " << seed << ", model " << t);
        for (const PresolveCase& pc : cases) {
            if (!wide) {
                auditPresolve(lp, pc);
                auditPresolve(withoutObjective(lp), pc);
                continue;
            }
            INFO("presolve case: " << pc.name << "\nmodel:\n" << describe(lp));
            Presolver presolver;
            presolver.setOptions(pc.options);
            const LpProblem reduced = presolver.presolve(lp);
            CHECK_FALSE(presolver.isInfeasible());
            if (presolver.isInfeasible()) {
                continue;
            }
            for (const bool at_best : {true, false}) {
                std::vector<Real> xr;
                for (const Index j : presolver.colMapping()) {
                    xr.push_back(at_best ? best[j] : past[j]);
                }
                const std::vector<Real> full = presolver.postsolve(xr);
                INFO("reduced:\n" << describe(reduced) << "postsolved" << describe(full));
                const bool kept = pointFeasible(reduced, xr, kFeasTol);
                CHECK((kept || !at_best));
                CHECK((!kept || pointFeasible(lp, full, kFeasTol)));
                // To the integrality tolerance: an ulp of 3e7 is 4e-9.
                CHECK((!at_best || std::ranges::equal(full, best, [](Real a, Real b) {
                    return std::abs(a - b) <= 1e-6;
                })));
            }
        }
    }
}

int envInt(const char* name, int fallback) {
    const char* value = std::getenv(name);
    return value != nullptr ? std::stoi(value) : fallback;
}

}  // namespace

TEST_CASE("Validity: presolve keeps the optimum of random models, tiny coefficients included",
          "[validity]") {
    checkRandomPresolve(984, 0, 400);
}

// The same check on a draw of any size, hidden. For example:
//   MIPX_FUZZ_SEED=7 MIPX_FUZZ_COUNT=20000 mipx-tests "[.presolve-fuzz]"
// MIPX_FUZZ_FIRST skips to a model, so a draw can be split or one repeated.
TEST_CASE("Presolve fuzz: a random draw of the validity audit", "[.presolve-fuzz]") {
    checkRandomPresolve(envInt("MIPX_FUZZ_SEED", 1), envInt("MIPX_FUZZ_FIRST", 0),
                        envInt("MIPX_FUZZ_COUNT", 4000));
}

// The same with small integer coefficients only and equalities in every model.
TEST_CASE("Presolve fuzz: a random draw with equalities", "[.presolve-fuzz-equalities]") {
    checkRandomPresolve(envInt("MIPX_FUZZ_SEED", 1), envInt("MIPX_FUZZ_FIRST", 0),
                        envInt("MIPX_FUZZ_COUNT", 4000), true);
}

TEST_CASE("Validity: presolve keeps the optimum of random models with large coefficients",
          "[validity]") {
    checkRandomLargeCoefs(992, 0, 400);
}

TEST_CASE("Presolve fuzz: a random draw with large coefficients", "[.presolve-fuzz-large]") {
    checkRandomLargeCoefs(envInt("MIPX_FUZZ_SEED", 1), envInt("MIPX_FUZZ_FIRST", 0),
                          envInt("MIPX_FUZZ_COUNT", 4000));
}

// The models of #982's draw that failed, and four of later ones (seeds
// 20261220 and 98401). The sides are the sums the draw computed, to the last digit.
TEST_CASE("Regression #984: presolve keeps the optimum past rounded rows and tiny pivots",
          "[validity]") {
    constexpr auto I = VarType::Integer;
    constexpr auto B = VarType::Binary;
    constexpr auto C = VarType::Continuous;
    struct Model {
        const char* name;
        LpProblem lp;
    };
    std::vector<Model> models;
    // An integer point 1e-9 to 1e-7 past a row's side: presolve's tolerance
    // admits it, the enumeration does not.
    models.push_back(
        {"312", makeModel(Sense::Minimize, {-4, 1, 2, -1, 1, 0, 0}, {-2, 1, 1, 0, 0, 0, 0},
                          {1.3, 2, 4, 3, 3, 1, 1}, {I, I, I, I, I, B, B},
                          {{0, 2, 3, -1.0000000000000001e-09, -4, 0, 0},
                           {-1, -7, 0, 0, 5, 0, 0},
                           {0, 0, 0, 1, 0, -3, 0},
                           {0, 0, 0, 1, 0, -1, 0},
                           {0, 0, 0, 0, 1, 0, -3},
                           {0, 0, 0, 0, 1, 0, -1}},
                          {9, -7, -kInf, 0, -kInf, 0}, {10, -7, 0, kInf, 0, kInf})});
    LpProblem m422 = makeModel(Sense::Maximize, {3, -2, 4}, {-1.5, 1, 0}, {1, 4, 1}, {I, I, B},
                               {{5, 1e-08, 3}}, {-1.99999996}, {-1.99999996});
    m422.obj_offset = 1.5;
    models.push_back({"422", std::move(m422)});
    models.push_back(
        {"477",
         makeModel(Sense::Minimize, {0, 0, -4, 4, 0, 0, 0}, {0, 0, 0, -1, 0, -2.5, 0},
                   {3, 1, 1, 2, 1, 3.5, 1}, {I, B, I, I, I, C, B},
                   {{0, -4, -1, 7, -4, 0, 0},
                    {1, -3, -1, 3, 0, 1.0000000000000001e-09, 0},
                    {1, 0, 0, 0, 0, 0, -3},
                    {1, 0, 0, 0, 0, 0, -1}},
                   {-kInf, 1.0000000035000001, -kInf, 0}, {3, 1.0000000035000001, 0, kInf})});
    models.push_back({"1016", makeModel(Sense::Minimize, {-4, 4, 2, -3, 1, 4}, {0, 0, 0, 0.5, 0, 0},
                                        {1, 1, 1, 2.2999999999999998, 1, 1}, {B, I, B, I, B, B},
                                        {{0, -3, -1, 7, -1, 0},
                                         {-1e-08, 0, 1, -1, 3, -4},
                                         {-2, -3, -9.9999999999999995e-08, 2, -7, -2}},
                                        {5, -1, -kInf}, {5, -1, -8.0000001000000012})});
    models.push_back(
        {"1489",
         makeModel(Sense::Minimize, {3, 2, -2, 4}, {0, 0, 0, 0}, {1, 1, 1, kInf}, {B, B, B, C},
                   {{7, -2, -9.9999999999999995e-07, 1},
                    {3, 0, -1e-08, 2},
                    {-1.0000000000000001e-09, 2, 0, -2}},
                   {5, 3, -1.0000000000000001e-09}, {8, 3, -1.0000000000000001e-09})});
    models.push_back(
        {"1995", makeModel(Sense::Minimize, {2, 4, 0, -3, 1, -2}, {-2, 1, -2, -1, 0, 0},
                           {0, 2.2999999999999998, 1, 1, 1, kInf}, {I, I, I, I, B, C},
                           {{5, 0, 0, -7, 0, -1e-08},
                            {-2, 3, -9.9999999999999995e-08, 1, -2, 0},
                            {2, 0, 0, 7, -2, -1}},
                           {-12.000000007500001, 7.0000001000000003, 2.25},
                           {-12.000000007500001, 7.0000001000000003, 2.25})});
    models.push_back(
        {"3612", makeModel(Sense::Maximize, {1, -2, -4, 4, 1, 0}, {-2, 0, 0, -2, 0, 0},
                           {-0.69999999999999996, 1, 2, 0, 1, 1}, {I, B, I, I, I, B},
                           {{-7, 2, -1.0000000000000001e-09, -3, 0, 0},
                            {-3, 0, -3, 1e-08, 0, 0},
                            {3, -3, 0, -1e-08, 5, 0},
                            {0, 0, 1, 0, 0, -2},
                            {0, 0, 1, 0, 0, -1}},
                           {-kInf, 2.9999999800000001, -5.9999999800000001, -kInf, 0},
                           {18.999999999, 2.9999999800000001, -5.9999999800000001, 0, kInf})});
    // Two aggregator pivots of 1e-6: the first one's rounding, 2.8e-10, came
    // back from postsolve as 2.8e-4 on the integer column x0.
    models.push_back(
        {"2094",
         makeModel(Sense::Maximize, {-3, -3, -4, 2}, {0, 1, 0, -1}, {1, 2, 3, 1}, {I, I, I, I},
                   {{9.9999999999999995e-07, -2, 1, -7},
                    {0, 0, 7, -1.0000000000000001e-09},
                    {0, 5, -9.9999999999999995e-07, -4}},
                   {7, 14.000000001, 8.9999979999999997}, {7, 17.000000001, 8.9999979999999997})});
    // The dual-fixing substitution read a row tight at the optimum (0, 1, -1,
    // -1), its entries rounded by earlier passes, as ruling that point out.
    models.push_back(
        {"3987", makeModel(Sense::Minimize, {-2, -3, 4, 4}, {0, 0, -2, -2.5}, {1, 1, 1, 3.5},
                           {I, I, I, C}, {{0, 5, 5, -0.5}, {-3, 0, 2, 0}, {2, -3, 2, -3}},
                           {-kInf, -3, -2}, {2.5, kInf, -2})});
    // Equation probing tied the columns of coefficient 1e-9 to the binary,
    // though the equation holds to 1e-9 wherever they are.
    models.push_back(
        {"1533", makeModel(Sense::Minimize, {2, -3, -1, 4, -2, 0}, {-0.5, 0, 0, 0, 0, 0},
                           {1, 1, 1, 3, 4, 1}, {I, I, I, I, C, B},
                           {{1.0000000000000001e-09, 2, -3, -2, -3, 0},
                            {0, 0, 0, 0, 1, -4},
                            {0, 0, 0, 0, 1, -1.5}},
                           {1.0000000000000001e-09, -kInf, 0}, {1.0000000000000001e-09, 0, kInf})});
    models.push_back(
        {"2798", makeModel(Sense::Minimize, {-2, -4, -4, -4, 0, -4}, {-1, 0, 0.5, -1, 0, 0},
                           {2.2999999999999998, 1, 2, 1, 1, 1}, {I, B, I, I, B, B},
                           {{2, 0, -1.0000000000000001e-09, 0, 5, 2}, {-4, 0, -4, 0, 0, 1e-08}},
                           {6.9999999989999999, -8}, {6.9999999989999999, -8})});
    // A continuous bound through a coefficient of 1e-8, 2.7e-8 inside the
    // optimum by the rounding of its row's side, read as infeasible.
    LpProblem m88213 =
        makeModel(Sense::Minimize, {-1, -4, -3, 3, -3, -4, 0}, {-2, -2.5, -2, 0, -2, -2.5, 0},
                  {-1, 0, -0.69999999999999996, 2, 1, 0, kInf}, {I, I, I, I, I, I, C},
                  {{5, -7, -3, -4, 7, 0, 2},
                   {-7, 7, 9.9999999999999995e-07, -2, -4, 0, -2},
                   {-4, 7, 0, 0, 1, -3, -1e-08}},
                  {-3.5, 7.4999979999999997, -7.500000000000001e-09},
                  {-2.5, 9.4999979999999997, -7.500000000000001e-09});
    m88213.obj_offset = 1.5;
    models.push_back({"88213", m88213});
    // Probing took a general integer column, down to [0, 1] once a clique had
    // been added, for a binary the probe had fixed: infeasible.
    models.push_back(
        {"110050",
         makeModel(Sense::Maximize, {-4, -2, -2, -1, 4, -2, -2}, {0, -1, -1, -0.5, 0, 0, -1},
                   {1.3, 1.3, 1, 1, 1, 1, 1.3}, {I, I, I, I, B, B, I},
                   {{7, 0, 3, 5, -4, -4, 0}, {-4, 1, -1, 3, -1, 0, 1}, {0, 7, 5, -7, -2, -3, 7}},
                   {-kInf, -kInf, 7}, {-4, -1, kInf})});
    for (const Model& m : models) {
        INFO("model " << m.name);
        for (PresolveCase pc : randomCheckCases()) {
            // 2094 fails at a cap of 1 only; 3987 from 3 on; 88213 from 7.
            for (const Index rounds : {1, 2, 3, 20}) {
                INFO("round cap " << rounds);
                pc.max_rounds = rounds;
                auditPresolve(m.lp, pc);
                auditPresolve(withoutObjective(m.lp), pc);
            }
        }
    }

    // 88213 has two right answers and no third: 16.5 keeps every row but for
    // rounding (1.4e-16), and 13.5 is 1e-8 past the last row, which the
    // solver's tolerance allows.
    REQUIRE_THAT(enumerate(m88213, true).best, WithinAbs(16.5, kObjTol));
    REQUIRE_THAT(enumerate(withRowSlack(m88213, kFeasTol), true).best, WithinAbs(13.5, kObjTol));
    for (const PresolveCase& pc : randomCheckCases()) {
        INFO("88213 solved, presolve case: " << pc.name);
        MipSolver solver;
        solver.setVerbose(false);
        solver.setNumThreads(1);
        solver.setGapTolerance(0.0);
        solver.setRootPresolveOptions(pc.options);
        solver.load(m88213);
        const auto result = solver.solve();
        REQUIRE(result.status == Status::Optimal);
        CHECK(pointFeasible(m88213, result.solution, kFeasTol));
        CHECK_THAT(result.objective, WithinAbs(16.5, kObjTol) || WithinAbs(13.5, kObjTol));
    }
}

// Two models of seed 98403's draw, with coefficients of 1e-9 that a rule read
// as 0 or as equal.
TEST_CASE("Regression #990: presolve counts a tiny coefficient by its column's range",
          "[validity]") {
    constexpr auto I = VarType::Integer;
    constexpr auto B = VarType::Binary;
    constexpr auto C = VarType::Continuous;
    // Once x0 and x1 are fixed the first two rows are parallel but for 7e-9 on
    // the free x3: the second was dropped, and (2, -1, 0, -3e9) is 20 past it.
    const LpProblem m147415 =
        makeModel(Sense::Maximize, {1, -2, -2, 2}, {1, -2, -0.5, -kInf}, {2, -1, 3, kInf},
                  {I, I, I, C}, {{-4, 0, -1, 1e-09}, {-2, 1, 3, -1e-08}, {-3, -1e-06, 0, 0}},
                  {-11.0000000015, -kInf, -6.9999989999999999},
                  {-11.0000000015, 5.0000000150000004, -5.9999989999999999});
    // The aggregator rounded the sides of 3 <= -1e-9 x1 + 3 x2 - 3 x3 <= 5 to
    // an equation, and equation probing tied x1 to x3 by it.
    LpProblem m151661 = makeModel(
        Sense::Minimize, {-3, 4, -2, 4, -3, 4, -1}, {0, -1, 1, 0, -2, -0.5, -kInf},
        {1, 0.3, 3, 1, 1, 3, kInf}, {B, I, I, I, I, I, C},
        {{-1, 0, 3, 1e-09, 3, -4, 0}, {-3, 2, 5, -3, 1, -1e-09, 1.5}, {0, -1e-09, 3, -3, -7, 0, 0}},
        {-kInf, 1.9999999970000002, 3}, {-5.9999999989999999, 2.9999999970000002, 5});
    m151661.obj_offset = 1.5;
    for (const LpProblem& lp : {m147415, m151661}) {
        INFO("model of " << lp.num_cols << " columns");
        for (PresolveCase pc : randomCheckCases()) {
            for (const Index rounds : {1, 2, 3, 20}) {
                INFO("round cap " << rounds);
                pc.max_rounds = rounds;
                auditPresolve(lp, pc);
                auditPresolve(withoutObjective(lp), pc);
            }
        }
    }

    // With the sense flipped the far point was the reduced model's optimum.
    LpProblem flipped = m147415;
    flipped.sense = Sense::Minimize;
    REQUIRE_THAT(enumerate(flipped, true).best, WithinAbs(-5.0, kObjTol));
    for (const PresolveCase& pc : randomCheckCases()) {
        INFO("147415 flipped, presolve case: " << pc.name);
        MipSolver solver;
        solver.setVerbose(false);
        solver.setNumThreads(1);
        solver.setGapTolerance(0.0);
        solver.setRootPresolveOptions(pc.options);
        solver.load(flipped);
        const auto result = solver.solve();
        REQUIRE(result.status == Status::Optimal);
        CHECK(pointFeasible(flipped, result.solution, kFeasTol));
        // A row tolerance of 1e-6 moves x3, whose coefficient is 1e-9, by 1e3.
        CHECK(result.objective <= -5.0 + 1e-5);
    }
}

TEST_CASE("Regression #990: an integer pivot's test keeps to its rows' sides", "[validity]") {
    constexpr auto I = VarType::Integer;
    constexpr auto B = VarType::Binary;
    // In the first three, 5e-7 x2 reaches 5e-5 and was ignored next to a pivot
    // of 1000. A coefficient that is no multiple of the pivot is refused now.
    // Put on the first row's side it let in (1, 0, 100, 1), 5e-5 past that
    // side and 11 over the optimum.
    const LpProblem loosened =
        makeModel(Sense::Maximize, {10, 5, 1, 1}, {0, 0, 0, 0}, {1, 1, 100, 1}, {B, B, I, B},
                  {{1000, 1000, 5e-7, 0}, {1, 0, 0, -1}}, {-kInf, 0}, {1000, kInf});
    // Every integer point misses the first row by 1.4e-4 or more; x0 was taken
    // for integral, as 5e-5 is enough on the row's other side.
    const LpProblem missed =
        makeModel(Sense::Maximize, {0, 0, 1}, {0, 0, 0}, {1, 1, 100}, {B, B, I},
                  {{1000, 1000, 5e-7}, {100, 0, -1}}, {999.99986, 0}, {999.99986, kInf});
    // Substituting x0 left it 5e-8 from integral at x2 = 99, where an integral
    // x0 misses the first row by 5e-5. The optimum is 0.
    const LpProblem dropped =
        makeModel(Sense::Maximize, {0, 0, 1}, {0, 0, 0}, {1, 1, 100}, {B, B, I},
                  {{1000, 1000, 5e-7}, {1, 0, -0.01}}, {1000, 0}, {1000, kInf});
    // Sides 8e-9 apart read as an equation's. The upper one is 1.6e-7 of 0.05
    // from a multiple of it, the lower one is a multiple.
    const LpProblem gap =
        makeModel(Sense::Minimize, {1, 1, 2}, {0, 0, 0}, {10, 3, 3}, {I, I, I},
                  {{0.05, -0.05, -0.05}, {1, 1, 2}}, {0.05, 3}, {0.05 + 8e-9, kInf});
    // Fixing x3 leaves the first row's side 7e-10 below 0.007, which is 7e-7
    // of its pivot: it was rounded to 0.006.
    const LpProblem rounded =
        makeModel(Sense::Maximize, {1, 1, 1, 0}, {0, 0, 0, 1e7}, {10, 10, 10, 1e7}, {I, I, I, I},
                  {{0.001, 0.001, 0, 1}, {1, 0, -1, 0}}, {-kInf, 0}, {10000000.007, kInf});
    // x1 came out 8e-8 from integral, from 1e-9 x2 in the second row, and x0,
    // substituted before it, 100 times that.
    const LpProblem chained = makeModel(
        Sense::Maximize, {0, 0, 1, 0, 0}, {0, 0, 0, 0, 0}, {203, 2, 80, 2, 1}, {I, I, I, I, B},
        {{1, -100, 0, 0, -3}, {0, 1, -1e-9, -1, 0}, {0, 1, 0.0125, 0, 0}}, {0, 0, -kInf},
        {0, 0, 2});
    // The second row proves x0 integral, but substituted from the first one x0
    // is 5e-6 from integral at x2 = 1, where the second row misses by 5e-9.
    const LpProblem small_proof = makeModel(
        Sense::Maximize, {0, 0, 2, 0, 1}, {0, 0, 0, 0, 0}, {2, 2, 1, 1, 1}, {I, I, B, B, B},
        {{1, -1, 5e-6, 0, 0}, {0.001, 0, 0.001, 0.001, 0}, {1, 0, 0, 0, -1}}, {0, 0.002 - 8e-9, 0},
        {0, 0.002, kInf});
    const std::vector<std::pair<std::string, LpProblem>> models = {
        {"chained", chained},   {"small proof", small_proof}, {"gap", gap},
        {"loosened", loosened}, {"missed", missed},           {"dropped", dropped},
        {"rounded", rounded}};
    for (const auto& model : models) {
        const LpProblem& lp = model.second;
        DYNAMIC_SECTION("model: " << model.first) {
            std::vector<PresolveCase> cases = presolveCases();
            cases.push_back({"MIP defaults", PresolveOptions::mip()});
            // A tightened bound of x0 is 1.6e-7 inside the one its row implies.
            PresolveOptions loose_bounds;
            loose_bounds.enable_aggregator = true;
            loose_bounds.enable_activity_bound_tightening = false;
            cases.push_back({"aggregator without bound tightening", loose_bounds});
            for (const PresolveCase& pc : cases) {
                auditPresolve(lp, pc);
                auditPresolve(withoutObjective(lp), pc);
            }
        }
    }

    // 1000.0000000005 is 5e-7 from a multiple of 0.001, over 0.001: at x1 = 100
    // x0 came out 5e-5 from integral. Too wide to enumerate.
    const LpProblem large_quotient = makeModel(
        Sense::Maximize, {0, 10, 0, 1}, {0, 0, 0, 0}, {100000001, 100, 1, 1}, {I, I, B, B},
        {{0.001, -1000.0000000005, -0.001, 0}, {1, 0, 0, 1e6}}, {0, -kInf}, {0, 100000001});
    // 9e-10 from a multiple here, but x1 = 1e5 made it 9e-5.
    const LpProblem wide_range = makeModel(
        Sense::Maximize, {0, 10, 0, 1}, {0, 0, 0, 0}, {100000001, 100000, 1, 1}, {I, I, B, B},
        {{0.001, -1.0000000000009, -0.001, 0}, {1, 0, 0, 1e6}}, {0, -kInf}, {0, 100000001});
    for (const LpProblem& lp : {large_quotient, wide_range}) {
        const std::vector<Real> point = {100000000, lp.col_upper[1], 0, 0};
        REQUIRE(pointFeasible(lp, point, kFeasTol));
        for (const PresolveCase& pc : randomCheckCases()) {
            INFO("x1 up to " << lp.col_upper[1] << ", presolve case: " << pc.name);
            Presolver presolver;
            presolver.setOptions(pc.options);
            const LpProblem reduced = presolver.presolve(lp);
            REQUIRE_FALSE(presolver.isInfeasible());
            std::vector<Real> xr;
            for (const Index j : presolver.colMapping()) {
                xr.push_back(point[j]);
            }
            const std::vector<Real> full = presolver.postsolve(xr);
            INFO("reduced:\n" << describe(reduced) << "postsolved" << describe(full));
            CHECK(pointFeasible(lp, full, kFeasTol));
        }
    }

    // 1000.000000000003 is within rounding of 1000, but x1 = x2 = 1e6 made an
    // x0 that cancels to near 0 come out 3e-6 from integral.
    const LpProblem cancelling = makeModel(
        Sense::Maximize, {0, 1, 0, 1}, {-kInf, 0, 0, 0}, {kInf, 1e6, 1e6, 1}, {I, I, I, B},
        {{1, -1000.000000000003, 1000, 0}, {1e-4, 0, 0, 1}}, {0, -kInf}, {0, 1});
    const std::vector<Real> missing = {0, 1e6, 1e6, 0};
    REQUIRE_FALSE(pointFeasible(cancelling, missing, kFeasTol));
    for (const PresolveCase& pc : randomCheckCases()) {
        INFO("cancelling terms, presolve case: " << pc.name);
        Presolver presolver;
        presolver.setOptions(pc.options);
        const LpProblem reduced = presolver.presolve(cancelling);
        REQUIRE_FALSE(presolver.isInfeasible());
        std::vector<Real> xr;
        for (const Index j : presolver.colMapping()) {
            xr.push_back(missing[j]);
        }
        const std::vector<Real> full = presolver.postsolve(xr);
        INFO("reduced:\n" << describe(reduced) << "postsolved" << describe(full));
        CHECK((!pointFeasible(reduced, xr, kFeasTol) || pointFeasible(cancelling, full, kFeasTol)));
    }

    // The same coefficients in an inequality, whose side of 500 was rounded to
    // 0: the one optimum is 3e-5 past that.
    const LpProblem cut =
        makeModel(Sense::Maximize, {0, 1, 1, 1}, {-kInf, 0, 0, 0}, {kInf, 1e7, 1, 1}, {I, I, B, B},
                  {{1000, 1000.000000000003, 1000, 0}, {1000, 1000, 0, 0}, {1, 0, 0, 1}},
                  {-kInf, 0, -kInf}, {500, kInf, 0});
    const std::vector<Real> optimum = {-1e7, 1e7, 0, 1};
    REQUIRE(pointFeasible(cut, optimum, kFeasTol));
    for (const PresolveCase& pc : randomCheckCases()) {
        INFO("cut side, presolve case: " << pc.name);
        Presolver presolver;
        presolver.setOptions(pc.options);
        const LpProblem reduced = presolver.presolve(cut);
        REQUIRE_FALSE(presolver.isInfeasible());
        std::vector<Real> xr;
        for (const Index j : presolver.colMapping()) {
            xr.push_back(optimum[j]);
        }
        const std::vector<Real> full = presolver.postsolve(xr);
        INFO("reduced:\n" << describe(reduced) << "postsolved" << describe(full));
        CHECK(pointFeasible(reduced, xr, kFeasTol));
        CHECK(pointFeasible(cut, full, kFeasTol));
        CHECK_THAT(full[1], WithinAbs(1e7, kObjTol));
    }

    // x0 and x1 both round the first row's side, and an inexact multiple moves
    // the row by 9.7e-8 for each. Unrecorded, that took the side from 58000000
    // to 57999999 and cut off the optimum, when the inexact pivot was second.
    const Real wide = 29000000;
    const Real inexact = 1 + 15 * std::ldexp(1.0, -52);
    for (const auto& [a0, a1] : {std::pair{1.0, inexact}, std::pair{inexact, 1.0}}) {
        const LpProblem twice =
            makeModel(Sense::Maximize, {3, 3, -1, -1, 1, 1, 1}, {0, 0, 0, 0, 0, 0, 0},
                      {wide, wide, wide, wide, 3, 1, 1}, {I, I, I, I, I, B, B},
                      {{a0, a1, 0, 0, 1, 0, 0},
                       {1, 0, -1, 0, 0, 0, 0},
                       {0, 1, 0, -1, 0, 0, 0},
                       {1, 0, 0, 0, 0, -1, 0},
                       {0, 1, 0, 0, 0, 0, -1}},
                      {-kInf, -kInf, -kInf, 0, 0}, {58000000.5, 0, 0, kInf, kInf});
        const std::vector<Real> best = {wide, wide, wide, wide, 0, 1, 1};
        REQUIRE(pointFeasible(twice, best, kFeasTol));
        for (const PresolveCase& pc : randomCheckCases()) {
            INFO("inexact pivot " << (a0 == 1.0 ? "x1" : "x0") << ", presolve case: " << pc.name);
            Presolver presolver;
            presolver.setOptions(pc.options);
            const LpProblem reduced = presolver.presolve(twice);
            REQUIRE_FALSE(presolver.isInfeasible());
            std::vector<Real> xr;
            for (const Index j : presolver.colMapping()) {
                xr.push_back(best[j]);
            }
            const std::vector<Real> full = presolver.postsolve(xr);
            INFO("reduced:\n" << describe(reduced) << "postsolved" << describe(full));
            CHECK(pointFeasible(reduced, xr, kFeasTol));
            CHECK(pointFeasible(twice, full, kFeasTol));
        }
    }
}

TEST_CASE("Regression #992: a row's side is rounded within the row tolerance", "[validity]") {
    constexpr auto I = VarType::Integer;
    constexpr auto B = VarType::Binary;
    // x0 = 1 misses the first row by 5e-5, 5e-8 of its coefficient: the row
    // was scaled to x0 + x1 <= 1, for 111 where the optimum is 100.
    const LpProblem binary =
        makeModel(Sense::Maximize, {10, 5, 1, 1}, {0, 0, 0, 0}, {1, 1, 100, 1}, {B, B, I, B},
                  {{1000, 1000, 0, 0}, {1, 0, 0, -1}}, {-kInf, 0}, {999.99995, kInf});
    // The aggregator took the side for a multiple of 1000 and held the row at
    // it, for x0 = 2.99999995 and 132 where the optimum is 122.
    const LpProblem integer =
        makeModel(Sense::Maximize, {10, 5, 1, 1}, {0, 0, 0, 0}, {3, 3, 100, 3}, {I, I, I, I},
                  {{1000, 1000, 0, 0}, {1, 0, 0, -1}}, {-kInf, 0}, {2999.99995, kInf});
    // The same from below: x0 + x1 >= 1 needs 5e-5 more than x0 = 1 gives.
    const LpProblem lower =
        makeModel(Sense::Minimize, {5, 10, 1, 1}, {0, 0, 0, 0}, {1, 1, 100, 1}, {B, B, I, B},
                  {{1000, 1000, 0, 0}, {-1, 0, 0, 1}}, {1000.00005, 0}, {kInf, kInf});
    std::vector<PresolveCase> cases = presolveCases();
    cases.push_back({"MIP defaults", PresolveOptions::mip()});
    const std::vector<std::pair<std::string, LpProblem>> models = {
        {"binary", binary}, {"integer", integer}, {"lower", lower}};
    for (const auto& model : models) {
        DYNAMIC_SECTION("model: " << model.first) {
            for (const PresolveCase& pc : cases) {
                auditPresolve(model.second, pc);
                auditPresolve(withoutObjective(model.second), pc);
            }
        }
    }
}

// Integer-row strengthening sets the first row's coefficients to d, its largest
// activity less its side, small next to the row's numbers. The new side missed
// its multiple of d by the rounding of those, and the Chvatal-Gomory step rounded
// it down a whole d.
TEST_CASE("Regression #994: strengthening a row keeps the optimum its rounding would cut off",
          "[validity]") {
    constexpr auto I = VarType::Integer;
    constexpr auto B = VarType::Binary;
    // d = 5e-7, within the feasibility tolerance: every point is.
    const LpProblem within =
        makeModel(Sense::Maximize, {9, 9}, {0, 0}, {4, 1}, {I, B},
                  {{1000.0000000000002, 1000.0000000000002}}, {-kInf}, {4999.9999994999998});
    // d = 5e-5 once x3 is fixed at 4: (0, 1, 1, 3) is the optimum, 17.
    const LpProblem above =
        makeModel(Sense::Maximize, {2, 7, 10, 0}, {-1, 1, 0, 0}, {0, 2, 1, 4}, {I, I, B, I},
                  {{0, 14000, 14000.000000000009, -7000.0000000000018},
                   {-0.99999999999999978, 1.0000000000000002, -0.99999999999999978, 0}},
                  {-kInf, -kInf}, {13999.999949999999, 2.0000049999999998});
    // d = 5e-6 once x0 is fixed at 0, which cut off (0, 0, 3).
    const LpProblem feasibility =
        makeModel(Sense::Maximize, {0, 0, 0}, {0, -1, -1}, {1, 1, 3}, {I, I, I},
                  {{200000.00000000006, -99999.999999999913, 100000}, {0, 100000, 100000}},
                  {-kInf, 199999.99999499999}, {399999.99999500002, kInf});
    const std::vector<std::pair<std::string, LpProblem>> models = {
        {"within", within}, {"above", above}, {"feasibility", feasibility}};
    std::vector<PresolveCase> cases = presolveCases();
    cases.push_back({"MIP defaults", PresolveOptions::mip()});
    for (const auto& model : models) {
        DYNAMIC_SECTION("model: " << model.first) {
            for (const PresolveCase& pc : cases) {
                auditPresolve(model.second, pc);
                auditPresolve(withoutObjective(model.second), pc);
            }
        }
    }

    // A row left alone keeps its coefficients: no 5e-7 for 1000.
    PresolveOptions options = PresolveOptions::mip();
    Presolver presolver;
    presolver.setOptions(options);
    presolver.setMaxRounds(1);
    const LpProblem reduced = presolver.presolve(within);
    for (Index i = 0; i < reduced.num_rows; ++i) {
        for (const Real a : reduced.matrix.row(i).values) {
            CHECK(std::abs(a) > 0.5);
        }
    }
}

// Enumerating the first row gives a clique with both literals of x2 (x4 is
// 1 - x2), and adding it left a clique over x0 and x3 that no point meets.
TEST_CASE("Regression #995: a clique with a literal fixed on the way keeps the optimum",
          "[validity]") {
    constexpr auto I = VarType::Integer;
    constexpr auto B = VarType::Binary;
    const LpProblem lp = makeModel(
        Sense::Minimize, {-1, 1, 2, -2, -4, -4}, {0, 1, 0, 0, 0, -1}, {1, 4, 3, 1, 1, 0},
        {B, I, I, B, B, I}, {{-2, 0, 7, 2, 5, 0}, {7, 1, -3, -4, -2, 7}, {5, -4, -3, 2, -7, -2}},
        {7, -kInf, -8}, {7, 3, -8});
    REQUIRE(pointFeasible(lp, {1, 3, 1, 1, 0, 0}, 0.0));
    std::vector<PresolveCase> cases = presolveCases();
    cases.push_back({"MIP defaults", PresolveOptions::mip()});
    for (const PresolveCase& pc : cases) {
        auditPresolve(lp, pc);
        auditPresolve(withoutObjective(lp), pc);
    }
}

// Fixing a continuous column off its value moves a row's side: by 1e-8 that is
// a whole unit of an integer column with a coefficient of 1e-8. The solver
// scales such a row up and holds it tightly, so the full solve was wrong too.
TEST_CASE("Regression #993: no column is fixed where that moves an integer one by a unit",
          "[validity]") {
    constexpr auto C = VarType::Continuous;
    constexpr auto I = VarType::Integer;
    constexpr auto B = VarType::Binary;
    struct Model {
        std::string name;
        LpProblem lp;
        std::vector<Real> best;
    };
    const std::vector<Model> models = {
        // The last row forces x5 to its bound, 1e-8 past the 3 it fixes x5 at.
        {"forcing row",
         makeModel(Sense::Maximize, {1, -1, -4, -3, 4, -3}, {0, -1.5, 0, -2, 0, -kInf},
                   {1.3, 0, 1, -1, 1, kInf}, {I, I, B, I, B, C},
                   {{3, -2, -4, 0, -7, 0}, {0, -2, 0, -1e-8, 3, 1}, {-2, -2, 0, 0, 0, 1}},
                   {3, -kInf, 1}, {3, 3.0000000199999999, 1}),
         {1, 0, 0, -2, 0, 3}},
        // y, of width 1e-8, was fixed at 1, which takes a unit of x0 or x1.
        {"fixed column",
         makeModel(Sense::Minimize, {3, 3, 1}, {0, 0, 1}, {3, 3, 1.0000000099999999}, {I, I, C},
                   {{1e-8, 1e-8, 1}}, {1.0000000099999999}, {kInf}),
         {0, 0, 1.0000000099999999}}};
    std::vector<PresolveCase> cases = presolveCases();
    cases.push_back({"MIP defaults", PresolveOptions::mip()});
    for (const Model& model : models) {
        DYNAMIC_SECTION("model: " << model.name) {
            REQUIRE(pointFeasible(model.lp, model.best, 0.0));
            for (const PresolveCase& pc : cases) {
                auditPresolve(model.lp, pc);
                auditPresolve(withoutObjective(model.lp), pc);
            }
            MipSolver solver;
            solver.setVerbose(false);
            solver.setNumThreads(1);
            solver.load(model.lp);
            const auto result = solver.solve();
            REQUIRE(result.status == Status::Optimal);
            CHECK_THAT(result.objective, WithinAbs(objective(model.lp, model.best), 1e-6));
        }
    }
}

// Each fixing of a column of width up to 1e-8 moves a row's sides by a little,
// and the integer logic that reads the row next takes them as exact.
TEST_CASE("Regression #944: fixings that add up in a row cut off no integer point", "[validity]") {
    constexpr auto C = VarType::Continuous;
    constexpr auto B = VarType::Binary;
    constexpr auto I = VarType::Integer;
    struct Model {
        std::string name;
        LpProblem lp;
        std::vector<Real> best;
    };
    std::vector<Model> models;
    {
        // c1 to c10 at 0 leave r0 9.9e-8 short of x0 = x1 = 1.
        std::vector<Real> obj(14, 1.0);
        std::vector<Real> lb(14, 0.0);
        std::vector<Real> ub(14, 5e-9);
        std::vector<VarType> types(14, C);
        std::vector<std::vector<Real>> rows(5, std::vector<Real>(14, 0.0));
        for (Index j = 2; j < 12; ++j) {
            rows[0][j] = -2.0;
        }
        obj[1] = 2.0;
        obj[12] = obj[13] = 0.0;
        lb[12] = lb[13] = -kInf;
        ub[0] = ub[1] = 1.0;
        ub[12] = ub[13] = kInf;
        types[0] = types[1] = B;
        rows[0][0] = rows[0][1] = 0.001;
        rows[1][0] = rows[1][1] = 1.0;
        rows[2][0] = rows[2][1] = rows[2][12] = rows[2][13] = 1.0;
        rows[3][12] = rows[3][13] = 1.0;
        rows[4][12] = 1.0;
        rows[4][13] = -1.0;
        std::vector<Real> best(14, 5e-9);
        best[0] = best[1] = 1.0;
        best[12] = best[13] = 0.0;
        models.push_back({"substitution",
                          makeModel(Sense::Minimize, obj, lb, ub, types, rows,
                                    {-kInf, 1, 2, -kInf, -100}, {0.001999901, kInf, kInf, 0, 100}),
                          best});
    }
    models.push_back(
        {"small coefficient",
         makeModel(Sense::Minimize, {0, 0, 0, 1}, {0, 0, 0, 0}, {1, 1, 1, 9e-12}, {B, B, B, C},
                   {{2e-6, 2e-6, 2e-6, -1}, {1, 1, 0, 0}, {0, 1, 1, 0}, {1, 0, 1, 0}},
                   {-kInf, 1, 1, 1}, {3.999992e-6, kInf, kInf, kInf}),
         {1, 1, 0, 9e-12}});
    {
        // Twelve y at 0 leave x1 >= 1.00000012.
        std::vector<Real> obj(13, 0.0);
        std::vector<Real> ub(13, 1e-8);
        std::vector<VarType> types(13, C);
        std::vector<Real> best(13, 1e-8);
        obj[0] = best[0] = 1.0;
        ub[0] = 3.0;
        types[0] = I;
        models.push_back({"fixed columns",
                          makeModel(Sense::Minimize, obj, std::vector<Real>(13, 0.0), ub, types,
                                    {std::vector<Real>(13, 1.0)}, {1.00000012}, {kInf}),
                          best});
    }
    {
        // As above, but each y alone is within the limit: only their sum is not.
        std::vector<Real> obj(32, 0.0);
        std::vector<Real> ub(32, 4e-9);
        std::vector<VarType> types(32, C);
        std::vector<Real> best(32, 4e-9);
        obj[0] = best[0] = 1.0;
        ub[0] = 3.0;
        types[0] = I;
        models.push_back({"sum of fixed columns",
                          makeModel(Sense::Minimize, obj, std::vector<Real>(32, 0.0), ub, types,
                                    {std::vector<Real>(32, 1.0)}, {1.00000012}, {kInf}),
                          best});
    }
    // y at 0 moves the second row by 5e-11, next to 1e-4: the LP then reads
    // x0 + x1 + x2 <= 3.9999995 against >= 4.
    models.push_back(
        {"small move next to a small coefficient",
         makeModel(Sense::Minimize, {2, 1, 1, 1}, {0, 0, 0, 0}, {3, 3, 1, 1e-10}, {I, I, B, C},
                   {{0.01, 0.01, 0.02, 1}, {1e-4, 1e-4, 1e-4, -0.5}, {1, 1, 1, 0}},
                   {0.0400000001, -kInf, 4}, {kInf, 0.00039999995, kInf}),
         {0, 3, 1, 1e-10}});
    // A row here is already displaced when it becomes forcing, so its gap alone is
    // not how far its columns may be from where it puts them.
    models.push_back(
        {"displaced forcing row",
         makeModel(Sense::Minimize, {1, -3, -2, 0, 1, 1, 1, 0, 0}, {0, 0, 0, 0, 0, 0, 0, 1, 0},
                   {1, 1, 1, 1e-9, 1e-9, 1e-9, 1e-9, 1.000000001, 1e-9},
                   {B, B, B, C, C, C, C, C, C},
                   {{-1, 0, -1, -1, -1, -1, -1, -1, -1},
                    {-10, -10, 10, 0, 10, 10, 10, 0, 0},
                    {1, 1, 0, 0, 0, 0, 0, 0, 0},
                    {-1, -1, -1, 0, 0, 0, 0, 0, 0},
                    {0, -1, -1, 0, 0, 0, 0, 0, 0},
                    {2, 1, 1, 0, 0, 0, 0, 0, 0}},
                   {-kInf, -kInf, 1, -2, -2, -kInf}, {-2.000000003, 1e-8, kInf, kInf, kInf, 2}),
         {0, 1, 1, 1e-9, 0, 1e-9, 0, 1, 1e-9}});
    // The y row has no integer column: the y at 0 leave z <= 0, and z bounds x0.
    models.push_back(
        {"through a continuous column",
         makeModel(Sense::Minimize, {-3, 1, 1, 1, 0}, {0, 0, 0, 0, -5}, {1, 1e-8, 1e-8, 1e-8, kInf},
                   {B, C, C, C, C}, {{0, 1, 1, 1, -1}, {-1, 0, 0, 0, 1}}, {0, -0.99999997},
                   {kInf, kInf}),
         {1, 1e-8, 1e-8, 1e-8, 3e-8}});
    // x0 + x1 + x2 = 2 cancels the integer columns of the second row.
    models.push_back(
        {"cancelled integer columns",
         makeModel(Sense::Minimize, {-1, 0, -2, 1, 1, 0}, {0, 0, 0, 0, 0, 0},
                   {1, 1, 1, 1e-8, 1e-8, 1e-8}, {B, B, B, C, C, C},
                   {{-1, 0, 1, 0, -2, -2},
                    {-1, -1, -1, -1, -1, -1},
                    {-2, -1, 0, 0, 0, 0},
                    {-1, -1, -1, 0, 0, 0},
                    {-1, -1, 0, 0, 0, 0}},
                   {-4e-8, -2.00000003, -2, -2, -1}, {kInf, -2.00000003, kInf, -2, kInf}),
         {1, 0, 1, 1e-8, 1e-8, 1e-8}});
    // Each row y + y' <= width forces its pair to 0, which moves the last row by
    // the width. 14 of 9e-9, or 31 of 4e-9, leave x0 >= 1.00000012. One of 4e-9
    // is within the limit, so there it is their sum that is not.
    for (const auto& [pairs, width] :
         {std::pair<Index, Real>{14, 9e-9}, std::pair<Index, Real>{31, 4e-9}}) {
        const Index cols = 1 + 2 * pairs;
        std::vector<Real> obj(cols, 0.0);
        std::vector<Real> ub(cols, 1.0);
        std::vector<VarType> types(cols, C);
        std::vector<Real> best(cols, 0.0);
        std::vector<std::vector<Real>> rows(pairs + 1, std::vector<Real>(cols, 0.0));
        std::vector<Real> row_lb(pairs + 1, -kInf);
        std::vector<Real> row_ub(pairs + 1, width);
        obj[0] = best[0] = 1.0;
        ub[0] = 3.0;
        types[0] = I;
        for (Index k = 0; k < pairs; ++k) {
            rows[k][1 + 2 * k] = rows[k][2 + 2 * k] = 1.0;
            best[1 + 2 * k] = width;
        }
        rows[pairs].assign(cols, 1.0);
        row_lb[pairs] = 1.00000012;
        row_ub[pairs] = kInf;
        models.push_back({width > 5e-9 ? "forcing rows" : "sum of forcing rows",
                          makeModel(Sense::Minimize, obj, std::vector<Real>(cols, 0.0), ub, types,
                                    rows, row_lb, row_ub),
                          best});
    }
    std::vector<PresolveCase> cases = presolveCases();
    cases.push_back({"MIP defaults", PresolveOptions::mip()});
    for (const Model& model : models) {
        DYNAMIC_SECTION("model: " << model.name) {
            REQUIRE(pointFeasible(model.lp, model.best, 1e-15));
            for (const PresolveCase& pc : cases) {
                CAPTURE(pc.name);
                MipSolver solver;
                solver.setVerbose(false);
                solver.setNumThreads(1);
                solver.setRootPresolveOptions(pc.options);
                solver.load(model.lp);
                const auto result = solver.solve();
                REQUIRE(result.status == Status::Optimal);
                CHECK_THAT(result.objective, WithinAbs(objective(model.lp, model.best), 1e-6));
            }
        }
    }
}

// The singleton row crosses x's own bound by less than 1e-8, and the next row
// has room for z = 1 only with x at one of the two. Presolve fixed x at the
// other. Each model is feasible to within 1e-8 only.
TEST_CASE("Regression #1025: bounds that cross within tolerance leave the column between them",
          "[validity]") {
    constexpr auto C = VarType::Continuous;
    constexpr auto B = VarType::Binary;
    // Powers of two, so that the forcing row is met exactly.
    constexpr Real kCross = 0x1p-28;
    constexpr Real kRoom = 0x1p-20;
    struct Model {
        std::string name;
        LpProblem lp;
        std::vector<Real> best;
    };
    const std::vector<Model> models = {
        {"continuous column, x at its own bound",
         makeModel(Sense::Minimize, {-1, 0, 0}, {0, 1, 0}, {1, 2, 1}, {B, C, C},
                   {{0, 1, 0}, {0, -100, 1}, {1, 0, -1}, {1, 1, 1}}, {-kInf, -kInf, -kInf, -kInf},
                   {0.999999996, -99.9999996, 0.9999996, 10}),
         {1, 1, 4e-7}},
        {"continuous column, x at the row's bound",
         makeModel(Sense::Minimize, {-1, 0, 0}, {0, 1, 0}, {1, 2, 1}, {B, C, C},
                   {{0, 1, 0}, {0, 100, 1}, {1, 0, -1}, {1, 1, 1}}, {-kInf, -kInf, -kInf, -kInf},
                   {0.999999996, 100, 0.9999996, 10}),
         {1, 0.999999996, 4e-7}},
        {"integer column, x at its own bound",
         makeModel(Sense::Minimize, {-1, 0}, {0, 1}, {1, 2}, {B, C},
                   {{0, 1}, {kRoom, -1024}, {1, 1}}, {-kInf, -kInf, -kInf},
                   {1 - kCross, -1024 * (1 - kCross), 10}),
         {1, 1}},
        {"integer column, x at the row's bound",
         makeModel(Sense::Minimize, {-1, 0}, {0, 1}, {1, 2}, {B, C},
                   {{0, 1}, {kRoom, 1024}, {1, 1}}, {-kInf, -kInf, -kInf}, {1 - kCross, 1024, 10}),
         {1, 1 - kCross}}};
    std::vector<PresolveCase> cases = presolveCases();
    cases.push_back({"MIP defaults", PresolveOptions::mip()});
    for (const Model& model : models) {
        DYNAMIC_SECTION("model: " << model.name) {
            REQUIRE(pointFeasible(model.lp, model.best, 1e-8));
            for (const PresolveCase& pc : cases) {
                CAPTURE(pc.name);
                MipSolver solver;
                solver.setVerbose(false);
                solver.setNumThreads(1);
                solver.setRootPresolveOptions(pc.options);
                solver.load(model.lp);
                const auto result = solver.solve();
                REQUIRE(result.status == Status::Optimal);
                CHECK_THAT(result.objective, WithinAbs(-1.0, 1e-6));
            }
        }
    }
}

// The first row is redundant with x at its own bound, and goes. 9e-9 past it, x
// misses that row by 9e-6. The cost on x pulls it there.
TEST_CASE("Regression #1025: a crossing keeps to the bound a dropped row relied on", "[validity]") {
    constexpr auto C = VarType::Continuous;
    struct Model {
        std::string name;
        LpProblem lp;
    };
    const std::vector<Model> models = {
        {"lower bound", makeModel(Sense::Minimize, {1e-3, 0, -1}, {1, 0, 0}, {2, 1, 1}, {C, C, C},
                                  {{1000, 0, -1}, {1, 1, 0}}, {999, -kInf}, {kInf, 0.999999991})},
        {"upper bound", makeModel(Sense::Minimize, {-1e-3, 0, -1}, {0, 0, 0}, {1, 1, 1}, {C, C, C},
                                  {{1000, 0, 1}, {1, -1, 0}}, {-kInf, 1.000000009}, {1001, kInf})},
        // Each column alone moves the first row by 6e-7, both by 1.2e-6.
        {"two columns",
         makeModel(Sense::Minimize, {1e-3, 1e-3, 0, 0, -1}, {1, 1, 0, 0, 0}, {2, 2, 1, 1, 1},
                   {C, C, C, C, C}, {{100, 100, 0, 0, -1}, {1, 0, 1, 0, 0}, {0, 1, 0, 1, 0}},
                   {199, -kInf, -kInf}, {kInf, 1 - 6e-9, 1 - 6e-9})}};
    std::vector<PresolveCase> cases = presolveCases();
    cases.push_back({"dual simplex defaults", PresolveOptions::dualSimplex()});
    for (const Model& model : models) {
        for (const PresolveCase& pc : cases) {
            CAPTURE(model.name, pc.name);
            Presolver presolver;
            presolver.setOptions(pc.options);
            presolver.setMaxRounds(pc.max_rounds);
            const LpProblem reduced = presolver.presolve(model.lp);
            REQUIRE_FALSE(presolver.isInfeasible());
            if (presolver.stats().gave_up_emptied_row) {
                continue;
            }
            std::vector<Real> x(reduced.num_cols);
            if (reduced.num_cols > 0) {
                DualSimplexSolver solver;
                solver.setVerbose(false);
                solver.load(reduced);
                REQUIRE(solver.solve().status == Status::Optimal);
                x = solver.getPrimalValues();
            }
            const auto full = presolver.postsolve(x);
            CHECK(pointFeasible(model.lp, full, 1.001e-6));
            CHECK(full.back() > 1 - 1e-6);
        }
    }
}

// The first row is dropped with x >= 0, and x >= 1 comes later: 9e-9 below 1, x
// misses that row by nothing. Held at 1, it leaves y no room, and b is lost.
TEST_CASE("Regression #1025: a row dropped at a looser bound does not hold the column",
          "[validity]") {
    constexpr auto C = VarType::Continuous;
    constexpr auto B = VarType::Binary;
    // b, x, y, z, p, u
    const LpProblem lp = makeModel(Sense::Minimize, {-1, 0, 0, 0, 0, 0}, {0, 0, -1, 0, 0, 0},
                                   {1, 2, 1, 1, 1, 1}, {B, C, C, C, C, C},
                                   {{0, 1000, 0, -1, 0, 0},
                                    {0, 1000, 1, 0, 0, 0},
                                    {1, 0, -1, 0, 0, 0},
                                    {0, 1, 0, 0, -1, 0},
                                    {0, 1, 0, 0, 0, 1},
                                    {0, 0, 0, 1, 1, 1}},
                                   {-1, -kInf, -kInf, 1, -kInf, -kInf},
                                   {kInf, 1000, 0.999991, kInf, 0.999999991, 2.5});
    REQUIRE(pointFeasible(lp, {1, 0.999999991, 9e-6, 0, 0, 0}, 1.1e-8));
    MipSolver solver;
    solver.setVerbose(false);
    solver.setNumThreads(1);
    solver.load(lp);
    const auto result = solver.solve();
    REQUIRE(result.status == Status::Optimal);
    CHECK_THAT(result.objective, WithinAbs(-1.0, 1e-6));
}

// Two crossings of 4e-9 add up to less than the tolerance; and a third row on a
// column whose bounds crossed too far is not read.
TEST_CASE("Regression #1025: crossings of one column add up to the tolerance", "[validity]") {
    constexpr auto C = VarType::Continuous;
    // x + y, parallel, take the second crossing once merged.
    const LpProblem merged =
        makeModel(Sense::Minimize, {1, 1, -1, 0}, {1, 0, 0, 0}, {2, 1, 1, 1}, {C, C, C, C},
                  {{1, 0, 0, 0}, {1, 1, 0, 0}, {100, 100, -1, 0}, {0, 0, 1, 1}},
                  {-kInf, 2.000000004, -kInf, 0.7}, {0.999999996, kInf, 199.5, kInf});
    // x + 1000 r, where r's bounds cross before the merge and x takes the second
    // crossing once the last two rows fix f. Columns x, r, z, w, f, g, h.
    const LpProblem scaled =
        makeModel(Sense::Minimize, {1, 1000, 0, 0, 0, 0, 0}, {0, 1, 0, 0, 0, 0, 0},
                  {1, 2, 1, 1, 1, 1, 1}, {C, C, C, C, C, C, C},
                  {{0, 1, 0, 0, 0, 0, 0},
                   {1, 1000, 0, 0, 1, 0, 0},
                   {100, 100000, -1, 0, 0, 0, 0},
                   {0, 0, 1, 1, 0, 0, 0},
                   {0, 0, 0, 0, 1, -1, 0},
                   {0, 0, 0, 0, 0, 1, 1}},
                  {-kInf, 1001.000000004, -kInf, 0.7, -kInf, -kInf},
                  {0.999999996, kInf, 100099.5, kInf, 0, 0});
    REQUIRE(pointFeasible(scaled, {1, 1, 1, 0, 0, 0, 0}, 4.1e-9));
    const LpProblem far = makeModel(Sense::Minimize, {1}, {1}, {2}, {C}, {{1}, {1}, {1}},
                                    {-kInf, 1.000000009, -kInf}, {0.999999991, kInf, 5});
    std::vector<PresolveCase> cases = presolveCases();
    cases.push_back({"dual simplex defaults", PresolveOptions::dualSimplex()});
    for (const PresolveCase& pc : cases) {
        CAPTURE(pc.name);
        Presolver presolver;
        presolver.setOptions(pc.options);
        presolver.setMaxRounds(pc.max_rounds);
        (void)presolver.presolve(merged);
        CHECK_FALSE(presolver.isInfeasible());
        (void)presolver.presolve(scaled);
        CHECK_FALSE(presolver.isInfeasible());
        CHECK_FALSE(presolver.stats().gave_up_emptied_row);
    }
    Presolver presolver;
    (void)presolver.presolve(far);
    CHECK((presolver.isInfeasible() || presolver.stats().gave_up_emptied_row));
}

// Each row crosses the bound the one before left by 9e-9, and the first and the
// last are 1.8e-8 apart. Swapped each time, the bounds would follow them.
TEST_CASE("Regression #1025: a column whose bounds crossed does not creep past the tolerance",
          "[validity]") {
    const LpProblem lp = makeModel(Sense::Minimize, {1}, {1}, {2}, {VarType::Continuous},
                                   {{1}, {1}}, {-kInf, 1.000000009}, {0.999999991, kInf});
    Presolver presolver;
    presolver.setOptions(PresolveOptions{});
    (void)presolver.presolve(lp);
    CHECK((presolver.isInfeasible() || presolver.stats().gave_up_emptied_row));
}

// A row held a few 1e-9 off its side, by a fixing or by its own slack, was
// substituted into another row at 10 or 100 times that, next to a coefficient
// of 1e-3 or less.
TEST_CASE("Regression #1082: a substitution carries no row's move past an integer point",
          "[validity]") {
    constexpr auto C = VarType::Continuous;
    constexpr auto B = VarType::Binary;
    constexpr Real kWidth = 0x1p-28;
    struct Model {
        std::string name;
        LpProblem lp;
        std::vector<Real> best;
        Real within;  // the optimum within the feasibility tolerance
    };
    std::vector<Model> models = {
        // The second row became an equation 3.7e-9 off, and x2 then went into the
        // first: x0 was 1.
        {"implied equation",
         makeModel(Sense::Minimize, {3, 2, 0, 0, 0}, {0, 0, 1, 1, 0},
                   {1, 1, 1 + kWidth, 1 + kWidth, 1}, {B, B, C, C, C},
                   {{1e-5, 0, 1024, 0, 0}, {0, 0.001, -10, 1, 1}}, {1024.0000038146973, -kInf},
                   {kInf, -9.0000000335276127}),
         {0, 0, 1 + kWidth, 1 + kWidth, 0},
         0},
        // Fixing x6 left x4 alone with x3 in the last row, and x4 then went into
        // the first: x1 was 0. -5 takes x0 = 1, where the last row wants x6 to be
        // 1.000000999 against its bound of 1. That is within the 1e-6 of
        // feasibility, and a search need not keep it (dev/tolerances.md).
        {"doubleton equation",
         makeModel(Sense::Minimize, {-2, -3, 0, 0, 0, 0, 0, 0},
                   {0, 0, 0, 2, 0, 0.99999999999, 0, 0}, {1, 1, 1, 2 + kWidth, 1e-11, 1, 1, 1},
                   {B, B, B, C, C, C, C, C},
                   {{0, 0.001, 0, 1, 1024, 1, 0, 0},
                    {0, 0, -1, -10, 0, 0, 1, 0},
                    {-1, 0, 0, -10, 100, 0, 0, -1},
                    {-1, 0, 0, -1, 100, 0, 1, 0}},
                   {-kInf, -kInf, -kInf, -1.999999}, {3.001, -19.999999, -20.5, -1.999999}),
         {0, 1, 0, 2, 0, 1, 1e-6, 0.5},
         -5},
        // The first row, its sides 1e-9 apart, was held at the upper one, and x1
        // then went into the second at 1000 times that: x0 was 0.
        {"equation with a width",
         makeModel(Sense::Minimize, {-2, 0}, {0, 0}, {1, 2}, {B, C}, {{-0.5, 1}, {0.001, 1000}},
                   {0.5, -kInf}, {0.500000001, 1000.001}),
         {1, 1},
         -2},
        // Fixing x1 moved the first row, and sparsify then took nine times that
        // row from the second: x0 was 0.
        {"sparsify",
         makeModel(Sense::Minimize, {-3, 0, 0, 0}, {0, 0, 0, 0}, {1, kWidth, 2, 10}, {B, C, C, C},
                   {{-1, 1, -1, -0.5}, {-9, 0, -11, -5}}, {-1 + kWidth, -kInf}, {-1 + kWidth, -9}),
         {1, kWidth, 0, 0},
         -3},
        // Fixing x2 moved the first row by 1e-9, and x3 took that on into the
        // second at 1000 times that: x0 was 1.
        {"a neighbour's row",
         makeModel(Sense::Minimize, {1, -1, 0, 0}, {0, 0, 0, 0}, {1, 1, 1e-9, 1}, {B, B, C, C},
                   {{2, 1, 1, 2}, {2000, 0, 0, 2001}}, {3.000000001, -kInf}, {3.000000009, 2001}),
         {0, 1, 1e-9, 1},
         -1}};
    {
        // A hundred columns fixed in the first row, each 4e-11 wide and within
        // the limits, together moved it by 4e-9: x1 took 100 times that on into
        // the second, and x0 was 0.
        constexpr int kFixed = 100;
        constexpr Real kEach = 4e-11;
        std::vector<Real> obj(kFixed + 2, 0.0);
        std::vector<Real> lower(kFixed + 2, 0.0);
        std::vector<Real> upper(kFixed + 2, kEach);
        std::vector<VarType> types(kFixed + 2, C);
        std::vector<std::vector<Real>> rows(2, std::vector<Real>(kFixed + 2, 0.0));
        std::vector<Real> best(kFixed + 2, kEach);
        std::ranges::fill(rows[0], 1.0);
        obj[0] = -1;
        types[0] = B;
        upper[0] = best[0] = 1;
        lower[1] = -1;
        upper[1] = 1;
        best[1] = 0;
        rows[0][0] = 0;
        rows[1][0] = 0.1;
        rows[1][1] = 100;
        models.push_back({"many fixings in one row",
                          makeModel(Sense::Minimize, obj, lower, upper, types, rows,
                                    {kFixed * kEach, -kInf}, {kFixed * kEach, 0.1}),
                          best, -1});
    }
    {
        // Two columns fixed in each of a hundred rows y_i + z_i + w_i = 4e-9:
        // each moved its row by no more than the limits, but the row of all the
        // y_i by 4e-7 together, and x0 was 0.
        constexpr int kRows = 100;
        constexpr Real kEach = 2e-9;
        constexpr int kCols = 3 * kRows + 1;
        std::vector<Real> obj(kCols, 0.0);
        std::vector<Real> lower(kCols, 0.0);
        std::vector<Real> upper(kCols, kEach);
        std::vector<VarType> types(kCols, C);
        std::vector<std::vector<Real>> rows(kRows + 1, std::vector<Real>(kCols, 0.0));
        std::vector<Real> row_lower(kRows + 1, 2 * kEach);
        std::vector<Real> row_upper(kRows + 1, 2 * kEach);
        std::vector<Real> best(kCols, kEach);
        obj[0] = -1;
        types[0] = B;
        upper[0] = best[0] = 1;
        rows[kRows][0] = 0.1;
        row_lower[kRows] = -kInf;
        row_upper[kRows] = 0.1;
        for (int i = 0; i < kRows; ++i) {
            const int y = 3 * i + 1;
            lower[y] = -1;
            upper[y] = 1;
            best[y] = 0;
            rows[i][y] = rows[i][y + 1] = rows[i][y + 2] = 1;
            rows[kRows][y] = 1;
        }
        models.push_back(
            {"fixings in many rows of one neighbour",
             makeModel(Sense::Minimize, obj, lower, upper, types, rows, row_lower, row_upper), best,
             -1});
    }
    std::vector<PresolveCase> cases = presolveCases();
    cases.push_back({"MIP defaults", PresolveOptions::mip()});
    for (const Model& model : models) {
        DYNAMIC_SECTION("model: " << model.name) {
            REQUIRE(pointFeasible(model.lp, model.best, 1e-14));
            const auto check = [&](MipSolver& solver) {
                solver.setVerbose(false);
                solver.setNumThreads(1);
                solver.load(model.lp);
                const auto result = solver.solve();
                REQUIRE(result.status == Status::Optimal);
                CHECK(result.objective <= objective(model.lp, model.best) + 1e-6);
                CHECK(result.objective >= model.within - 1e-6);
            };
            {
                INFO("no presolve");
                MipSolver solver;
                solver.setPresolve(false);
                check(solver);
            }
            for (const PresolveCase& pc : cases) {
                CAPTURE(pc.name);
                MipSolver solver;
                solver.setRootPresolveOptions(pc.options);
                check(solver);
            }
        }
    }
}

// A row with sides 8e-9 apart, taken as an equation at its upper side, bounded the
// column that stays from that side alone.
TEST_CASE("Regression #1093: a doubleton with a width keeps the points at its lower side",
          "[validity]") {
    constexpr auto C = VarType::Continuous;
    constexpr auto B = VarType::Binary;
    struct Model {
        std::string name;
        LpProblem lp;
        std::vector<Real> best;
    };
    const std::vector<Model> models = {
        // x3 went to -4e-9, and 100 times that in the first row made x0 0.
        {"kept column's bounds",
         makeModel(Sense::Minimize, {-3, 1, 0, 0}, {0, 0, 1, 0}, {1, 1, 1.000000004, 2},
                   {B, B, C, C}, {{1e-4, -1e-4, 0, -100}, {0, 0, 1, -1}}, {-kInf, 1},
                   {0, 1.000000008}),
         {1, 1, 1, 0}},
        // The last row holds at the upper side of the first only. Substituting
        // x1 cancels it, and with x2 at the bound the lower side gives, x1 held
        // to its own missed that row by 8e-6.
        {"a row the substitution empties",
         makeModel(Sense::Minimize, {-1, 0, 1}, {0, 0, 0}, {1, 1, 1}, {B, C, C},
                   {{0, 1, 1}, {1, 0, 1}, {0, 1000, 1000}}, {1.5, -kInf, 1500.000008},
                   {1.500000008, 1.75, kInf}),
         {1, 0.999999999, 0.500000009}},
        // x1 costs 1e6 times what it is held back by, 8e-9. With x2 at the bound
        // the lower side gives, x0 = 0 looked 0.004 better than x0 = 1, and was
        // that much worse.
        {"a cost on the column substituted",
         makeModel(Sense::Minimize, {-500000 + 0.004, -1e6, 0}, {0, -1, 0}, {1, 0, 2}, {B, C, C},
                   {{0, 1, 1}, {-1, 0, 1}}, {0.5, 0}, {0.500000008, kInf}),
         {1, -0.499999992, 1}}};
    std::vector<PresolveCase> cases = presolveCases();
    cases.push_back({"MIP defaults", PresolveOptions::mip()});
    for (const Model& model : models) {
        CAPTURE(model.name);
        REQUIRE(pointFeasible(model.lp, model.best, 1e-9));
        for (const PresolveCase& pc : cases) {
            CAPTURE(pc.name);
            MipSolver solver;
            solver.setVerbose(false);
            solver.setNumThreads(1);
            solver.setRootPresolveOptions(pc.options);
            solver.load(model.lp);
            const auto result = solver.solve();
            REQUIRE(result.status == Status::Optimal);
            // The point's own cost: the reduced model may have it wrong.
            CHECK(objective(model.lp, result.solution) <= objective(model.lp, model.best) + 1e-6);

            // The solver solves again without presolve where the point it gets
            // back misses a row, so presolve's own is looked at too.
            Presolver presolver;
            presolver.setOptions(pc.options);
            presolver.setMaxRounds(pc.max_rounds);
            const LpProblem reduced = presolver.presolve(model.lp);
            REQUIRE_FALSE(presolver.isInfeasible());
            std::vector<Real> point;
            if (reduced.num_cols > 0) {
                MipSolver plain;
                plain.setVerbose(false);
                plain.setNumThreads(1);
                plain.setPresolve(false);
                plain.load(reduced);
                const auto reduced_result = plain.solve();
                REQUIRE(reduced_result.status == Status::Optimal);
                point = reduced_result.solution;
            }
            CHECK(pointFeasible(model.lp, presolver.postsolve(point), 1e-6));
        }
    }
}

// Both models end in a row with coefficients of 5e-6, left where terms of 1e3
// cancel. A feasible point misses it by a hair, and the Chvatal-Gomory step, which
// scaled the row by 1e6, took that hair for a side one unit up: infeasible.
TEST_CASE("Regression #1000: rounding a row of cancelled terms keeps the points a hair past it",
          "[validity]") {
    constexpr auto B = VarType::Binary;
    constexpr auto I = VarType::Integer;
    struct Model {
        std::string name;
        LpProblem lp;
        std::vector<Real> best;
        Real within;  // the optimum within the integrality tolerance
    };
    const std::vector<Model> models = {
        // 7000 x0 - 7000.000005 x2 with x0 for x2, 1e-13 off by rounding.
        // (0, 1, 0) misses the last row by 5e-6, which x0 = x2 = 7.2e-10 make up.
        {"rounding",
         makeModel(Sense::Minimize, {4, -4, 0}, {0, 0, 0}, {1, 1, 1}, {B, B, B},
                   {{-2000000.0000000009, 0, 1999999.9999999991},
                    {0, -99999.999999999884, -200000},
                    {7000, 0, -14000}},
                   {-kInf, -kInf, -kInf}, {0, -99999.999949999998, -5.0000000000000004e-06}),
         {1, 1, 1},
         -4},
        // 1000 times the equation, which the point meets to 1e-14, taken from
        // the last row.
        {"equation",
         makeModel(Sense::Maximize, {1, 3, -3, 3, -4}, {1, 0, 0, -1, -1}, {2, 1, 4, 1, 1},
                   {I, I, I, I, I},
                   {{3000, 0, 0, 3000.0000000000027, 1000},
                    {0.99999999999999889, 1, -1.9999999999999969, -1.0000000000000007,
                     -1.0000000000000004},
                    {2000, 3000, 0, 0, -1000.0000000000005}},
                   {6000, -8, 2000.0000050000001}, {kInf, -8, kInf}),
         {1, 1, 4, 1, 1},
         -8}};
    std::vector<PresolveCase> cases = presolveCases();
    cases.push_back({"MIP defaults", PresolveOptions::mip()});
    PresolveOptions no_aggregator = PresolveOptions::mip();
    no_aggregator.enable_aggregator = false;
    cases.push_back({"MIP defaults, no aggregator", no_aggregator});
    for (const Model& model : models) {
        DYNAMIC_SECTION("model: " << model.name) {
            REQUIRE(pointFeasible(model.lp, model.best, 1e-13));
            for (const PresolveCase& pc : cases) {
                auditPresolve(model.lp, pc);
                auditPresolve(withoutObjective(model.lp), pc);
            }
            MipSolver solver;
            solver.setVerbose(false);
            solver.setNumThreads(1);
            solver.load(model.lp);
            const auto result = solver.solve();
            REQUIRE(result.status == Status::Optimal);
            INFO("objective " << result.objective);
            CHECK((std::abs(result.objective - objective(model.lp, model.best)) <= 1e-6 ||
                   std::abs(result.objective - model.within) <= 1e-6));
        }
    }
}

TEST_CASE("Validity: a point is excused within integrality by one move per column", "[validity]") {
    constexpr auto I = VarType::Integer;
    const auto model = [](std::vector<std::vector<Real>> rows, std::vector<Real> lo,
                          std::vector<Real> hi) {
        return makeModel(Sense::Minimize, {0}, {0}, {3}, {I}, std::move(rows), std::move(lo),
                         std::move(hi));
    };
    // x = 1.0000000005 meets the row.
    CHECK(feasibleWithinIntegrality(model({{1e5}}, {100000.00005}, {100000.00005}), {1}));
    CHECK_FALSE(feasibleWithinIntegrality(model({{1e5}}, {100000.00005}, {100000.00005}), {2}));
    // 1.000002 is past the tolerance.
    CHECK_FALSE(feasibleWithinIntegrality(model({{1e5}}, {100000.2}, {100000.2}), {1}));
    // Each row can be met alone, by 1.0000005 and by 0.9999995, and not both.
    CHECK(feasibleWithinIntegrality(model({{1e5}}, {100000.05}, {kInf}), {1}));
    CHECK(feasibleWithinIntegrality(model({{1e5}}, {-kInf}, {99999.95}), {1}));
    CHECK_FALSE(feasibleWithinIntegrality(
        model({{1e5}, {1e5}}, {100000.05, -kInf}, {kInf, 99999.95}), {1}));
}

// The 2-D enumeration (two continuous columns) is new with #258 and only the
// presolve audit reads it, so it is checked here against a plain solve.
TEST_CASE("Validity: the two-column enumeration agrees with a solve without presolve",
          "[validity]") {
    std::mt19937 rng(1258);
    Int bounded = 0;
    Int unbounded = 0;
    for (int t = 0; t < 100; ++t) {
        ModelSpec spec;
        spec.continuous_pair = true;
        spec.max_int = 3;
        const LpProblem lp = randomModel(rng, spec);
        const Enumeration e = enumerate(lp, true);
        if (e.unbounded) {
            ++unbounded;
            continue;
        }
        INFO("model " << t << ":\n" << describe(lp));
        MipSolver solver;
        solver.setVerbose(false);
        solver.setNumThreads(1);
        solver.setGapTolerance(0.0);
        solver.setPresolve(false);
        solver.setCutsEnabled(false);
        solver.load(lp);
        const auto result = solver.solve();
        if (!e.feasible) {
            CHECK(result.status == Status::Infeasible);
            continue;
        }
        ++bounded;
        INFO("enumerated optimum " << e.best << " at" << describe(e.argbest));
        CHECK(pointFeasible(lp, e.argbest, kFeasTol));
        REQUIRE(result.status == Status::Optimal);
        CHECK_THAT(result.objective, WithinAbs(e.best, kObjTol));
    }
    CHECK(bounded > 0);
    CHECK(unbounded > 0);
}

// =============================================================================
// Node propagators
// =============================================================================

TEST_CASE("Validity: bound propagation keeps every feasible point of the node", "[validity]") {
    const auto models = auditModels(1227, 300, true);
    std::mt19937 rng(7);
    Int tightened = 0;
    Int pruned = 0;
    for (std::size_t t = 0; t < models.size(); ++t) {
        const LpProblem lp = linearized(models[t]);
        INFO("model " << t << ":\n" << describe(lp));

        // The global structures the tree attaches, built on the root model.
        ConflictGraph graph;
        graph.build(lp);
        CliqueTable cliques;
        cliques.build(lp, graph);
        ImplicationGraph implications;
        VariableBoundStore vbs;
        ProbingEngine probing;
        const auto probe_stats = probing.probe(lp, implications, vbs);
        if (probe_stats.infeasible) {
            CHECK_FALSE(anyFeasible(lp));
            continue;
        }

        for (int node = 0; node < 6; ++node) {
            std::vector<Real> lower;
            std::vector<Real> upper;
            if (node == 0) {
                lower = lp.col_lower;
                upper = lp.col_upper;
            } else {
                randomBox(lp, rng, lower, upper);
            }
            const LpProblem box = withBox(lp, lower, upper);
            for (int attach = 0; attach < 3; ++attach) {
                INFO("node " << node << " attach " << attach << "\nbox:\n" << describe(box));
                DomainPropagator dp;
                dp.load(lp);
                if (attach == 1) {
                    dp.setCliqueTable(&cliques);
                } else if (attach == 2 && implications.numImplications() > 0) {
                    dp.setImplicationGraph(&implications);
                }
                for (Index j = 0; j < lp.num_cols; ++j) {
                    dp.setBound(j, lower[j], upper[j]);
                }
                if (!dp.propagate()) {
                    ++pruned;
                    CHECK_FALSE(anyFeasible(box));
                    continue;
                }
                std::vector<Real> new_lower(lp.num_cols);
                std::vector<Real> new_upper(lp.num_cols);
                for (Index j = 0; j < lp.num_cols; ++j) {
                    new_lower[j] = dp.getLower(j);
                    new_upper[j] = dp.getUpper(j);
                    tightened += (new_lower[j] > lower[j] || new_upper[j] < upper[j]) ? 1 : 0;
                }
                checkInside(box, new_lower, new_upper);
            }
        }
    }
    // The audit is not vacuous: propagation both tightened and pruned.
    CHECK(tightened > 0);
    CHECK(pruned > 0);
}

TEST_CASE("Validity: propagation conflicts exclude no feasible point", "[validity][conflicts]") {
    const auto models = auditModels(8227, 400, true);
    std::mt19937 rng(824);
    Int mixed_clauses = 0;
    Int mixed_shorter = 0;
    Int through_continuous = 0;
    for (std::size_t t = 0; t < models.size(); ++t) {
        const LpProblem lp = linearized(models[t]);
        INFO("model " << t << ":\n" << describe(lp));
        const bool mixed = std::ranges::contains(lp.col_type, VarType::Continuous);
        std::vector<std::vector<Real>> feasible;
        forEachFeasible(lp, [&](const Slice& s) { feasible.push_back(s.x); });

        ConflictGraph graph;
        graph.build(lp);
        CliqueTable cliques;
        cliques.build(lp, graph);
        ImplicationGraph implications;
        VariableBoundStore vbs;
        ProbingEngine probing;
        if (probing.probe(lp, implications, vbs).infeasible) {
            continue;
        }

        for (int dive = 0; dive < 24; ++dive) {
            DomainPropagator dp;
            dp.load(lp, true);
            if (dive % 3 == 1) {
                dp.setCliqueTable(&cliques);
            } else if (dive % 3 == 2 && implications.numImplications() > 0) {
                dp.setImplicationGraph(&implications);
            }
            // Branch at random on the discrete columns until the box fails.
            std::set<std::pair<Index, bool>> path;
            bool ok = dp.propagate();
            for (Int level = 1; ok; ++level) {
                std::vector<Index> open;
                for (Index j = 0; j < lp.num_cols; ++j) {
                    if (isIntegral(lp.col_type[j]) && dp.getLower(j) < dp.getUpper(j) - 0.5) {
                        open.push_back(j);
                    }
                }
                if (open.empty()) {
                    break;
                }
                const Index j = open[test::validityInt(rng, 0, static_cast<int>(open.size()) - 1)];
                const bool is_upper = test::validityInt(rng, 0, 1) == 1;
                const int width = static_cast<int>(std::lround(dp.getUpper(j) - dp.getLower(j)));
                const Real split = dp.getLower(j) + test::validityInt(rng, 0, width - 1);
                path.emplace(j, is_upper);
                dp.setBranchBound(j, is_upper, is_upper ? split : split + 1.0, level);
                ok = dp.propagate();
            }
            if (ok) {
                continue;
            }
            const auto& trail = *dp.boundReasons();
            const auto learned = analyzeBoundConflict(trail);
            if (!learned) {
                continue;
            }
            std::ostringstream clause;
            for (const auto& lit : learned->literals) {
                clause << " x" << lit.variable << (lit.is_upper ? "<=" : ">=") << lit.bound;
            }
            INFO("dive " << dive << " clause" << clause.str());
            CHECK(learned->scope.cutoff == kInf);
            for (const auto& lit : learned->literals) {
                CHECK(isIntegral(lp.col_type[lit.variable]));
                // The two sides of a column must leave it a value.
                for (const auto& other : learned->literals) {
                    CHECK((other.variable != lit.variable || other.is_upper == lit.is_upper ||
                           (lit.is_upper ? other.bound <= lit.bound : lit.bound <= other.bound)));
                }
            }
            const auto excluded = [&](const std::vector<Real>& x) {
                return std::ranges::all_of(learned->literals, [&](const BranchDecision& lit) {
                    return lit.is_upper ? x[lit.variable] <= lit.bound
                                        : x[lit.variable] >= lit.bound;
                });
            };
            CHECK(std::ranges::none_of(feasible, excluded));
            if (mixed) {
                ++mixed_clauses;
                mixed_shorter += learned->literals.size() < path.size() ? 1 : 0;
                for (const auto id : trail.contradiction()->supports.ids()) {
                    if (trail.isContinuous(trail.reason(id).endpoint.col) &&
                        trail.reason(id).level > 0) {
                        ++through_continuous;
                        break;
                    }
                }
            }
        }
    }
    // The audit is not vacuous on models with a continuous column.
    INFO("clauses " << mixed_clauses << ", shorter than the path " << mixed_shorter
                    << ", through a continuous bound " << through_continuous);
    CHECK(mixed_clauses > 100);
    CHECK(mixed_shorter > 10);
    CHECK(through_continuous > 10);
}

TEST_CASE("Validity: probing learns only what every feasible point satisfies", "[validity]") {
    const auto models = auditModels(2227, 300, true);
    Int learned_fixings = 0;
    Int learned_implications = 0;
    Int learned_bounds = 0;
    for (std::size_t t = 0; t < models.size(); ++t) {
        const LpProblem lp = linearized(models[t]);
        INFO("model " << t << ":\n" << describe(lp));
        ImplicationGraph implications;
        VariableBoundStore vbs;
        ProbingEngine probing;
        const auto stats = probing.probe(lp, implications, vbs);
        if (stats.infeasible) {
            CHECK_FALSE(anyFeasible(lp));
            continue;
        }
        learned_fixings += static_cast<Int>(probing.fixings().size());
        learned_implications += implications.numImplications();
        learned_bounds += vbs.numVUBs() + vbs.numVLBs();
        forEachFeasible(lp, [&](const Slice& s) {
            INFO("feasible point" << describe(s.x));
            for (const auto& [var, value] : probing.fixings()) {
                INFO("fixing x" << var << " = " << value);
                CHECK_THAT(s.x[var], WithinAbs(value, kFeasTol));
            }
            for (const auto& eq : probing.equivalences()) {
                INFO("equivalence x" << eq.var_a << (eq.same_sense ? " = x" : " = 1 - x")
                                     << eq.var_b);
                const Real b = eq.same_sense ? s.x[eq.var_b] : 1.0 - s.x[eq.var_b];
                CHECK_THAT(s.x[eq.var_a], WithinAbs(b, kFeasTol));
            }
            for (Index from : implications.binaryVars()) {
                for (bool val : {false, true}) {
                    if ((s.x[from] > 0.5) != val) {
                        continue;
                    }
                    for (const auto& imp : implications.implications(from, val)) {
                        INFO("implication x" << from << "=" << val << " => x" << imp.to_var << "="
                                             << imp.to_val);
                        CHECK((s.x[imp.to_var] > 0.5) == imp.to_val);
                    }
                }
            }
            // Variable bounds, over the whole feasible range of the
            // continuous column: its intervals' ends, infinite ones included.
            auto valueRange = [&](Index j) -> Interval {
                if (j != s.cont) {
                    return {s.x[j], s.x[j]};
                }
                Interval r{kInf, -kInf};
                for (const auto& iv : s.cont_set) {
                    r.lo = std::min(r.lo, iv.lo);
                    r.hi = std::max(r.hi, iv.hi);
                }
                return r;
            };
            for (Index j = 0; j < lp.num_cols; ++j) {
                const Interval range = valueRange(j);
                for (const auto& vub : vbs.vubs(j)) {
                    INFO("vub x" << j << " <= " << vub.coeff << "*x" << vub.binary_var << " + "
                                 << vub.constant << ", x" << j << " up to " << range.hi);
                    CHECK(range.hi <= vub.coeff * s.x[vub.binary_var] + vub.constant + kFeasTol);
                }
                for (const auto& vlb : vbs.vlbs(j)) {
                    INFO("vlb x" << j << " >= " << vlb.coeff << "*x" << vlb.binary_var << " + "
                                 << vlb.constant << ", x" << j << " down to " << range.lo);
                    CHECK(range.lo >= vlb.coeff * s.x[vlb.binary_var] + vlb.constant - kFeasTol);
                }
            }
        });
    }
    CHECK(learned_fixings > 0);
    CHECK(learned_implications > 0);
    CHECK(learned_bounds > 0);
}

TEST_CASE("Validity: conflicts and cliques hold at every feasible point", "[validity]") {
    const auto models = auditModels(3227, 300, true);
    Index num_cliques = 0;
    for (std::size_t t = 0; t < models.size(); ++t) {
        const LpProblem lp = linearized(models[t]);
        INFO("model " << t << ":\n" << describe(lp));
        ConflictGraph graph;
        graph.build(lp);
        CliqueTable cliques;
        cliques.build(lp, graph);
        cliques.mergeAndSubsume();
        num_cliques += cliques.numCliques();
        forEachFeasible(lp, [&](const Slice& s) {
            INFO("feasible point" << describe(s.x));
            for (Index j = 0; j < lp.num_cols; ++j) {
                if (!graph.isBinary(j)) {
                    continue;
                }
                for (bool comp : {false, true}) {
                    const Literal a{j, comp};
                    if (!literalTrue(s.x, a)) {
                        continue;
                    }
                    for (const Literal b : graph.neighbors(a)) {
                        INFO("conflict x" << a.var << (a.complemented ? "'" : "") << " x" << b.var
                                          << (b.complemented ? "'" : ""));
                        CHECK_FALSE(literalTrue(s.x, b));
                    }
                }
            }
            for (Index c = 0; c < cliques.numCliques(); ++c) {
                const auto& clique = cliques.clique(c);
                Index count = 0;
                for (const auto& lit : clique.literals) {
                    count += literalTrue(s.x, lit) ? 1 : 0;
                }
                INFO("clique " << c);
                CHECK(count <= 1);
                if (clique.is_equality) {
                    CHECK(count == 1);
                }
            }
        });
    }
    CHECK(num_cliques > 0);
}

TEST_CASE("Validity: presolve's cliques hold at every feasible point of its reduced model",
          "[validity]") {
    std::vector<LpProblem> models = auditModels(1070, 300, true);
    // Binary models, whose columns outlive presolve more often.
    std::mt19937 rng(1070);
    for (int t = 0; t < 300; ++t) {
        LpProblem lp;
        lp.num_cols = 6 + t % 4;
        lp.num_rows = 5;
        for (Index j = 0; j < lp.num_cols; ++j) {
            lp.obj.push_back(static_cast<Real>(rng() % 11U) - 5.0);
            lp.col_lower.push_back(0.0);
            lp.col_upper.push_back(1.0);
            lp.col_type.push_back(VarType::Binary);
        }
        std::vector<Triplet> entries;
        for (Index i = 0; i < lp.num_rows; ++i) {
            Real most = 0.0;
            for (Index j = 0; j < lp.num_cols; ++j) {
                if (rng() % 2U == 0) {
                    const Real size = static_cast<Real>(rng() % 4U) + 1.0;
                    const Real a = rng() % 3U == 0 ? -size : size;
                    entries.push_back({i, j, a});
                    most += std::max(a, 0.0);
                }
            }
            lp.row_lower.push_back(-kInf);
            lp.row_upper.push_back(std::floor(most / 2.0));
        }
        lp.matrix = SparseMatrix(lp.num_rows, lp.num_cols, entries);
        models.push_back(std::move(lp));
    }

    Index num_cliques = 0;
    Index num_complemented = 0;
    for (std::size_t t = 0; t < models.size(); ++t) {
        const LpProblem lp = linearized(models[t]);
        PresolveOptions options = PresolveOptions::mip();
        Presolver plain;
        plain.setOptions(options);
        const LpProblem expected = plain.presolve(lp);
        options.keep_cliques = true;
        Presolver presolver;
        presolver.setOptions(options);
        const LpProblem reduced = presolver.presolve(lp);
        INFO("model " << t << ":\n" << describe(lp) << "reduced:\n" << describe(reduced));
        // Keeping the cliques changes nothing in presolve.
        CHECK(plain.cliques().empty());
        CHECK(presolver.isInfeasible() == plain.isInfeasible());
        CHECK(describe(reduced) == describe(expected));
        if (presolver.isInfeasible()) {
            CHECK(presolver.cliques().empty());
            continue;
        }
        for (const Clique& clique : presolver.cliques()) {
            ++num_cliques;
            CHECK(clique.literals.size() >= 2);
            for (const Literal lit : clique.literals) {
                REQUIRE(lit.var >= 0);
                REQUIRE(lit.var < reduced.num_cols);
                CHECK(isBinaryColumn(reduced, lit.var));
                num_complemented += lit.complemented ? 1 : 0;
            }
        }
        forEachFeasible(
            reduced,
            [&](const Slice& s) {
                INFO("feasible point" << describe(s.x));
                for (std::size_t c = 0; c < presolver.cliques().size(); ++c) {
                    const Clique& clique = presolver.cliques()[c];
                    const auto count = std::ranges::count_if(
                        clique.literals, [&](Literal lit) { return literalTrue(s.x, lit); });
                    INFO("clique " << c);
                    CHECK(count <= 1);
                    if (clique.is_equality) {
                        CHECK(count == 1);
                    }
                }
            },
            true);
    }
    CHECK(num_cliques > 0);
    CHECK(num_complemented > 0);
}

TEST_CASE("Validity: symmetry handling keeps an image of every feasible point", "[validity]") {
    // The solver detects orbits of interchangeable columns, adds the cut
    // x_variable <= x_canonical for each orbital fix, and at every node raises
    // lb(canonical) to lb(variable), which those cuts imply. That is valid
    // when every feasible point has an image under the orbits' permutations
    // that satisfies the cuts (and, since the image must satisfy the rows
    // too, when the detected orbits are real symmetries).
    const auto models = auditModels(6227, 300, true);
    Int symmetric = 0;
    for (std::size_t t = 0; t < models.size(); ++t) {
        const LpProblem lp = linearized(models[t]);
        SymmetryManager symmetry;
        symmetry.detect(lp);
        if (!symmetry.hasSymmetry()) {
            continue;
        }
        ++symmetric;
        LpProblem with_cuts = lp;
        const Index cuts = symmetry.addSymmetryCuts(with_cuts);
        INFO("model " << t << " (" << cuts << " symmetry cuts):\n" << describe(with_cuts));
        std::vector<std::vector<Index>> orbits;
        bool searchable = true;
        for (const auto& orbit : symmetry.orbits()) {
            searchable = searchable && orbit.size() <= 6;
            if (orbit.size() > 1) {
                orbits.push_back(orbit);
            }
        }
        if (!searchable) {
            continue;  // Too many permutations to try; the cuts stay unjudged.
        }
        forEachFeasible(lp, [&](const Slice& s) {
            for (const auto& x : slicePoints(s)) {
                // Try every combination of one permutation per orbit.
                std::vector<std::vector<Index>> perm = orbits;
                for (auto& p : perm) {
                    std::sort(p.begin(), p.end());
                }
                bool found = false;
                while (!found) {
                    auto y = x;
                    for (std::size_t o = 0; o < orbits.size(); ++o) {
                        for (std::size_t k = 0; k < orbits[o].size(); ++k) {
                            y[orbits[o][k]] = x[perm[o][k]];
                        }
                    }
                    // The image must be as good, or pruning x's twin loses it.
                    found = pointFeasible(with_cuts, y, kFeasTol) &&
                            std::abs(objective(lp, y) - objective(lp, x)) <= kObjTol;
                    std::size_t o = 0;
                    while (o < perm.size() &&
                           !std::next_permutation(perm[o].begin(), perm[o].end())) {
                        ++o;
                    }
                    if (o == perm.size()) {
                        break;
                    }
                }
                INFO("feasible point" << describe(x));
                CHECK(found);
            }
        });
    }
    CHECK(symmetric > 0);
}

TEST_CASE("Validity: reduced-cost fixing keeps every point better than the incumbent",
          "[validity]") {
    const auto models = auditModels(4227, 300, true);
    std::mt19937 rng(11);
    Int tightened_total = 0;
    for (std::size_t t = 0; t < models.size(); ++t) {
        LpProblem lp = linearized(models[t]);
        // The fixer works on minimization models with no offset, as the
        // solver hands it its internal form.
        if (lp.sense == Sense::Maximize) {
            for (auto& c : lp.obj) {
                c = -c;
            }
            lp.sense = Sense::Minimize;
        }
        lp.obj_offset = 0.0;
        INFO("model " << t << ":\n" << describe(lp));

        for (int node = 0; node < 4; ++node) {
            std::vector<Real> lower;
            std::vector<Real> upper;
            if (node == 0) {
                lower = lp.col_lower;
                upper = lp.col_upper;
            } else {
                randomBox(lp, rng, lower, upper);
            }
            const LpProblem box = withBox(lp, lower, upper);
            const Enumeration e = enumerate(box);
            if (!e.feasible || e.unbounded) {
                continue;
            }
            DualSimplexSolver lp_solver;
            lp_solver.setVerbose(false);
            lp_solver.load(box);
            if (lp_solver.solve().status != Status::Optimal) {
                continue;
            }
            const auto rc = lp_solver.getReducedCosts();
            const auto primals = lp_solver.getPrimalValues();
            const Real lp_obj = lp_solver.getObjective();

            // Incumbents at the optimum and above it.
            std::vector<Real> objectives;
            forEachFeasible(box, [&](const Slice& s) {
                std::vector<Real> x;
                if (bestOfSlice(box, s, x)) {
                    objectives.push_back(objective(box, x));
                }
            });
            std::sort(objectives.begin(), objectives.end());
            const std::vector<Real> incumbents = {
                objectives.front(), objectives[objectives.size() / 2], objectives.back()};
            for (Real incumbent : incumbents) {
                for (bool global : {true, false}) {
                    INFO("node " << node << " incumbent " << incumbent << " lp " << lp_obj
                                 << (global ? " global" : " local") << "\nbox:\n"
                                 << describe(box));
                    ReducedCostFixer fixer;
                    fixer.load(lp);
                    std::vector<Real> new_lower = lower;
                    std::vector<Real> new_upper = upper;
                    std::vector<Index> tightened;
                    const bool ok = global
                                        ? fixer.applyGlobalFixing(rc, primals, lp_obj, incumbent,
                                                                  new_lower, new_upper, tightened)
                                        : fixer.applyLocalFixing(rc, primals, lp_obj, incumbent,
                                                                 new_lower, new_upper, tightened);
                    tightened_total += static_cast<Int>(tightened.size());
                    // Every point strictly better than the incumbent survives.
                    forEachFeasible(box, [&](const Slice& s) {
                        std::vector<Real> x;
                        REQUIRE(bestOfSlice(box, s, x));
                        if (objective(box, x) >= incumbent - kObjTol) {
                            return;
                        }
                        INFO("improving point" << describe(x) << " obj " << objective(box, x));
                        REQUIRE(ok);
                        for (Index j = 0; j < lp.num_cols; ++j) {
                            CHECK(x[j] >= new_lower[j] - kFeasTol);
                            CHECK(x[j] <= new_upper[j] + kFeasTol);
                        }
                    });
                }
            }
        }
    }
    CHECK(tightened_total > 0);
}

// Objective propagation (#117) may drop every point whose objective is not
// strictly better than the incumbent, but nothing better. For the continuous
// column that is a sub-interval of each feasible interval, checked at its ends.
TEST_CASE("Validity: objective propagation keeps every point better than the incumbent",
          "[validity][objprop]") {
    const auto models = auditModels(6227, 300, true);
    std::mt19937 rng(13);
    Int tightened_total = 0;
    Int pruned_total = 0;
    for (std::size_t t = 0; t < models.size(); ++t) {
        LpProblem lp = linearized(models[t]);
        // The solver's internal form: a minimization. The offset is kept.
        if (lp.sense == Sense::Maximize) {
            for (auto& c : lp.obj) {
                c = -c;
            }
            lp.obj_offset = -lp.obj_offset;
            lp.sense = Sense::Minimize;
        }
        INFO("model " << t << ":\n" << describe(lp));
        ObjectivePropagator obj_prop;
        obj_prop.load(lp);

        for (int node = 0; node < 4; ++node) {
            std::vector<Real> lower;
            std::vector<Real> upper;
            if (node == 0) {
                lower = lp.col_lower;
                upper = lp.col_upper;
            } else {
                randomBox(lp, rng, lower, upper);
            }
            const LpProblem box = withBox(lp, lower, upper);
            const Enumeration e = enumerate(box);
            if (!e.feasible || e.unbounded) {
                continue;
            }
            std::vector<Real> objectives;
            forEachFeasible(box, [&](const Slice& s) {
                std::vector<Real> x;
                if (bestOfSlice(box, s, x)) {
                    objectives.push_back(objective(box, x));
                }
            });
            std::sort(objectives.begin(), objectives.end());
            const std::vector<Real> incumbents = {objectives.front(),
                                                  objectives[objectives.size() / 2],
                                                  objectives.back(), objectives.back() + 1.0};
            for (Real incumbent : incumbents) {
                // Node propagation, and at the root the global cutoff bounds.
                for (bool global : {false, true}) {
                    if (global && node != 0) {
                        continue;
                    }
                    INFO("node " << node << " incumbent " << incumbent
                                 << (global ? " global" : " node") << "\nbox:\n"
                                 << describe(box));
                    std::vector<Real> new_lower = lower;
                    std::vector<Real> new_upper = upper;
                    bool ok = true;
                    if (global) {
                        ObjectiveCutoffBounds bounds;
                        bounds.load(lp, &obj_prop, nullptr, nullptr);
                        bounds.refresh(incumbent);
                        std::vector<Index> tightened;
                        ok = bounds.enforce(new_lower, new_upper, tightened);
                        tightened_total += static_cast<Int>(tightened.size());
                    } else {
                        DomainPropagator dp;
                        dp.load(lp);
                        dp.setObjectiveCutoff(&obj_prop, incumbent);
                        for (Index j = 0; j < lp.num_cols; ++j) {
                            dp.setBound(j, lower[j], upper[j]);
                        }
                        ok = dp.propagate();
                        tightened_total += dp.numObjectiveTightenings();
                        if (ok) {
                            for (Index j = 0; j < lp.num_cols; ++j) {
                                new_lower[j] = dp.getLower(j);
                                new_upper[j] = dp.getUpper(j);
                            }
                        }
                    }
                    pruned_total += ok ? 0 : 1;
                    const Real limit = incumbent - kObjTol;
                    forEachFeasible(box, [&](const Slice& s) {
                        std::vector<Real> best;
                        REQUIRE(bestOfSlice(box, s, best));
                        if (objective(box, best) >= limit) {
                            return;
                        }
                        INFO("improving slice" << describe(best) << " obj "
                                               << objective(box, best));
                        REQUIRE(ok);
                        for (Index j = 0; j < lp.num_cols; ++j) {
                            if (j == s.cont) {
                                continue;
                            }
                            CHECK(s.x[j] >= new_lower[j] - kFeasTol);
                            CHECK(s.x[j] <= new_upper[j] + kFeasTol);
                        }
                        if (s.cont < 0) {
                            return;
                        }
                        auto at_zero = s.x;
                        at_zero[s.cont] = 0.0;
                        const Real base = objective(box, at_zero);
                        const Real c = box.obj[s.cont];
                        for (const auto& iv : s.cont_set) {
                            Real lo = iv.lo;
                            Real hi = iv.hi;
                            if (c > 0.0) {
                                hi = std::min(hi, (limit - base) / c);
                            } else if (c < 0.0) {
                                lo = std::max(lo, (limit - base) / c);
                            }
                            if (lo > hi) {
                                continue;
                            }
                            INFO("improving interval [" << lo << ", " << hi << "]");
                            if (std::isfinite(lo)) {
                                CHECK(lo >= new_lower[s.cont] - kFeasTol);
                            } else {
                                CHECK(new_lower[s.cont] == -kInf);
                            }
                            if (std::isfinite(hi)) {
                                CHECK(hi <= new_upper[s.cont] + kFeasTol);
                            } else {
                                CHECK(new_upper[s.cont] == kInf);
                            }
                        }
                    });
                }
            }
        }
    }
    // The audit is not vacuous: the objective row both tightened and pruned.
    CHECK(tightened_total > 0);
    CHECK(pruned_total > 0);
}

// =============================================================================
// The solver end to end
// =============================================================================

// Propagators that only run inside the search (tree presolve, orbital fixing
// and symmetry cuts, conflict analysis, root probing and clique propagation)
// are audited through the solver: whatever it switches on, the optimum it
// reports must be the enumerated one.
TEST_CASE("Validity: the solver finds the enumerated optimum under every propagator",
          "[validity]") {
    struct SolverCase {
        const char* name;
        std::function<void(MipSolver&)> configure;
    };
    const std::vector<SolverCase> cases = {
        {"default", [](MipSolver&) {}},
        {"no root cuts", [](MipSolver& s) { s.setCutsEnabled(false); }},
        {"tree presolve at every node",
         [](MipSolver& s) {
             s.setTreePresolveAutoTuning(false);
             s.setTreePresolveControls(100, 0, 1);
         }},
        // Tree presolve runs only on all-discrete models below the root, and
        // with root cuts on those rarely branch: the case above reached it on
        // a single model, and only while the LP happened to return a
        // fractional vertex there (#297). Without root cuts several models
        // branch, so the coverage check below does not hinge on one vertex.
        {"tree presolve at every node, no root cuts",
         [](MipSolver& s) {
             s.setCutsEnabled(false);
             s.setTreePresolveAutoTuning(false);
             s.setTreePresolveControls(100, 0, 1);
         }},
        // The objective's step closes those trees too (#999).
        {"tree presolve at every node, no root cuts, objective integrality off",
         [](MipSolver& s) {
             s.setCutsEnabled(false);
             s.setTreePresolveAutoTuning(false);
             s.setTreePresolveControls(100, 0, 1);
             s.setObjectiveIntegralityEnabled(false);
         }},
        {"objective integrality off",
         [](MipSolver& s) { s.setObjectiveIntegralityEnabled(false); }},
        {"symmetry off", [](MipSolver& s) { s.setSymmetryEnabled(false); }},
        {"no tree pseudocosts", [](MipSolver& s) { s.setTreePseudocostsEnabled(false); }},
        {"balanced branch score (opt-in)", [](MipSolver& s) { s.setBalancedBranchScore(true); }},
        {"conflict activity and restarts (opt-in), no root cuts",
         [](MipSolver& s) {
             s.setCutsEnabled(false);
             s.setBoundConflictLearningEnabled(true);
             s.setConflictActivityBranchingEnabled(true);
             s.setRestartControls(96, 2);
             s.setConflictRestartThreshold(2);
         }},
        {"propagation and LP conflict proofs (opt-in), no root cuts",
         [](MipSolver& s) {
             s.setCutsEnabled(false);
             s.setBoundConflictLearningEnabled(true);
             s.setConflictLpProofsEnabled(true);
         }},
        {"objective propagation off",
         [](MipSolver& s) { s.setObjectivePropagationEnabled(false); }},
        {"presolve off", [](MipSolver& s) { s.setPresolve(false); }},
        {"probing (opt-in) with the default clique table",
         [](MipSolver& s) { s.setProbingEnabled(true); }},
        {"clique table off", [](MipSolver& s) { s.setCliqueTableEnabled(false); }},
        {"all opt-in",
         [](MipSolver& s) {
             s.setProbingEnabled(true);
             s.setCliqueTableEnabled(true);
             s.setRestartsEnabled(true);
             s.setCutStrengthening(true);
             s.setImpliedIntegerCuts(true);
             s.setImpliedIntegerBounds(true);
             s.setImpliedIntegerBranching(true);
             s.setTreeCutsEnabled(true);
             s.setObjectivePropagationEnabled(true);
             PresolveOptions o = s.getRootPresolveOptions();
             o.enable_coefficient_tightening = true;
             o.enable_probing = true;
             s.setRootPresolveOptions(o);
         }},
    };
    const auto models = auditModels(5227, 200, true);
    Int tree_presolve_runs = 0;
    Int symmetry_orbits = 0;
    Int mixed_conflicts = 0;
    for (const auto& sc : cases) {
        for (std::size_t t = 0; t < models.size(); ++t) {
            const LpProblem& lp = models[t];
            const Enumeration e = enumerate(linearized(lp));
            if (e.unbounded) {
                continue;
            }
            INFO("solver case: " << sc.name << "\nmodel " << t << ":\n" << describe(lp));
            MipSolver solver;
            solver.setVerbose(false);
            solver.setNumThreads(1);
            solver.setGapTolerance(0.0);
            sc.configure(solver);
            solver.load(lp);
            const auto result = solver.solve();
            tree_presolve_runs += solver.getTreePresolveStats().runs;
            symmetry_orbits += solver.getSymmetryStats().orbits;
            if (std::ranges::contains(lp.col_type, VarType::Continuous)) {
                mixed_conflicts += solver.getConflictStats().bound_conflicts_learned;
            }
            if (!e.feasible) {
                CHECK(result.status == Status::Infeasible);
                continue;
            }
            REQUIRE(result.status == Status::Optimal);
            REQUIRE(result.solution.size() >= static_cast<std::size_t>(lp.num_cols));
            std::vector<Real> x(result.solution.begin(), result.solution.begin() + lp.num_cols);
            INFO("solution" << describe(x) << " reported objective " << result.objective);
            CHECK(pointFeasible(lp, x, kFeasTol));
            CHECK_THAT(objective(lp, x), WithinAbs(e.best, kObjTol));
            CHECK_THAT(result.objective, WithinAbs(e.best, kObjTol));
        }
    }
    // The search-time propagators did run.
    CHECK(tree_presolve_runs > 0);
    CHECK(symmetry_orbits > 0);
    CHECK(mixed_conflicts > 0);
}

TEST_CASE("Validity: conflicts learned on mixed models keep the enumerated optimum",
          "[validity][conflicts]") {
    // Eleven binaries and a continuous column share narrow ranged rows, so
    // the tree needs many nodes and propagation often finds them infeasible
    // through the continuous column's bounds.
    std::mt19937 rng(824);
    Int optimal = 0;
    Int learned = 0;
    Int reused = 0;
    Int combined = 0;
    std::int64_t literals = 0;
    std::int64_t path_literals = 0;
    for (int t = 0; t < 60; ++t) {
        constexpr Index num_binaries = 11;
        constexpr Index num_rows = 4;
        LpProblem lp;
        lp.num_cols = num_binaries + 1;
        lp.num_rows = num_rows;
        lp.col_lower.assign(lp.num_cols, 0.0);
        lp.col_upper.assign(lp.num_cols, 1.0);
        lp.col_type.assign(lp.num_cols, VarType::Binary);
        lp.col_upper.back() = 4.0;
        lp.col_type.back() = VarType::Continuous;
        std::vector<Real> anchor(lp.num_cols);
        for (Index j = 0; j < lp.num_cols; ++j) {
            lp.obj.push_back(test::validityInt(rng, -9, 9));
            anchor[j] = test::validityInt(rng, 0, 1);
        }
        std::vector<Triplet> entries;
        for (Index i = 0; i < num_rows; ++i) {
            Real activity = 0.0;
            for (Index j = 0; j < lp.num_cols; ++j) {
                if (j < num_binaries && test::validityInt(rng, 0, 2) == 0) {
                    continue;
                }
                const Real a =
                    j < num_binaries ? test::validityInt(rng, 3, 19) : test::validityInt(rng, 1, 3);
                entries.push_back({i, j, a});
                activity += a * anchor[j];
            }
            // Some rows move off the anchor, so some models are infeasible.
            const Real lower = activity + test::validityInt(rng, -1, 1);
            lp.row_lower.push_back(lower);
            lp.row_upper.push_back(lower + 1.0);
        }
        lp.matrix = SparseMatrix(num_rows, lp.num_cols, std::move(entries));
        const Enumeration e = enumerate(lp);
        for (const auto& [lp_proofs, loop] : {std::pair{false, false}, std::pair{true, false},
                                              std::pair{false, true}, std::pair{true, true}}) {
            INFO("model " << t << " LP proofs " << lp_proofs << " loop " << loop << ":\n"
                          << describe(lp));
            MipSolver solver;
            solver.setVerbose(false);
            solver.setNumThreads(1);
            solver.setGapTolerance(0.0);
            solver.setCutsEnabled(false);
            solver.setPresolve(false);
            solver.setBoundConflictLearningEnabled(true);
            // These leave fewer nodes for the conflicts.
            solver.setProbeUntilBestReliable(false);
            solver.setNodeCliquePropagation(false);
            solver.setConflictLpProofsEnabled(lp_proofs);
            solver.setNodePropagationLoopEnabled(loop);
            solver.load(lp);
            const auto result = solver.solve();
            const auto& stats = solver.getConflictStats();
            learned += stats.bound_conflicts_learned;
            // The loop's rows leave the clauses little to add.
            reused += loop ? 0 : stats.bound_conflict_tightenings + stats.bound_conflict_cutoffs;
            combined += stats.lp_combined_proofs_learned;
            literals += stats.bound_conflict_literals;
            path_literals += stats.bound_conflict_path_literals;
            if (!e.feasible) {
                CHECK(result.status == Status::Infeasible);
                continue;
            }
            ++optimal;
            REQUIRE(result.status == Status::Optimal);
            CHECK(pointFeasible(lp, result.solution, kFeasTol));
            // A point may use the rows' tolerance, worth at most this much
            // in the continuous column's cost.
            CHECK_THAT(result.objective, WithinAbs(e.best, 10 * kObjTol));
        }
    }
    INFO("optimal " << optimal << " learned " << learned << " reused " << reused << " combined "
                    << combined << " literals " << literals << " of " << path_literals);
    CHECK(optimal > 20);
    CHECK(learned > 100);
    CHECK(reused > 100);
    CHECK(literals < path_literals);
}

TEST_CASE("Validity: conflicts through a continuous objective column keep the optimum",
          "[validity][conflicts]") {
    // Assign jobs to two like machines, min z >= each machine's load. The LP
    // bound stays at half the total, so the tree is deep. The cutoff bounds z
    // at the root, and the load rows then find nodes infeasible: each such
    // conflict rests on a bound that holds only under the cutoff.
    std::mt19937 rng(8240);
    Int learned = 0;
    Int reused = 0;
    for (int t = 0; t < 12; ++t) {
        constexpr Index num_jobs = 11;
        constexpr Index z = 2 * num_jobs;
        LpProblem lp;
        lp.num_cols = z + 1;
        lp.num_rows = num_jobs + 2;
        lp.obj.assign(lp.num_cols, 0.0);
        lp.obj[z] = 1.0;
        lp.col_lower.assign(lp.num_cols, 0.0);
        lp.col_upper.assign(lp.num_cols, 1.0);
        lp.col_upper[z] = 250.0 * num_jobs;
        lp.col_type.assign(lp.num_cols, VarType::Binary);
        lp.col_type[z] = VarType::Continuous;
        lp.row_lower.assign(lp.num_rows, 1.0);
        lp.row_upper.assign(lp.num_rows, 1.0);
        std::vector<Triplet> entries;
        std::array<Real, num_jobs> duration{};
        for (auto& d : duration) {
            d = test::validityInt(rng, 50, 250);
        }
        for (Index m = 0; m < 2; ++m) {
            const Index load = num_jobs + m;
            for (Index j = 0; j < num_jobs; ++j) {
                const Index col = 2 * j + m;
                entries.push_back({j, col, 1.0});
                entries.push_back({load, col, duration[j]});
            }
            entries.push_back({load, z, -1.0});
            lp.row_lower[load] = -kInf;
            lp.row_upper[load] = 0.0;
        }
        lp.matrix = SparseMatrix(lp.num_rows, lp.num_cols, std::move(entries));
        Real best = kInf;
        for (unsigned first = 0; first < (1U << num_jobs); ++first) {
            std::array<Real, 2> loads{};
            for (Index j = 0; j < num_jobs; ++j) {
                loads[first >> j & 1U] += duration[j];
            }
            best = std::min(best, std::max(loads[0], loads[1]));
        }
        // Inherited bounds hold what the conflicts found for the parent (#929),
        // and the step of z, integral in a best solution, closes most of the
        // tree (#999), so the counts are taken without them, and without the
        // propagation loop, whose rows leave the conflicts no bound.
        struct Config {
            bool lp_proofs;
            bool inherit;
            bool integrality;
            bool keep = false;
            bool loop = true;
        };
        for (const auto& [lp_proofs, inherit, integrality, keep, loop] :
             {Config{false, false, false, false, false}, Config{false, false, false},
              Config{false, true, false, false, false}, Config{false, true, false},
              Config{true, true, false, false, false}, Config{true, true, false},
              Config{false, false, true, false, false}, Config{false, false, true},
              Config{true, true, true, false, false}, Config{true, true, true},
              Config{false, true, false, true, false}, Config{true, true, true, true, false}}) {
            INFO("model " << t << " LP proofs " << lp_proofs << " inherit " << inherit
                          << " integrality " << integrality << " keep " << keep << " loop " << loop
                          << ":\n"
                          << describe(lp));
            MipSolver solver;
            solver.setVerbose(false);
            solver.setNumThreads(1);
            solver.setGapTolerance(0.0);
            solver.setCutsEnabled(false);
            solver.setPresolve(false);
            solver.setSymmetryEnabled(false);
            solver.setBoundConflictLearningEnabled(true);
            solver.setConflictLpProofsEnabled(lp_proofs);
            solver.setInheritBoundsEnabled(inherit);
            solver.setObjectiveIntegralityEnabled(integrality);
            solver.setPreLpPropagationBoundsEnabled(keep);
            solver.setNodePropagationLoopEnabled(loop);
            solver.load(lp);
            const auto result = solver.solve();
            REQUIRE(result.status == Status::Optimal);
            CHECK(solver.getObjectiveLattice().detected() == integrality);
            CHECK(pointFeasible(lp, result.solution, kFeasTol));
            CHECK_THAT(result.objective, WithinAbs(best, 10 * kObjTol));
            const auto& stats = solver.getConflictStats();
            if (!lp_proofs && !inherit && !integrality && !loop) {
                learned += stats.bound_conflicts_learned;
                reused += stats.bound_conflict_tightenings + stats.bound_conflict_cutoffs;
            }
        }
    }
    INFO("learned " << learned << " reused " << reused);
    CHECK(learned > 20);
    CHECK(reused > 10);
}

TEST_CASE("Validity: kept row bounds beside a wide continuous column keep the optimum",
          "[validity]") {
    // y is continuous, in a range of 2e6, and an equality row sets it to an
    // integer combination of the columns x. Rows on y then bound the x, with
    // activity bounds computed through the wide range.
    std::mt19937 rng(1121);
    std::int64_t kept_columns = 0;
    std::int64_t dropped_columns = 0;
    std::array<std::int64_t, 2> loop_fixings{};
    Int optimal = 0;
    for (int t = 0; t < 60; ++t) {
        constexpr Index cols = 6;
        constexpr Index y = cols;
        constexpr Int base = 4;  // x in 0..3
        LpProblem lp;
        lp.num_cols = cols + 1;
        lp.num_rows = 4;
        lp.col_lower.assign(lp.num_cols, 0.0);
        lp.col_upper.assign(lp.num_cols, base - 1.0);
        lp.col_type.assign(lp.num_cols, VarType::Integer);
        lp.col_type[y] = VarType::Continuous;
        lp.col_lower[y] = -1e6;
        lp.col_upper[y] = 1e6;
        std::array<std::array<Real, cols>, 3> weight{};
        std::vector<Triplet> entries;
        for (Index j = 0; j < cols; ++j) {
            lp.obj.push_back(-static_cast<Real>(test::validityInt(rng, 5, 30)));
            for (Index i = 0; i < 3; ++i) {
                weight[i][j] = test::validityInt(rng, i == 0 ? -20 : 2, 20);
                if (weight[i][j] != 0.0) {
                    entries.push_back({i, j, weight[i][j]});
                }
            }
        }
        lp.obj.push_back(0.25);
        // The last row bounds y by a multiple of the first x.
        entries.push_back({0, y, -1.0});
        entries.push_back({3, y, 1.0});
        entries.push_back({3, 0, -7.0});
        const Real shift = test::validityInt(rng, -40, 40) + 0.5;
        const Real cap1 = test::validityInt(rng, 40, 90);
        const Real cap2 = test::validityInt(rng, 40, 90);
        const Real top = test::validityInt(rng, -10, 30);
        lp.row_lower = {shift, cap1 - 15.0, -kInf, top - 12.0};
        lp.row_upper = {shift, cap1, cap2, top};
        lp.matrix = SparseMatrix(lp.num_rows, lp.num_cols, std::move(entries));
        Real best = kInf;
        for (Int code = 0; code < 4096; ++code) {  // 4^6 points
            std::array<Real, 3> activity{};
            Real cost = 0.0;
            Int rest = code;
            Real first = 0.0;
            for (Index j = 0; j < cols; ++j, rest /= base) {
                const Real x = rest % base;
                first = j == 0 ? x : first;
                cost += lp.obj[j] * x;
                for (Index i = 0; i < 3; ++i) {
                    activity[i] += weight[i][j] * x;
                }
            }
            const Real value = activity[0] - shift;
            const Real last = value - 7.0 * first;
            if (activity[1] >= lp.row_lower[1] && activity[1] <= lp.row_upper[1] &&
                activity[2] <= lp.row_upper[2] && last >= lp.row_lower[3] &&
                last <= lp.row_upper[3]) {
                best = std::min(best, cost + 0.25 * value);
            }
        }
        optimal += best < kInf;
        INFO("model " << t << ":\n" << describe(lp));
        for (const Int threads : {1, 3}) {
            for (const auto& [keep, loop] :
                 {std::pair{false, false}, std::pair{true, false}, std::pair{false, true}}) {
                CAPTURE(threads, keep, loop);
                MipSolver solver;
                solver.setVerbose(false);
                solver.setNumThreads(threads);
                solver.setGapTolerance(0.0);
                solver.setCutsEnabled(false);
                solver.setPresolve(false);
                solver.setPreLpPropagationBoundsEnabled(keep);
                solver.setNodePropagationLoopEnabled(loop);
                solver.setParallelConflicts(loop);
                solver.load(lp);
                const auto result = solver.solve();
                if (loop) {
                    loop_fixings[threads > 1] += solver.getLpStats().pre_lp_propagation_fixings;
                } else {
                    (keep ? kept_columns : dropped_columns) +=
                        solver.getLpStats().inherited_bound_columns;
                }
                if (best == kInf) {
                    CHECK(result.status == Status::Infeasible);
                    continue;
                }
                REQUIRE(result.status == Status::Optimal);
                CHECK(pointFeasible(lp, result.solution, kFeasTol));
                CHECK_THAT(result.objective, WithinAbs(best, 100 * kObjTol));
            }
        }
    }
    INFO("optimal " << optimal << " columns inherited with " << kept_columns << " without "
                    << dropped_columns);
    CHECK(optimal > 20);
    // The children start from the bounds that their parent kept.
    CHECK(kept_columns > dropped_columns);
    CHECK(loop_fixings[0] > 0);
    CHECK(loop_fixings[1] > 0);
}

TEST_CASE("Validity: explained reduced-cost fixings hold at every point within the cutoff",
          "[validity][conflicts]") {
    // Seven integer columns and a continuous one. Branch at random, take the
    // duals of the LP and ask for an explanation of the bounds they give and of
    // stronger ones. Each one given must hold at every feasible point within
    // the cutoff that meets its supports. Then solve the LP again under the
    // explained bounds and those propagated from them, and check the clause of
    // a ray the same way.
    constexpr Index num_integers = 7;
    constexpr Index y = num_integers;
    constexpr Index num_rows = 4;
    std::mt19937 rng(828);
    Int explained = 0;
    Int explained_continuous = 0;
    Int refused = 0;
    Int rays = 0;
    Int shorter = 0;
    std::mt19937 rng_late(1064);
    Int late_explained = 0;
    Int late_refused = 0;
    Int late_derived = 0;
    Int late_weaker = 0;
    Int late_contradictions = 0;
    for (int t = 0; t < 400; ++t) {
        LpProblem lp;
        lp.num_cols = num_integers + 1;
        lp.num_rows = num_rows;
        lp.col_lower.assign(lp.num_cols, 0.0);
        lp.col_upper.assign(lp.num_cols, 2.0);
        lp.col_type.assign(lp.num_cols, VarType::Integer);
        lp.col_upper[y] = 6.0;
        lp.col_type[y] = VarType::Continuous;
        lp.obj_offset = test::validityInt(rng, -3, 3);
        std::vector<Real> dense(static_cast<std::size_t>(num_rows) * lp.num_cols);
        std::vector<Triplet> entries;
        for (Index j = 0; j < lp.num_cols; ++j) {
            lp.obj.push_back(test::validityInt(rng, 0, 9));
        }
        for (Index i = 0; i < num_rows; ++i) {
            Real most = 0.0;
            for (Index j = 0; j < lp.num_cols; ++j) {
                if (test::validityInt(rng, 0, 2) == 0) {
                    continue;
                }
                const Real a = test::validityInt(rng, 1, 7);
                dense[i * lp.num_cols + j] = a;
                entries.push_back({i, j, a});
                most += a * lp.col_upper[j];
            }
            lp.row_lower.push_back(std::floor(0.4 * most));
            lp.row_upper.push_back(test::validityInt(rng, 0, 1) == 0 ? kInf
                                                                     : std::floor(0.6 * most));
        }
        lp.matrix = SparseMatrix(num_rows, lp.num_cols, std::move(entries));

        // Every integer assignment, with the interval left to y.
        struct Slice {
            std::array<Real, num_integers> x;
            Real cost;
            Real y_lower;
            Real y_upper;
        };
        std::vector<Slice> slices;
        Real best = kInf;
        for (Int code = 0; code < 2187; ++code) {  // 3^7 assignments
            Slice s{{}, lp.obj_offset, 0.0, lp.col_upper[y]};
            Int rest = code;
            for (Index j = 0; j < num_integers; ++j, rest /= 3) {
                s.x[j] = rest % 3;
                s.cost += lp.obj[j] * s.x[j];
            }
            for (Index i = 0; i < num_rows; ++i) {
                Real activity = 0.0;
                for (Index j = 0; j < num_integers; ++j) {
                    activity += dense[i * lp.num_cols + j] * s.x[j];
                }
                const Real a = dense[i * lp.num_cols + y];
                if (a > 0.0) {
                    s.y_lower = std::max(s.y_lower, (lp.row_lower[i] - activity) / a);
                    s.y_upper = std::min(s.y_upper, (lp.row_upper[i] - activity) / a);
                } else if (activity < lp.row_lower[i] || activity > lp.row_upper[i]) {
                    s.y_upper = -kInf;
                }
            }
            if (s.y_lower <= s.y_upper) {
                best = std::min(best, s.cost + lp.obj[y] * s.y_lower);
                slices.push_back(s);
            }
        }
        if (slices.empty()) {
            continue;
        }
        const Real cutoff = best + test::validityInt(rng, 0, 6);
        // Does a feasible point of the slice within the cutoff meet the bounds?
        const auto meets = [&](const Slice& s, std::span<const BoundEndpoint> bounds, Real within) {
            Real lower = s.y_lower;
            Real upper = s.y_upper;
            if (lp.obj[y] > 0.0) {
                upper = std::min(upper, (within - s.cost) / lp.obj[y]);
            } else if (s.cost > within) {
                return false;
            }
            for (const auto& [col, is_upper, value] : bounds) {
                if (col == y) {
                    (is_upper ? upper : lower) =
                        is_upper ? std::min(upper, value) : std::max(lower, value);
                } else if (is_upper ? s.x[col] > value : s.x[col] < value) {
                    return false;
                }
            }
            return lower <= upper;
        };

        DomainPropagator dp;
        dp.load(lp, true);
        DualSimplexSolver simplex;
        simplex.setVerbose(false);
        simplex.load(lp);
        for (Int level = 1; level <= 3; ++level) {
            const Index j = test::validityInt(rng, 0, num_integers - 1);
            const bool is_upper = test::validityInt(rng, 0, 1) == 1;
            if (dp.getLower(j) < dp.getUpper(j)) {
                dp.setBranchBound(j, is_upper, is_upper ? dp.getUpper(j) - 1 : dp.getLower(j) + 1,
                                  level);
            }
            simplex.setColBounds(j, dp.getLower(j), dp.getUpper(j));
        }
        if (simplex.solve().status != Status::Optimal) {
            continue;
        }
        INFO("model " << t << " cutoff " << cutoff << ":\n" << describe(lp));
        const auto& trail = *dp.boundReasons();
        std::vector<BoundEndpoint> wanted;
        for (Index j = 0; j < num_integers; ++j) {
            for (Real v = dp.getLower(j); v < dp.getUpper(j); ++v) {
                wanted.push_back({j, true, v});
                wanted.push_back({j, false, v + 1.0});
            }
        }
        wanted.push_back({y, true, 0.0});
        wanted.push_back({y, false, lp.col_upper[y]});
        auto reasons =
            explainReducedCostBounds(lp, simplex.getDualValues(), {}, trail, cutoff, wanted);
        refused += static_cast<Int>(wanted.size() - reasons.size());
        for (const auto& reason : reasons) {
            ++explained;
            explained_continuous += reason.endpoint.col == y;
            CHECK(reason.scope.cutoff == cutoff);
            std::vector<BoundEndpoint> premises;
            for (const auto id : reason.supports) {
                premises.push_back(trail.reason(id).endpoint);
            }
            // Just past the bound, no point may be left.
            const auto& [col, is_upper, value] = reason.endpoint;
            const Real step = col == y ? 1e-7 : 1.0;
            premises.push_back({col, !is_upper, is_upper ? value + step : value - step});
            INFO("column " << col << (is_upper ? " <= " : " >= ") << value);
            CHECK(std::ranges::none_of(slices,
                                       [&](const Slice& s) { return meets(s, premises, cutoff); }));
        }

        // Set some of the bounds, those without an explanation too, in two
        // copies: one is told the reasons at once and one after propagation.
        // The two trails must come out the same.
        std::vector<BoundEndpoint> some;
        for (const auto& bound : wanted) {
            if (bound.col != y && test::validityInt(rng_late, 0, 3) == 0) {
                some.push_back(bound);
            }
        }
        // On y the bound explained, or one it does not imply.
        for (const auto& reason : reasons) {
            if (reason.endpoint.col == y && test::validityInt(rng_late, 0, 1) == 0) {
                some.push_back(reason.endpoint);
                some.back().value +=
                    (reason.endpoint.is_upper ? -0.25 : 0.25) * test::validityInt(rng_late, 0, 2);
            }
        }
        DomainPropagator early_dp = dp;
        DomainPropagator late_dp = dp;
        early_dp.setReasonLevel(4);
        late_dp.setReasonLevel(4);
        auto early_reasons =
            explainReducedCostBounds(lp, simplex.getDualValues(), {}, trail, cutoff, some);
        auto next = early_reasons.begin();
        for (const auto& bound : some) {
            const auto& [col, is_upper, wanted_value] = bound;
            const Real slack =
                col == y ? DeferredFixings::kContinuousSlack * std::max(1.0, std::abs(wanted_value))
                         : 0.0;
            const Real value = wanted_value + (is_upper ? slack : -slack);
            if (next != early_reasons.end() && next->endpoint.col == col &&
                next->endpoint.is_upper == is_upper &&
                (col == y || next->endpoint.value == value)) {
                // If it is weaker than the bound in use, both are set.
                const Real given = next->endpoint.value;
                const bool implied = is_upper ? given <= value : given >= value;
                early_dp.setExplainedBound({col, is_upper, implied ? value : given},
                                           BoundReasonSource::ReducedCost, next->supports,
                                           next->scope);
                ++next;
            }
            early_dp.setBound(col, is_upper ? -kInf : value, is_upper ? value : kInf);
        }
        DeferredFixings fixings(late_dp, &lp);
        fixings.set(simplex.getDualValues(), {}, cutoff, some);
        CHECK(early_dp.propagate(t % 4) == late_dp.propagate(t % 4));
        const auto counts = fixings.explain();
        late_explained += counts.explained;
        late_refused += counts.unexplained;
        const auto& early = *early_dp.boundReasons();
        const auto& late = fixings.trail();
        // The late trail has an unused entry before a bound of y where no weaker
        // one was explained. Without those, the entries match one to one.
        std::vector<BoundReasonId> matching;
        std::vector<BoundReasonId> renamed(late.size(), kNoBoundReason);
        for (BoundReasonId id = 0; id < late.size(); ++id) {
            const auto& entry = late.reason(id);
            if (entry.endpoint.col == y && entry.source == BoundReasonSource::Opaque &&
                entry.previous != kNoBoundReason &&
                entry.endpoint.value == late.reason(entry.previous).endpoint.value) {
                renamed[id] = renamed[entry.previous];
                continue;
            }
            renamed[id] = static_cast<BoundReasonId>(matching.size());
            matching.push_back(id);
            late_derived += id >= trail.size() && entry.source != BoundReasonSource::Opaque &&
                            entry.source != BoundReasonSource::ReducedCost;
            late_weaker += id >= trail.size() && entry.endpoint.col == y &&
                           entry.source == BoundReasonSource::ReducedCost &&
                           late.current(y, entry.endpoint.is_upper) != id;
        }
        const auto same_supports = [&](const BoundReasonSupports& a, const BoundReasonSupports& b) {
            return std::ranges::equal(a.ids(), b.ids(), {}, {},
                                      [&](BoundReasonId id) { return renamed[id]; });
        };
        REQUIRE(early.size() == matching.size());
        const auto same_scope = [](const BoundReasonScope& a, const BoundReasonScope& b) {
            return a.node_local == b.node_local && a.cutoff == b.cutoff;
        };
        for (BoundReasonId id = 0; id < early.size(); ++id) {
            const auto& a = early.reason(id);
            const auto& b = late.reason(matching[id]);
            INFO("reason " << id << " on column " << a.endpoint.col);
            CHECK(a.endpoint.col == b.endpoint.col);
            CHECK(a.endpoint.is_upper == b.endpoint.is_upper);
            CHECK(a.endpoint.value == b.endpoint.value);
            CHECK(a.source == b.source);
            CHECK(a.source_index == b.source_index);
            CHECK(a.level == b.level);
            CHECK(a.previous ==
                  (b.previous == kNoBoundReason ? kNoBoundReason : renamed[b.previous]));
            // A cutoff does not matter to a bound that is local to the node.
            CHECK(a.scope.node_local == b.scope.node_local);
            CHECK((a.scope.node_local || a.scope.cutoff == b.scope.cutoff));
            CHECK(same_supports(a.supports, b.supports));
        }
        REQUIRE(early.contradiction().has_value() == late.contradiction().has_value());
        if (early.contradiction()) {
            ++late_contradictions;
            const auto a = *early.contradiction();
            const auto b = *late.contradiction();
            CHECK(a.source == b.source);
            CHECK(a.source_index == b.source_index);
            CHECK((a.scope.node_local ? b.scope.node_local : same_scope(a.scope, b.scope)));
            CHECK(same_supports(a.supports, b.supports));
        }

        for (auto& reason : reasons) {
            const auto& [col, is_upper, value] = reason.endpoint;
            if (is_upper ? value < dp.getLower(col) : value > dp.getUpper(col)) {
                continue;
            }
            dp.setExplainedBound(reason.endpoint, BoundReasonSource::ReducedCost, reason.supports,
                                 reason.scope);
        }
        // To a fixpoint these few rows would leave the LP no ray to find.
        if (t % 3 > 0 && !dp.propagate(t % 3)) {
            continue;
        }
        for (Index j = 0; j < lp.num_cols; ++j) {
            simplex.setColBounds(j, dp.getLower(j), dp.getUpper(j));
        }
        if (simplex.solve().status != Status::Infeasible) {
            continue;
        }
        const auto learned =
            shortenConflictWithReasons(lp, simplex.getDualRay(), {}, trail, cutoff);
        if (!learned) {
            continue;
        }
        ++rays;
        shorter += learned->literals.size() < 3;
        CHECK(learned->scope.cutoff <= cutoff);
        std::vector<BoundEndpoint> forbidden;
        for (const auto& literal : learned->literals) {
            CHECK(literal.level > 0);
            forbidden.push_back({literal.variable, literal.is_upper, literal.bound});
        }
        CHECK(std::ranges::none_of(
            slices, [&](const Slice& s) { return meets(s, forbidden, learned->scope.cutoff); }));
    }
    INFO("explained " << explained << " continuous " << explained_continuous << " refused "
                      << refused << " rays " << rays << " shorter " << shorter << " late "
                      << late_explained << " refused " << late_refused << " derived "
                      << late_derived << " weaker " << late_weaker << " contradictions "
                      << late_contradictions);
    CHECK(late_explained > 100);
    CHECK(late_refused > 100);
    CHECK(late_derived > 100);
    CHECK(late_weaker > 20);
    CHECK(late_contradictions > 10);
    CHECK(explained > 100);
    CHECK(explained_continuous > 10);
    CHECK(refused > 100);
    CHECK(rays > 5);
    CHECK(shorter > 0);
}

TEST_CASE("Validity: conflicts through reduced-cost fixings keep the enumerated optimum",
          "[validity][conflicts]") {
    // Assign jobs to three machines at a cost, with a shared overtime column.
    // The capacities are tight together, so after a node's fixings the LP is
    // often infeasible where no single row is. A continuous overtime keeps tree
    // presolve out, and an integer one lets it in.
    struct Config {
        Int threads;
        ParallelMode mode;
        bool continuous;
    };
    const auto config = GENERATE(
        Config{1, ParallelMode::Deterministic, true}, Config{1, ParallelMode::Deterministic, false},
        Config{3, ParallelMode::Deterministic, true}, Config{3, ParallelMode::Opportunistic, true});
    // The loop keeps the row bounds itself, so each is on alone.
    const auto [keep, loop] =
        GENERATE(std::pair{false, false}, std::pair{true, false}, std::pair{false, true});
    CAPTURE(config.threads, config.mode, config.continuous, keep, loop);
    std::mt19937 rng(8280);
    MipConflictStats total;
    for (int t = 0; t < 36; ++t) {
        constexpr Index machines = 3;
        constexpr Index jobs = 8;
        constexpr Index over = machines * jobs;
        constexpr Real over_cost = 4.0;
        LpProblem lp;
        lp.num_cols = over + 1;
        lp.num_rows = jobs + machines;
        lp.col_lower.assign(lp.num_cols, 0.0);
        lp.col_upper.assign(lp.num_cols, 1.0);
        lp.col_upper[over] = 5.0;
        lp.col_type.assign(lp.num_cols, VarType::Binary);
        lp.col_type[over] = config.continuous ? VarType::Continuous : VarType::Integer;
        lp.obj.assign(lp.num_cols, over_cost);
        lp.row_lower.assign(lp.num_rows, 1.0);
        lp.row_upper.assign(lp.num_rows, 1.0);
        std::array<Real, jobs> size{};
        Real total_size = 0.0;
        for (auto& s : size) {
            s = test::validityInt(rng, 8, 30);
            total_size += s;
        }
        const Real capacity = std::ceil(total_size / machines) + t % 3;
        std::vector<Triplet> entries;
        for (Index m = 0; m < machines; ++m) {
            lp.row_lower[jobs + m] = -kInf;
            lp.row_upper[jobs + m] = capacity;
            entries.push_back({jobs + m, over, -1.0});
            for (Index j = 0; j < jobs; ++j) {
                const Index col = m * jobs + j;
                lp.obj[col] = test::validityInt(rng, 5, 25);
                entries.push_back({j, col, 1.0});
                entries.push_back({jobs + m, col, size[j]});
            }
        }
        lp.matrix = SparseMatrix(lp.num_rows, lp.num_cols, std::move(entries));
        Real best = kInf;
        for (Int code = 0; code < 6561; ++code) {  // 3^8 assignments
            std::array<Real, machines> load{};
            Real cost = 0.0;
            Int rest = code;
            for (Index j = 0; j < jobs; ++j, rest /= machines) {
                load[rest % machines] += size[j];
                cost += lp.obj[rest % machines * jobs + j];
            }
            const Real excess = std::max(0.0, std::ranges::max(load) - capacity);
            if (excess <= lp.col_upper[over]) {
                best = std::min(best, cost + over_cost * excess);
            }
        }
        INFO("model " << t << ":\n" << describe(lp));
        // The LP cutoff stops most LPs short of their rays (#889), so the
        // counts are taken without it and the answers checked with it too.
        for (const bool lp_cutoff : {true, false}) {
            CAPTURE(lp_cutoff);
            MipSolver solver;
            solver.setVerbose(false);
            solver.setNumThreads(config.threads);
            solver.setParallelMode(config.mode);
            solver.setParallelConflicts(config.threads > 1);
            solver.setGapTolerance(0.0);
            solver.setCutsEnabled(false);
            solver.setPresolve(false);
            solver.setLpObjectiveCutoffEnabled(lp_cutoff);
            // Both flags, then each alone.
            solver.setBoundConflictLearningEnabled(t / 3 % 3 != 1);
            solver.setConflictRayShorteningEnabled(t / 3 % 3 != 2);
            solver.setPreLpPropagationBoundsEnabled(keep);
            solver.setNodePropagationLoopEnabled(loop);
            solver.load(lp);
            const auto result = solver.solve();
            const auto& stats = solver.getConflictStats();
            if (!lp_cutoff) {
                total.rc_bounds_deferred += stats.rc_bounds_deferred;
                total.rc_bounds_explained += stats.rc_bounds_explained;
                total.rc_bounds_unexplained += stats.rc_bounds_unexplained;
                total.ray_after_fixing += stats.ray_after_fixing;
                total.ray_after_fixing_qualified += stats.ray_after_fixing_qualified;
                total.ray_explained += stats.ray_explained;
                total.bound_conflicts_learned += stats.bound_conflicts_learned;
                total.bound_conflict_fallbacks += stats.bound_conflict_fallbacks;
            }
            CHECK(stats.ray_after_fixing_qualified <= stats.ray_after_fixing);
            if (best == kInf) {
                CHECK(result.status == Status::Infeasible);
                continue;
            }
            REQUIRE(result.status == Status::Optimal);
            CHECK(pointFeasible(lp, result.solution, kFeasTol));
            CHECK_THAT(result.objective, WithinAbs(best, 100 * kObjTol));
        }
    }
    INFO("fixings explained " << total.rc_bounds_explained << " unexplained "
                              << total.rc_bounds_unexplained << " rays after fixing "
                              << total.ray_after_fixing << " qualified "
                              << total.ray_after_fixing_qualified << " explained "
                              << total.ray_explained << " learned " << total.bound_conflicts_learned
                              << " fallbacks " << total.bound_conflict_fallbacks);
    CHECK(total.rc_bounds_explained > 0);
    // Most nodes end without a conflict that asks.
    CHECK(total.rc_bounds_deferred > total.rc_bounds_explained + total.rc_bounds_unexplained);
    CHECK(total.ray_explained > 0);
    CHECK(total.bound_conflicts_learned > 0);
}

TEST_CASE("Validity: end-to-end solves under the opt-in families, every incumbent feasible",
          "[validity]") {
    // Part 2 of the audit (#235): equality-heavy models over wider general
    // integers, some rows with a coefficient of 1e-9 to 1e-6, solved with
    // each opt-in family and all of them at once. Every incumbent the search
    // accepts, heuristic or not, must be feasible on the model as given.
    //
    // A near-tolerance coefficient lets the solver accept a point that
    // violates a row by less than its feasibility tolerance, which the
    // enumeration (at 1e-9) rejects. So the reported solution must be
    // feasible at kFeasTol and at least as good as the enumerated optimum, and
    // exactly as good when it is feasible at the enumeration's tolerance.
    struct SolverCase {
        const char* name;
        std::function<void(MipSolver&)> configure;
    };
    auto coefficientTightening = [](MipSolver& s) {
        PresolveOptions o = s.getRootPresolveOptions();
        o.enable_coefficient_tightening = true;
        s.setRootPresolveOptions(o);
    };
    auto multiRowCuts = [](MipSolver& s) {
        s.setCutFamilyEnabled(CutFamily::IntersectionCut, true);
        s.setCutFamilyEnabled(CutFamily::MultiRow, true);
    };
    const std::vector<SolverCase> cases = {
        {"default", [](MipSolver&) {}},
        {"no cuts, no presolve",
         [](MipSolver& s) {
             s.setCutsEnabled(false);
             s.setPresolve(false);
         }},
        {"propagation and LP conflict proofs (opt-in), no cuts, no presolve",
         [](MipSolver& s) {
             s.setCutsEnabled(false);
             s.setPresolve(false);
             s.setBoundConflictLearningEnabled(true);
             s.setConflictLpProofsEnabled(true);
         }},
        {"intersection and multi-row cuts (opt-in)", multiRowCuts},
        {"cut strengthening (opt-in)", [](MipSolver& s) { s.setCutStrengthening(true); }},
        {"implied integer columns in cuts (opt-in)",
         [](MipSolver& s) { s.setImpliedIntegerCuts(true); }},
        {"implied integer columns' bounds rounded (opt-in)",
         [](MipSolver& s) { s.setImpliedIntegerBounds(true); }},
        {"implied integer columns branched on (opt-in)",
         [](MipSolver& s) { s.setImpliedIntegerBranching(true); }},
        {"probing (opt-in) with the default clique table",
         [](MipSolver& s) { s.setProbingEnabled(true); }},
        {"clique table off", [](MipSolver& s) { s.setCliqueTableEnabled(false); }},
        {"cliques from probing and cuts, propagated at every node (opt-in)",
         [](MipSolver& s) {
             s.setCliqueTableProbing(true);
             s.setNodeCliquePropagation(true);
         }},
        {"coefficient tightening (opt-in)", coefficientTightening},
        {"objective propagation off",
         [](MipSolver& s) { s.setObjectivePropagationEnabled(false); }},
        {"tree presolve and tree cuts at every node",
         [](MipSolver& s) {
             s.setTreePresolveAutoTuning(false);
             s.setTreePresolveControls(100, 0, 1);
             s.setTreeCutsEnabled(true);
         }},
        {"all opt-in",
         [&](MipSolver& s) {
             multiRowCuts(s);
             coefficientTightening(s);
             s.setCutStrengthening(true);
             s.setImpliedIntegerCuts(true);
             s.setImpliedIntegerBounds(true);
             s.setImpliedIntegerBranching(true);
             s.setCliqueTableEnabled(true);
             s.setProbingEnabled(true);
             s.setRestartsEnabled(true);
             s.setTreeCutsEnabled(true);
             s.setObjectivePropagationEnabled(true);
         }},
    };

    std::mt19937 rng(235);
    std::vector<LpProblem> models;
    std::vector<std::vector<Real>> anchors;
    for (int t = 0; t < 120; ++t) {
        ModelSpec spec;
        spec.min_int = 3;
        spec.max_int = 5;
        spec.int_width = 5;
        spec.equalities = true;
        spec.continuous = t % 3 == 1;
        spec.tiny_coefs = t % 2 == 0;
        spec.symmetric = t % 7 == 3;
        anchors.emplace_back();
        models.push_back(randomModel(rng, spec, &anchors.back()));
    }

    Int judged = 0;
    Int incumbents = 0;
    for (const auto& sc : cases) {
        for (std::size_t t = 0; t < models.size(); ++t) {
            const LpProblem& lp = models[t];
            const Enumeration e = enumerate(linearized(lp));
            if (e.unbounded) {
                continue;
            }
            INFO("solver case: " << sc.name << "\nmodel " << t << ":\n"
                                 << describe(lp) << "enumerated optimum " << e.best << " at"
                                 << describe(e.argbest));
            MipSolver solver;
            solver.setVerbose(false);
            solver.setNumThreads(1);
            solver.setGapTolerance(0.0);
            sc.configure(solver);
            std::vector<std::pair<std::vector<Real>, std::string>> seen;
            solver.setIncumbentObserver([&](const std::vector<Real>& x, const std::string& source) {
                seen.emplace_back(x, source);
            });
            solver.load(lp);
            const auto result = solver.solve();
            for (const auto& [x, source] : seen) {
                INFO("incumbent from " << source << describe(x));
                REQUIRE(x.size() >= static_cast<std::size_t>(lp.num_cols));
                CHECK(pointFeasible(lp, std::vector<Real>(x.begin(), x.begin() + lp.num_cols),
                                    kFeasTol));
                ++incumbents;
            }
            if (!e.feasible) {
                // Infeasible at 1e-9 may still hold a point within kFeasTol.
                // The search keeps every point within the row slack (kTol
                // times the row's magnitude, at least kTol), so when the
                // anchor is one the solver must find a solution.
                if (pointFeasible(lp, anchors[t], DomainPropagator::kTol)) {
                    INFO("anchor" << describe(anchors[t]) << " is feasible within kTol");
                    CHECK(result.status == Status::Optimal);
                }
                if (result.status == Status::Optimal) {
                    std::vector<Real> x(result.solution.begin(),
                                        result.solution.begin() + lp.num_cols);
                    CHECK(pointFeasible(lp, x, kFeasTol));
                } else {
                    CHECK(result.status == Status::Infeasible);
                }
                continue;
            }
            ++judged;
            CHECK(result.status == Status::Optimal);
            if (result.status != Status::Optimal) {
                continue;
            }
            REQUIRE(result.solution.size() >= static_cast<std::size_t>(lp.num_cols));
            std::vector<Real> x(result.solution.begin(), result.solution.begin() + lp.num_cols);
            INFO("solution" << describe(x) << " reported objective " << result.objective
                            << ", enumerated " << e.best);
            CHECK(pointFeasible(lp, x, kFeasTol));
            const Real sign = lp.sense == Sense::Minimize ? 1.0 : -1.0;
            CHECK_THAT(result.objective, WithinAbs(objective(lp, x), kObjTol));
            if (pointFeasible(lp, x, 1e-9)) {
                CHECK_THAT(objective(lp, x), WithinAbs(e.best, kObjTol));
            } else {
                CHECK(sign * objective(lp, x) <= sign * e.best + kObjTol);
            }
        }
    }
    CHECK(judged > 500);
    CHECK(incumbents > 0);
}

// =============================================================================
// Regressions: the reproducers of bugs the audits above found, each kept
// with its issue number.
// =============================================================================

TEST_CASE("Regression #228: presolve keeps fractional bounds of integer columns", "[validity]") {
    constexpr auto I = VarType::Integer;
    // min x0 over x0 integer in [0.5, 3]: the optimum is x0 = 1.
    const LpProblem lower_side =
        makeModel(Sense::Minimize, {1, 0}, {0.5, 0}, {3, 2}, {I, I}, {{1, 1}}, {-kInf}, {4});
    // max -3 x0 over x0 integer in [-0.5, 2]: the optimum is x0 = 0.
    const LpProblem upper_side =
        makeModel(Sense::Maximize, {-3, 0}, {-0.5, 0}, {2, 2}, {I, I}, {{1, 1}}, {-kInf}, {3});
    for (const auto& lp : {lower_side, upper_side}) {
        auditPresolve(lp, presolveCases()[0]);
        MipSolver solver;
        solver.setVerbose(false);
        solver.load(lp);
        const auto result = solver.solve();
        REQUIRE(result.status == Status::Optimal);
        CHECK(pointFeasible(lp, result.solution, kFeasTol));
        CHECK_THAT(objective(lp, result.solution), WithinAbs(enumerate(lp).best, kObjTol));
    }
    // x0 integer in [0.3, 0.7] has no integer value.
    const LpProblem crossed =
        makeModel(Sense::Minimize, {1, 0}, {0.3, 0}, {0.7, 2}, {I, I}, {{1, 1}}, {-kInf}, {4});
    auditPresolve(crossed, presolveCases()[0]);
    for (bool presolve : {true, false}) {
        INFO("presolve " << presolve);
        MipSolver solver;
        solver.setVerbose(false);
        solver.setPresolve(presolve);
        solver.load(crossed);
        CHECK(solver.solve().status == Status::Infeasible);
    }
}

TEST_CASE("Regression #229: the objective offset takes the wrong sign when maximizing",
          "[validity]") {
    // max -x0 + 1.5 s.t. x0 + x1 >= 1 over [0, 1]^2: the optimum is 1.5.
    const LpProblem lp = [] {
        LpProblem m = makeModel(Sense::Maximize, {-1, 0}, {0, 0}, {1, 1},
                                {VarType::Continuous, VarType::Continuous}, {{1, 1}}, {1}, {kInf});
        m.obj_offset = 1.5;
        return m;
    }();
    DualSimplexSolver lp_solver;
    lp_solver.setVerbose(false);
    lp_solver.load(lp);
    REQUIRE(lp_solver.solve().status == Status::Optimal);
    CHECK_THAT(lp_solver.getObjective(), WithinAbs(1.5, kObjTol));

    MipSolver solver;
    solver.setVerbose(false);
    solver.setPresolve(false);
    solver.load(lp);
    CHECK_THAT(solver.solve().objective, WithinAbs(1.5, kObjTol));
}

TEST_CASE("Regression #230: the tree search loses the optimum of a maximization", "[validity]") {
    // max -4x0 - 3x1 - 2x2 - 2x3 s.t. -4x0 - 7x1 - 4x2 <= 15, all integer.
    // The optimum is 9 at (-1, -1, -1, 0); the solver stops at 8 after one
    // node. The same model as a minimization solves correctly, and root cuts
    // usually close the gap before the tree is entered, which hides this.
    constexpr auto I = VarType::Integer;
    const LpProblem lp = makeModel(Sense::Maximize, {-4, -3, -2, -2}, {-1, -2, -2, 0}, {1, 0, 1, 1},
                                   {I, I, I, I}, {{-4, -7, -4, 0}}, {-kInf}, {15});
    REQUIRE_THAT(enumerate(lp).best, WithinAbs(9.0, kObjTol));
    MipSolver solver;
    solver.setVerbose(false);
    solver.setNumThreads(1);
    solver.setCutsEnabled(false);
    solver.setPresolve(false);
    solver.load(lp);
    const auto result = solver.solve();
    REQUIRE(result.status == Status::Optimal);
    CHECK_THAT(objective(lp, result.solution), WithinAbs(9.0, kObjTol));

    // With default settings: max 3x0 - 2x1 + 3x2 - x3 s.t. -x0 - 4x1 + 2x2 <= -3,
    // 7x1 + 7x2 - 4x3 <= 9. The optimum is 4 at (2, 1, 0, 0); the solver
    // returns 3.
    const LpProblem defaults =
        makeModel(Sense::Maximize, {3, -2, 3, -1}, {0, 0, -2, 0}, {2, 1, 1, 1}, {I, I, I, I},
                  {{-1, -4, 2, 0}, {0, 7, 7, -4}}, {-kInf, -kInf}, {-3, 9});
    REQUIRE_THAT(enumerate(defaults).best, WithinAbs(4.0, kObjTol));
    MipSolver default_solver;
    default_solver.setVerbose(false);
    default_solver.setNumThreads(1);
    default_solver.load(defaults);
    const auto default_result = default_solver.solve();
    REQUIRE(default_result.status == Status::Optimal);
    CHECK_THAT(objective(defaults, default_result.solution), WithinAbs(4.0, kObjTol));
}

TEST_CASE("Regression #231: presolve treats semi-continuous columns as integer", "[validity]") {
    // min -2x0 + 2x1 + 4x2 s.t. -x0 <= 1, -4x0 + 2x2 = -4, x2 semi-continuous
    // in {0} or [1.5, 4]. The optimum is -6 at (1, -2, 0). Read as an interval
    // the semi column loses its 0, so a direct presolve call refuses the model
    // and presolves its linearization instead.
    constexpr auto I = VarType::Integer;
    const LpProblem lp =
        makeModel(Sense::Minimize, {-2, 2, 4}, {1, -2, 1.5}, {2, -1, 4},
                  {I, I, VarType::SemiContinuous}, {{-1, 0, 0}, {-4, 0, 2}}, {-kInf, -4}, {1, -4});
    REQUIRE_THAT(enumerate(lp).best, WithinAbs(-6.0, kObjTol));
    Presolver presolver;
    CHECK_THROWS_AS(presolver.presolve(lp), std::invalid_argument);
    auditPresolve(linearized(lp), presolveCases()[0]);
}

// A general-integer knapsack whose column k also sits in three equality rows
// over integer columns x0..x2, with coefficients near 1000 and |x| up to
// 20000. Only k = kv and x = xs (drawn here) satisfy the rows, so once a node
// fixes k the propagator pins x through rows with terms near 1e7. The models
// are those of a seeded generator at the given indices; each comes with its
// optimum, too large to enumerate but, with k and x fixed and the equality
// rows dropped, a plain knapsack.
namespace {

struct ChainKnapsack {
    int index;
    LpProblem lp;
    Real optimum;
};

std::vector<ChainKnapsack> chainKnapsacks(const std::vector<int>& picks) {
    std::vector<ChainKnapsack> models;
    std::mt19937 rng(1);
    const auto val = [&] { return static_cast<Real>(test::validityInt(rng, -20000, 20000)); };
    const auto big = [&] { return test::validityReal(rng, 500.0, 1500.0); };
    const auto small = [&] { return test::validityReal(rng, 0.5, 3.0); };
    constexpr auto I = VarType::Integer;
    for (int t = 0; t <= picks.back(); ++t) {
        const Real xs[3] = {val(), val(), val()};
        const Index kc = t % 10;
        const Real kv = Real(t % 5);
        std::vector<std::vector<Real>> rows(4, std::vector<Real>(13, 0.0));
        std::vector<Real> rhs(3, 0.0);
        for (Index i = 0; i < 3; ++i) {
            rows[i][kc] = big();
            rhs[i] = rows[i][kc] * kv;
            for (Index j = 0; j < 3; ++j) {
                rows[i][10 + j] = j == i ? small() : big();
                rhs[i] += rows[i][10 + j] * xs[j];
            }
        }
        if (std::find(picks.begin(), picks.end(), t) == picks.end()) {
            continue;
        }
        rows[3] = {5, 5, 4, 9, 7, 5, 3, 5, 3, 1, 0, 0, 0};
        std::vector<Real> obj = {-15, -14, -17, -17, -2, -17, -14, -8, -14, -13, 0, 0, 0};
        if (t % 2 == 1) {
            obj[kc] = -100.0;
        }
        std::vector<Real> lower(10, 0.0);
        std::vector<Real> upper(10, 5.0);
        lower.insert(lower.end(), 3, -20000.0);
        upper.insert(upper.end(), 3, 20000.0);
        LpProblem lp =
            makeModel(Sense::Minimize, obj, lower, upper, std::vector<VarType>(13, I), rows,
                      {rhs[0], rhs[1], rhs[2], -kInf}, {rhs[0], rhs[1], rhs[2], 82});

        LpProblem fixed = lp;
        fixed.col_lower[kc] = fixed.col_upper[kc] = kv;
        for (Index j = 0; j < 3; ++j) {
            fixed.col_lower[10 + j] = fixed.col_upper[10 + j] = xs[j];
            fixed.row_lower[j] = -kInf;
            fixed.row_upper[j] = kInf;
        }
        MipSolver knapsack;
        knapsack.setVerbose(false);
        knapsack.setNumThreads(1);
        knapsack.setGapTolerance(0.0);
        knapsack.load(fixed);
        const auto truth = knapsack.solve();
        REQUIRE(truth.status == Status::Optimal);
        models.push_back({t, std::move(lp), truth.objective});
    }
    return models;
}

/// Solves each model with cuts and presolve off, tree presolve forced at every
/// node and then off (which leaves the reduced-cost re-propagation).
void checkChainKnapsacks(const std::vector<int>& picks) {
    for (const auto& model : chainKnapsacks(picks)) {
        INFO("model t=" << model.index);
        for (const bool tree_presolve : {true, false}) {
            INFO("tree presolve at every node: " << tree_presolve);
            MipSolver solver;
            solver.setVerbose(false);
            solver.setNumThreads(1);
            solver.setGapTolerance(0.0);
            solver.setCutsEnabled(false);
            solver.setPresolve(false);
            solver.setTreePresolveEnabled(tree_presolve);
            solver.setTreePresolveAutoTuning(false);
            solver.setTreePresolveControls(1000, 1, 1);
            solver.load(model.lp);
            const auto result = solver.solve();
            REQUIRE(result.status == Status::Optimal);
            CHECK_THAT(result.objective, WithinAbs(model.optimum, kObjTol));
        }
    }
}

}  // namespace

TEST_CASE("Regression #234: tree presolve reads a tolerance crossing as infeasible", "[validity]") {
    // The propagator pinned x crossed by a few 1e-12: within its tolerance,
    // but the node code pruned at 1e-12. Tree presolve and the reduced-cost
    // re-propagation each lost the optimum (-455 or -540 for -461 or -544).
    checkChainKnapsacks({211, 2707, 4791});
}

TEST_CASE("Regression #235: integer rounding turns a near-integer bound into a crossing",
          "[validity]") {
    // A derived bound on x missed its integer by 1.9e-7, from the other
    // columns' bounds and the row sums at terms near 1e7. Rounding at 1e-8
    // floored it a whole unit below the lower bound, and the propagator
    // pruned the node holding the optimum (-455 for -461).
    checkChainKnapsacks({751, 5621});
}

TEST_CASE("Regression #235: presolve rounds a bound divided by a tiny coefficient", "[validity]") {
    // An equality row with integer coefficients and one of 1e-7, its rhs off
    // an integer by that term at the optimum. Presolve fixed the other
    // columns, divided the leftover rhs by 1e-7, got a bound 3.5e-8 above an
    // integer, rounded it a whole unit up and reported the model infeasible.
    constexpr auto I = VarType::Integer;
    constexpr auto B = VarType::Binary;
    const std::vector<std::pair<LpProblem, Real>> models = {
        // min -x0 - 2x1 - 3x2 s.t. -7x0 + 1e-7 x2 = -28 + 1e-7: -9 at (4, 1, 1),
        // via a singleton row.
        {makeModel(Sense::Minimize, {-1, -2, -3}, {1, 0, 0}, {5, 1, 1}, {I, I, B}, {{-7, 0, 1e-7}},
                   {-28 + 1e-7}, {-28 + 1e-7}),
         -9.0},
        // max -3x0 + 2x1 + 2x2 s.t. 7x0 - 3x1 + 1e-7 x2 = 18 + 2e-7: -3 at
        // (3, 1, 2), via activity bound tightening.
        {makeModel(Sense::Maximize, {-3, 2, 2}, {-1, 0, 1}, {4, 1, 5}, {I, B, I}, {{7, -3, 1e-7}},
                   {18 + 2e-7}, {18 + 2e-7}),
         -3.0},
    };
    for (const auto& [lp, optimum] : models) {
        INFO(describe(lp));
        REQUIRE_THAT(enumerate(lp).best, WithinAbs(optimum, kObjTol));
        MipSolver solver;
        solver.setVerbose(false);
        solver.setNumThreads(1);
        solver.load(lp);
        const auto result = solver.solve();
        REQUIRE(result.status == Status::Optimal);
        CHECK_THAT(result.objective, WithinAbs(optimum, kObjTol));
    }
}

namespace {

/// Equality rows over integers near 2e4 with fractional coefficients near
/// 1e4, so terms reach 1e9. Each rhs is the anchor's activity, rounded once
/// to double: the anchor sits on its rows up to that rounding.
struct LargeTermModel {
    LpProblem lp;
    std::vector<Real> anchor;
};

std::vector<LargeTermModel> largeTermModels(int count) {
    constexpr auto I = VarType::Integer;
    constexpr Index n = 4;
    constexpr Index m = 2;
    std::mt19937 rng(2361);
    std::vector<LargeTermModel> models;
    for (int t = 0; t < count; ++t) {
        std::vector<Real> xs(n);
        for (auto& v : xs) {
            v = test::validityInt(rng, -20000, 20000);
        }
        std::vector<std::vector<Real>> rows(m, std::vector<Real>(n));
        std::vector<Real> rhs(m);
        for (Index i = 0; i < m; ++i) {
            long double act = 0;
            for (Index j = 0; j < n; ++j) {
                rows[i][j] = test::validityReal(rng, 1e3, 1e5) * (j % 2 == 1 ? -1 : 1);
                act += static_cast<long double>(rows[i][j]) * xs[j];
            }
            rhs[i] = static_cast<Real>(act);
        }
        std::vector<Real> lower(n);
        std::vector<Real> upper(n);
        std::vector<Real> obj(n);
        for (Index j = 0; j < n; ++j) {
            lower[j] = xs[j] - 2;
            upper[j] = xs[j] + 2;
            obj[j] = test::validityInt(rng, -3, 3);
        }
        models.push_back({makeModel(Sense::Minimize, obj, lower, upper, std::vector<VarType>(n, I),
                                    rows, rhs, rhs),
                          xs});
    }
    return models;
}

}  // namespace

TEST_CASE("Regression #236: a row with terms near 1e9 reads its own point as infeasible",
          "[validity]") {
    // The activity sums round by more than an absolute 1e-8 at this size, so
    // the propagator rejected the anchor's own domain and the solver called
    // feasible models infeasible. Rows now hold to 1e-8 relative to their
    // magnitude.
    Int solved = 0;
    for (const auto& [lp, anchor] : largeTermModels(400)) {
        if (!pointFeasible(lp, anchor, kFeasTol)) {
            continue;
        }
        INFO(describe(lp) << "anchor" << describe(anchor));
        DomainPropagator prop;
        prop.load(lp);
        for (Index j = 0; j < lp.num_cols; ++j) {
            prop.setBound(j, anchor[j], anchor[j]);
        }
        CHECK(prop.propagate());
        for (const bool presolve : {false, true}) {
            INFO("presolve: " << presolve);
            MipSolver solver;
            solver.setVerbose(false);
            solver.setNumThreads(1);
            solver.setGapTolerance(0.0);
            solver.setPresolve(presolve);
            solver.setCutsEnabled(presolve);
            solver.load(lp);
            const auto result = solver.solve();
            REQUIRE(result.status == Status::Optimal);
            const std::vector<Real> x(result.solution.begin(),
                                      result.solution.begin() + lp.num_cols);
            CHECK(pointFeasible(lp, x, kFeasTol));
            CHECK(result.objective <= objective(lp, anchor) + kObjTol);
            ++solved;
        }
    }
    CHECK(solved > 300);
}

TEST_CASE("Regression #236: a point past a row presolve dropped is not returned as Optimal",
          "[validity]") {
    // A fixed column folded into the row leaves its rhs 9 (or 9e-6) short.
    // The emptied row's relative slack at 1e9 is about 10, so the review of
    // the first fix found presolve dropping it and returning x as Optimal.
    // Its excess, 9 or 9e-6, is past 1e-6 but within that slack, so presolve
    // now gives up (#679) and the model as loaded is infeasible.
    constexpr auto C = VarType::Continuous;
    for (const Real base : {1e3, 1e9}) {
        const Real x = base + (base > 1e6 ? 9.0 : 9e-6);
        const LpProblem lp = makeModel(Sense::Minimize, {1}, {x}, {x}, {C}, {{1}}, {-kInf}, {base});
        INFO(describe(lp));
        MipSolver solver;
        solver.setVerbose(false);
        solver.setNumThreads(1);
        solver.load(lp);
        CHECK(solver.solve().status == Status::Infeasible);
    }
}

TEST_CASE("Regression #236: propagation through a tiny coefficient keeps the exact point",
          "[validity]") {
    // c x0 + a x1 = c K + t a with x0 fixed at K: x1 = t exactly. The bound on
    // x1 divides the rhs rounding of c K by a, up to 5e-4 for a near 1e-6, and
    // the propagator crossed x1's bounds on 2440 of 3000 such rows. A term
    // below the row's slack now bounds nothing.
    constexpr auto I = VarType::Integer;
    std::mt19937 rng(236);
    const auto mantissa = [&] { return test::validityReal(rng, 1.0, 10.0); };
    for (int trial = 0; trial < 3000; ++trial) {
        const Real k = std::floor(std::pow(10.0, mantissa() / 2.0 + 1.0));
        const Real c = test::validityInt(rng, 1, 9);
        const Real coefficient_mantissa = mantissa();
        const Real a = coefficient_mantissa * std::pow(10.0, -test::validityInt(rng, 7, 10));
        const Real t = test::validityInt(rng, 1, 4);
        const LpProblem lp = makeModel(Sense::Minimize, {0, 1}, {k, 0}, {k, 5}, {I, I}, {{c, a}},
                                       {c * k + t * a}, {c * k + t * a});
        INFO(describe(lp));
        DomainPropagator prop;
        prop.load(lp);
        REQUIRE(prop.propagate());
        CHECK(prop.getLower(1) <= t);
        CHECK(prop.getUpper(1) >= t);
    }
}

TEST_CASE("Regression #240: incumbents stay inside the column bounds with cuts on", "[validity]") {
    // Rounding submitted x3 = -1125 against bounds [1500, 2500] (-1125 is
    // x3's lower bound plus fixed x4's value), and the solve ended Optimal
    // with it, with presolve on and off.
    constexpr auto C = VarType::Continuous;
    constexpr auto I = VarType::Integer;
    LpProblem lp = makeModel(
        Sense::Maximize, {67968.75, -7.296875, -475, 0.0033593749999999999, 0.0013749999999999999},
        {-0.000475, -kInf, -0.029999999999999999, 1500, -2625}, {kInf, kInf, kInf, 2500, -2625},
        {I, I, I, C, I},
        {{262500000, -26250, 0, 1.25, 0},
         {-187.5, 0.02375, 4.75, -3.1250000000000001e-05, 0},
         {0, -0.014999999999999999, 2.25, 1.7500000000000002e-05, 6.2500000000000003e-06}},
        {-100156.25, -0.095468750000000005, -kInf}, {-80156.25, kInf, kInf});
    lp.obj_offset = 9.5;
    // Only the root cut defaults before #874 back a round out here.
    for (const auto& [presolve, old_cuts] : {std::pair{true, true}, std::pair{false, true},
                                             std::pair{true, false}, std::pair{false, false}}) {
        INFO("presolve " << presolve << " old cuts " << old_cuts);
        MipSolver solver;
        solver.setVerbose(false);
        solver.setNumThreads(1);
        solver.setNodeLimit(300);
        solver.setTimeLimit(2.0);
        solver.setPresolve(presolve);
        if (old_cuts) {
            solver.setRootCutOrthogonalSelection(false);
            solver.setRootCutRetryBackoff(false);
            solver.setTableauCuts(false);
            solver.setCliqueSearch(false);
            solver.setRowVariableBounds(false);
        }
        std::vector<std::string> bad;
        solver.setIncumbentObserver([&](const std::vector<Real>& x, const std::string& source) {
            if (!pointFeasible(lp, x, kFeasTol * 10)) {
                bad.push_back(source + ": " + describe(x));
            }
        });
        solver.load(lp);
        const auto result = solver.solve();
        if (old_cuts) {
            CHECK(solver.getCutStats().root_rounds_backed_out > 0);
        }
        for (const auto& b : bad) {
            UNSCOPED_INFO(b);
        }
        CHECK(bad.empty());
        if (result.status == Status::Optimal) {
            INFO(describe(result.solution));
            CHECK(pointFeasible(lp, result.solution, kFeasTol * 10));
        }
        // The second cut round leaves the root LP infeasible and is backed
        // out; the answer must agree with a solve that never cuts.
        MipSolver ref;
        ref.setVerbose(false);
        ref.setNumThreads(1);
        ref.setNodeLimit(300);
        ref.setTimeLimit(2.0);
        ref.setPresolve(presolve);
        ref.setCutsEnabled(false);
        ref.load(lp);
        const auto expected = ref.solve();
        if (expected.status == Status::Optimal) {
            CHECK(result.status != Status::Infeasible);
        }
        if (result.status == Status::Optimal && expected.status == Status::Optimal) {
            CHECK(std::abs(result.objective - expected.objective) <=
                  kObjTol * std::max(1.0, std::abs(expected.objective)));
        }
    }
}

namespace {

// Presolve on, as in the #244 sweep; the final point must hold the model as
// given, and its objective must match a solve without presolve.
void requirePresolveAgrees(const LpProblem& lp) {
    INFO(describe(lp));
    auto solveWith = [&](bool presolve) {
        MipSolver solver;
        solver.setVerbose(false);
        solver.setNumThreads(1);
        solver.setNodeLimit(300);
        solver.setTimeLimit(2.0);
        solver.setPresolve(presolve);
        solver.load(lp);
        return solver.solve();
    };
    const auto result = solveWith(true);
    const auto expected = solveWith(false);
    REQUIRE(expected.status == Status::Optimal);
    REQUIRE(result.status == Status::Optimal);
    INFO(describe(result.solution));
    CHECK(pointFeasible(lp, result.solution, kFeasTol * 10));
    CHECK(std::abs(result.objective - expected.objective) <=
          kObjTol * std::max(1.0, std::abs(expected.objective)));
}

}  // namespace

TEST_CASE("Regression #244: presolve keeps the equality that fixes x2 in an LP", "[validity]") {
    // Postsolve returned x2 = 10000 (its upper bound); row 4 with x1 fixed by
    // row 1 forces x2 = -7500.
    constexpr auto C = VarType::Continuous;
    LpProblem lp =
        makeModel(Sense::Maximize, {6.875, -4375, 1.8750000000000002e-05},
                  {0.375, 3.7499999999999997e-05, -7500},
                  {0.72499999999999998, 0.00048749999999999998, 10000}, {C, C, C},
                  {{-137500, 0, 0},
                   {0, 1, 0},
                   {0, -262500000, 0},
                   {0, 125, 2.3750000000000001e-05},
                   {0, 1625000, 0.0025000000000000001},
                   {0, -21250000, 0}},
                  {-51562.5, 0.00026250000000000004, -77656.25, -kInf, 407.8125, -kInf},
                  {-51562.5, 0.00026250000000000004, -60156.25, kInf, 407.8125, -5578.125});
    lp.obj_offset = 1;
    requirePresolveAgrees(lp);
}

TEST_CASE("Regression #244: presolve keeps a ranged row of an LP", "[validity]") {
    constexpr auto C = VarType::Continuous;
    LpProblem lp = makeModel(
        Sense::Minimize, {6000, 0, -1.8750000000000002e-05, 0, 0},
        {-kInf, -30000, -26250, -52.5, -kInf}, {kInf, kInf, kInf, -12.5, 42500}, {C, C, C, C, C},
        {{0, 0, 0, 0.025000000000000001, 3.1250000000000001e-05},
         {-25000, -0.047500000000000001, 0.041250000000000002, -22.5, -0.036250000000000004},
         {2.5, 0, 1.875e-06, 0.0043750000000000004, -3.625e-06},
         {-40000000, 0, 0.125, 0, 0}},
        {-kInf, 507.8125, -0.23828125, -13125}, {kInf, kInf, -0.17828125, -13125});
    lp.obj_offset = 4.5;
    requirePresolveAgrees(lp);
}

TEST_CASE("Regression #257: MipSolver checks an LP's postsolved point", "[validity]") {
    // Doubleton aggregation eliminates x0 = 10000 - 10000 x1 and skipped the
    // projection x1 <= 1, within 1e-8 of x1's own bound. Presolved, x1 sat at
    // 1 + 5e-9 and postsolve clamped x0 = -5e-5 to 0: the row missed by 5e-5.
    // Presolve now takes the projection (#325); the check must hold either way.
    constexpr auto C = VarType::Continuous;
    const LpProblem lp = makeModel(Sense::Minimize, {1, 0}, {0, 0}, {10000, 1.000000005}, {C, C},
                                   {{1, 10000}}, {10000}, {10000});
    requirePresolveAgrees(lp);

    // The measure the CLI compares to tell such a miss from the LP's own.
    const std::vector<Real> clamped = {0.0, 1.000000005};
    CHECK_FALSE(pointHoldsModel(lp, clamped));
    CHECK(std::abs(pointViolation(lp, clamped) - 5e-5) <= 1e-9);
    CHECK(pointViolation(lp, std::vector<Real>{0.0, 1.0}) == 0.0);
    CHECK(std::abs(pointViolation(lp, std::vector<Real>{-1e-3, 1.0}) - 1e-3) <= 1e-9);
    CHECK(pointViolation(lp, std::vector<Real>{0.0}) == kInf);
}

TEST_CASE("Regression #673: MipSolver checks a large-activity LP's postsolved point",
          "[validity]") {
    // tests/data/presolve_misses_row_lp.lp: presolve removes every row and
    // column, and the postsolved point misses r1, whose activity is 1e10, by
    // about 1e-5, far inside the row's slack of 1e-8 x 1e10. The CLI solves
    // it again without presolve; MipSolver, which the Python binding calls,
    // must not return that point either. (#673's model at 1e9 missed by 0.03
    // through the 1e-6 substitution #668 no longer takes; at 1e9 #668's
    // outward projection misses by less than 1e-6, hence 1e10.)
    constexpr auto C = VarType::Continuous;
    const LpProblem lp =
        makeModel(Sense::Minimize, {-1, 0, 0}, {-kInf, 0, 0}, {kInf, 10000000000.3, 1}, {C, C, C},
                  {{1, 0, 1}, {-1e6, 1, 0}}, {-kInf, 1}, {20000, 1});
    Presolver presolver;
    const LpProblem reduced = presolver.presolve(lp);
    REQUIRE_FALSE(presolver.isInfeasible());
    REQUIRE(reduced.num_cols == 0);
    CHECK(pointViolation(lp, presolver.postsolve({})) > 1e-6);

    requirePresolveAgrees(lp);
    MipSolver solver;
    solver.setVerbose(false);
    solver.load(lp);
    const auto result = solver.solve();
    INFO(describe(result.solution) << " status " << static_cast<int>(result.status));
    CHECK(pointFeasible(lp, result.solution, kFeasTol));
    CHECK(std::abs(result.objective + 9999.9999993) <= 1e-9 * 1e4);
}

TEST_CASE("Validity: a repaired point near the cutoff is the answer of the retry", "[validity]") {
    // The model above with x2 integer. At a gap tolerance of 0 the repaired
    // point does not stand by itself, so the model is solved again without
    // presolve. That solve can find nothing below the cutoff, a caller's or the
    // one of the jump on the loaded model (#897), and the repaired point stands.
    constexpr auto C = VarType::Continuous;
    constexpr auto I = VarType::Integer;
    const LpProblem lp =
        makeModel(Sense::Minimize, {-1, 0, 0}, {-kInf, 0, 0}, {kInf, 10000000000.3, 1}, {C, C, I},
                  {{1, 0, 1}, {-1e6, 1, 0}}, {-kInf, 1}, {20000, 1});
    const Real optimum = -9999.9999993;
    const bool loaded_jump = GENERATE(false, true);
    for (const Real slack : {1e-7, 1e-3, 1e3, kInf}) {
        CAPTURE(slack, loaded_jump);
        MipSolver solver;
        solver.setVerbose(false);
        solver.setGapTolerance(0.0);
        solver.setFeasibilityJumpBeforePresolve(loaded_jump);
        if (slack < kInf) {
            solver.setObjectiveCutoff(optimum + slack);
        }
        solver.load(lp);
        const auto result = solver.solve();
        INFO(describe(result.solution) << " status " << static_cast<int>(result.status));
        CHECK(result.status == Status::Optimal);
        REQUIRE_FALSE(result.solution.empty());
        CHECK(pointFeasible(lp, result.solution, kFeasTol));
        CHECK(std::abs(result.objective - optimum) <= 1e-9 * 1e4);
    }
}

TEST_CASE("Regression #673: MipSolver keeps #668's infeasible seeds infeasible", "[validity]") {
    // Exactly infeasible LPs from #603's generator (seeds 11230, 45924,
    // 116738, 118972). Presolve called them infeasible itself until #668,
    // whose doubleton pivot lets it call them feasible (the rows it
    // substitutes into cancel, and the forcing and
    // empty-row tests excuse the miss at the row's scale), with a postsolved
    // point that misses the model as loaded by 1e-5 to 5. The check must
    // catch that point, so presolve or not the answer is Infeasible.
    constexpr auto C = VarType::Continuous;
    const std::vector<LpProblem> seeds = {
        makeModel(Sense::Minimize, {7, -49}, {-kInf, -kInf}, {10000, -3}, {C, C},
                  {{0.01, 1}, {-1, -10000}, {-1000000, -10000}, {1, 2}},
                  {-kInf, 20000.02001, -10009969971.0, 9994},
                  {97.000107, kInf, -9999970000.0, 9994}),
        makeModel(Sense::Minimize, {-10, 0}, {1000, 5}, {1001.001, kInf}, {C, C},
                  {{-10, 10}, {-3, 10}, {-49, 1000000}, {-7, 0.3}, {-0.001, -10000}},
                  {-9950, -2953.95, 4951004.9520000005, -6998.5, -50000.94998899999},
                  {-9950, -2950, kInf, kInf, kInf}),
        makeModel(Sense::Minimize, {1, -49}, {-kInf, 0}, {kInf, 100.001}, {C, C},
                  {{-0.01, 10000}, {-7, 1000}, {-1, 7}, {0.001, 1000000}},
                  {-10, -kInf, -1000.001, -kInf}, {kInf, -7000, -1000.001, 1.000009}),
        makeModel(Sense::Minimize, {-1, 3}, {1000, -kInf}, {kInf, 5}, {C, C},
                  {{-0.1, 1}, {-1, 1}, {1, -100}}, {-kInf, -995, 500.0005}, {-95, -995, kInf}),
    };
    for (const LpProblem& lp : seeds) {
        INFO(describe(lp));
        for (const bool presolve : {true, false}) {
            INFO("presolve " << presolve);
            MipSolver solver;
            solver.setVerbose(false);
            solver.setPresolve(presolve);
            solver.load(lp);
            const auto result = solver.solve();
            CHECK(result.status == Status::Infeasible);
            CHECK(result.solution.empty());
        }
    }
}

TEST_CASE("Regression #244: presolve keeps the rows of an all-integer MIP", "[validity]") {
    constexpr auto I = VarType::Integer;
    LpProblem lp =
        makeModel(Sense::Maximize, {0, 2.8125000000000003e-05, 0.00040781250000000003, 0.53125},
                  {-3750, 10000, -15000, 15}, {kInf, 10000, kInf, 15}, {I, I, I, I},
                  {{-3.1250000000000001e-06, 0, 1.875e-06, 0.001},
                   {-5.0000000000000001e-09, -2e-08, -8.7500000000000006e-09, 0},
                   {1.5000000000000002e-08, 4.3750000000000005e-08, 0, 0},
                   {0, 0.000175, -0.00036250000000000003, 0},
                   {0, -1.3750000000000001e-08, 0, -1.8750000000000002e-05},
                   {2.5000000000000004e-07, 0, 0, 0},
                   {0, -0.1125, 0, 0}},
                  {-kInf, -kInf, -kInf, 7.1875, -0.00041875000000000001, -kInf, -1125},
                  {kInf, -0.00025625000000000002, 0.001, 7.1875, -0.00041875000000000001,
                   0.0093749999999999997, -1125});
    lp.obj_offset = 6.125;
    requirePresolveAgrees(lp);
}

TEST_CASE("Regression #244: presolve keeps a row of a mixed MIP", "[validity]") {
    constexpr auto C = VarType::Continuous;
    constexpr auto I = VarType::Integer;
    LpProblem lp = makeModel(
        Sense::Maximize, {-45000, 0.00039375, 38906.25, -4.8437500000000005e-05},
        {-0.000825, -35000, -0.00052499999999999997, 17500},
        {-0.00038749999999999999, -35000, -0.00022499999999999999, 17500}, {C, C, C, I},
        {{-500, 0, 0, 0},
         {112.5, -2.0000000000000003e-06, 275, 3.7500000000000001e-07},
         {0, 3.3750000000000001e-08, 0.25, 0},
         {-4000000, 0, 3125000, 0.00125},
         {0, 0.0016250000000000001, 0, 0.0013750000000000001},
         {-200000, 0.002, 387500, -0.002},
         {-25000000, 0, -7500000, -0.38750000000000001},
         {0, 2.2500000000000004e-07, -12.5, -4.3750000000000005e-07}},
        {-kInf, -kInf, -kInf, -kInf, -70.3125, -172.8125, 5718.75, -kInf},
        {kInf, -0.070156250000000003, -0.0012750000000000001, 400, 4.6875, -147.8125, kInf, kInf});
    lp.obj_offset = 6.125;
    requirePresolveAgrees(lp);
}

TEST_CASE("Regression #242: node propagation on unbounded integers stays bounded", "[validity]") {
    // Presolved, a row of this model pushes x1 up and x3 down a unit at a
    // time, without end. Unbounded, the second node's propagation ran out of
    // 4 GB; bounded, 300 nodes take milliseconds, so the node limit is
    // reached long before the time limit.
    constexpr auto C = VarType::Continuous;
    constexpr auto I = VarType::Integer;
    LpProblem lp = makeModel(
        Sense::Minimize, {-0.01328125, 37.34375, -12.03125, -0.00021875, -32.34375},
        {237.5, -0.23749999999999999, -kInf, -kInf, -kInf},
        {237.5, kInf, kInf, kInf, -0.025000000000000001}, {C, I, I, I, I},
        {{-0.048750000000000002, -18.75, 20, 0.00027500000000000002, 0},
         {38.75, 48750, 0, -0.35000000000000003, 0},
         {-0.0038750000000000004, 0, 0, 4.250000000000001e-05, 0},
         {-0.00125, 0, 5, 3.0000000000000008e-05, 0},
         {0, 87.5, 237.5, -0.00125, 0},
         {-3.1250000000000001e-06, -0.004875, 0.0038750000000000004, 0, 0.0038750000000000004},
         {18.75, 27500, -21250, -0.17500000000000002, -37500},
         {0, 0, -42.5, 0, 0}},
        {-kInf, -4125, -kInf, 1.565625, 74.375, 0.00070625000000000006, 1843.75, -kInf},
        {kInf, -1500, kInf, kInf, kInf, 0.00070625000000000006, kInf, kInf});
    lp.obj_offset = -1.25;
    MipSolver solver;
    solver.setVerbose(false);
    solver.setNumThreads(1);
    solver.setCutsEnabled(false);
    solver.setNodeLimit(300);
    solver.setTimeLimit(60.0);
    solver.load(lp);
    const auto result = solver.solve();
    CHECK(result.status == Status::NodeLimit);
    CHECK(result.nodes <= 300);
}
