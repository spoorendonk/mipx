// LP validity audit for the dual simplex (#237).
//
// Every model is built around a known answer, so each result is checked
// without trusting the solver:
//
//   - Optimal models are built from a KKT point: a primal point x*, row
//     multipliers y and reduced costs d with the signs that make x* optimal,
//     and the objective c = A^T y + d. The optimum is c^T x* plus the offset.
//     The solver's own x and y are then checked as a certificate: primal
//     feasibility, dual feasibility of y (with d recomputed here as
//     c - A^T y) and a zero duality gap, term by term (complementary
//     slackness).
//   - Infeasible models add to a feasible one the row g^T x >= beta + delta,
//     where g is a positive combination of rows whose sides bound g^T x by
//     beta. The Farkas ray the solver returns is checked against the
//     LpSolver::getDualRay() contract.
//   - Unbounded models open a feasible one along a ray r (every row and
//     bound that r moves towards is made infinite) and tilt c so c^T r < 0.
//     The primal ray the solver returns is checked against the
//     LpSolver::getPrimalRay() contract (#238), as is every Unbounded the
//     warm rounds produce.
//
// Shapes: equality, ranged, one-sided and free rows; free, fixed, boxed and
// half-bounded columns; degenerate points (zero multipliers on active rows
// and bounds, more active rows than columns); row and column scalings that
// spread the coefficients over 1e-9..1e9; minimize and maximize. Each optimal
// model is also re-solved warm after bound changes, as branch-and-bound does,
// and compared with a cold solve of the changed model.
//
// Multipliers follow the minimization convention after the sense is undone:
// for min, y_i >= 0 where row i sits at its lower side and y_i <= 0 at its
// upper; d_j likewise for column bounds. getDualValues() and
// getReducedCosts() negate for maximize, so the same test applies to the
// objective -c of the equivalent minimization.

#include "mipx/barrier.h"
#include "mipx/dual_simplex.h"
#include "mipx/mip_solver.h"
#include "mipx/mip_stats.h"
#include "mipx/pdlp.h"
#include "plain_dual_options.h"
#include "validity_rng.hpp"

#include <algorithm>
#include <catch2/catch_test_macros.hpp>
#include <cmath>
#include <cstdint>
#include <random>
#include <sstream>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

using namespace mipx;

namespace {

// Relative tolerances of the certificate checks. The dual simplex works to
// 1e-7 in its scaled space; these allow an order of magnitude on top for the
// unscaling back to the model as given.
constexpr long double kPrimalRel = 1e-6L;
constexpr long double kDualRel = 1e-6L;
constexpr long double kObjRel = 1e-6L;
// Warm rounds cut bounds at arbitrary points, so their optima often sit on
// rows of mixed scale exactly at a bound; the scaled 1e-7 maps to a little
// more than 1e-6 relative there (seen up to 2e-6).
constexpr long double kWarmRel = 1e-5L;
// How far two optima that both hold to kWarmRel may differ (seen up to
// 2.5e-5 relative); a larger gap fails whatever the certificates say.
constexpr Real kWarmObjRel = 1e-4;

enum class Shape : std::uint8_t { Optimal, Infeasible, Unbounded };

struct Generated {
    LpProblem lp;
    Shape shape = Shape::Optimal;
    Real optimum = 0.0;  // in the model's own sense, offset included
};

class Rng {
public:
    explicit Rng(std::uint32_t seed) : gen_(seed) {}
    Real uniform(Real lo, Real hi) { return test::validityReal(gen_, lo, hi); }
    int pick(int lo, int hi) { return test::validityInt(gen_, lo, hi); }
    bool coin(Real p) { return uniform(0.0, 1.0) < p; }
    // A value with a few significant digits, so sums stay exact-ish.
    Real value(Real lo, Real hi) { return std::round(uniform(lo, hi) * 8.0) / 8.0; }

private:
    std::mt19937 gen_;
};

// Column shapes and where x*_j sits in them.
enum class ColKind : std::uint8_t { Boxed, Fixed, Free, LowerOnly, UpperOnly };
// Row shapes.
enum class RowKind : std::uint8_t { Equality, Lower, Upper, Ranged, Free };

struct Options {
    bool scaled = false;      // spread coefficients over 1e-9..1e9
    bool degenerate = false;  // many active rows and zero multipliers
    bool maximize = false;
};

// Build an LP with known optimum c^T x* (min convention) from a KKT point.
Generated generateOptimal(Rng& rng, const Options& opt) {
    const int n = rng.pick(2, 7);
    const int m = rng.pick(1, opt.degenerate ? 9 : 6);

    std::vector<Real> x(n), cl(n), cu(n), d(n, 0.0);
    for (int j = 0; j < n; ++j) {
        const auto kind = static_cast<ColKind>(rng.pick(0, 4));
        x[j] = rng.value(-4.0, 4.0);
        const Real w = rng.value(0.5, 5.0);
        switch (kind) {
            case ColKind::Boxed: {
                const int at = rng.pick(0, 2);  // 0 lower, 1 upper, 2 interior
                cl[j] = at == 0 ? x[j] : x[j] - w;
                cu[j] = at == 1 ? x[j] : x[j] + w;
                if (at == 0) {
                    d[j] = rng.coin(opt.degenerate ? 0.5 : 0.2) ? 0.0 : rng.value(0.125, 3.0);
                } else if (at == 1) {
                    d[j] = rng.coin(opt.degenerate ? 0.5 : 0.2) ? 0.0 : -rng.value(0.125, 3.0);
                }
                break;
            }
            case ColKind::Fixed:
                cl[j] = cu[j] = x[j];
                d[j] = rng.value(-3.0, 3.0);
                break;
            case ColKind::Free:
                cl[j] = -kInf;
                cu[j] = kInf;
                break;
            case ColKind::LowerOnly:
                cu[j] = kInf;
                if (rng.coin(0.6)) {
                    cl[j] = x[j];
                    d[j] = rng.coin(opt.degenerate ? 0.5 : 0.2) ? 0.0 : rng.value(0.125, 3.0);
                } else {
                    cl[j] = x[j] - w;
                }
                break;
            case ColKind::UpperOnly:
                cl[j] = -kInf;
                if (rng.coin(0.6)) {
                    cu[j] = x[j];
                    d[j] = rng.coin(opt.degenerate ? 0.5 : 0.2) ? 0.0 : -rng.value(0.125, 3.0);
                } else {
                    cu[j] = x[j] + w;
                }
                break;
        }
    }

    std::vector<std::vector<Real>> a(m, std::vector<Real>(n, 0.0));
    std::vector<Real> rl(m), ru(m), y(m, 0.0);
    for (int i = 0; i < m; ++i) {
        bool any = false;
        for (int j = 0; j < n; ++j) {
            if (rng.coin(0.6)) {
                a[i][j] = rng.value(-5.0, 5.0);
                any = any || a[i][j] != 0.0;
            }
        }
        if (!any) {
            a[i][rng.pick(0, n - 1)] = 1.0;
        }
        Real act = 0.0;
        for (int j = 0; j < n; ++j) {
            act += a[i][j] * x[j];
        }
        const auto kind = static_cast<RowKind>(rng.pick(0, 4));
        const Real slack = rng.value(0.5, 4.0);
        const bool active = rng.coin(opt.degenerate ? 0.85 : 0.6);
        const Real zero_y = opt.degenerate ? 0.5 : 0.15;
        switch (kind) {
            case RowKind::Equality:
                rl[i] = ru[i] = act;
                y[i] = rng.value(-3.0, 3.0);
                break;
            case RowKind::Lower:
                rl[i] = active ? act : act - slack;
                ru[i] = kInf;
                if (active && !rng.coin(zero_y)) {
                    y[i] = rng.value(0.125, 3.0);
                }
                break;
            case RowKind::Upper:
                rl[i] = -kInf;
                ru[i] = active ? act : act + slack;
                if (active && !rng.coin(zero_y)) {
                    y[i] = -rng.value(0.125, 3.0);
                }
                break;
            case RowKind::Ranged: {
                const int at = active ? rng.pick(0, 1) : 2;
                rl[i] = at == 0 ? act : act - slack;
                ru[i] = at == 1 ? act : act + slack;
                if (at < 2 && !rng.coin(zero_y)) {
                    y[i] = (at == 0 ? 1.0 : -1.0) * rng.value(0.125, 3.0);
                }
                break;
            }
            case RowKind::Free:
                rl[i] = -kInf;
                ru[i] = kInf;
                break;
        }
    }

    // c = A^T y + d, so x* with (y, d) satisfies the KKT conditions.
    std::vector<Real> c(d);
    for (int i = 0; i < m; ++i) {
        for (int j = 0; j < n; ++j) {
            c[j] += a[i][j] * y[i];
        }
    }

    // Optional scaling: A' = R A S, x' = S^{-1} x, c' = S c, rows times R.
    std::vector<Real> rs(m, 1.0), cs(n, 1.0);
    if (opt.scaled) {
        for (auto& v : rs) {
            v = std::pow(10.0, rng.pick(-4, 4));
        }
        for (auto& v : cs) {
            v = std::pow(10.0, rng.pick(-4, 4));
        }
    }

    Generated g;
    LpProblem& lp = g.lp;
    lp.name = "lp_validity";
    lp.num_cols = n;
    lp.num_rows = m;
    lp.obj_offset = rng.value(-10.0, 10.0);
    lp.col_type.assign(n, VarType::Continuous);
    lp.obj.resize(n);
    lp.col_lower.resize(n);
    lp.col_upper.resize(n);
    Real opt_min = 0.0;
    for (int j = 0; j < n; ++j) {
        lp.obj[j] = c[j] * cs[j];
        lp.col_lower[j] = cl[j] == -kInf ? -kInf : cl[j] / cs[j];
        lp.col_upper[j] = cu[j] == kInf ? kInf : cu[j] / cs[j];
        opt_min += c[j] * x[j];
    }
    std::vector<Triplet> entries;
    lp.row_lower.resize(m);
    lp.row_upper.resize(m);
    for (int i = 0; i < m; ++i) {
        for (int j = 0; j < n; ++j) {
            if (a[i][j] != 0.0) {
                entries.push_back({i, j, a[i][j] * rs[i] * cs[j]});
            }
        }
        lp.row_lower[i] = rl[i] == -kInf ? -kInf : rl[i] * rs[i];
        lp.row_upper[i] = ru[i] == kInf ? kInf : ru[i] * rs[i];
    }
    lp.matrix = SparseMatrix(m, n, std::move(entries));
    if (opt.maximize) {
        lp.sense = Sense::Maximize;
        for (auto& v : lp.obj) {
            v = -v;
        }
        g.optimum = -opt_min + lp.obj_offset;
    } else {
        g.optimum = opt_min + lp.obj_offset;
    }
    return g;
}

std::vector<std::vector<Real>> denseRows(const LpProblem& lp) {
    std::vector<std::vector<Real>> a(lp.num_rows, std::vector<Real>(lp.num_cols, 0.0));
    for (Index i = 0; i < lp.num_rows; ++i) {
        const auto rv = lp.matrix.row(i);
        for (Index k = 0; k < rv.size(); ++k) {
            a[i][rv.indices[k]] += rv.values[k];
        }
    }
    return a;
}

void setRows(LpProblem& lp, const std::vector<std::vector<Real>>& a) {
    std::vector<Triplet> entries;
    for (Index i = 0; i < static_cast<Index>(a.size()); ++i) {
        for (Index j = 0; j < lp.num_cols; ++j) {
            if (a[i][j] != 0.0) {
                entries.push_back({i, j, a[i][j]});
            }
        }
    }
    lp.num_rows = static_cast<Index>(a.size());
    lp.matrix = SparseMatrix(lp.num_rows, lp.num_cols, std::move(entries));
}

// Add g^T x >= beta + delta, where g = sum_i w_i sigma_i a_i over rows with the
// side sigma_i finite, so every point meeting the rows has g^T x <= beta.
Generated generateInfeasible(Rng& rng, const Options& opt) {
    Generated g = generateOptimal(rng, opt);
    LpProblem& lp = g.lp;
    auto a = denseRows(lp);
    std::vector<Real> gv(lp.num_cols, 0.0);
    long double beta = 0.0L;
    long double scale = 0.0L;
    bool used = false;
    for (Index i = 0; i < lp.num_rows; ++i) {
        const bool up = lp.row_upper[i] != kInf;
        const bool lo = lp.row_lower[i] != -kInf;
        if ((!up && !lo) || !rng.coin(0.7)) {
            continue;
        }
        const Real sigma = up && (!lo || rng.coin(0.5)) ? 1.0 : -1.0;
        const Real side = sigma > 0.0 ? lp.row_upper[i] : lp.row_lower[i];
        // Weight by the row's size, so scaled rows contribute evenly.
        Real rmax = 0.0;
        for (Real v : a[i]) {
            rmax = std::max(rmax, std::abs(v));
        }
        const Real w = rng.value(0.5, 3.0) / rmax;
        for (Index j = 0; j < lp.num_cols; ++j) {
            gv[j] += w * sigma * a[i][j];
        }
        beta += static_cast<long double>(w) * sigma * side;
        scale = std::max(scale, std::abs(static_cast<long double>(w) * side));
        used = true;
    }
    if (!used) {
        // No row qualified: contradict a column bound instead.
        Index j = 0;
        while (j < lp.num_cols && lp.col_upper[j] == kInf && lp.col_lower[j] == -kInf) {
            ++j;
        }
        if (j == lp.num_cols) {
            j = 0;
            lp.col_upper[0] = lp.col_lower[0] = 0.0;
        }
        std::fill(gv.begin(), gv.end(), 0.0);
        if (lp.col_upper[j] != kInf) {
            gv[j] = 1.0;
            beta = lp.col_upper[j];
        } else {
            gv[j] = -1.0;
            beta = -lp.col_lower[j];
        }
        scale = std::abs(beta);
    }
    a.push_back(gv);
    setRows(lp, a);
    const long double delta = 1.0L + 0.1L * scale;
    lp.row_lower.push_back(static_cast<Real>(beta + delta));
    lp.row_upper.push_back(kInf);
    g.shape = Shape::Infeasible;
    return g;
}

// Open the optimal model along a ray r and tilt the objective along -r.
Generated generateUnbounded(Rng& rng, const Options& opt) {
    Generated g = generateOptimal(rng, opt);
    LpProblem& lp = g.lp;
    const Index n = lp.num_cols;
    std::vector<Real> r(n, 0.0);
    const int support = rng.pick(1, std::min<int>(3, n));
    for (int k = 0; k < support; ++k) {
        const Index j = rng.pick(0, n - 1);
        const Real magnitude = rng.value(0.25, 2.0);
        r[j] = rng.coin(0.5) ? magnitude : -magnitude;
        if (lp.col_lower[j] == lp.col_upper[j]) {
            lp.col_lower[j] = -kInf;  // a fixed column cannot move; free it
            lp.col_upper[j] = kInf;
        }
        if (r[j] > 0.0) {
            lp.col_upper[j] = kInf;
        } else {
            lp.col_lower[j] = -kInf;
        }
    }
    const auto a = denseRows(lp);
    for (Index i = 0; i < lp.num_rows; ++i) {
        long double ar = 0.0L;
        for (Index j = 0; j < n; ++j) {
            ar += static_cast<long double>(a[i][j]) * r[j];
        }
        if (ar > 0.0L) {
            lp.row_upper[i] = kInf;
        } else if (ar < 0.0L) {
            lp.row_lower[i] = -kInf;
        }
    }
    // Minimization terms: c_min = obj (min) or -obj (max). Make c_min^T r < 0.
    const Real s = lp.sense == Sense::Maximize ? -1.0 : 1.0;
    long double cr = 0.0L;
    long double rr = 0.0L;
    for (Index j = 0; j < n; ++j) {
        cr += static_cast<long double>(s * lp.obj[j]) * r[j];
        rr += static_cast<long double>(r[j]) * r[j];
    }
    const long double t = (cr + 1.0L + 0.5L * std::abs(cr)) / rr;
    for (Index j = 0; j < n; ++j) {
        lp.obj[j] -= static_cast<Real>(s * t * r[j]);
    }
    g.shape = Shape::Unbounded;
    return g;
}

// ---------------------------------------------------------------------------
// Certificate checks, all in long double against the model as given.
// ---------------------------------------------------------------------------

std::string describe(const LpProblem& lp) {
    std::ostringstream os;
    os.precision(17);
    os << (lp.sense == Sense::Maximize ? "max" : "min") << " offset " << lp.obj_offset << "\n  c:";
    for (Real v : lp.obj) {
        os << ' ' << v;
    }
    os << "\n  cols:";
    for (Index j = 0; j < lp.num_cols; ++j) {
        os << " [" << lp.col_lower[j] << ", " << lp.col_upper[j] << "]";
    }
    for (Index i = 0; i < lp.num_rows; ++i) {
        os << "\n  " << lp.row_lower[i] << " <=";
        const auto rv = lp.matrix.row(i);
        for (Index k = 0; k < rv.size(); ++k) {
            os << ' ' << rv.values[k] << "*x" << rv.indices[k];
        }
        os << " <= " << lp.row_upper[i];
    }
    return os.str();
}

// Returns an empty string when (x, y) proves `reported` optimal for lp.
std::string checkOptimal(const LpProblem& lp, const std::vector<Real>& x,
                         const std::vector<Real>& y, Real reported,
                         long double primal_rel = kPrimalRel) {
    std::ostringstream err;
    err.precision(17);
    if (static_cast<Index>(x.size()) != lp.num_cols ||
        static_cast<Index>(y.size()) != lp.num_rows) {
        return "solution vectors have the wrong size";
    }
    const long double s = lp.sense == Sense::Maximize ? -1.0L : 1.0L;

    // Objective as reported equals c^T x + offset.
    long double cx = lp.obj_offset;
    long double cx_mag = std::abs(static_cast<long double>(lp.obj_offset));
    for (Index j = 0; j < lp.num_cols; ++j) {
        cx += static_cast<long double>(lp.obj[j]) * x[j];
        cx_mag += std::abs(static_cast<long double>(lp.obj[j]) * x[j]);
    }
    if (std::abs(cx - reported) > kObjRel * std::max(1.0L, cx_mag)) {
        err << "objective " << reported << " != c^T x + offset " << static_cast<double>(cx) << "; ";
    }

    // Primal feasibility, relative to the row's magnitude.
    std::vector<long double> act(lp.num_rows, 0.0L);
    std::vector<long double> act_mag(lp.num_rows, 0.0L);
    for (Index i = 0; i < lp.num_rows; ++i) {
        const auto rv = lp.matrix.row(i);
        for (Index k = 0; k < rv.size(); ++k) {
            const long double t = static_cast<long double>(rv.values[k]) * x[rv.indices[k]];
            act[i] += t;
            act_mag[i] = std::max(act_mag[i], std::abs(t));
        }
    }
    auto finiteMag = [](Real v) {
        return std::isfinite(v) ? std::abs(static_cast<long double>(v)) : 0.0L;
    };
    std::vector<long double> row_tol(lp.num_rows);
    for (Index i = 0; i < lp.num_rows; ++i) {
        row_tol[i] = primal_rel * std::max({1.0L, act_mag[i], finiteMag(lp.row_lower[i]),
                                            finiteMag(lp.row_upper[i])});
        if (act[i] < lp.row_lower[i] - row_tol[i] || act[i] > lp.row_upper[i] + row_tol[i]) {
            err << "row " << i << " activity " << static_cast<double>(act[i]) << " outside ["
                << lp.row_lower[i] << ", " << lp.row_upper[i] << "]; ";
        }
    }
    // A bound may be missed by as much as moves no row by more than its own
    // tolerance: the dual simplex holds bounds to 1e-7 in its scaled space,
    // where a column of tiny coefficients is stretched (#236 policy). On such
    // a column that is far more than 1e-6 in the model's units.
    std::vector<long double> col_tol(lp.num_cols);
    for (Index j = 0; j < lp.num_cols; ++j) {
        col_tol[j] = primal_rel * std::max({1.0L, finiteMag(lp.col_lower[j]),
                                            finiteMag(lp.col_upper[j]), finiteMag(x[j])});
    }
    // The widened tolerance below excuses a bound miss only. A column off
    // its bound on the feasible side still breaks complementarity at this.
    const std::vector<long double> col_tol_strict = col_tol;
    {
        std::vector<long double> reach(lp.num_cols, kInf);
        for (Index i = 0; i < lp.num_rows; ++i) {
            const auto rv = lp.matrix.row(i);
            for (Index k = 0; k < rv.size(); ++k) {
                if (rv.values[k] != 0.0) {
                    auto& r = reach[rv.indices[k]];
                    r = std::min(r, row_tol[i] / std::abs(static_cast<long double>(rv.values[k])));
                }
            }
        }
        for (Index j = 0; j < lp.num_cols; ++j) {
            if (std::isfinite(reach[j])) {
                col_tol[j] = std::max(col_tol[j], reach[j]);
            }
        }
    }
    for (Index j = 0; j < lp.num_cols; ++j) {
        if (x[j] < lp.col_lower[j] - col_tol[j] || x[j] > lp.col_upper[j] + col_tol[j]) {
            err << "x" << j << " = " << x[j] << " outside [" << lp.col_lower[j] << ", "
                << lp.col_upper[j] << "]; ";
        }
    }

    // Reduced costs in minimization terms: d = s*c - A^T (s*y), since y is
    // reported in the model's own sense.
    std::vector<long double> d(lp.num_cols);
    std::vector<long double> d_mag(lp.num_cols);
    for (Index j = 0; j < lp.num_cols; ++j) {
        d[j] = s * lp.obj[j];
        d_mag[j] = std::abs(d[j]);
    }
    for (Index i = 0; i < lp.num_rows; ++i) {
        const long double yi = s * y[i];
        const auto rv = lp.matrix.row(i);
        for (Index k = 0; k < rv.size(); ++k) {
            const long double t = static_cast<long double>(rv.values[k]) * yi;
            d[rv.indices[k]] -= t;
            d_mag[rv.indices[k]] = std::max(d_mag[rv.indices[k]], std::abs(t));
        }
    }

    // Dual feasibility (each multiplier's sign is allowed by the side or
    // bound it prices) and the duality gap, term by term: for a feasible pair
    // each term is >= 0 and their sum is c^T x minus the dual objective, so
    // each must vanish (complementary slackness).
    //
    // A multiplier's sign is checked by its weight in the dual, |y_i| times
    // the row's largest coefficient: the dual simplex holds it to tolerance
    // in row-equilibrated units, so on a row of 1e-7 coefficients a wrong-
    // signed y_i of 1e-6 weighs nothing.
    long double dual_scale = 1.0L;
    for (Index j = 0; j < lp.num_cols; ++j) {
        dual_scale = std::max(dual_scale, d_mag[j]);
    }
    for (Index i = 0; i < lp.num_rows; ++i) {
        const long double yi = s * y[i];
        if (yi == 0.0L) {
            continue;
        }
        const Real side = yi > 0.0L ? lp.row_lower[i] : lp.row_upper[i];
        if (!std::isfinite(side)) {
            long double row_max = 0.0L;
            const auto rv = lp.matrix.row(i);
            for (Index k = 0; k < rv.size(); ++k) {
                row_max = std::max(row_max, std::abs(static_cast<long double>(rv.values[k])));
            }
            if (std::abs(yi) * row_max > kDualRel * dual_scale) {
                err << "y" << i << " = " << y[i] << " needs a finite "
                    << (yi > 0.0L ? "lower" : "upper") << " side; ";
            }
            continue;
        }
        const long double term = yi * (act[i] - side);  // >= 0 when complementary
        const long double tol =
            std::abs(yi) * row_tol[i] * 10.0L + kObjRel * std::max(1.0L, std::abs(yi * side));
        if (std::abs(term) > tol) {
            err << "row " << i << " complementarity y=" << y[i] << " slack "
                << static_cast<double>(act[i] - side) << "; ";
        }
    }
    for (Index j = 0; j < lp.num_cols; ++j) {
        const long double tol_d = kDualRel * std::max(1.0L, d_mag[j]);
        if (d[j] > tol_d && lp.col_lower[j] == -kInf) {
            err << "d" << j << " = " << static_cast<double>(d[j])
                << " > 0 with no lower bound (dual infeasible); ";
            continue;
        }
        if (d[j] < -tol_d && lp.col_upper[j] == kInf) {
            err << "d" << j << " = " << static_cast<double>(d[j])
                << " < 0 with no upper bound (dual infeasible); ";
            continue;
        }
        if (std::abs(d[j]) <= tol_d) {
            continue;
        }
        const Real bound = d[j] > 0.0L ? lp.col_lower[j] : lp.col_upper[j];
        // > 0: off the bound on the feasible side; < 0: past the bound.
        const long double term = d[j] * (x[j] - bound);
        const long double off = term > 0.0L ? col_tol_strict[j] : col_tol[j];
        const long double tol =
            std::abs(d[j]) * off * 10.0L + kObjRel * std::max(1.0L, std::abs(d[j] * bound));
        if (std::abs(term) > tol) {
            err << "x" << j << " complementarity d=" << static_cast<double>(d[j]) << " gap "
                << static_cast<double>(x[j] - bound) << "; ";
        }
    }
    return err.str();
}

// Returns an empty string when y satisfies the LpSolver::getDualRay() contract.
//
// d = A^T y is accumulated in long double, and an entry meeting a finite
// bound always counts at its value. An entry meeting an infinite bound counts
// as zero when it is below the pivot tolerance of the ray's size in
// row-equilibrated units, max_i |y_i| * max_k |a_ik|: that is an entry the
// ratio test skipped (or one within a capped repair step), as the contract
// allows. Measuring it against max |y| alone would read rows of very
// different scales wrongly.
//
// With `marginal`, a ray whose alpha falls short of beta within tolerance is
// accepted: it proves the model infeasible up to tolerance, which is all a
// model built without a known status (the warm-start rounds) can promise.
std::string checkFarkas(const LpProblem& lp, const std::vector<Real>& y, bool marginal = false) {
    if (static_cast<Index>(y.size()) != lp.num_rows) {
        return "dual ray has size " + std::to_string(y.size());
    }
    long double size = 0.0L;
    long double beta = 0.0L;
    long double mag = 0.0L;
    std::vector<long double> d(lp.num_cols, 0.0L);
    for (Index i = 0; i < lp.num_rows; ++i) {
        const long double yi = y[i];
        if (yi > 0.0L) {
            if (lp.row_upper[i] == kInf) {
                return "y" + std::to_string(i) + " > 0 on a row with no upper side";
            }
            beta += yi * lp.row_upper[i];
            mag += std::abs(yi * lp.row_upper[i]);
        } else if (yi < 0.0L) {
            if (lp.row_lower[i] == -kInf) {
                return "y" + std::to_string(i) + " < 0 on a row with no lower side";
            }
            beta += yi * lp.row_lower[i];
            mag += std::abs(yi * lp.row_lower[i]);
        }
        const auto rv = lp.matrix.row(i);
        for (Index k = 0; k < rv.size(); ++k) {
            const long double t = static_cast<long double>(rv.values[k]) * yi;
            d[rv.indices[k]] += t;
            size = std::max(size, std::abs(t));
        }
    }
    if (std::all_of(y.begin(), y.end(), [](Real v) { return v == 0.0; })) {
        return "dual ray is zero";
    }
    long double alpha = 0.0L;
    for (Index j = 0; j < lp.num_cols; ++j) {
        if (d[j] == 0.0L) {
            continue;
        }
        const Real bound = d[j] > 0.0L ? lp.col_lower[j] : lp.col_upper[j];
        if (std::isfinite(bound)) {
            alpha += d[j] * bound;
            mag += std::abs(d[j] * bound);
        } else if (std::abs(d[j]) > 1e-7L * size) {
            std::ostringstream os;
            os << "d" << j << " = " << static_cast<double>(d[j]) << " meets an infinite bound";
            return os.str();
        }
    }
    const long double margin =
        marginal ? -kPrimalRel * std::max(1.0L, mag) : 1e-9L * std::max(size, mag);
    if (alpha - beta <= margin) {
        std::ostringstream os;
        os << "alpha " << static_cast<double>(alpha) << " does not exceed beta "
           << static_cast<double>(beta);
        return os.str();
    }
    return {};
}

// Returns an empty string when r satisfies the LpSolver::getPrimalRay()
// contract.
//
// q = A r is accumulated in long double. The column signs must hold exactly.
// A row entry meeting a finite side counts as zero when it is below the
// pivot tolerance of the ray's size in the row's units, max_j |a_ij| * |r|:
// round-off in the ray's small entries, as the contract allows. Measuring it
// against the row's own terms max_j |a_ij r_j| would not do: an entry of
// 1e-12 against |r| = 3e-3, alone in its row, is still round-off. c^T r must
// be negative (in minimization terms) by more than round-off of its terms.
std::string checkPrimalRay(const LpProblem& lp, const std::vector<Real>& r) {
    if (static_cast<Index>(r.size()) != lp.num_cols) {
        return "primal ray has size " + std::to_string(r.size());
    }
    if (std::all_of(r.begin(), r.end(), [](Real v) { return v == 0.0; })) {
        return "primal ray is zero";
    }
    long double rmax = 0.0L;
    for (Real v : r) {
        rmax = std::max(rmax, std::abs(static_cast<long double>(v)));
    }
    const long double s = lp.sense == Sense::Maximize ? -1.0L : 1.0L;
    long double cr = 0.0L;
    long double cmag = 0.0L;
    for (Index j = 0; j < lp.num_cols; ++j) {
        if ((r[j] > 0.0 && lp.col_upper[j] != kInf) || (r[j] < 0.0 && lp.col_lower[j] != -kInf)) {
            std::ostringstream os;
            os << "r" << j << " = " << r[j] << " moves towards a finite bound";
            return os.str();
        }
        const long double t = s * static_cast<long double>(lp.obj[j]) * r[j];
        cr += t;
        cmag += std::abs(t);
    }
    if (cr >= -1e-9L * cmag) {
        std::ostringstream os;
        os << "c^T r = " << static_cast<double>(cr) << " (minimization terms) is not negative";
        return os.str();
    }
    for (Index i = 0; i < lp.num_rows; ++i) {
        long double q = 0.0L;
        long double amax = 0.0L;
        const auto rv = lp.matrix.row(i);
        for (Index k = 0; k < rv.size(); ++k) {
            q += static_cast<long double>(rv.values[k]) * r[rv.indices[k]];
            amax = std::max(amax, std::abs(static_cast<long double>(rv.values[k])));
        }
        const bool blocked =
            (q > 0.0L && lp.row_upper[i] != kInf) || (q < 0.0L && lp.row_lower[i] != -kInf);
        if (blocked && std::abs(q) > 1e-7L * amax * rmax) {
            std::ostringstream os;
            os << "(A r)" << i << " = " << static_cast<double>(q) << " meets a finite side";
            return os.str();
        }
    }
    return {};
}

const char* statusName(Status s) {
    switch (s) {
        case Status::Optimal:
            return "Optimal";
        case Status::Infeasible:
            return "Infeasible";
        case Status::Unbounded:
            return "Unbounded";
        case Status::IterLimit:
            return "IterLimit";
        case Status::TimeLimit:
            return "TimeLimit";
        case Status::NodeLimit:
            return "NodeLimit";
        case Status::Error:
            return "Error";
        case Status::ObjectiveCutoff:
            return "ObjectiveCutoff";
    }
    return "?";
}

struct Audit {
    int models = 0;
    // Warm rounds where the two solves differ only within tolerance: one
    // proved the model infeasible up to tolerance and the other returned a
    // point, or both optima hold to tolerance at different objectives.
    int tolerance_calls = 0;
    std::vector<std::string> failures;

    void fail(const std::string& what, const LpProblem& lp) {
        if (failures.size() < 8) {
            failures.push_back(what + "\n" + describe(lp));
        } else {
            failures.emplace_back(what);
        }
    }
};

// Solve with the solver as branch-and-bound uses it and check the verdict.
// Returns the status, so a caller can go on to warm starts.
Status checkSolve(DualSimplexSolver& solver, const Generated& g, const std::string& tag,
                  Audit& audit, bool check_known_optimum = true) {
    const LpResult res = solver.solve();
    const LpProblem& lp = g.lp;
    const auto want = g.shape == Shape::Optimal      ? Status::Optimal
                      : g.shape == Shape::Infeasible ? Status::Infeasible
                                                     : Status::Unbounded;
    if (res.status == Status::Unbounded) {
        const std::string err = checkPrimalRay(lp, solver.getPrimalRay());
        if (!err.empty()) {
            std::ostringstream os;
            os.precision(17);
            os << tag << ": primal ray: " << err << "\n  r:";
            for (Real v : solver.getPrimalRay()) {
                os << ' ' << v;
            }
            audit.fail(os.str(), lp);
        }
    } else if (!solver.getPrimalRay().empty()) {
        audit.fail(tag + ": primal ray after status " + statusName(res.status), lp);
    }
    if (res.status != want) {
        audit.fail(tag + ": status " + statusName(res.status) + ", expected " + statusName(want),
                   lp);
        return res.status;
    }
    if (want == Status::Optimal) {
        const std::string err =
            checkOptimal(lp, solver.getPrimalValues(), solver.getDualValues(), res.objective);
        if (!err.empty()) {
            audit.fail(tag + ": optimal certificate: " + err, lp);
        }
        if (std::abs(res.objective - solver.getObjective()) >
            kObjRel * std::max(1.0, std::abs(res.objective))) {
            audit.fail(tag + ": LpResult.objective differs from getObjective()", lp);
        }
        if (check_known_optimum &&
            std::abs(res.objective - g.optimum) > kObjRel * std::max(1.0, std::abs(g.optimum))) {
            std::ostringstream os;
            os.precision(17);
            os << tag << ": objective " << res.objective << ", known optimum " << g.optimum;
            audit.fail(os.str(), lp);
        }
    } else if (want == Status::Infeasible) {
        const std::string err = checkFarkas(lp, solver.getDualRay());
        if (!err.empty()) {
            audit.fail(tag + ": Farkas ray: " + err, lp);
        }
    }
    return res.status;
}

void report(const Audit& audit) {
    INFO("models " << audit.models << ", tolerance calls " << audit.tolerance_calls << ", failures "
                   << audit.failures.size());
    for (const auto& f : audit.failures) {
        UNSCOPED_INFO(f);
    }
    CHECK(audit.failures.empty());
}

Options optionsFor(int variant) {
    return Options{.scaled = (variant & 1) != 0,
                   .degenerate = (variant & 2) != 0,
                   .maximize = (variant & 4) != 0};
}

std::string tagFor(const char* kind, std::uint32_t seed, int variant) {
    const Options o = optionsFor(variant);
    std::ostringstream os;
    os << kind << " seed " << seed << (o.scaled ? " scaled" : "")
       << (o.degenerate ? " degenerate" : "") << (o.maximize ? " max" : " min");
    return os.str();
}

// 8 variants per seed. Sweeps of 60000 seeds (1.9M models) were run while
// fixing #237; this many keeps the suite inside its time budget.
constexpr std::uint32_t kSeeds = 300;

// One model through rounds of branching-style bound changes, re-solved warm
// each round and compared with a cold solve of the changed model.
void auditWarm(std::uint32_t seed, int variant, Audit& audit) {
    Rng rng(300000U + seed * 8U + static_cast<std::uint32_t>(variant));
    Generated g = generateOptimal(rng, optionsFor(variant));
    DualSimplexSolver warm;
    warm.setVerbose(false);
    warm.load(g.lp);
    const std::string tag = tagFor("warm", seed, variant);
    ++audit.models;
    if (checkSolve(warm, g, tag, audit) != Status::Optimal) {
        return;
    }
    for (int round = 0; round < 3; ++round) {
        const auto x = warm.getPrimalValues();
        const int changes = rng.pick(1, 2);
        for (int k = 0; k < changes; ++k) {
            const Index j = rng.pick(0, g.lp.num_cols - 1);
            Real lo = g.lp.col_lower[j];
            Real hi = g.lp.col_upper[j];
            const Real step = std::max(1e-3, 0.25 * std::abs(x[j])) * rng.value(0.5, 2.0);
            switch (rng.pick(0, 3)) {
                case 0:  // down branch: cut x_j off from above
                    hi = x[j] - step;
                    break;
                case 1:  // up branch
                    lo = x[j] + step;
                    break;
                case 2:  // fix at the current value
                    lo = hi = x[j];
                    break;
                default:  // relax back to free
                    lo = -kInf;
                    hi = kInf;
                    break;
            }
            if (lo > hi) {
                std::swap(lo, hi);  // keep the box nonempty
            }
            g.lp.col_lower[j] = lo;
            g.lp.col_upper[j] = hi;
            warm.setColBounds(j, lo, hi);
        }
        DualSimplexSolver cold;
        cold.setVerbose(false);
        cold.load(g.lp);
        const LpResult cr = cold.solve();
        const LpResult wr = warm.solve();
        const std::string rtag = tag + " round " + std::to_string(round);
        // Neither solve's Unbounded is known to be right here: check each ray.
        for (const auto* sv : {&warm, &cold}) {
            const char* who = sv == &warm ? " warm" : " cold";
            if (sv->getStatus() == Status::Unbounded) {
                const std::string err = checkPrimalRay(g.lp, sv->getPrimalRay());
                if (!err.empty()) {
                    audit.fail(rtag + who + " primal ray: " + err, g.lp);
                    return;
                }
            } else if (!sv->getPrimalRay().empty()) {
                audit.fail(rtag + who + " primal ray after status " + statusName(sv->getStatus()),
                           g.lp);
                return;
            }
        }
        // Bounds cut at arbitrary points leave models that are feasible, or
        // infeasible, only to within the solver's scaled tolerance. A ray
        // valid up to tolerance on one side and a point valid to tolerance
        // on the other make a tolerance call rather than a wrong answer;
        // the point must still hold, or a wrong Optimal would pass (#250).
        const bool split = (cr.status == Status::Optimal && wr.status == Status::Infeasible) ||
                           (cr.status == Status::Infeasible && wr.status == Status::Optimal);
        if (split) {
            const bool warm_inf = wr.status == Status::Infeasible;
            const auto& inf = warm_inf ? warm : cold;
            const auto& opt = warm_inf ? cold : warm;
            if (checkFarkas(g.lp, inf.getDualRay(), true).empty()) {
                const std::string err = checkOptimal(
                    g.lp, opt.getPrimalValues(), opt.getDualValues(), opt.getObjective(), kWarmRel);
                if (!err.empty()) {
                    audit.fail(rtag + (warm_inf ? ": cold" : ": warm") +
                                   " optimal certificate against the other's Farkas ray: " + err,
                               g.lp);
                    return;
                }
                ++audit.tolerance_calls;
                continue;
            }
        }
        if (cr.status != wr.status) {
            std::ostringstream os;
            os.precision(17);
            os << rtag << ": warm " << statusName(wr.status) << ", cold " << statusName(cr.status);
            for (const auto* sv : {&warm, &cold}) {
                if (sv->getStatus() == Status::Optimal) {
                    os << "\n  " << (sv == &warm ? "warm" : "cold") << " obj " << sv->getObjective()
                       << " certificate: "
                       << checkOptimal(g.lp, sv->getPrimalValues(), sv->getDualValues(),
                                       sv->getObjective());
                    os << "\n  x:";
                    for (Real v : sv->getPrimalValues()) {
                        os << ' ' << v;
                    }
                } else if (sv->getStatus() == Status::Infeasible) {
                    os << "\n  " << (sv == &warm ? "warm" : "cold")
                       << " Farkas: " << checkFarkas(g.lp, sv->getDualRay(), true);
                }
            }
            audit.fail(os.str(), g.lp);
            return;
        }
        if (wr.status == Status::Optimal) {
            const std::string err = checkOptimal(g.lp, warm.getPrimalValues(), warm.getDualValues(),
                                                 wr.objective, kWarmRel);
            if (!err.empty()) {
                audit.fail(rtag + ": warm optimal certificate: " + err, g.lp);
                return;
            }
            // Both optima hold to tolerance, so they may differ by as much
            // as the tolerance moves the optimum; flag it only when the cold
            // one fails its own certificate.
            const Real obj_gap =
                std::abs(wr.objective - cr.objective) / std::max(1.0, std::abs(cr.objective));
            if (obj_gap > kObjRel && obj_gap <= kWarmObjRel &&
                checkOptimal(g.lp, cold.getPrimalValues(), cold.getDualValues(), cr.objective,
                             kWarmRel)
                    .empty()) {
                ++audit.tolerance_calls;
            } else if (std::abs(wr.objective - cr.objective) >
                       kObjRel * std::max(1.0, std::abs(cr.objective))) {
                std::ostringstream os;
                os.precision(17);
                os << rtag << ": warm objective " << wr.objective << ", cold " << cr.objective;
                audit.fail(os.str(), g.lp);
                return;
            }
        } else if (wr.status == Status::Infeasible) {
            const std::string err = checkFarkas(g.lp, warm.getDualRay(), true);
            if (!err.empty()) {
                std::ostringstream os;
                os.precision(17);
                os << rtag << ": warm Farkas ray: " << err
                   << " (cold ray: " << checkFarkas(g.lp, cold.getDualRay(), true) << ")\n  y:";
                for (Real v : warm.getDualRay()) {
                    os << ' ' << v;
                }
                audit.fail(os.str(), g.lp);
            }
            return;
        } else {
            return;
        }
    }
}

// Empty when the solver's verdict carries a certificate valid to tolerance for
// a model of unknown status: a point at kWarmRel, a Farkas ray up to
// tolerance, or a primal ray. Any other status certifies nothing.
std::string certify(const DualSimplexSolver& sv, const LpProblem& lp) {
    switch (sv.getStatus()) {
        case Status::Optimal:
            return checkOptimal(lp, sv.getPrimalValues(), sv.getDualValues(), sv.getObjective(),
                                kWarmRel);
        case Status::Infeasible:
            return checkFarkas(lp, sv.getDualRay(), true);
        case Status::Unbounded:
            return checkPrimalRay(lp, sv.getPrimalRay());
        default:
            return std::string("status ") + statusName(sv.getStatus());
    }
}

// One model through rounds of cut-like rows added with addRows (#241), as
// branch-and-cut adds them: each round cuts off the current LP point by a
// margin, is re-solved warm, and is compared with a cold solve of the
// extended model. A warm answer fails only when it carries no certificate
// while the cold one does; two certified answers that differ are tolerance
// calls, since cuts at arbitrary points leave models that are feasible only
// to within tolerance.
void auditCuts(std::uint32_t seed, int variant, Audit& audit) {
    Rng rng(700000U + seed * 8U + static_cast<std::uint32_t>(variant));
    const Options opt = optionsFor(variant);
    Generated g = generateOptimal(rng, opt);
    DualSimplexSolver warm;
    warm.setVerbose(false);
    warm.load(g.lp);
    const std::string tag = tagFor("cuts", seed, variant);
    ++audit.models;
    if (checkSolve(warm, g, tag, audit) != Status::Optimal) {
        return;
    }
    const Index n = g.lp.num_cols;
    for (int round = 0; round < 3; ++round) {
        const auto x = warm.getPrimalValues();
        std::vector<Index> idx;
        std::vector<Real> val;
        long double gx = 0.0L;
        Real gmax = 0.0;
        for (Index j = 0; j < n; ++j) {
            if (!rng.coin(0.6)) {
                continue;
            }
            Real v = rng.value(-5.0, 5.0);
            if (v == 0.0) {
                continue;
            }
            if (opt.scaled) {
                v *= std::pow(10.0, rng.pick(-4, 4));
            }
            idx.push_back(j);
            val.push_back(v);
            gx += static_cast<long double>(v) * x[j];
            gmax = std::max(gmax, std::abs(v * x[j]));
        }
        if (idx.empty()) {
            const Index j = rng.pick(0, n - 1);
            idx.push_back(j);
            val.push_back(1.0);
            gx = x[j];
            gmax = std::abs(x[j]);
        }
        const Real delta = 0.05 * std::max(1.0, gmax) * rng.uniform(0.25, 2.0);
        Real lo = -kInf;
        Real hi = kInf;
        if (rng.coin(0.5)) {
            lo = static_cast<Real>(gx) + delta;
        } else {
            hi = static_cast<Real>(gx) - delta;
        }
        const std::vector<Index> starts{0};
        const std::vector<Real> los{lo};
        const std::vector<Real> his{hi};
        warm.addRows(starts, idx, val, los, his);
        auto rows = denseRows(g.lp);
        rows.emplace_back(n, 0.0);
        for (std::size_t k = 0; k < idx.size(); ++k) {
            rows.back()[idx[k]] = val[k];
        }
        setRows(g.lp, rows);
        g.lp.row_lower.push_back(lo);
        g.lp.row_upper.push_back(hi);

        DualSimplexSolver cold;
        cold.setVerbose(false);
        cold.load(g.lp);
        const LpResult cr = cold.solve();
        const LpResult wr = warm.solve();
        const std::string rtag = tag + " round " + std::to_string(round);
        const std::string werr = certify(warm, g.lp);
        const std::string cerr = certify(cold, g.lp);
        if (!werr.empty() && cerr.empty()) {
            std::ostringstream os;
            os.precision(17);
            os << rtag << ": warm " << statusName(wr.status) << " uncertified (" << werr
               << "), cold " << statusName(cr.status) << " obj " << cr.objective;
            auto dump = [&os](const char* name, const std::vector<Real>& v) {
                os << "\n  " << name << ':';
                for (Real e : v) {
                    os << ' ' << e;
                }
            };
            if (wr.status == Status::Optimal) {
                os << "\n  warm obj " << wr.objective;
                dump("x", warm.getPrimalValues());
                dump("y", warm.getDualValues());
            } else if (wr.status == Status::Infeasible) {
                dump("ray", warm.getDualRay());
            } else if (wr.status == Status::Unbounded) {
                dump("ray", warm.getPrimalRay());
            }
            audit.fail(os.str(), g.lp);
            return;
        }
        if (!werr.empty() || wr.status != Status::Optimal) {
            return;  // nothing further to cut, or no certified point to cut
        }
        if (cerr.empty() &&
            (cr.status != Status::Optimal || std::abs(wr.objective - cr.objective) >
                                                 kObjRel * std::max(1.0, std::abs(cr.objective)))) {
            ++audit.tolerance_calls;
        }
    }
}

// ---------------------------------------------------------------------------
// Models the audit found wrong answers on (#237), fixed as literals so they
// do not depend on the generator or the standard library's distributions.
// ---------------------------------------------------------------------------

LpProblem literalLp(Sense sense, Real offset, std::vector<Real> obj, std::vector<Real> lo,
                    std::vector<Real> up, std::vector<Real> rl, std::vector<Real> ru,
                    std::vector<Triplet> entries) {
    LpProblem lp;
    lp.sense = sense;
    lp.obj_offset = offset;
    lp.num_cols = static_cast<Index>(obj.size());
    lp.num_rows = static_cast<Index>(rl.size());
    lp.obj = std::move(obj);
    lp.col_lower = std::move(lo);
    lp.col_upper = std::move(up);
    lp.col_type.assign(static_cast<std::size_t>(lp.num_cols), VarType::Continuous);
    lp.row_lower = std::move(rl);
    lp.row_upper = std::move(ru);
    lp.matrix = SparseMatrix(lp.num_rows, lp.num_cols, std::move(entries));
    return lp;
}

LpResult solveLiteral(DualSimplexSolver& solver, const LpProblem& lp) {
    solver.setVerbose(false);
    solver.setIterationLimit(10000);
    solver.load(lp);
    return solver.solve();
}

void requireCertifiedOptimal(const LpProblem& lp) {
    DualSimplexSolver solver;
    const LpResult res = solveLiteral(solver, lp);
    INFO(describe(lp));
    REQUIRE(res.status == Status::Optimal);
    CHECK(checkOptimal(lp, solver.getPrimalValues(), solver.getDualValues(), res.objective) == "");
}

void requireCertifiedInfeasible(const LpProblem& lp) {
    DualSimplexSolver solver;
    const LpResult res = solveLiteral(solver, lp);
    INFO(describe(lp));
    REQUIRE(res.status == Status::Infeasible);
    CHECK(checkFarkas(lp, solver.getDualRay()) == "");
}

// The interior-point backends on the same generators (#239). They return no
// rays, so the audit checks the status against the known one: a limit or
// Error is allowed, any other wrong status is not. An Optimal must also
// match the known optimum.
Generated generate(Shape shape, std::uint32_t seed, int variant) {
    const Options opt = optionsFor(variant);
    const auto v = static_cast<std::uint32_t>(variant);
    switch (shape) {
        case Shape::Optimal: {
            Rng rng(seed * 8U + v + 1U);
            return generateOptimal(rng, opt);
        }
        case Shape::Infeasible: {
            Rng rng(100000U + seed * 8U + v);
            return generateInfeasible(rng, opt);
        }
        case Shape::Unbounded:
            break;
    }
    Rng rng(200000U + seed * 8U + v);
    return generateUnbounded(rng, opt);
}

Status checkStatus(LpSolver& solver, const Generated& g, const std::string& tag, Real obj_rel,
                   Audit& audit) {
    const LpResult res = solver.solve();
    const auto want = g.shape == Shape::Optimal      ? Status::Optimal
                      : g.shape == Shape::Infeasible ? Status::Infeasible
                                                     : Status::Unbounded;
    const bool definite = res.status == Status::Optimal || res.status == Status::Infeasible ||
                          res.status == Status::Unbounded;
    if (definite && res.status != want) {
        audit.fail(tag + ": status " + statusName(res.status) + ", expected " + statusName(want),
                   g.lp);
    } else if (res.status == Status::Optimal &&
               std::abs(res.objective - g.optimum) > obj_rel * std::max(1.0, std::abs(g.optimum))) {
        std::ostringstream os;
        os.precision(17);
        os << tag << ": objective " << res.objective << ", known optimum " << g.optimum;
        audit.fail(os.str(), g.lp);
    }
    return res.status;
}

// PDLP gets a fixed iteration budget, not a time limit, so the audit does not
// depend on the machine. Its Optimal is held to 1e-4, the accuracy its
// default tolerances promise (#205).
constexpr std::uint32_t kPdlpSeeds = 100;
constexpr Real kPdlpObjRel = 1e-4;

PdlpOptions pdlpOptions() {
    PdlpOptions opts;
    opts.use_gpu = false;
    opts.verbose = false;
    opts.max_iter = 20000;
    opts.polish_max_iter = 20000;
    return opts;
}

constexpr Shape kShapes[] = {Shape::Optimal, Shape::Infeasible, Shape::Unbounded};

const char* shapeName(Shape shape) {
    return shape == Shape::Optimal      ? "optimal"
           : shape == Shape::Infeasible ? "infeasible"
                                        : "unbounded";
}

}  // namespace

TEST_CASE("LP validity: optimal LPs give a valid primal-dual certificate", "[lp_validity]") {
    Audit audit;
    for (std::uint32_t seed = 0; seed < kSeeds; ++seed) {
        for (int variant = 0; variant < 8; ++variant) {
            Rng rng(seed * 8U + static_cast<std::uint32_t>(variant) + 1U);
            const Generated g = generateOptimal(rng, optionsFor(variant));
            DualSimplexSolver solver;
            solver.setVerbose(false);
            solver.load(g.lp);
            ++audit.models;
            checkSolve(solver, g, tagFor("optimal", seed, variant), audit);
        }
    }
    report(audit);
}

TEST_CASE("LP validity: infeasible LPs give a valid Farkas ray", "[lp_validity]") {
    Audit audit;
    for (std::uint32_t seed = 0; seed < kSeeds; ++seed) {
        for (int variant = 0; variant < 8; ++variant) {
            Rng rng(100000U + seed * 8U + static_cast<std::uint32_t>(variant));
            const Generated g = generateInfeasible(rng, optionsFor(variant));
            DualSimplexSolver solver;
            solver.setVerbose(false);
            solver.load(g.lp);
            ++audit.models;
            checkSolve(solver, g, tagFor("infeasible", seed, variant), audit);
        }
    }
    report(audit);
}

TEST_CASE("LP validity: unbounded LPs give a valid primal ray", "[lp_validity]") {
    Audit audit;
    for (std::uint32_t seed = 0; seed < kSeeds; ++seed) {
        for (int variant = 0; variant < 8; ++variant) {
            Rng rng(200000U + seed * 8U + static_cast<std::uint32_t>(variant));
            const Generated g = generateUnbounded(rng, optionsFor(variant));
            DualSimplexSolver solver;
            solver.setVerbose(false);
            solver.load(g.lp);
            ++audit.models;
            checkSolve(solver, g, tagFor("unbounded", seed, variant), audit);
        }
    }
    report(audit);
}

TEST_CASE("LP validity: warm re-solves after bound changes match a cold solve", "[lp_validity]") {
    Audit audit;
    for (std::uint32_t seed = 0; seed < kSeeds; ++seed) {
        for (int variant = 0; variant < 8; ++variant) {
            auditWarm(seed, variant, audit);
        }
    }
    report(audit);
}

TEST_CASE("LP validity: warm re-solves after addRows are certified when a cold solve is",
          "[lp_validity]") {
    Audit audit;
    for (std::uint32_t seed = 0; seed < kSeeds; ++seed) {
        for (int variant = 0; variant < 8; ++variant) {
            auditCuts(seed, variant, audit);
        }
    }
    report(audit);
}

TEST_CASE("Regression #237: an empty ratio test proves infeasibility without dual feasibility",
          "[lp_validity]") {
    // The leaving row has no eligible entering column, but some nonbasic
    // reduced cost has the wrong sign. The solver refactorized four times and
    // then reported Error.
    requireCertifiedInfeasible(literalLp(Sense::Maximize, -7.125,
                                         {17.8125, -4.890625, -13.0625, 11.9375},
                                         {-kInf, -kInf, -kInf, -3.375}, {kInf, 6.25, 7.375, -1.875},
                                         {-12.75, 12.375, -kInf, -12.3125, -24.186764122050818},
                                         {-12.75, kInf, 0.828125, -10.3125, kInf},
                                         {{0, 0, 3.25},
                                          {0, 1, -3.25},
                                          {0, 3, 4.5},
                                          {1, 0, 2},
                                          {1, 1, 1.625},
                                          {2, 1, 2.5},
                                          {2, 2, -3.625},
                                          {3, 0, -4.625},
                                          {3, 1, -2.875},
                                          {3, 2, 4.75},
                                          {4, 0, -3.7050438596491224},
                                          {4, 1, -4.4828956820931642},
                                          {4, 2, 1.7499999999999998},
                                          {4, 3, 1.875}}));
}

TEST_CASE("Regression #237: a free column with a tiny coefficient repairs the leaving row",
          "[lp_validity]") {
    // x1 is free and enters rows 0 and 1 only through coefficients near
    // 2e-8, below the pivot tolerance. The dual ratio test skipped it and
    // read the empty row as a proof: Infeasible on a feasible LP.
    requireCertifiedOptimal(
        literalLp(Sense::Maximize, -2.75, {36.25, 0.000421875, 16875, -2.6875, 11.25},
                  {-0.26250000000000001, -kInf, -kInf, -0.125, -0.16250000000000001},
                  {-0.26250000000000001, kInf, kInf, -0.125, kInf},
                  {-0.0014578125000000001, 0.001453125, -kInf, -1.9828125000000001},
                  {kInf, 0.001840625, 12656.25, -1.7078125000000002},
                  {{0, 0, 0.002},
                   {0, 1, -2.1250000000000002e-08},
                   {0, 2, 0.37500000000000006},
                   {0, 4, -0.0015},
                   {1, 0, -0.002875},
                   {1, 1, -1.6250000000000003e-08},
                   {1, 2, -5},
                   {1, 3, 0.00015000000000000001},
                   {1, 4, -0.0032500000000000003},
                   {2, 1, 0.375},
                   {3, 0, 2.25},
                   {3, 2, 3375},
                   {3, 3, -0.0625},
                   {3, 4, 2.25}}));
}

TEST_CASE("Regression #237: a repair that needs an astronomically long step does not count",
          "[lp_validity]") {
    // Infeasible by construction. Repairing the leaving row through entries
    // near 1e-9 would move a column by about 1e14, where its value is
    // round-off; doing so reported Optimal at |x| near 1e16.
    requireCertifiedInfeasible(
        literalLp(Sense::Maximize, 3.125,
                  {-0.00093749999999999997, 4484.375, -0.00092656250000000009, 1839.0625,
                   0.082656250000000001, -0.00175},
                  {-kInf, -kInf, 22500, 0.021250000000000002, -kInf, 375},
                  {kInf, 0.000125, kInf, kInf, kInf, kInf},
                  {-13593.75, -1.65625, -0.0046249999999999998, -2203.125, -26014.622338392852},
                  {-13593.75, 0.96875, -0.0046249999999999998, kInf, kInf},
                  {{0, 0, 0.25},
                   {0, 1, -4375000},
                   {0, 2, 0.087500000000000008},
                   {0, 3, -312500},
                   {0, 4, -28.75},
                   {1, 0, -0.000125},
                   {1, 1, -3125},
                   {1, 2, -0.00030000000000000003},
                   {1, 3, 387.5},
                   {2, 0, -1.2499999999999999e-07},
                   {2, 2, -2.0000000000000002e-07},
                   {3, 3, -250000},
                   {3, 4, 21.25},
                   {3, 5, 1.625},
                   {4, 0, -0.78125001785714265},
                   {4, 1, 1.375},
                   {4, 2, -1.2499999549999998},
                   {4, 3, -0.023928571428571428},
                   {4, 4, 4.9285714285714286e-06}}));
}

TEST_CASE("Regression #237: a basic variable just past its bound blocks the primal ray",
          "[lp_validity]") {
    // In the primal phase, row 2's logical sat a hair above its upper bound,
    // so its ratio-test step came out below -1e-7 and the row was skipped as
    // not blocking: Unbounded on a bounded LP (optimum 10.2109375).
    const LpProblem lp =
        literalLp(Sense::Maximize, 0.75, {-0.097187499999999996, -47812.5, 0.004875, 0.0, -7500},
                  {-225.5922724253347, -kInf, -kInf, -kInf, -1.2500000000000001e-05},
                  {-225.5922724253347, kInf, kInf, 0.0061250000000000002, 0.00033750000000000002},
                  {-kInf, -kInf, 0.080937499999999996, 0.0087187500000000008},
                  {-26562.5, kInf, 0.093437500000000007, 0.0092187499999999995},
                  {{0, 0, -362.5},
                   {0, 1, -412500000},
                   {1, 2, 3.875},
                   {1, 3, -1250000},
                   {2, 0, -0.00022499999999999999},
                   {2, 1, 162.5},
                   {2, 2, 3.2500000000000004e-05},
                   {3, 0, -4.125e-05},
                   {3, 3, -3.125}});
    requireCertifiedOptimal(lp);
}

TEST_CASE("Regression #237: a small entry that blocks first is pivoted on, not overshot",
          "[lp_validity]") {
    // The optimal basis pivots on row 0's -7.5e-9. The primal ratio test
    // skipped it and stepped past row 0's bound; the dual phase stepped back,
    // and the two cycled until the iteration limit.
    const LpProblem lp =
        literalLp(Sense::Maximize, -6.125, {-8.4375000000000004e-05, 4656.25}, {-kInf, -kInf},
                  {-20000, -0.0040000000000000001}, {-kInf, -137500, -kInf, -kInf},
                  {-0.00067500000000000004, kInf, kInf, 875},
                  {{0, 0, -7.500000000000001e-09},
                   {0, 1, 0.22500000000000003},
                   {1, 0, 3.875},
                   {2, 1, -0.48750000000000004},
                   {3, 0, -0.022500000000000003}});
    requireCertifiedOptimal(lp);
    DualSimplexSolver solver;
    CHECK(std::abs(solveLiteral(solver, lp).objective - -22.21875) < 1e-6);
}

TEST_CASE("Regression #698: the unscaled clean-up finds an improving ray", "[lp_validity]") {
    // Presolved #599 seed 81041. From x = (0, 0, 1000), the direction
    // (1, 0, 1e9) holds row 1 and decreases row 0 and the objective.
    const LpProblem lp = literalLp(
        Sense::Minimize, 0.0, {-7.0, 1.0, 0.0}, {-kInf, 0.0, -kInf}, {kInf, 1.001, kInf},
        {-kInf, -kInf}, {-1.0e6, -0.999999},
        {{0, 0, 1.0}, {0, 1, -49.0}, {0, 2, -1000.0}, {1, 0, 1.0e6}, {1, 1, 0.3}, {1, 2, -0.001}});
    DualSimplexSolver solver;
    solver.setVerbose(false);
    solver.load(lp);
    REQUIRE(solver.solve().status == Status::Unbounded);
    const auto ray = solver.getPrimalRay();
    REQUIRE(checkPrimalRay(lp, ray) == "");
    CHECK(ray[0] > 0.0);
    CHECK(std::abs(ray[2] - 1.0e9 * ray[0]) <= 1.0e-12 * ray[2]);
}

TEST_CASE("Regression #698: a finite row blocks the clean-up ray", "[lp_validity]") {
    // Add x0 <= 1e-12, giving an optimum of -7e-12 at x1 = 0. The ratio test
    // skips the tiny movement on this row, which the ray check catches.
    const LpProblem lp =
        literalLp(Sense::Minimize, 0.0, {-7.0, 1.0, 0.0}, {-kInf, 0.0, -kInf}, {kInf, 1.001, kInf},
                  {-kInf, -kInf, -kInf}, {-1.0e6, -0.999999, 1.0e-12},
                  {{0, 0, 1.0},
                   {0, 1, -49.0},
                   {0, 2, -1000.0},
                   {1, 0, 1.0e6},
                   {1, 1, 0.3},
                   {1, 2, -0.001},
                   {2, 0, 1.0}});
    DualSimplexSolver solver;
    const LpResult result = solveLiteral(solver, lp);
    REQUIRE(result.status == Status::Optimal);
    CHECK(solver.getPrimalRay().empty());
    CHECK(std::abs(result.objective + 7.0e-12) <= 1.0e-18);
    const auto x = solver.getPrimalValues();
    CHECK(x[0] <= lp.row_upper[2] + 1.0e-18);
    CHECK(checkOptimal(lp, x, solver.getDualValues(), result.objective) == "");
}

TEST_CASE("Regression #698: a clean-up ray needs a feasible point", "[lp_validity]") {
    // The added row misses its upper bound by 1e-4 at the fixed x3 and x4.
    // Unscaled computePrimals skips x3 = 1e-14 and finds the original model's
    // improving direction, which also satisfies the new row. The model-unit
    // check of the point still sees the violation and rejects Unbounded.
    const LpProblem lp = literalLp(
        Sense::Minimize, 0.0, {-7.0, 1.0, 0.0, 0.0, 0.0}, {-kInf, 0.0, -kInf, 1.0e-14, 1000.0},
        {kInf, 1.001, kInf, 1.0e-14, 1000.0}, {-kInf, -kInf, -kInf}, {-1.0e6, -0.999999, 1000.0},
        {{0, 0, 1.0},
         {0, 1, -49.0},
         {0, 2, -1000.0},
         {1, 0, 1.0e6},
         {1, 1, 0.3},
         {1, 2, -0.001},
         {2, 3, 1.0e10},
         {2, 4, 1.0}});
    DualSimplexSolver solver;
    CHECK(solveLiteral(solver, lp).status != Status::Unbounded);
    CHECK(solver.getPrimalRay().empty());
}

TEST_CASE("Regression #238: the primal ray does not outlive a change to the model",
          "[lp_validity]") {
    // min -x0 s.t. x0 - x1 <= 1, x >= 0: unbounded along r = (1, 1).
    const LpProblem lp = literalLp(Sense::Minimize, 0.0, {-1.0, 0.0}, {0.0, 0.0}, {kInf, kInf},
                                   {-kInf}, {1.0}, {{0, 0, 1.0}, {0, 1, -1.0}});
    const std::vector<Index> starts{0, 1};
    const std::vector<Index> idx{0};
    const std::vector<Real> vals{1.0};
    const std::vector<Real> lo{-kInf};
    const std::vector<Real> up{5.0};
    for (int change = 0; change < 4; ++change) {
        DualSimplexSolver solver;
        REQUIRE(solveLiteral(solver, lp).status == Status::Unbounded);
        REQUIRE(checkPrimalRay(lp, solver.getPrimalRay()) == "");
        switch (change) {
            case 0:
                solver.addRows(starts, idx, vals, lo, up);  // x0 <= 5 stops the ray
                break;
            case 1: {
                const std::vector<Index> rows{0};
                solver.removeRows(rows);
                break;
            }
            case 2:
                solver.setColBounds(0, 0.0, 5.0);
                break;
            default: {
                const std::vector<Real> obj{1.0, 0.0};
                solver.setObjective(obj);
                break;
            }
        }
        INFO("change " << change);
        CHECK(solver.getPrimalRay().empty());
    }
}

TEST_CASE("Regression #243: a cold solve of a one-point feasible set is not Infeasible",
          "[lp_validity]") {
    // x2 is fixed, row 4 fixes x0 at its upper bound, and row 3 is tight at
    // x1's lower bound: x = (0.03875, 16250, 0.0003375) is the only feasible
    // point. A cold solve returned Infeasible (audit seed 27267, variant 7).
    requireCertifiedOptimal(literalLp(Sense::Maximize, 5.25, {-567.1875, 0.000125, -30000},
                                      {0.02375, 16250, 0.00033750000000000002},
                                      {0.03875, 32500, 0.00033750000000000002},
                                      {-kInf, -kInf, -kInf, -kInf, -121.09375},
                                      {kInf, kInf, kInf, -0.00059843750000000001, -121.09375},
                                      {{0, 1, -0.625},
                                       {1, 1, 2.5000000000000002e-06},
                                       {2, 0, 0.26250000000000001},
                                       {3, 1, 1.2500000000000001e-08},
                                       {3, 2, -2.375},
                                       {4, 0, -3125}}));
}

TEST_CASE("Regression #243: a row repaired exactly to its bound is not a Farkas proof",
          "[lp_validity]") {
    // Audit seed 44060, variant 3. Like the case above, a cold solve returned
    // Infeasible: the skipped small entries could repair the leaving row by
    // exactly its violation, and rounding put the repair just short of it.
    requireCertifiedOptimal(literalLp(
        Sense::Minimize, 9.75,
        {0.00013750000000000001, -146093.75, 5250, 0.00037500000000000001, 0.00021875},
        {-28750, -0.0001125, -0.00075000000000000002, -kInf, -2875},
        {-28750, -0.0001125, -0.00075000000000000002, -22500, -2000},
        {-kInf, 0.00013593750000000002, -kInf, -435.9375, -kInf, -0.0087500000000000008, 69531.25},
        {kInf, 0.00013593750000000002, kInf, kInf, kInf, -0.0087500000000000008, kInf},
        {{0, 1, 25000},
         {0, 2, -625},
         {0, 3, -0.0004125},
         {1, 1, -3.8750000000000004},
         {1, 2, -0.20000000000000001},
         {1, 3, 2e-08},
         {2, 0, 2},
         {2, 3, 0.125},
         {2, 4, 28.75},
         {3, 0, 0.033750000000000002},
         {3, 1, -4750000},
         {4, 0, -1.0000000000000002e-06},
         {4, 1, -462.5},
         {4, 2, -48.75},
         {4, 3, 4.2500000000000008e-06},
         {4, 4, -2.5000000000000002e-06},
         {5, 1, 400},
         {5, 2, -45},
         {5, 4, -1.2500000000000001e-06},
         {6, 0, -2.125},
         {6, 1, -75000000}}));
}

namespace {

// What MipSolver::lpOptions() gives a MIP's LPs by default.
DualSimplexOptions nodeLpOptions() {
    DualSimplexOptions options = DualSimplexOptions::mip();
    options.final_dual_tolerance = 0.0;
    options.final_primal_tolerance = 0.0;
    return options;
}

// Solve `lp` cold, add the cut row, and re-solve warm under every iteration
// limit below the measured total. The warm verdict, `warm_status`, fails the
// solver's check and triggers a cold retry; a warm Optimal gets the unscaled
// clean-up first, which must not settle it. Require a limited run that
// restores the warm basis after the cold retry so the test exercises the #249
// bug, where the restored warm point was returned with the rejected verdict.
void requireNoVerdictOnLimit(const LpProblem& lp, const std::vector<Index>& idx,
                             const std::vector<Real>& vals, Real lo, Real up,
                             [[maybe_unused]] Int default_iterations, Status warm_status,
                             Status full_status) {
    const std::vector<Index> starts{0};
    const std::vector<Real> los{lo};
    const std::vector<Real> ups{up};
    auto resolve = [&](Int limit, const DualSimplexOptions& options) {
        DualSimplexSolver solver;
        solver.setOptions(options);
        REQUIRE(solveLiteral(solver, lp).status == Status::Optimal);
        solver.addRows(starts, idx, vals, los, ups);
        solver.setIterationLimit(limit);
        const LpResult result = solver.solve();
        return std::tuple{result, solver.getRefactorStats(), solver.basisStartStats()};
    };
    const DualSimplexOptions plain = mipx::test::plainDualOptions();
    const auto [full, full_refactors, full_starts] = resolve(10000, plain);
    REQUIRE(full.status == full_status);
#if !defined(MIPX_FP_CONTRACT_OFF)
    REQUIRE(full.iterations == default_iterations);
#endif
    REQUIRE(full_refactors.start >= 2);
    REQUIRE(full_starts.cold_fallback);
    REQUIRE(full_starts.reach_only_cleanup == (warm_status == Status::Optimal));
    bool restored_warm_basis = false;
    for (Int limit = 1; limit < full.iterations; ++limit) {
        const auto [limited, refactors, starts_stats] = resolve(limit, plain);
        INFO("iteration limit " << limit << " of " << full.iterations);
        CHECK(limited.status == Status::IterLimit);
        restored_warm_basis |= refactors.cold_restore > 0;
    }
    CHECK(restored_warm_basis);

    // The same limits on the options a MIP's LPs run on. Their path may have
    // no failed verdict in it, but no limit may give one.
    const DualSimplexOptions mip = nodeLpOptions();
    const LpResult mip_full = std::get<0>(resolve(10000, mip));
    REQUIRE(mip_full.status == full_status);
    REQUIRE(mip_full.iterations >= 1);
    for (Int limit = 0; limit < mip_full.iterations; ++limit) {
        INFO("mip(), iteration limit " << limit << " of " << mip_full.iterations);
        CHECK(std::get<0>(resolve(limit, mip)).status == Status::IterLimit);
    }
}

}  // namespace

TEST_CASE("Regression #249: a warm Optimal that failed its check is not returned on a limit",
          "[lp_validity]") {
    // Audit cuts seed 46234, variant 5, round 0, with x4's cost, x2's entry in
    // row 1 and x0's in the cut changed: as it was, the unscaled clean-up
    // (#1129) settles the refuted Optimal, and no cold run follows (#1145).
    // Here the clean-up does not settle it, after three iterations with the
    // warm solve's, and the cold run takes six more: a limit can also fall
    // inside the clean-up.
    const LpProblem lp = literalLp(
        Sense::Maximize, 6.375,
        {53.90625, -0.10781250000000001, 1293.75, 4312.5, -309.375, 13656.25},
        {-kInf, -kInf, -0.033750000000000002, -kInf, 0.025000000000000001, -kInf},
        {0.58750000000000002, 425, 0.018749999999999999, kInf, 0.025000000000000001, kInf},
        {-0.87187500000000007, -0.012}, {-0.87187500000000007, -0.012},
        {{0, 0, 1.875},
         {0, 5, 462.5},
         {1, 1, -3.7499999999999997e-05},
         {1, 2, 5.0625000000000009},
         {1, 3, 1.5},
         {1, 5, 0.125}});
    requireNoVerdictOnLimit(lp, {0, 1, 2, 5},
                            {-0.00020312500000000002, 36250, -50000, 0.00013750000000000001},
                            15712721.894821055, kInf, 9, Status::Optimal, Status::Optimal);
}

TEST_CASE("Regression #249: a warm Infeasible that failed its check is not returned on a limit",
          "[lp_validity]") {
    // Audit cuts seed 5527, variant 3, round 0: the warm re-solve's
    // Infeasible after two iterations has a ray that fails the Farkas
    // contract, and wrongly so: the cold run finds the optimum four
    // iterations later. A limit between the two used to return Infeasible.
    // The warm verdict takes a third iteration since #545, its recheck on
    // fresh factors, so the total is 7.
    const LpProblem lp =
        literalLp(Sense::Minimize, -0.125,
                  {-3281.25, 0.0070000000000000001, -3562.5, 0.016875000000000001, -4.03125},
                  {-kInf, -250, -kInf, -250, -1.5}, {kInf, -250, kInf, 175, 8.25},
                  {-2609.375, 0.013359375, -kInf, -0.001475, 137.34375},
                  {kInf, 0.013359375, 48.28125, kInf, 147.34375},
                  {{0, 3, -33.75},
                   {1, 0, 4.625},
                   {1, 1, -1.6250000000000001e-06},
                   {1, 3, -3.0000000000000001e-05},
                   {1, 4, 0.004875},
                   {2, 0, -7500},
                   {2, 1, -0.032500000000000001},
                   {2, 2, 23750},
                   {3, 1, 3.8750000000000005e-07},
                   {3, 2, -0.33750000000000002},
                   {3, 3, -4.8750000000000008e-06},
                   {3, 4, -0.00022500000000000002},
                   {4, 0, 33750},
                   {4, 1, -0.037499999999999999},
                   {4, 3, -0.375},
                   {4, 4, 43.75}});
    requireNoVerdictOnLimit(lp, {0, 1, 2, 4}, {-0.17500000000000002, 2500, 0.0002875, -125}, -kInf,
                            -638300.83653284155, 7, Status::Infeasible, Status::Optimal);
}

TEST_CASE("Regression #282: a tiny reduced cost on a large fixed column leaves no duality gap",
          "[lp_validity]") {
    // min x0 s.t. x0 - 6.4e-7 x1 >= 1, x0 in [0, 10], x1 fixed at 31250: the
    // optimum is x0 = 1.02 with y = 1, so x1's reduced cost is 6.4e-7, under
    // the check's zero threshold. The check used to drop it from the dual
    // objective while c^T x kept its share, a gap of 0.02 on a correct
    // optimum, and a warm re-solve of it started over cold. Now it counts at
    // the fixed bound, and the warm re-solve stands with no iterations.
    const LpProblem lp = literalLp(Sense::Minimize, 0.0, {1.0, 0.0}, {0.0, 31250.0},
                                   {10.0, 31250.0}, {1.0}, {kInf}, {{0, 0, 1.0}, {0, 1, -6.4e-7}});
    DualSimplexSolver solver;
    REQUIRE(solveLiteral(solver, lp).status == Status::Optimal);
    const LpResult warm = solver.solve();
    REQUIRE(warm.status == Status::Optimal);
    CHECK(warm.iterations == 0);
    CHECK(std::abs(warm.objective - 1.02) <= 1e-12);
    CHECK(checkOptimal(lp, solver.getPrimalValues(), solver.getDualValues(), warm.objective) == "");
}

TEST_CASE("Regression #307: a cut scaled under the feasibility tolerance is not read as met",
          "[lp_validity]") {
    // Audit cuts seed 1498, variant 1, round 1. The cut R5: 5000 x0 >= 0.0631
    // on x0 fixed at 0 makes the model infeasible, but scaling took R5's side
    // to 1.7e-8, under the scaled tolerance, and a cold solve returned Optimal
    // at x0 = 0. The point misses R5 in the model's units, so the unscaled
    // clean-up re-solves it and proves infeasibility.
    requireCertifiedInfeasible(literalLp(
        Sense::Minimize, 3.25, {-0.0365625, 3437.5, 71.40625}, {0.0, -kInf, -kInf},
        {0.0, -0.000875, kInf}, {0.0, -56.25, -133.75, -1696.875, -kInf, 0.063107155964762199},
        {0.0, kInf, kInf, kInf, 10.569738188569698, kInf},
        {{0, 0, 0.075},
         {1, 0, 0.0875},
         {1, 2, 87.5},
         {2, 0, 0.125},
         {2, 1, 20000},
         {2, 2, 387.5},
         {3, 1, 225000},
         {3, 2, 5000},
         {4, 1, 2.25},
         {4, 2, -37.5},
         {5, 0, 5000}}));
}

TEST_CASE("Regression #307: a cold optimum holds its rows in the model's units", "[lp_validity]") {
    // Audit cuts seed 391, variant 2, round 2. The updated basis can leave R2
    // outside its upper side (29689.8 vs 29687.5) or, with contraction off,
    // inside it at 29666.7 while still pricing that side (#527). Either
    // residual triggers the unscaled clean-up.
    const LpProblem lp = literalLp(
        Sense::Maximize, -5.5, {412.5, 0.27500000000000002, -10.9375, -33.125, -24375, -48437.5},
        {-0.0074999999999999997, -23.75, -0.40000000000000002, 0.0, -8.7499999999999999e-05, -kInf},
        {kInf, -23.75, kInf, 0.0, kInf, kInf},
        {-0.734375, -5187.5, 19687.5, -kInf, -kInf, 82005931973.974762},
        {2.890625, -1687.5, 29687.5, 105898.98155945227, -4936153111.1139011, kInf},
        {{0, 0, -275},
         {0, 1, -0.1125},
         {0, 2, 12.5},
         {0, 5, 17500},
         {1, 0, -275000},
         {1, 1, 212.5},
         {1, 2, 43750},
         {1, 3, -37500},
         {1, 4, -42500000},
         {2, 5, -475000000},
         {3, 0, 0.0025000000000000001},
         {3, 1, -4750},
         {3, 2, -0.00015000000000000001},
         {3, 5, 42500},
         {4, 0, -0.0625},
         {4, 2, -25},
         {4, 4, 0.00013750000000000001},
         {4, 5, 425},
         {5, 0, 2.25},
         {5, 1, 1.5},
         {5, 2, 387.5},
         {5, 3, -31.25},
         {5, 4, 0.0035000000000000001},
         {5, 5, 0.0042500000000000003}});
    requireCertifiedOptimal(lp);
}

TEST_CASE("Regression #306: a cold optimum holds its reduced-cost signs in the model's units",
          "[lp_validity]") {
    // Audit cuts seed 2554, variant 1, round 1. A cold Optimal held its rows
    // but left d3 = -1.3e-6 on C3, which has no upper bound: the scaled dual
    // tolerance read through C3's column scale. The clean-up re-solves it
    // unscaled.
    requireCertifiedOptimal(
        literalLp(Sense::Maximize, -2.5,
                  {0.00015000000000000001, 2.875, -2.625, 0.0, -1.375, -0.0074999999999999997},
                  {-kInf, -kInf, -2.75, -0.00073749999999999998, -1.625, 237.5},
                  {-37500, -2, 0.5, kInf, kInf, 237.5}, {-kInf, -0.97716022017357163, -kInf},
                  {kInf, kInf, -121491684.42963625},
                  {{0, 0, 0.00016250000000000002},
                   {0, 2, -0.25},
                   {0, 3, -5000},
                   {0, 4, -2.125},
                   {0, 5, -0.044999999999999998},
                   {1, 1, 0.36250000000000004},
                   {1, 2, 0.10000000000000001},
                   {2, 0, 3000},
                   {2, 1, -46.25},
                   {2, 2, -0.10000000000000001},
                   {2, 3, -26.25},
                   {2, 4, 0.003375},
                   {2, 5, 1250}}));
}

TEST_CASE("Regression #319: a column the ray guard prices out keeps a reduced cost y agrees with",
          "[lp_validity]") {
    // Audit cuts seed 2609, round 1 (degenerate max: every cost cancels
    // through the equality row). Column 2's ray has a gain of one ulp of its
    // terms (3e10), so the #241 guard prices it out; it used to report d2 =
    // 0.0 where c - A^T y gives -5.8e-6. On the double data the LP is
    // unbounded along that ray in exact arithmetic, with gain -1.4e-6 per
    // unit, so the d_j itself is a tolerance call; HiGHS reports Optimal
    // 44.1387 at another vertex.
    const LpProblem lp =
        literalLp(Sense::Maximize, 1.5,
                  {-10390.625, 4156.25, -0.017812500000000002, 0.0, 0.97968750000000004},
                  {-kInf, -0.005875, 37.5, -kInf, -kInf}, {kInf, kInf, kInf, kInf, kInf},
                  {-kInf, -kInf, -0.017953125, -1.063412214487327, -165064.88031677148},
                  {0.36250000000000004, -16953.125, -0.017953125, kInf, kInf},
                  {{0, 4, 0.010000000000000002},
                   {1, 0, 4000000},
                   {1, 2, 7.5},
                   {1, 4, -337.5},
                   {2, 0, 4.375},
                   {2, 1, -1.75},
                   {2, 2, 7.5000000000000002e-06},
                   {2, 4, -0.00041250000000000005},
                   {3, 0, -0.0047499999999999999},
                   {3, 2, -0.029999999999999999},
                   {3, 3, 0.036249999999999998},
                   {3, 4, 0.043750000000000004},
                   {4, 0, -0.0016250000000000001},
                   {4, 1, 0.004875},
                   {4, 2, -4500}});
    DualSimplexSolver solver;
    const LpResult res = solveLiteral(solver, lp);
    INFO(describe(lp));
    REQUIRE(res.status == Status::Optimal);
    CHECK(res.iterations < 1000);
    CHECK(std::abs(res.objective - 44.13867576598027) <= 1e-6 * 44.13867576598027);
    const std::vector<Real> y = solver.getDualValues();
    const std::vector<Real> rc = solver.getReducedCosts();
    REQUIRE(y.size() == static_cast<std::size_t>(lp.num_rows));
    REQUIRE(rc.size() == static_cast<std::size_t>(lp.num_cols));
    std::vector<long double> d(lp.obj.begin(), lp.obj.end());
    std::vector<long double> mag(lp.num_cols);
    for (Index j = 0; j < lp.num_cols; ++j) {
        mag[j] = std::abs(d[j]);
    }
    for (Index i = 0; i < lp.num_rows; ++i) {
        const auto rv = lp.matrix.row(i);
        for (Index k = 0; k < rv.size(); ++k) {
            const long double t = static_cast<long double>(rv.values[k]) * y[i];
            d[rv.indices[k]] -= t;
            mag[rv.indices[k]] = std::max(mag[rv.indices[k]], std::abs(t));
        }
    }
    for (Index j = 0; j < lp.num_cols; ++j) {
        INFO("column " << j << ": reported " << rc[j] << ", c - A^T y "
                       << static_cast<double>(d[j]));
        CHECK(std::abs(rc[j] - d[j]) <= 1e-9L * std::max(1.0L, mag[j]));
    }
}

TEST_CASE("Regression #306: a clean-up that misses a row keeps the scaled optimum",
          "[lp_validity]") {
    // Audit cuts seed 45269, variant 1, round 1. The cold Optimal held its
    // rows but not its multipliers in the model's units; the unscaled
    // clean-up's Optimal left R2 at 0.0342467 over its side 0.0342187. The
    // scaled optimum is put back, and it certifies.
    requireCertifiedOptimal(literalLp(
        Sense::Minimize, 1.25,
        {0.265625, 0.12484375, -0.00021875, 34.53125, 0.0, 1357.8125, -0.00075000000000000002},
        {-kInf, 62.5, -7750, 0.1875, -0.0625, -0.037499999999999999, -1125},
        {kInf, 262.5, 1000, kInf, kInf, -0.037499999999999999, -1125},
        {-kInf, -0.015046874999999999, -kInf, 0.00054062499999999998 - 0.00027499999999999996,
         -kInf, -kInf},
        {kInf, -0.015046874999999999, 0.034218749999999999, 0.00054062499999999998,
         -58642805.359828077, -54881666.357542016},
        {{0, 0, 4.2500000000000003e-05},
         {0, 5, 0.01375},
         {1, 0, 3.7500000000000003e-05},
         {1, 1, 3.7499999999999997e-05},
         {1, 5, 0.48749999999999999},
         {2, 0, -0.0021250000000000002},
         {2, 1, -0.0002875},
         {2, 2, 2.5000000000000002e-06},
         {2, 3, -0.13750000000000001},
         {2, 5, -4.25},
         {2, 6, 2.0000000000000002e-05},
         {3, 0, 2.6250000000000004e-05},
         {3, 1, -3.7500000000000006e-07},
         {3, 6, 1.7499999999999999e-07},
         {4, 1, -3.75},
         {4, 2, 3250},
         {4, 4, -0.0037499999999999999},
         {4, 6, 38750},
         {5, 2, 15000},
         {5, 4, -0.000175},
         {5, 6, 1625}}));
}

// Infeasible, with a gap too thin for checkFarkas' 1e-9 margin: the ray is held
// to the getDualRay() contract only.
void requireInfeasible(const LpProblem& lp) {
    DualSimplexSolver solver;
    const LpResult res = solveLiteral(solver, lp);
    INFO(describe(lp));
    REQUIRE(res.status == Status::Infeasible);
    CHECK(checkFarkas(lp, solver.getDualRay(), true) == "");
}

TEST_CASE("Regression #602: a proved infeasibility is not traded for a point that misses",
          "[lp_validity]") {
    // Exactly infeasible: the equality needs x0 9e-9 above its bound. The
    // scaled Optimal sits on the bound and holds its rows relatively (9e-9 of
    // sides of 3.3e10), so it was put back over the clean-up's Infeasible,
    // with a row missed by 300.
    SECTION("seed 11329 reduced, one column") {
        requireCertifiedInfeasible(
            literalLp(Sense::Minimize, 0.0, {-333333323.3333334}, {-kInf}, {1.0000009899970308},
                      {-333334666.33383334, -kInf}, {-333334666.33383334, -33333366633.63334},
                      {{0, 0, -333334333.3333334}, {1, 0, -33333333333.633335}}));
    }
    SECTION("seed 11329 reduced, two columns: infeasible by 1.5e-12 of its terms") {
        requireInfeasible(literalLp(
            Sense::Minimize, 0.0, {-333333323.3333334, 0.0}, {-kInf, -3.0166656686666666},
            {kInf, -3.016665656663696}, {-333334666.33383334, -kInf, 6.049994},
            {-333334666.33383334, -33333366633.63334, 6.049994},
            {{0, 0, -333334333.3333334}, {1, 0, -33333333333.633335}, {2, 0, -3.0}, {2, 1, -3.0}}));
    }
    SECTION("seed 11329") {
        requireCertifiedInfeasible(literalLp(Sense::Minimize, 0.0, {10.0, -1.0, 0.0, -10000.0},
                                             {-kInf, -kInf, -kInf, -kInf}, {kInf, kInf, 97.0, 1e-4},
                                             {-0.47, -998.5, -kInf, 6.049994, -10000.00999},
                                             {-0.47, -998.5, -0.3, 6.049994, -10000.00999},
                                             {{0, 1, -1.0},
                                              {0, 2, -0.01},
                                              {1, 0, -1000.0},
                                              {1, 1, 3.0},
                                              {1, 3, -10000.0},
                                              {2, 0, -0.3},
                                              {2, 3, -1e6},
                                              {3, 0, -3.0},
                                              {3, 2, -3.0},
                                              {4, 0, -10000.0},
                                              {4, 3, 0.3}}));
    }
    // #621's infeas 21532, exactly infeasible. The ray r1 + 2e4 r3 proves a
    // gap of 9.85e-6 with terms of 2e7, a hundred times its round-off, but
    // 1e-12 of those terms refused it, and the clean-up put back a point that
    // misses r1 by 1e-5.
    SECTION("#670: a proof whose gap is 5e-13 of its terms") {
        requireInfeasible(literalLp(
            Sense::Minimize, 0.0, {-10000.0, -1.0, 0.5, 0.0, 1.0},
            {990.0, 100.0, 0.0, 0.4999999975, 0.5}, {kInf, 110.0, 5e-9, 0.5000000025, 0.5000000099},
            {-kInf, -94999.99999, 49.4, -1000.25, -kInf}, {-1.0, kInf, 49.4, kInf, -150.0},
            {{0, 2, -0.001},
             {0, 4, -2.0},
             {1, 1, -1000.0},
             {1, 3, 10000.0},
             {2, 0, -0.0001},
             {2, 3, 100.0},
             {2, 4, -1.0},
             {3, 1, -10.0},
             {3, 2, 0.001},
             {3, 3, -0.5},
             {4, 1, -2.0},
             {4, 3, 100.0}}));
    }
}

TEST_CASE("Regression #655: a ray that meets the contract but proves nothing is cleaned up",
          "[lp_validity]") {
    // Feasible, integer data, rows of 1e10. The scaled solve ended Infeasible
    // on a ray the contract admits: its margin is relative to the ray's terms.
    SECTION("feasible at (1, 1, 0); the ray's gap is exactly zero") {
        // The rows also hold within 1e-9 at (0, 1 + 1e-8, 2.1e-10), whose
        // objective, -3.3333e10, is 3% below the exact -32259591508: x2
        // enters r1 by 3.3e10. The simplex returns that tolerance optimum,
        // so the objective is not pinned, only the certificate.
        requireCertifiedOptimal(literalLp(
            Sense::Minimize, 0.0, {1073741825.0, -33333333333.0, -333334333.0}, {0.0, -kInf, 0.0},
            {1.0, 3.0, kInf}, {0.0, -4.0, -kInf, -333334336.0}, {0.0, -4.0, 300.0, -333334336.0},
            {{0, 2, -3.0},
             {1, 0, -7.0},
             {1, 1, 3.0},
             {1, 2, -33333333333.0},
             {2, 0, 333334333.0},
             {2, 1, -333334333.0},
             {2, 2, -1000.0},
             {3, 0, -3.0},
             {3, 1, -333334333.0},
             {3, 2, 1073741825.0}}));
    }
    SECTION("feasible at (-1, -1, 0, 2), every row tight; a free side's d_j is round-off") {
        const LpProblem lp =
            literalLp(Sense::Minimize, 0.0, {-1000.0, -1.0, -7.0, -1073741825.0},
                      {-2.0, -2.0, -kInf, -kInf}, {-1.0, -1.0, 2.0, 2.0},
                      {666668663.0, 2001.0, -kInf, -999.0}, {kInf, 2001.0, 3221225475.0, kInf},
                      {{0, 0, 3.0},
                       {0, 2, -1.0},
                       {0, 3, 333334333.0},
                       {1, 1, -1.0},
                       {1, 3, 1000.0},
                       {2, 0, -1073741825.0},
                       {2, 2, -333334333.0},
                       {2, 3, 1073741825.0},
                       {3, 0, 1000.0},
                       {3, 1, -7.0},
                       {3, 3, -3.0}});
        requireCertifiedOptimal(lp);
        DualSimplexSolver solver;
        CHECK(std::abs(solveLiteral(solver, lp).objective + 2147482649.0) <= 1e-12 * 2147482649.0);
    }
}

TEST_CASE("Regression #602: an approximate ray is no proof over a point that misses",
          "[lp_validity]") {
    // Feasible, with a scaled Optimal that misses a row by 3.8e-6; neither may
    // become Infeasible. The clean-up's ray meets its contract on both.
    DualSimplexSolver solver;
    SECTION("a column unbounded where the ray has 2^-32 of its terms: z = 16384") {
        const LpProblem lp =
            literalLp(Sense::Minimize, 0.0, {0.0, 1.0}, {1.0, 0.0}, {1.0, kInf}, {0x1p20 + 0x1p-18},
                      {kInf}, {{0, 0, 0x1p20}, {0, 1, 0x1p-32}});
        CHECK(solveLiteral(solver, lp).status != Status::Infeasible);
    }
    SECTION("scaling drops the entry that makes it feasible: z = 0.25") {
        const LpProblem lp = literalLp(Sense::Minimize, 0.0, {0.0, 1.0}, {1.0, 0.0}, {1.0, kInf},
                                       {0x1p20 + 0x1p-18, -kInf}, {kInf, 0x1p54},
                                       {{0, 0, 0x1p20}, {0, 1, 0x1p-16}, {1, 1, 0x1p54}});
        CHECK(solveLiteral(solver, lp).status != Status::Infeasible);
    }
    // The second row less the first is 2^-34 z >= 2^-18, so z >= 2^16; x free.
    // Scaling and unscaling round the two entries of z, which differ by an
    // ulp, so the ray's d_z can come out exactly zero, and z is unbounded on
    // the side that d_z's round-off reaches.
    const auto rounded_equal = [](Real z_lower) {
        constexpr Real a = 0x1p20;
        return literalLp(Sense::Minimize, 0.0, {0.0, 1.0}, {-kInf, z_lower}, {kInf, kInf},
                         {a, a + 0x1p-18}, {a, kInf},
                         {{0, 0, a}, {0, 1, 500000.0}, {1, 0, a}, {1, 1, 500000.0 + 0x1p-34}});
    };
    SECTION("scaling rounds two entries equal: z free") {
        CHECK(solveLiteral(solver, rounded_equal(-kInf)).status != Status::Infeasible);
    }
    SECTION("scaling rounds two entries equal: z >= 0") {
        CHECK(solveLiteral(solver, rounded_equal(0.0)).status != Status::Infeasible);
    }
}

TEST_CASE("Regression #602: an entry addCols drops is no proof either", "[lp_validity]") {
    // The z = 0.25 model above with z added by addCols(), whose own scaling
    // drops z's small entry in the first row.
    DualSimplexSolver solver;
    solver.setVerbose(false);
    solver.setIterationLimit(10000);
    solver.load(literalLp(Sense::Minimize, 0.0, {0.0}, {1.0}, {1.0}, {0x1p20 + 0x1p-18, -kInf},
                          {kInf, 0x1p54}, {{0, 0, 0x1p20}}));
    const std::vector<Index> starts = {0};
    const std::vector<Index> rows = {0, 1};
    const std::vector<Real> values = {0x1p-16, 0x1p54};
    const std::vector<Real> obj = {1.0};
    const std::vector<Real> lower = {0.0};
    const std::vector<Real> upper = {kInf};
    solver.addCols(starts, rows, values, obj, lower, upper);
    CHECK(solver.solve().status != Status::Infeasible);
}

TEST_CASE("Regression #682: exactly infeasible sweep LPs on the dual simplex", "[lp_validity]") {
    MipSolver mip;
    mip.setVerbose(false);
    SECTION("seed3469: a proof that needs a bound implied through a free column") {
        // r2, r3 and r4 give 4.999995 <= x1 <= 4.99999499900005; the ray
        // 204.1 r2 + r3 + 102040.9 r4 proves a gap of 1e-3 against round-off
        // of 1e-8. Its d_1 straddles zero within round-off, so it needs an
        // upper bound on x1, which no row implies over the model's bounds,
        // only over the free x0's implied ones. Refused, the clean-up put
        // back the scaled point, which misses r3 by 1e-3.
        const LpProblem lp = literalLp(
            Sense::Minimize, 0.0, {0.0, 1000.0, 10.0}, {-kInf, -95.0, -103.0}, {kInf, kInf, 97.001},
            {-kInf, -3.0050030000000003, 2499.9975, -5000024.99897, 43.999956},
            {3000004.0, -3.0050030000000003 + 1.0020030000000002, kInf, kInf, 43.999956},
            {{0, 0, -1000000.0},
             {0, 2, 1.0},
             {1, 0, 0.001},
             {1, 1, -1.0},
             {1, 2, -1.0},
             {2, 0, -1000.0},
             {2, 1, -100.0},
             {3, 0, 10.0},
             {3, 1, -1000000.0},
             {4, 0, 2.0},
             {4, 1, 10.0}});
        // The gap is 1e-10 of the ray's terms, under checkFarkas' 1e-9.
        requireInfeasible(lp);
        mip.load(lp);
        CHECK(mip.solve().status == Status::Infeasible);
    }
    SECTION("seed17472: infeasible below round-off, Optimal accepted") {
        // x1 must exceed its bound of 1000 by 9.4e-13 (a few ulps). Rows
        // alone need a miss of 9.4e-7. The Farkas sum 1e6 r2 + r0 has a gap
        // of 0.97 on terms of 1e15, whose data round-off is about as large,
        // so no proof beyond round-off exists, and an Optimal stands if its
        // point is within the dual's check: kUnscaledAbsTol or
        // kResolvableRelTol (1e-12) of the row's 1e9 terms (r2 is missed by
        // 1.06e-6 today). Infeasible is right too, and ends the check.
        const LpProblem lp =
            literalLp(Sense::Minimize, 0.0, {-1.0, 0.0}, {-kInf, -kInf}, {kInf, 1000.0},
                      {-kInf, 999999991.0, -1000000000.03}, {-970000.96999, kInf, -1000000000.03},
                      {{0, 0, -10000.0},
                       {0, 1, -1000.0},
                       {1, 0, 3.0},
                       {1, 1, 1000000.0},
                       {2, 0, 0.01},
                       {2, 1, -1000000.0}});
        DualSimplexSolver solver;
        const LpResult res = solveLiteral(solver, lp);
        if (res.status == Status::Infeasible) {
            return;
        }
        REQUIRE(res.status == Status::Optimal);
        CHECK(std::abs(res.objective - 2.999903001) <= 1e-8);
        const std::vector<Real> x = solver.getPrimalValues();
        for (Index i = 0; i < lp.num_rows; ++i) {
            CAPTURE(i);
            const auto rv = lp.matrix.row(i);
            Real act = 0.0;
            Real mag = 0.0;
            for (Index k = 0; k < rv.size(); ++k) {
                const Real t = rv.values[k] * x[static_cast<std::size_t>(rv.indices[k])];
                act += t;
                mag = std::max(mag, std::abs(t));
            }
            const Real tol = std::max(1e-6, 1e-12 * mag);
            CHECK(act >= lp.row_lower[i] - tol);
            CHECK(act <= lp.row_upper[i] + tol);
        }
        CHECK(x[1] <= 1000.0);
        mip.load(lp);
        const Status mip_status = mip.solve().status;
        CHECK((mip_status == Status::Optimal || mip_status == Status::Infeasible));
    }
}

// An Infeasible whose ray fails the contract after the unscaled clean-up is
// withdrawn to Error, with no ray left to read (#318).
void requireErrorWithoutRay(const LpProblem& lp) {
    DualSimplexSolver solver;
    solver.setOptions(mipx::test::plainDualOptions());
    const LpResult res = solveLiteral(solver, lp);
    INFO(describe(lp));
    REQUIRE(res.status == Status::Error);
    CHECK(solver.getDualRay().empty());
}

TEST_CASE("Regression #305: a cold Farkas ray that fails in the model's units is cleaned up",
          "[lp_validity]") {
    // Audit cuts seed 63, scaled degenerate max, round 0. The cold Infeasible's
    // ray failed the contract in the model's units; the unscaled clean-up
    // re-solves from its basis and returns a ray that certifies.
    const LpProblem lp = literalLp(
        Sense::Maximize, 1.5,
        {-2531.25, 875, -19.53125, 0.026718749999999999, 0.0049687500000000001},
        {-kInf, -0.0015, -kInf, -kInf, -kInf}, {kInf, 0.00087500000000000002, kInf, -225, kInf},
        {-kInf, 0.515625, -74.6875, 165, -kInf, 0.0017875, -kInf, -3875, 7276265.8105204403},
        {9375, 0.515625, -74.6875, kInf, kInf, kInf, 35.625, kInf, kInf},
        {{0, 0, -1750000},
         {0, 3, -18.75},
         {0, 4, 2.75},
         {1, 4, 0.00027500000000000002},
         {2, 1, -6250},
         {2, 2, -200},
         {2, 4, -0.0074999999999999997},
         {3, 1, -16250},
         {3, 2, 225},
         {3, 3, -0.27500000000000002},
         {4, 0, 36250000},
         {4, 1, 1250000},
         {4, 3, -12.5},
         {5, 0, -0.025000000000000001},
         {5, 2, 0.0035000000000000001},
         {5, 3, -2.5000000000000002e-06},
         {6, 0, 25000},
         {6, 1, -23750},
         {7, 0, 2250000},
         {7, 1, -1750000},
         {7, 2, -13750},
         {7, 3, -23.75},
         {7, 4, -3.75},
         {8, 0, -0.0047499999999999999},
         {8, 4, 3750}});
    requireCertifiedInfeasible(lp);

    // With a budget that ends inside the clean-up, its limit is no verdict
    // and its point no bound: Error, not IterLimit. A budget that ends in
    // the scaled solve is that solve's IterLimit; the scaled solve reaches a
    // verdict only with iterations left, so the clean-up always gets some,
    // and only a budget cut inside it gives Error.
    DualSimplexSolver first;
    first.setOptions(mipx::test::plainDualOptions());
    const LpResult full = solveLiteral(first, lp);
    REQUIRE(full.status == Status::Infeasible);
    int errors = 0;
    for (Int limit = 1; limit < full.iterations; ++limit) {
        DualSimplexSolver cut_short;
        cut_short.setOptions(mipx::test::plainDualOptions());
        cut_short.setVerbose(false);
        cut_short.setIterationLimit(limit);
        cut_short.load(lp);
        const LpResult res = cut_short.solve();
        INFO("iteration limit " << limit);
        CHECK((res.status == Status::IterLimit || res.status == Status::Error));
        CHECK(cut_short.getDualRay().empty());
        errors += res.status == Status::Error ? 1 : 0;
    }
    CHECK(errors > 0);

    // On the options a MIP's LPs run on, no limit gives a verdict either.
    const auto limitedMip = [&](Int limit) {
        DualSimplexSolver solver;
        solver.setOptions(nodeLpOptions());
        solver.setVerbose(false);
        solver.setIterationLimit(limit);
        solver.load(lp);
        const LpResult res = solver.solve();
        return std::pair{res, solver.getDualRay().empty()};
    };
    const LpResult mip_full = limitedMip(10000).first;
    REQUIRE(mip_full.status == Status::Infeasible);
    for (Int limit = 0; limit < mip_full.iterations; ++limit) {
        const auto [res, no_ray] = limitedMip(limit);
        INFO("mip(), iteration limit " << limit << " of " << mip_full.iterations);
        CHECK((res.status == Status::IterLimit || res.status == Status::Error));
        CHECK(no_ray);
    }
}

TEST_CASE("Regression #305: a cold Infeasible on a feasible model is withdrawn to Error",
          "[lp_validity]") {
    // Audit cuts seed 44, scaled max, round 0. The model is feasible (HiGHS:
    // Optimal); it needs the free x2 near 2.3e7 against coefficients of
    // 0.0026 and 2.75e8, and the cold solve skipped that pivot as round-off.
    // Its ray leaves d2 = -0.0026 on x2, which has no bound, in the scaled
    // and the unscaled solve alike.
    requireErrorWithoutRay(literalLp(
        Sense::Maximize, -5.625, {-0.0, -0.12, -82500}, {-625, -612.5, -kInf}, {150, -112.5, kInf},
        {-181.25, -0.10312500000000001, -kInf, -kInf, 2357403.6549608898},
        {-56.25, kInf, -253.75, 114062.5, kInf},
        {{0, 0, 0.5},
         {1, 2, 1750.0000000000002},
         {2, 0, 0.47500000000000003},
         {2, 1, 0.23750000000000002},
         {2, 2, -487500},
         {3, 1, -400},
         {3, 2, -275000000},
         {4, 1, -3750},
         {4, 2, 0.0026250000000000002}}));
}

TEST_CASE("Regression #305: a Farkas ray lost to round-off is withdrawn to Error",
          "[lp_validity]") {
    // Audit cuts seed 4293, scaled min, round 1. The model is infeasible
    // (HiGHS agrees), but the ray leaves d4 = -8.75e-5 on x4, which has no
    // upper bound, after the clean-up too: no certificate, so no verdict.
    requireErrorWithoutRay(
        literalLp(Sense::Minimize, 3.875,
                  {0.0026046875000000002, -9.046875, -0.0061875000000000003, -3187.5, 86406.25,
                   -1.0625, 4187.5},
                  {-13750, 1.75, 625, -0.0032499999999999999, 5.0000000000000002e-05, -kInf, -kInf},
                  {kInf, 1.75, 4875, -0.0032499999999999999, kInf, kInf, -0.00062500000000000001},
                  {-151875, -kInf, -939.0625, -kInf, -kInf},
                  {-151875, -0.234375, -939.0625, 34406.269001280452, -5307395.7057410125},
                  {{0, 0, 4.625},
                   {0, 1, -2500},
                   {0, 4, 400000000},
                   {0, 5, 12500},
                   {0, 6, 43750000},
                   {1, 0, -3.7500000000000003e-05},
                   {1, 1, 0.26250000000000001},
                   {1, 3, 325},
                   {1, 5, 0.087500000000000008},
                   {2, 0, 0.035000000000000003},
                   {2, 2, -0.35000000000000003},
                   {2, 3, 175000},
                   {2, 4, 125000},
                   {2, 5, -37.5},
                   {2, 6, -137500},
                   {3, 0, -4.875},
                   {3, 1, -17500},
                   {3, 2, -0.32500000000000001},
                   {3, 4, -0.10000000000000001},
                   {4, 0, 362.5},
                   {4, 2, -0.0046249999999999998},
                   {4, 4, -8.7499999999999999e-05},
                   {4, 6, -4.625}}));
}

TEST_CASE("Regression #305: a Farkas ray on the round-off threshold is no proof", "[lp_validity]") {
    // Audit cuts seed 59370, scaled degenerate min, round 0 (HiGHS:
    // Unbounded, so feasible). The ray is R5 alone, which leaves d5 = 0.0005
    // on the free x5 against terms of 5000: exactly kPivotTol of them, which
    // a double check rounds onto the threshold and passed.
    requireErrorWithoutRay(literalLp(Sense::Minimize, 5.125,
                                     {-0.084687499999999999, 0.0028437499999999999, 35,
                                      0.0079843750000000002, 0.00056875000000000003, -898.4375},
                                     {62.5, -kInf, -kInf, -2000, 3750, -kInf},
                                     {125, -500, kInf, kInf, kInf, kInf},
                                     {-kInf, 80625, -36875, -kInf, -kInf, 10241014.322327748},
                                     {0.12625, 80625, kInf, kInf, 12.03125, kInf},
                                     {{0, 2, -0.050000000000000003},
                                      {0, 3, -4.8750000000000006e-05},
                                      {0, 4, 2.7500000000000004e-06},
                                      {0, 5, 4.125},
                                      {1, 0, -250},
                                      {1, 1, -32.5},
                                      {1, 2, -350000},
                                      {1, 3, -42.5},
                                      {1, 5, 3000000},
                                      {2, 0, -387.5},
                                      {2, 4, 2.625},
                                      {2, 5, -1000000},
                                      {3, 2, -62500},
                                      {3, 3, -37.5},
                                      {3, 4, 1.5},
                                      {3, 5, -375000},
                                      {4, 0, 0.36249999999999999},
                                      {4, 3, 0.021250000000000002},
                                      {5, 1, 625},
                                      {5, 3, -5000},
                                      {5, 5, -0.00050000000000000001}}));
    // Audit cuts seed 2367, scaled degenerate max, round 0. The ray is R7
    // alone, whose 0.00025 on the free x2 is kPivotTol of its 2500 on x0; read
    // back through the scales, that tie fell under the threshold.
    requireErrorWithoutRay(literalLp(
        Sense::Maximize, -7.25,
        {0.0014375, -292.1875, 74843.75, 0.059375000000000004, 500, -0.0050000000000000001},
        {12500, -kInf, -kInf, -kInf, -0.0036250000000000002, -2500},
        {22500, 0.037499999999999999, kInf, -20, -0.0036250000000000002, -2500},
        {-46093.75, -0.008984375000000001, 1171.875, 83593.75, -kInf, -kInf, 127656.25, -kInf},
        {-46093.75, -0.0069843750000000001, 1171.875, kInf, kInf, kInf, 141406.25,
         29360547.152363472},
        {{0, 0, -4.75},
         {0, 2, -287500000},
         {0, 3, -125},
         {1, 0, 5.0000000000000004e-08},
         {1, 4, 2.375},
         {2, 1, 387500},
         {2, 2, 16250000},
         {2, 3, 325},
         {2, 5, 2.5},
         {3, 0, -4.125},
         {3, 1, 2500000},
         {3, 2, -137500000},
         {3, 5, -25},
         {4, 0, -4.5000000000000006e-08},
         {4, 2, -4.75},
         {4, 4, 0.050000000000000003},
         {4, 5, 4.8749999999999999e-07},
         {5, 0, 0.0035000000000000001},
         {5, 1, -1125},
         {5, 2, 312500},
         {5, 4, -46250},
         {6, 0, 5},
         {6, 1, -5000000},
         {6, 2, 262500000},
         {6, 3, 125},
         {6, 4, -45000000},
         {6, 5, -46.25},
         {7, 0, 2500},
         {7, 2, 0.00025000000000000001},
         {7, 3, -0.018749999999999999},
         {7, 4, -0.0013749999999999999},
         {7, 5, -5}}));
}

TEST_CASE("Regression #278: cost perturbation leaves a certified optimum on a dual-degenerate LP",
          "[lp_validity]") {
    // A capacitated transportation LP whose costs take three values, so most
    // optimal bases tie and the dual simplex meets zero reduced costs on
    // nearly every pivot: the degeneracy that made it stall on Netlib. The
    // cold solve perturbs the costs and takes the perturbation off at the
    // end; the answer must be certified against the costs as loaded, and
    // match the solve without perturbation.
    constexpr Index kSupply = 4;
    constexpr Index kDemand = 5;
    const std::vector<Real> supply = {7.0, 5.0, 6.0, 4.0};
    for (const Sense sense : {Sense::Minimize, Sense::Maximize}) {
        std::vector<Real> obj;
        std::vector<Triplet> entries;
        for (Index i = 0; i < kSupply; ++i) {
            for (Index j = 0; j < kDemand; ++j) {
                const Index col = i * kDemand + j;
                const Real c = (i + j) % 3 == 0 ? 0.0 : 1.0 + static_cast<Real>((i + j) % 2);
                obj.push_back(sense == Sense::Minimize ? c : -c);
                entries.push_back({i, col, 1.0});
                entries.push_back({kSupply + j, col, 1.0});
            }
        }
        const auto n = static_cast<std::size_t>(kSupply * kDemand);
        std::vector<Real> rl(static_cast<std::size_t>(kSupply), -kInf);
        std::vector<Real> ru = supply;
        rl.resize(static_cast<std::size_t>(kSupply + kDemand), 4.0);
        ru.resize(static_cast<std::size_t>(kSupply + kDemand), kInf);
        const LpProblem lp = literalLp(sense, 0.0, obj, std::vector<Real>(n, 0.0),
                                       std::vector<Real>(n, 3.0), rl, ru, entries);
        INFO("sense " << (sense == Sense::Minimize ? "min" : "max"));

        std::vector<Real> objective;
        for (const bool perturb : {true, false}) {
            INFO("cost perturbation " << perturb);
            DualSimplexSolver solver;
            DualSimplexOptions options = solver.getOptions();
            options.enable_cost_perturbation = perturb;
            solver.setOptions(options);
            const LpResult res = solveLiteral(solver, lp);
            REQUIRE(res.status == Status::Optimal);
            CHECK(checkOptimal(lp, solver.getPrimalValues(), solver.getDualValues(),
                               res.objective) == "");
            objective.push_back(res.objective);
        }
        CHECK(std::abs(objective[0] - objective[1]) <= 1e-9);
    }
}

TEST_CASE("Regression #245: observed incumbents hold the model as loaded", "[lp_validity]") {
    // A model of the #244 sweep: presolved, its root LP incumbent held the
    // reduced model but missed row 2 of this one by 1.24e-6.
    const std::uint32_t seed = 14373;
    const int variant = 5;
    Rng rng(500000U + seed * 8U + static_cast<std::uint32_t>(variant));
    Generated g = generateOptimal(rng, optionsFor(variant));
    for (Index j = 0; j < g.lp.num_cols; ++j) {
        if (rng.coin(0.6)) {
            g.lp.col_type[j] = VarType::Integer;
        }
    }
    const LpProblem& lp = g.lp;
    MipSolver solver;
    solver.setVerbose(false);
    solver.setNumThreads(1);
    solver.setNodeLimit(300);
    solver.setTimeLimit(60.0);
    Int observed = 0;
    // The gate's own test: every bound and row to 1e-6, integers to 1e-6.
    constexpr Real kTol = 1e-6;
    solver.setIncumbentObserver([&](const std::vector<Real>& x, const std::string& source) {
        ++observed;
        INFO("source " << source);
        REQUIRE(static_cast<Index>(x.size()) == lp.num_cols);
        for (Index j = 0; j < lp.num_cols; ++j) {
            CHECK(x[j] >= lp.col_lower[j] - kTol);
            CHECK(x[j] <= lp.col_upper[j] + kTol);
            if (lp.col_type[j] != VarType::Continuous) {
                CHECK(std::abs(x[j] - std::round(x[j])) <= kTol);
            }
        }
        for (Index i = 0; i < lp.num_rows; ++i) {
            const auto row = lp.matrix.row(i);
            Real activity = 0.0;
            for (Index k = 0; k < row.size(); ++k) {
                activity += row.values[k] * x[row.indices[k]];
            }
            INFO("row " << i << " activity " << activity);
            CHECK(activity >= lp.row_lower[i] - kTol);
            CHECK(activity <= lp.row_upper[i] + kTol);
        }
    });
    solver.load(lp);
    const auto result = solver.solve();
    CHECK(result.status == Status::Optimal);
    CHECK(observed > 0);
}

TEST_CASE("LP validity: barrier gives no wrong status on generated LPs", "[lp_validity]") {
    // Seeds 83 (variant 5) and 90 (variant 6) of the optimal shape crashed
    // in crossover (#239).
    Audit audit;
    for (const Shape shape : kShapes) {
        for (std::uint32_t seed = 0; seed < 100; ++seed) {
            for (int variant = 0; variant < 8; ++variant) {
                const Generated g = generate(shape, seed, variant);
                BarrierSolver solver;
                BarrierOptions opts;
                opts.verbose = false;
                solver.setOptions(opts);
                solver.load(g.lp);
                ++audit.models;
                checkStatus(solver, g, tagFor(shapeName(shape), seed, variant), kObjRel, audit);
            }
        }
    }
    report(audit);
}

TEST_CASE("LP validity: PDLP gives no wrong status on generated LPs", "[lp_validity]") {
    // Rays were accepted on absolute tolerances: Optimal and Unbounded
    // models came back Infeasible or Unbounded, and the dual ray took the
    // objective's sign, so no maximization was found infeasible (#239).
    // Termination compared residual norms with the norm of c, which hid the
    // dual infeasibility of an unbounded model (#239, #205).
    Audit audit;
    int proved = 0;
    for (const Shape shape : kShapes) {
        for (std::uint32_t seed = 0; seed < kPdlpSeeds; ++seed) {
            for (int variant = 0; variant < 8; ++variant) {
                const Generated g = generate(shape, seed, variant);
                PdlpSolver solver;
                solver.setOptions(pdlpOptions());
                solver.load(g.lp);
                ++audit.models;
                const Status st = checkStatus(solver, g, tagFor(shapeName(shape), seed, variant),
                                              kPdlpObjRel, audit);
                if (g.shape != Shape::Optimal &&
                    st == (g.shape == Shape::Infeasible ? Status::Infeasible : Status::Unbounded)) {
                    ++proved;
                }
            }
        }
    }
    report(audit);
    // At least 3 in 4 of the infeasible and unbounded models are proved
    // within the budget (1504 of 1600 when written; 1490 since a primal ray
    // also needs a feasible point, #246).
    CHECK(proved >= static_cast<int>(kPdlpSeeds) * 12);
}
