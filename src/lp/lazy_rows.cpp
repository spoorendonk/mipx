#include "mipx/lazy_rows.h"

#include "mipx/presolve.h"
#include "mipx/solve_clock.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <functional>
#include <numeric>
#include <string>
#include <utility>

namespace mipx {

namespace {

using Clock = SolveClock;

double secondsSince(Clock::time_point start) {
    return std::chrono::duration<double>(Clock::now() - start).count();
}

/// Rows are scanned for violations above this, in their own units or their
/// norm's when that is below 1; a point is taken when every row of the full
/// LP holds to the 1e-6 below.
constexpr Real kViolation = 1e-7;
constexpr Real kPointTolerance = 1e-6;

/// std::clamp, defined for crossed bounds too (an infeasible LP's).
Real clip(Real v, Real lower, Real upper) {
    return std::min(std::max(v, lower), upper);
}

bool isFree(const LpProblem& lp, Index i) {
    return lp.row_lower[i] <= -kInf && lp.row_upper[i] >= kInf;
}

/// A row that may be left out: no equality, no side that is infinite the
/// wrong way.
bool isInequality(const LpProblem& lp, Index i) {
    return !isFree(lp, i) && lp.row_lower[i] != lp.row_upper[i] && lp.row_lower[i] < kInf &&
           lp.row_upper[i] > -kInf;
}

/// Row @p i's activity at @p x; @p largest is its largest term.
Real activity(const LpProblem& lp, Index i, const std::vector<Real>& x, Real* largest = nullptr) {
    const auto row = lp.matrix.row(i);
    Real sum = 0.0;
    Real big = 0.0;
    for (Index t = 0; t < row.size(); ++t) {
        const Real v = row.values[t] * x[row.indices[t]];
        sum += v;
        big = std::max(big, std::abs(v));
    }
    if (largest != nullptr) {
        *largest = big;
    }
    return sum;
}

/// A point near the optimum: PDHG, averaged over the last half of its
/// iterations. Stops early when @p deadline passes.
std::vector<Real> approximatePoint(const LpProblem& lp, Int iterations, const Deadline& deadline) {
    const Index m = lp.num_rows;
    const Index n = lp.num_cols;
    const Real sense = lp.sense == Sense::Maximize ? -1.0 : 1.0;
    std::vector<Real> x(n);
    std::vector<Real> extrapolated(n);
    std::vector<Real> y(m, 0.0);
    std::vector<Real> ax(m);
    std::vector<Real> aty(n);
    std::vector<Real> average(n, 0.0);
    std::vector<Real> tau(n, 0.0);
    std::vector<Real> sigma(m, 0.0);
    for (Index i = 0; i < m; ++i) {
        const auto row = lp.matrix.row(i);
        for (Index t = 0; t < row.size(); ++t) {
            tau[row.indices[t]] += std::abs(row.values[t]);
            sigma[i] += std::abs(row.values[t]);
        }
    }
    Real cost_norm = 0.0;
    Real side_norm = 0.0;
    for (Index j = 0; j < n; ++j) {
        cost_norm += lp.obj[j] * lp.obj[j];
    }
    for (Index i = 0; i < m; ++i) {
        const Real side = std::isfinite(lp.row_lower[i])   ? lp.row_lower[i]
                          : std::isfinite(lp.row_upper[i]) ? lp.row_upper[i]
                                                           : 0.0;
        side_norm += side * side;
    }
    const Real weight = std::clamp(
        cost_norm > 0.0 && side_norm > 0.0 ? std::sqrt(cost_norm / side_norm) : 1.0, 1e-3, 1e3);
    for (Index j = 0; j < n; ++j) {
        tau[j] = tau[j] > 0.0 ? 1.0 / (tau[j] * weight) : 1.0 / weight;
        x[j] = clip(0.0, lp.col_lower[j], lp.col_upper[j]);
    }
    for (Index i = 0; i < m; ++i) {
        sigma[i] = sigma[i] > 0.0 ? weight / sigma[i] : weight;
    }
    Int averaged = 0;
    for (Int k = 0; k < iterations; ++k) {
        if (deadline.passed()) {
            break;
        }
        lp.matrix.multiplyTranspose(y, aty);
        for (Index j = 0; j < n; ++j) {
            const Real next = clip(x[j] - tau[j] * (sense * lp.obj[j] + aty[j]), lp.col_lower[j],
                                   lp.col_upper[j]);
            extrapolated[j] = 2.0 * next - x[j];
            x[j] = next;
        }
        lp.matrix.multiply(extrapolated, ax);
        for (Index i = 0; i < m; ++i) {
            const Real v = y[i] + sigma[i] * ax[i];
            y[i] = v - sigma[i] * clip(v / sigma[i], lp.row_lower[i], lp.row_upper[i]);
        }
        if (k >= iterations / 2) {
            ++averaged;
            for (Index j = 0; j < n; ++j) {
                average[j] += x[j];
            }
        }
    }
    if (averaged == 0) {
        return x;
    }
    for (Real& v : average) {
        v /= averaged;
    }
    return average;
}

/// The rows to leave out: those with no side, and the inequality rows that
/// approximatePoint() holds by a relative slack above the threshold.
std::vector<bool> omittedRows(const LpProblem& lp, const LazyRowsOptions& options,
                              const Deadline& deadline) {
    const auto x = approximatePoint(lp, options.pdhg_iterations, deadline);
    std::vector<bool> omitted(lp.num_rows, false);
    for (Index i = 0; i < lp.num_rows; ++i) {
        if (isFree(lp, i)) {
            omitted[i] = true;
            continue;
        }
        if (!isInequality(lp, i)) {
            continue;
        }
        Real largest = 0.0;
        const Real at = activity(lp, i, x, &largest);
        if (!std::isfinite(at)) {
            continue;
        }
        Real slack = kInf;
        if (std::isfinite(lp.row_lower[i])) {
            slack = std::min(slack, (at - lp.row_lower[i]) /
                                        std::max({1.0, largest, std::abs(lp.row_lower[i])}));
        }
        if (std::isfinite(lp.row_upper[i])) {
            slack = std::min(slack, (lp.row_upper[i] - at) /
                                        std::max({1.0, largest, std::abs(lp.row_upper[i])}));
        }
        omitted[i] = slack > options.slack_threshold;
    }
    return omitted;
}

/// @p lp with only @p rows, in that order.
LpProblem subProblem(const LpProblem& lp, const std::vector<Index>& rows) {
    LpProblem sub;
    sub.name = lp.name;
    sub.sense = lp.sense;
    sub.obj_offset = lp.obj_offset;
    sub.num_cols = lp.num_cols;
    sub.obj = lp.obj;
    sub.col_lower = lp.col_lower;
    sub.col_upper = lp.col_upper;
    sub.col_type = lp.col_type;
    sub.col_semi_lower = lp.col_semi_lower;
    sub.col_names = lp.col_names;
    sub.num_rows = static_cast<Index>(rows.size());
    std::vector<Triplet> entries;
    for (Index k = 0; k < sub.num_rows; ++k) {
        const Index i = rows[k];
        const auto row = lp.matrix.row(i);
        for (Index t = 0; t < row.size(); ++t) {
            entries.push_back({k, row.indices[t], row.values[t]});
        }
        sub.row_lower.push_back(lp.row_lower[i]);
        sub.row_upper.push_back(lp.row_upper[i]);
        sub.row_names.push_back("r" + std::to_string(i));
    }
    sub.matrix = SparseMatrix(sub.num_rows, lp.num_cols, std::move(entries));
    return sub;
}

/// The rows of @p lp that are left out and violated at @p x (or cut the ray
/// @p x), the most violated first by their norm.
std::vector<std::pair<Real, Index>> violatedRows(const LpProblem& lp, const std::vector<bool>& in,
                                                 const std::vector<Real>& norm,
                                                 const std::vector<Real>& x, bool ray) {
    std::vector<std::pair<Real, Index>> violated;
    for (Index i = 0; i < lp.num_rows; ++i) {
        if (in[i]) {
            continue;
        }
        const Real at = activity(lp, i, x);
        Real miss = 0.0;
        if (std::isfinite(lp.row_lower[i])) {
            miss = std::max(miss, (ray ? 0.0 : lp.row_lower[i]) - at);
        }
        if (std::isfinite(lp.row_upper[i])) {
            miss = std::max(miss, at - (ray ? 0.0 : lp.row_upper[i]));
        }
        if (miss > kViolation * std::min(1.0, norm[i])) {
            violated.emplace_back(miss / norm[i], i);
        }
    }
    return violated;
}

}  // namespace

LazyRowsResult solveLazyRows(const LpProblem& lp, DualSimplexSolver& solver,
                             const LazyRowsOptions& options) {
    const auto start = Clock::now();
    const Int iteration_limit = solver.getIterationLimit();
    // The caller's limits are put back on every way out, a throw included.
    struct Restore {
        DualSimplexSolver& solver;
        DualSimplexOptions options;
        Int limit;
        ~Restore() {
            solver.setOptions(options);
            solver.setIterationLimit(limit);
        }
    };
    const Restore restore{solver, solver.getOptions(), iteration_limit};
    const DualSimplexOptions& given = restore.options;
    // One deadline for detection and every solve.
    const Deadline deadline = Deadline::after(given.max_solve_seconds, start)
                                  .limitBy(given.deadline)
                                  .orStop(given.stop_flag);
    DualSimplexOptions limited = given;
    limited.max_solve_seconds = -1.0;
    limited.deadline = deadline;
    solver.setOptions(limited);
    const auto solveOnce = [&] {
        LpResult result = solver.solve();
        if (options.after_solve) {
            options.after_solve(solver);
        }
        return result;
    };
    LazyRowsResult out;
    LazyRowsStats& stats = out.stats;
    // Iterations and work of every solve so far; the result's are added last.
    Int iterations = 0;
    double work = 0.0;
    const auto finish = [&] {
        out.result.iterations += iterations;
        out.result.work_units += work;
    };
    // The limits passed: no answer.
    const auto stop = [&] {
        out.result = LpResult{};
        out.result.status =
            deadline.remainingSeconds() == 0.0 ? Status::TimeLimit : Status::IterLimit;
        finish();
    };
    // The full LP from scratch, its answer whatever it is.
    const auto solveFull = [&](LazyRowsStats::Outcome why) {
        if (deadline.passed()) {
            stop();
            return;
        }
        stats.outcome = why;
        stats.final_rows = lp.num_rows;
        solver.setIterationLimit(std::max<Int>(0, iteration_limit - iterations));
        solver.load(lp);
        out.result = solveOnce();
        if (out.result.status == Status::Optimal) {
            out.primals = solver.getPrimalValues();
            out.duals = solver.getDualValues();
            out.basis = solver.getBasis();
        }
        finish();
    };

    const Index m = lp.num_rows;
    const auto tooFew = [&](Index left_out) {
        return left_out == 0 || static_cast<Real>(left_out) < options.min_omitted_share * m;
    };
    Index candidates = 0;
    for (Index i = 0; i < m; ++i) {
        candidates += isFree(lp, i) || isInequality(lp, i) ? 1 : 0;
    }
    std::vector<bool> omitted;
    if (!tooFew(candidates)) {
        // At most a tenth of the time goes to the point.
        const Deadline detect =
            deadline.limitBy(Deadline::after(0.1 * given.max_solve_seconds, start));
        omitted = omittedRows(lp, options, detect);
    }
    stats.detect_seconds = secondsSince(start);
    if (tooFew(static_cast<Index>(std::count(omitted.begin(), omitted.end(), true)))) {
        stats.initial_rows = m;
        solveFull(LazyRowsStats::Outcome::TooFewOmitted);
        return out;
    }
    stats.initial_rows = m - static_cast<Index>(std::count(omitted.begin(), omitted.end(), true));
    if (deadline.passed()) {
        stop();
        return out;
    }

    std::vector<Real> norm(m, 1.0);
    for (Index i = 0; i < m; ++i) {
        const auto row = lp.matrix.row(i);
        const Real sum = std::transform_reduce(row.values.begin(), row.values.end(), 0.0,
                                               std::plus<>{}, [](Real v) { return v * v; });
        norm[i] = sum > 0.0 ? std::sqrt(sum) : 1.0;
    }
    std::vector<bool> in(m, false);
    std::vector<Index> rows;  // the relaxation's, in the solver's order
    for (Index i = 0; i < m; ++i) {
        if (!omitted[i]) {
            in[i] = true;
            rows.push_back(i);
        }
    }
    stats.initial_rows = static_cast<Index>(rows.size());
    solver.load(subProblem(lp, rows));

    // Adds the rows to the LP, basic logicals, in index order.
    const auto add = [&](std::vector<Index> which) {
        std::ranges::sort(which);
        std::vector<Index> starts;
        std::vector<Index> indices;
        std::vector<Real> values;
        std::vector<Real> lower;
        std::vector<Real> upper;
        for (const Index i : which) {
            starts.push_back(static_cast<Index>(indices.size()));
            const auto row = lp.matrix.row(i);
            indices.insert(indices.end(), row.indices.begin(), row.indices.end());
            values.insert(values.end(), row.values.begin(), row.values.end());
            lower.push_back(lp.row_lower[i]);
            upper.push_back(lp.row_upper[i]);
            in[i] = true;
            rows.push_back(i);
        }
        solver.addRows(starts, indices, values, lower, upper);
        stats.rows_added += static_cast<Index>(which.size());
    };

    Index cap = std::max<Index>(200, m / 20);
    Int since_growth = 0;
    Int first_iterations = 0;
    bool all_in = false;
    while (true) {
        const bool capped = stats.rounds > 0;
        const Int limit = std::max<Int>(0, iteration_limit - iterations);
        const Int resolve_limit = std::max(options.min_resolve_iterations, first_iterations);
        solver.setIterationLimit(capped ? std::min(limit, resolve_limit) : limit);
        out.result = solveOnce();
        const Status status = out.result.status;
        ++stats.rounds;
        if (!capped) {
            first_iterations = out.result.iterations;
        }
        stats.final_rows = static_cast<Index>(rows.size());
        if (status == Status::IterLimit && capped && out.result.iterations < limit) {
            iterations += out.result.iterations;
            work += out.result.work_units;
            solveFull(LazyRowsStats::Outcome::FullSolve);
            return out;
        }
        if (status == Status::Error) {
            iterations += out.result.iterations;
            work += out.result.work_units;
            solveFull(LazyRowsStats::Outcome::FullSolve);
            return out;
        }
        // An infeasible relaxation proves the LP infeasible.
        if (status != Status::Optimal && status != Status::Unbounded) {
            finish();
            return out;
        }
        const bool unbounded = status == Status::Unbounded;
        stats.unbounded_rounds += unbounded ? 1 : 0;
        if (unbounded && all_in) {
            finish();  // the full LP
            return out;
        }
        std::vector<Real> x = unbounded ? solver.getPrimalRay() : solver.getPrimalValues();
        std::vector<std::pair<Real, Index>> violated;
        if (static_cast<Index>(x.size()) == lp.num_cols) {
            violated = violatedRows(lp, in, norm, x, unbounded);
        }
        if (!unbounded && violated.empty()) {
            if (pointViolation(lp, x) > kPointTolerance) {
                iterations += out.result.iterations;
                work += out.result.work_units;
                solveFull(LazyRowsStats::Outcome::FullSolve);
                return out;
            }
            const auto row_duals = solver.getDualValues();
            const auto row_basis = solver.getBasis();
            out.primals = std::move(x);
            out.duals.assign(m, 0.0);
            out.basis.assign(static_cast<std::size_t>(lp.num_cols) + m, BasisStatus::Basic);
            std::copy_n(row_basis.begin(), lp.num_cols, out.basis.begin());
            for (std::size_t k = 0; k < rows.size(); ++k) {
                out.duals[rows[k]] = row_duals[k];
                out.basis[lp.num_cols + rows[k]] = row_basis[lp.num_cols + k];
            }
            finish();
            return out;
        }
        iterations += out.result.iterations;
        work += out.result.work_units;
        // No row left out cuts the ray, or too many rounds: the full LP.
        std::vector<Index> which;
        if ((unbounded && violated.empty()) || stats.rounds >= options.max_rounds ||
            stats.unbounded_rounds >= options.max_unbounded_rounds) {
            for (Index i = 0; i < m; ++i) {
                if (!in[i] && !isFree(lp, i)) {
                    which.push_back(i);
                }
            }
            all_in = true;
        } else {
            if (++since_growth >= 3) {  // every third round, bound or not
                cap = cap > m / 2 ? std::max<Index>(m, 1) : 2 * cap;
                since_growth = 0;
            }
            if (static_cast<Index>(violated.size()) > cap) {
                std::nth_element(violated.begin(), violated.begin() + cap, violated.end(),
                                 [](const auto& a, const auto& b) { return a.first > b.first; });
                violated.resize(cap);
            }
            for (const auto& entry : violated) {
                which.push_back(entry.second);
            }
        }
        add(std::move(which));
    }
}

}  // namespace mipx
