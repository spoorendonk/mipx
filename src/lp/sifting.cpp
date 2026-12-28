#include "mipx/sifting.h"

#include "mipx/presolve.h"
#include "mipx/solve_clock.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <limits>
#include <utility>

namespace mipx {

namespace {

using Clock = SolveClock;

double secondsSince(Clock::time_point start) {
    return std::chrono::duration<double>(Clock::now() - start).count();
}

/// A point is taken when every row and bound of the full LP holds to this.
constexpr Real kPointTolerance = 1e-6;
/// Phase 1 ends when no artificial is above this; when none prices out with
/// one above kInfeasible and a bound keeps every point's artificials above
/// it, the LP is infeasible. Otherwise the full LP is solved: its own solve
/// gives the verdict there.
constexpr Real kArtificialZero = 1e-7;
constexpr Real kInfeasible = 1e-6;
/// A column without its upper bound (lazy_upper_bounds) gets it back above
/// this over it.
constexpr Real kOverUpper = 1e-9;
/// In phase 1, a gain below this in size is rounding noise of a zero dual
/// (a column it leaves out with infinite range still denies the
/// infeasibility proof, and the full LP is solved).
constexpr Real kGainNoise = 1e-12;

/// Where a column sits while it is left out.
enum class Home : char {
    Lower,  // its finite lower bound
    Upper,  // its finite upper bound, the lower being infinite
    Free,   // 0; always in the restricted LP
    Fixed,  // lower == upper; never priced
};

}  // namespace

SiftingResult solveSifting(const LpProblem& lp, DualSimplexSolver& solver,
                           const SiftingOptions& options) {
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
    // One deadline for every solve.
    const Deadline deadline = Deadline::after(given.max_solve_seconds, start)
                                  .limitBy(given.deadline)
                                  .orStop(given.stop_flag);
    DualSimplexOptions limited = given;
    limited.max_solve_seconds = -1.0;
    limited.deadline = deadline;
    // A re-solve after addCols starts primal feasible, which lazy upper bounds
    // keep it (#615), and is meant to spend its pivots in the primal phase.
    // The warm box pass (#664) would take it there instead on every column
    // that joins lower-only with d_j < 0, which lazy upper bounds make most of
    // them. And reach pricing (#697) on those columns' infinite upper side
    // refutes warm optima by sub-tolerance d_j: the clean-up spends its budget
    // and the round is solved again cold from the slack basis. Together they
    // took tbfp-network from #615's 0.9 s to the 60 s limit (#802). So every
    // column, lazy or not, is held to a cold solve's standard: a warm Optimal
    // whose point holds in the model's units is accepted as a cold one is,
    // through the unscaled clean-up with no reach check (#645). One whose
    // point misses still gets the check and the cold start. This is no weaker
    // than before on the rounds that went cold, whose cold verdict was never
    // reach-checked either. On tbfp-network the refutations were spurious as
    // well: a lazy column's infinite side is not the LP's, its real upper
    // bound being finite. The other warm restarts (an upper bound put back on
    // a basic column over it, artificials leaving, phase 2's costs) are held
    // to the same standard and skip the box pass too, which warm solves did
    // before #774 made it a default. Neither option touches the full solve,
    // which load() starts cold.
    limited.warm_box_phase1 = false;
    limited.warm_verdict_as_cold = true;
    solver.setOptions(limited);
    const auto solveOnce = [&] {
        LpResult result = solver.solve();
        if (options.after_solve) {
            options.after_solve(solver);
        }
        return result;
    };

    SiftingResult out;
    SiftingStats& stats = out.stats;
    // Iterations and work of every solve so far.
    Int iterations = 0;
    double work = 0.0;
    const auto finish = [&] {
        out.result.iterations = iterations;
        out.result.work_units = work;
    };
    // The full LP from scratch, its answer whatever it is.
    const auto solveFull = [&](SiftingStats::Outcome why) {
        stats.outcome = why;
        if (deadline.passed()) {
            out.result = LpResult{};
            out.result.status =
                deadline.remainingSeconds() == 0.0 ? Status::TimeLimit : Status::IterLimit;
            finish();
            return;
        }
        stats.final_columns = lp.num_cols;
        solver.setIterationLimit(std::max<Int>(0, iteration_limit - iterations));
        solver.load(lp);
        out.result = solveOnce();
        iterations += out.result.iterations;
        work += out.result.work_units;
        if (out.result.status == Status::Optimal) {
            out.primals = solver.getPrimalValues();
            out.duals = solver.getDualValues();
            out.reduced_costs = solver.getReducedCosts();
            out.basis = solver.getBasis();
        }
        finish();
    };

    const Index m = lp.num_rows;
    const Index n = lp.num_cols;
    const Real sense = lp.sense == Sense::Maximize ? -1.0 : 1.0;
    std::vector<Home> home(n, Home::Lower);
    std::vector<Real> at(n, 0.0);  // the value a column has while left out
    Index candidates = 0;          // columns that can be left out
    for (Index j = 0; j < n; ++j) {
        const Real lower = lp.col_lower[j];
        const Real upper = lp.col_upper[j];
        if (lower > upper || lower == kInf || upper == -kInf) {
            solveFull(SiftingStats::Outcome::FullSolve);  // crossed: the solver's verdict
            return out;
        }
        if (lower == upper) {
            home[j] = Home::Fixed;
            at[j] = lower;
        } else if (lower > -kInf) {
            at[j] = lower;
            ++candidates;
        } else if (upper < kInf) {
            home[j] = Home::Upper;
            at[j] = upper;
            ++candidates;
        } else {
            home[j] = Home::Free;
        }
    }
    // A column left out prices out when its reduced cost passes
    // dual_tolerance times its largest entry, at most 1: the dual simplex
    // judges a reduced cost on scaled columns, so a column of tiny entries
    // whose reduced cost looks negligible here may not be (#628 review).
    std::vector<Real> price_tolerance(n, 0.0);
    {
        const auto cols = lp.matrix.csr_col_indices();
        const auto vals = lp.matrix.csr_values();
        for (std::size_t e = 0; e < cols.size(); ++e) {
            Real& t = price_tolerance[cols[e]];
            t = std::max(t, std::abs(vals[e]));
        }
        for (Real& t : price_tolerance) {
            t = options.dual_tolerance * std::min(t, 1.0);
        }
    }
    // The cost a column left out has in a minimization, before pricing.
    const auto key = [&](Index j) {
        return home[j] == Home::Upper ? -sense * lp.obj[j] : sense * lp.obj[j];
    };

    // The start set: the free columns, and each row's cheapest columns.
    std::vector<char> in(n, 0);
    for (Index j = 0; j < n; ++j) {
        in[j] = home[j] == Home::Free ? 1 : 0;
    }
    {
        std::vector<std::pair<Real, Index>> row_cols;
        for (Index i = 0; i < m; ++i) {
            const auto row = lp.matrix.row(i);
            row_cols.clear();
            for (Index t = 0; t < row.size(); ++t) {
                const Index j = row.indices[t];
                if (home[j] == Home::Lower || home[j] == Home::Upper) {
                    row_cols.emplace_back(key(j), j);
                }
            }
            const auto take = std::min<std::size_t>(
                row_cols.size(),
                static_cast<std::size_t>(std::max<Index>(0, options.start_per_row)));
            std::partial_sort(row_cols.begin(),
                              row_cols.begin() + static_cast<std::ptrdiff_t>(take), row_cols.end());
            for (std::size_t t = 0; t < take; ++t) {
                in[row_cols[t].second] = 1;
            }
        }
    }
    Index set_size = 0;  // real columns in the restricted LP
    Index set_candidates = 0;
    for (Index j = 0; j < n; ++j) {
        set_size += in[j];
        set_candidates += in[j] != 0 && home[j] != Home::Free ? 1 : 0;
    }
    stats.initial_columns = set_size;
    stats.max_columns = set_size;
    stats.final_columns = set_size;
    const auto pastShare = [&](Index size) {
        return options.give_up_column_share > 0.0 &&
               static_cast<Real>(size) > options.give_up_column_share * static_cast<Real>(n);
    };
    if (m == 0 || set_candidates == candidates) {
        solveFull(SiftingStats::Outcome::FullSolve);  // nothing to leave out
        return out;
    }
    if (pastShare(set_size)) {
        solveFull(SiftingStats::Outcome::GaveUp);
        return out;
    }
    if (deadline.passed()) {
        solveFull(SiftingStats::Outcome::Rounds);  // a limit, no solve
        return out;
    }

    // Each column is moved by its home value, so a column joins the
    // restricted LP at 0 and the rows' activity does not move: their bounds
    // are shifted by the activity of every column at home, once.
    std::vector<Real> shift(m, 0.0);
    lp.matrix.multiply(at, shift);
    Real offset = lp.obj_offset;
    for (Index j = 0; j < n; ++j) {
        offset += lp.obj[j] * at[j];
    }
    // The bounds a column has in the restricted LP.
    const auto lowerIn = [&](Index j) { return lp.col_lower[j] - at[j]; };
    const auto upperIn = [&](Index j) { return lp.col_upper[j] - at[j]; };
    // Whether a column joins without its upper bound.
    const auto joinsLazy = [&](Index j, bool phase1) {
        return !phase1 && options.lazy_upper_bounds && home[j] == Home::Lower &&
               lp.col_upper[j] < kInf;
    };

    // The restricted LP's columns in the solver's order: a column of lp, or
    // -1 for a phase 1 artificial.
    std::vector<Index> order;
    std::vector<char> lazy(n, 0);  // in the set without its upper bound
    std::vector<Int> idle(n, 0);   // rounds nonbasic at home with a wrong-signed d_j
    {
        LpProblem sub;
        sub.name = lp.name;
        sub.sense = lp.sense;
        sub.obj_offset = offset;
        sub.num_rows = m;
        sub.row_lower.resize(m);
        sub.row_upper.resize(m);
        for (Index i = 0; i < m; ++i) {
            sub.row_lower[i] = lp.row_lower[i] - shift[i];
            sub.row_upper[i] = lp.row_upper[i] - shift[i];
        }
        std::vector<Triplet> entries;
        for (Index j = 0; j < n; ++j) {
            if (in[j] == 0) {
                continue;
            }
            const auto k = static_cast<Index>(order.size());
            order.push_back(j);
            const auto col = lp.matrix.col(j);
            for (Index t = 0; t < col.size(); ++t) {
                entries.push_back({col.indices[t], k, col.values[t]});
            }
            sub.obj.push_back(lp.obj[j]);
            sub.col_lower.push_back(lowerIn(j));
            lazy[j] = joinsLazy(j, false) ? 1 : 0;
            sub.col_upper.push_back(lazy[j] != 0 ? kInf : upperIn(j));
            sub.col_type.push_back(VarType::Continuous);
        }
        sub.num_cols = static_cast<Index>(order.size());
        sub.matrix = SparseMatrix(m, sub.num_cols, std::move(entries));
        solver.load(sub);
    }

    // Columns of lp into the restricted LP, at the end, in index order.
    const auto addColumns = [&](std::vector<Index> which, bool phase1) {
        std::ranges::sort(which);
        std::vector<Index> starts;
        std::vector<Index> indices;
        std::vector<Real> values;
        std::vector<Real> obj;
        std::vector<Real> lower;
        std::vector<Real> upper;
        for (const Index j : which) {
            starts.push_back(static_cast<Index>(indices.size()));
            const auto col = lp.matrix.col(j);
            indices.insert(indices.end(), col.indices.begin(), col.indices.end());
            values.insert(values.end(), col.values.begin(), col.values.end());
            obj.push_back(phase1 ? 0.0 : lp.obj[j]);
            lower.push_back(lowerIn(j));
            lazy[j] = joinsLazy(j, phase1) ? 1 : 0;
            upper.push_back(lazy[j] != 0 ? kInf : upperIn(j));
            in[j] = 1;
            idle[j] = 0;
            order.push_back(j);
        }
        solver.addCols(starts, indices, values, obj, lower, upper);
        set_size += static_cast<Index>(which.size());
        stats.columns_added += static_cast<Index>(which.size());
        stats.max_columns = std::max(stats.max_columns, set_size);
    };
    // Removes the restricted LP's columns at @p positions (sorted).
    const auto removePositions = [&](const std::vector<Index>& positions) {
        solver.removeCols(positions);
        std::vector<Index> kept;
        kept.reserve(order.size() - positions.size());
        std::size_t next = 0;
        for (std::size_t k = 0; k < order.size(); ++k) {
            if (next < positions.size() && positions[next] == static_cast<Index>(k)) {
                ++next;
                const Index j = order[k];
                if (j >= 0) {
                    in[j] = 0;
                    lazy[j] = 0;
                    idle[j] = 0;
                    --set_size;
                }
                continue;
            }
            kept.push_back(order[k]);
        }
        order = std::move(kept);
    };
    // Every column without its upper bound gets it back.
    const auto restoreAllUpper = [&] {
        for (std::size_t k = 0; k < order.size(); ++k) {
            const Index j = order[k];
            if (j >= 0 && lazy[j] != 0) {
                solver.setColBounds(static_cast<Index>(k), lowerIn(j), upperIn(j));
                lazy[j] = 0;
                ++stats.upper_bounds_restored;
            }
        }
    };
    const auto anyLazy = [&] {
        return std::ranges::any_of(order, [&](Index j) { return j >= 0 && lazy[j] != 0; });
    };
    // The objective of the restricted LP, phase 1's or the real one.
    const auto setCosts = [&](bool phase1) {
        std::vector<Real> obj(order.size());
        for (std::size_t k = 0; k < order.size(); ++k) {
            const Index j = order[k];
            obj[k] = j < 0 ? sense : (phase1 ? 0.0 : lp.obj[j]);
        }
        solver.setObjective(obj);
    };

    const Int guard_budget = options.give_up_iterations_per_row > 0.0
                                 ? static_cast<Int>(std::min<Real>(
                                       options.give_up_iterations_per_row * static_cast<Real>(m),
                                       static_cast<Real>(std::numeric_limits<Int>::max())))
                                 : std::numeric_limits<Int>::max();
    Index k_add =
        std::clamp<Index>(static_cast<Index>(std::min<Real>(
                              options.k_per_row * static_cast<Real>(m), static_cast<Real>(n))),
                          1, n);
    Int since_growth = 0;
    bool phase1 = false;
    Index set_at_phase1_exit = -1;
    std::vector<Real> aty(n);
    std::vector<std::pair<Real, Index>> priced;

    const auto report = [&](Index priced_out) {
        if (options.after_round) {
            options.after_round(SiftingRound{.round = stats.rounds,
                                             .set_columns = set_size,
                                             .iterations = iterations,
                                             .priced_out = priced_out,
                                             .phase1 = phase1,
                                             .seconds = secondsSince(start)});
        }
    };

    while (true) {
        const Int remaining = std::max<Int>(0, iteration_limit - iterations);
        const Int guard_left = std::max<Int>(0, guard_budget - iterations);
        const bool guard_binds = guard_left < remaining;
        solver.setIterationLimit(std::min(remaining, guard_left));
        out.result = solveOnce();
        iterations += out.result.iterations;
        work += out.result.work_units;
        ++stats.rounds;
        stats.phase1_rounds += phase1 ? 1 : 0;
        stats.final_columns = set_size;
        const Status status = out.result.status;
        if (status == Status::IterLimit && guard_binds) {
            report(0);
            solveFull(SiftingStats::Outcome::GaveUp);
            return out;
        }
        if (status == Status::TimeLimit || status == Status::IterLimit) {
            report(0);
            finish();
            return out;
        }
        if (status == Status::Infeasible && !phase1 && set_size != set_at_phase1_exit) {
            // Phase 1: every bound in place, an artificial per row and
            // direction, sifted down to 0.
            report(0);
            restoreAllUpper();
            std::vector<Index> starts;
            std::vector<Index> indices;
            for (Index i = 0; i < m; ++i) {
                for (int s = 0; s < 2; ++s) {
                    starts.push_back(static_cast<Index>(indices.size()));
                    indices.push_back(i);
                    order.push_back(-1);
                }
            }
            std::vector<Real> values(indices.size());
            for (std::size_t t = 0; t < values.size(); ++t) {
                values[t] = t % 2 == 0 ? 1.0 : -1.0;
            }
            const std::vector<Real> zero(indices.size(), 0.0);
            const std::vector<Real> inf(indices.size(), kInf);
            solver.addCols(starts, indices, values, zero, zero, inf);
            phase1 = true;
            setCosts(true);
            continue;
        }
        if (status == Status::Unbounded && !phase1 && anyLazy()) {
            report(0);
            restoreAllUpper();
            continue;
        }
        if (status != Status::Optimal) {
            // An error; an infeasible phase 1, or a phase 2 infeasible again
            // with no column added since phase 1; or unbounded with every
            // bound in place: the full LP's own solve gives the verdict.
            report(0);
            solveFull(SiftingStats::Outcome::FullSolve);
            return out;
        }

        const std::vector<Real> x = solver.getPrimalValues();
        if (!phase1) {
            bool over = false;
            for (std::size_t k = 0; k < order.size(); ++k) {
                const Index j = order[k];
                if (j >= 0 && lazy[j] != 0 && x[k] > upperIn(j) + kOverUpper) {
                    solver.setColBounds(static_cast<Index>(k), lowerIn(j), upperIn(j));
                    lazy[j] = 0;
                    ++stats.upper_bounds_restored;
                    over = true;
                }
            }
            if (over) {
                report(0);
                continue;
            }
        }
        Real artificial = 0.0;
        if (phase1) {
            std::vector<Index> artificials;
            for (std::size_t k = 0; k < order.size(); ++k) {
                if (order[k] < 0) {
                    artificial = std::max(artificial, x[k]);
                    artificials.push_back(static_cast<Index>(k));
                }
            }
            if (artificial <= kArtificialZero) {
                report(0);
                removePositions(artificials);
                phase1 = false;
                setCosts(false);
                set_at_phase1_exit = set_size;
                continue;
            }
        }

        // Pricing: d = c - A^T y, in the model's sense; a column left out
        // prices out when moving it off its bound improves the objective.
        const std::vector<Real> y = solver.getDualValues();
        lp.matrix.multiplyTranspose(y, aty);
        const auto gain = [&](Index j) {  // < 0 improves, as in a minimization
            const Real d = sense * ((phase1 ? 0.0 : lp.obj[j]) - aty[j]);
            return home[j] == Home::Upper ? -d : d;
        };
        priced.clear();
        Index priced_out = 0;
        // Over the columns left out, the least the phase 1 objective can
        // change by when each moves over its whole range: with the duals y a
        // Lagrangian bound, so the restricted LP's phase 1 objective plus
        // this bounds the full LP's from below, once the restricted LP's own
        // nonbasic variables are charged too (below).
        Real bound_change = 0.0;
        for (Index j = 0; j < n; ++j) {
            if (in[j] != 0 || home[j] == Home::Fixed) {
                continue;
            }
            const Real g = gain(j);
            // Free columns are never left out (see Home).
            const Real range = home[j] == Home::Lower ? lp.col_upper[j] - lp.col_lower[j] : kInf;
            // In phase 1 a column of infinite range whose gain is negative
            // beyond noise also joins: left out, it would deny the bound
            // below its proof; in the set the scaled solve may move it, and
            // if it stays at its bound the proof charges its reduced cost.
            const bool out_priced =
                g < -price_tolerance[j] || (phase1 && range >= kInf && g < -kGainNoise);
            priced_out += out_priced ? 1 : 0;
            if (options.fill || out_priced) {
                priced.emplace_back(g, j);
            }
            if (phase1 && g < 0.0) {
                bound_change = range >= kInf ? -kInf : bound_change + g * range;
            }
        }
        report(priced_out);

        if (priced_out == 0) {
            if (phase1) {
                // The restricted optimum is optimal only within the solver's
                // dual tolerance: a nonbasic variable of the restricted LP
                // whose reduced cost d has the wrong sign inside it can still
                // lower the phase 1 objective, by d times its room to move,
                // without bound if that is infinite (#628 review). The
                // Lagrangian identity holds for any y, so the bound charges
                // each its least change; basic ones have d = 0.
                const std::vector<BasisStatus> sub_basis = solver.getBasis();
                // The least of d * delta over delta in [-down, up].
                const auto least = [](Real d, Real down, Real up) {
                    down = std::max(down, 0.0);
                    up = std::max(up, 0.0);
                    if (d < 0.0) {
                        return up >= kInf ? -kInf : d * up;
                    }
                    if (d > 0.0) {
                        return down >= kInf ? -kInf : -d * down;
                    }
                    return 0.0;
                };
                Real phase1_objective = 0.0;
                std::vector<Real> activity(m, 0.0);
                Index artificial_seen = 0;  // in row order, + then - per row
                for (std::size_t k = 0; k < order.size(); ++k) {
                    const Index j = order[k];
                    const bool basic = sub_basis[k] == BasisStatus::Basic;
                    if (j < 0) {
                        const Index i = artificial_seen / 2;
                        const Real sign = artificial_seen % 2 == 0 ? 1.0 : -1.0;
                        ++artificial_seen;
                        phase1_objective += x[k];
                        activity[i] += sign * x[k];
                        if (!basic) {
                            bound_change += least(1.0 - sign * sense * y[i], x[k], kInf);
                        }
                        continue;
                    }
                    const auto col = lp.matrix.col(j);
                    for (Index t = 0; t < col.size(); ++t) {
                        activity[col.indices[t]] += col.values[t] * x[k];
                    }
                    if (!basic) {
                        bound_change +=
                            least(-sense * aty[j], x[k] - lowerIn(j), upperIn(j) - x[k]);
                    }
                }
                for (Index i = 0; i < m; ++i) {
                    if (sub_basis[order.size() + i] != BasisStatus::Basic) {
                        bound_change +=
                            least(sense * y[i], activity[i] - (lp.row_lower[i] - shift[i]),
                                  (lp.row_upper[i] - shift[i]) - activity[i]);
                    }
                }
                if (artificial > kInfeasible && phase1_objective + bound_change > kInfeasible) {
                    // No point of lp takes the artificials to 0: infeasible.
                    out.result = LpResult{.status = Status::Infeasible};
                    finish();
                } else {
                    // Not proven: the full LP's own solve gives the verdict.
                    solveFull(SiftingStats::Outcome::FullSolve);
                }
                return out;
            }
            // Optimal for the full LP: the columns left out stay at home.
            const std::vector<BasisStatus> sub_basis = solver.getBasis();
            out.primals = at;
            out.basis.assign(static_cast<std::size_t>(n) + m, BasisStatus::AtLower);
            for (Index j = 0; j < n; ++j) {
                out.basis[j] = home[j] == Home::Fixed   ? BasisStatus::Fixed
                               : home[j] == Home::Upper ? BasisStatus::AtUpper
                                                        : BasisStatus::AtLower;
            }
            for (std::size_t k = 0; k < order.size(); ++k) {
                const Index j = order[k];
                out.primals[j] = at[j] + x[k];
                out.basis[j] = sub_basis[k];
            }
            for (Index i = 0; i < m; ++i) {
                out.basis[static_cast<std::size_t>(n) + i] = sub_basis[order.size() + i];
            }
            if (pointViolation(lp, out.primals) > kPointTolerance) {
                out.primals.clear();
                out.basis.clear();
                solveFull(SiftingStats::Outcome::FullSolve);
                return out;
            }
            out.duals = y;
            out.reduced_costs.resize(n);
            for (Index j = 0; j < n; ++j) {
                out.reduced_costs[j] = lp.obj[j] - aty[j];
            }
            finish();
            return out;
        }

        if (++since_growth > options.k_growth_rounds) {
            k_add = k_add > n / 2 ? n : 2 * k_add;
            since_growth = 1;
        }
        const auto take = std::min<std::size_t>(
            priced.size(), static_cast<std::size_t>(std::max<Index>(k_add, 1)));
        if (pastShare(set_size + static_cast<Index>(take))) {
            solveFull(SiftingStats::Outcome::GaveUp);
            return out;
        }
        if (stats.rounds >= options.max_rounds) {
            solveFull(SiftingStats::Outcome::FullSolve);
            return out;
        }
        std::nth_element(priced.begin(), priced.begin() + static_cast<std::ptrdiff_t>(take - 1),
                         priced.end());

        // Columns that sat at home with a wrong-signed reduced cost long
        // enough go, the largest reduced cost first, down to the target size.
        if (!phase1 && options.drop_above_per_row > 0.0) {
            const std::vector<BasisStatus> sub_basis = solver.getBasis();
            const Real target = options.drop_above_per_row * static_cast<Real>(m);
            std::vector<std::pair<Real, Index>> stale;  // (gain, position)
            for (std::size_t k = 0; k < order.size(); ++k) {
                const Index j = order[k];
                const BasisStatus st = sub_basis[k];
                const bool at_home =
                    (home[j] == Home::Lower && st == BasisStatus::AtLower && x[k] == 0.0) ||
                    (home[j] == Home::Upper && st == BasisStatus::AtUpper && x[k] == 0.0);
                const Real g = at_home ? gain(j) : 0.0;
                idle[j] = at_home && g > options.dual_tolerance ? idle[j] + 1 : 0;
                if (idle[j] >= options.drop_after_rounds) {
                    stale.emplace_back(g, static_cast<Index>(k));
                }
            }
            const Real excess = static_cast<Real>(set_size) - target;
            if (excess >= 1.0 && !stale.empty()) {
                const auto drop =
                    std::min<std::size_t>(stale.size(), static_cast<std::size_t>(excess));
                std::nth_element(stale.begin(),
                                 stale.begin() + static_cast<std::ptrdiff_t>(drop - 1), stale.end(),
                                 [](const auto& a, const auto& b) { return a.first > b.first; });
                std::vector<Index> positions;
                positions.reserve(drop);
                for (std::size_t t = 0; t < drop; ++t) {
                    positions.push_back(stale[t].second);
                }
                std::ranges::sort(positions);
                removePositions(positions);
                stats.columns_dropped += static_cast<Index>(drop);
            }
        }

        std::vector<Index> which;
        which.reserve(take);
        for (std::size_t t = 0; t < take; ++t) {
            which.push_back(priced[t].second);
        }
        addColumns(std::move(which), phase1);
    }
}

}  // namespace mipx
