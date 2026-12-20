#include "mipx/basis_store.h"

#include "mipx/presolve.h"
#include "rank_revealing_lu.h"

#include <algorithm>
#include <cmath>
#include <memory>
#include <numeric>
#include <stdexcept>

namespace mipx {

namespace {

/// `want` moved to a bound [lower, upper] has: Fixed when they are equal,
/// else the bound `want` names when finite, else the other finite one, else
/// Free. Fixed, Free and Basic ask for lower, else upper, else Free.
BasisStatus nonbasicAt(BasisStatus want, Real lower, Real upper) {
    const bool has_lower = std::isfinite(lower);
    const bool has_upper = std::isfinite(upper);
    if (has_lower && lower == upper) {
        return BasisStatus::Fixed;
    }
    if (want == BasisStatus::AtUpper) {
        return has_upper ? BasisStatus::AtUpper
                         : (has_lower ? BasisStatus::AtLower : BasisStatus::Free);
    }
    return has_lower ? BasisStatus::AtLower
                     : (has_upper ? BasisStatus::AtUpper : BasisStatus::Free);
}

/// The status that `value` suggests for a variable presolve removed: at a
/// bound it is on, within 1e-9 relative, else Basic. A guess: at a degenerate
/// point a variable on its bound can be basic.
BasisStatus statusAt(Real value, Real lower, Real upper) {
    const auto on = [value](Real bound) {
        return std::isfinite(bound) &&
               std::abs(value - bound) <= 1e-9 * std::max<Real>(1.0, std::abs(bound));
    };
    if (on(lower)) {
        return lower == upper ? BasisStatus::Fixed : BasisStatus::AtLower;
    }
    return on(upper) ? BasisStatus::AtUpper : BasisStatus::Basic;
}

/// 0..4: lower finite, upper finite, the two equal.
std::uint64_t boundType(Real lower, Real upper) {
    const bool has_lower = std::isfinite(lower);
    const bool has_upper = std::isfinite(upper);
    if (has_lower && lower == upper) {
        return 4;
    }
    return (has_lower ? 1U : 0U) | (has_upper ? 2U : 0U);
}

/// splitmix64's finalizer.
std::uint64_t mix(std::uint64_t z) {
    z += 0x9e3779b97f4a7c15ULL;
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

void combine(std::uint64_t& h, std::uint64_t v) {
    h = mix(h ^ mix(v));
}

/// c, row lower, row upper, col lower, col upper.
std::vector<Real> pointOf(const LpProblem& lp) {
    std::vector<Real> p;
    p.reserve((3 * static_cast<std::size_t>(lp.num_cols)) +
              (2 * static_cast<std::size_t>(lp.num_rows)));
    p.insert(p.end(), lp.obj.begin(), lp.obj.end());
    p.insert(p.end(), lp.row_lower.begin(), lp.row_lower.end());
    p.insert(p.end(), lp.row_upper.begin(), lp.row_upper.end());
    p.insert(p.end(), lp.col_lower.begin(), lp.col_lower.end());
    p.insert(p.end(), lp.col_upper.begin(), lp.col_upper.end());
    return p;
}

/// L2 distance from `a` (the new member) to `b` over three groups, c, row
/// sides and column bounds, each divided by the larger of 1 and the norm of
/// its part of `a`. Infinite entries are left out: within one key they are
/// infinite in both.
Real distance(std::span<const Real> a, std::span<const Real> b, Index n, Index m) {
    const auto group = [&](std::size_t from, std::size_t count) {
        Real diff2 = 0.0;
        Real norm2 = 0.0;
        for (std::size_t k = from; k < from + count; ++k) {
            if (std::isfinite(a[k]) && std::isfinite(b[k])) {
                diff2 += (a[k] - b[k]) * (a[k] - b[k]);
                norm2 += a[k] * a[k];
            }
        }
        return diff2 / std::max<Real>(1.0, norm2);
    };
    const auto nn = static_cast<std::size_t>(n);
    const auto mm = static_cast<std::size_t>(m);
    return std::sqrt(group(0, nn) + group(nn, 2 * mm) + group(nn + (2 * mm), 2 * nn));
}

std::vector<Index> identity(Index count) {
    std::vector<Index> ids(static_cast<std::size_t>(count));
    std::iota(ids.begin(), ids.end(), 0);
    return ids;
}

/// The Basic entries of a basis as the columns of a CSC matrix over the
/// model's rows: structurals with their entries, logicals as unit columns.
struct Candidates {
    std::vector<Index> starts{0};
    std::vector<Index> rows;
    std::vector<Real> values;
    std::vector<Index> vars;  // the variable of each column

    void finish(Index var) {
        vars.push_back(var);
        starts.push_back(static_cast<Index>(rows.size()));
    }
};

Candidates candidatesOf(const LpProblem& lp, std::span<const BasisStatus> basis) {
    const Index n = lp.num_cols;
    Candidates cand;
    for (Index j = 0; j < n; ++j) {
        if (basis[j] != BasisStatus::Basic) {
            continue;
        }
        // Raw CSR can repeat an entry; the CSC view groups a row's entries,
        // so sum them as the simplex does (as crossoverBasis does).
        const auto col = lp.matrix.col(j);
        for (Index e = 0; e < col.size();) {
            const Index row = col.indices[e];
            Real value = 0.0;
            do {
                value += col.values[e++];
            } while (e < col.size() && col.indices[e] == row);
            if (value != 0.0) {
                cand.rows.push_back(row);
                cand.values.push_back(value);
            }
        }
        cand.finish(j);
    }
    for (Index i = 0; i < lp.num_rows; ++i) {
        if (basis[n + i] == BasisStatus::Basic) {
            cand.rows.push_back(i);
            cand.values.push_back(1.0);
            cand.finish(n + i);
        }
    }
    return cand;
}

}  // namespace

Index completeBasis(const LpProblem& lp, std::span<BasisStatus> basis) {
    const Index n = lp.num_cols;
    const Index m = lp.num_rows;
    if (basis.size() != static_cast<std::size_t>(n) + static_cast<std::size_t>(m)) {
        throw std::invalid_argument("completeBasis: one status per column and row");
    }
    const auto bounded = [&](Index v, BasisStatus want) {
        return v < n ? nonbasicAt(want, lp.col_lower[v], lp.col_upper[v])
                     : nonbasicAt(want, lp.row_lower[v - n], lp.row_upper[v - n]);
    };
    for (Index v = 0; v < n + m; ++v) {
        if (basis[v] != BasisStatus::Basic) {
            basis[v] = bounded(v, basis[v]);
        }
    }

    const Candidates cand = candidatesOf(lp, basis);
    const auto count = static_cast<Index>(cand.vars.size());
    RankRevealingLU rank;
    // With no rows there is no basis matrix; a stop request (no time limit
    // is set) leaves the elimination unfinished. Both get the slack basis.
    if (m > 0) {
        rank.setup(m, cand.starts, cand.rows, cand.values);
    }
    if (m == 0 || rank.build() == RankRevealingLU::kBuildKernelReturnTimeout) {
        for (Index v : cand.vars) {
            basis[v] = bounded(v, BasisStatus::AtLower);
        }
        for (Index i = 0; i < m; ++i) {
            basis[n + i] = BasisStatus::Basic;
        }
        return 0;
    }
    Index kept = count;
    for (Index c : rank.colWithNoPivot()) {
        if (c < count) {
            basis[cand.vars[c]] = bounded(cand.vars[c], BasisStatus::AtLower);
            --kept;
        }
    }
    for (Index i : rank.rowWithNoPivot()) {
        if (i < m) {
            basis[n + i] = BasisStatus::Basic;
        }
    }
    if (std::count(basis.begin(), basis.end(), BasisStatus::Basic) != m) {
        throw std::logic_error("completeBasis: the completed basis has not one basic per row");
    }
    return kept;
}

BasisStore::BasisStore(BasisStoreOptions options) : options_(options) {
    if (!(options_.guard_share >= 0.0)) {  // NaN included
        throw std::invalid_argument("BasisStore: guard_share must be 0 or more");
    }
    // Infinite, it makes a share of 0 a NaN cap.
    if (!std::isfinite(options_.guard_proven_factor) || options_.guard_proven_factor < 1.0) {
        throw std::invalid_argument("BasisStore: guard_proven_factor must be finite, 1 or more");
    }
    if (options_.guard_retry < 0) {
        throw std::invalid_argument("BasisStore: guard_retry must be 0 or more");
    }
    if (!(options_.guard_presolve_growth >= 1.0)) {
        throw std::invalid_argument("BasisStore: guard_presolve_growth must be 1 or more");
    }
}

std::uint64_t BasisStore::structureKey(const LpProblem& lp) {
    std::uint64_t h = 0;
    combine(h, static_cast<std::uint64_t>(lp.num_cols));
    combine(h, static_cast<std::uint64_t>(lp.num_rows));
    combine(h, lp.sense == Sense::Minimize ? 0U : 1U);
    for (Index i = 0; i < lp.num_rows; ++i) {
        const auto row = lp.matrix.row(i);
        combine(h, static_cast<std::uint64_t>(row.size()));
        for (Index c : row.indices) {
            combine(h, static_cast<std::uint64_t>(c));
        }
        combine(h, boundType(lp.row_lower[i], lp.row_upper[i]));
    }
    for (Index j = 0; j < lp.num_cols; ++j) {
        combine(h, boundType(lp.col_lower[j], lp.col_upper[j]));
    }
    return h;
}

Index BasisStore::size(std::uint64_t key) const {
    const auto it = families_.find(key);
    return it == families_.end() ? 0 : static_cast<Index>(it->second.entries.size());
}

const BasisStore::Entry& BasisStore::pick(const Family& family, std::span<const Real> point,
                                          const LpProblem& lp, BasisStoreResult& out) const {
    const Entry* picked = nullptr;
    const auto count = static_cast<Index>(family.entries.size());
    for (Index age = 0; age < count; ++age) {
        const Entry& e = family.entries[static_cast<std::size_t>(count - 1 - age)];
        const Real d = distance(point, e.point, lp.num_cols, lp.num_rows);
        if (picked == nullptr || d < out.pick_distance) {
            picked = &e;
            out.picked_age = age;
            out.pick_distance = d;
        }
        if (options_.pick == BasisStoreOptions::Pick::Latest) {
            break;
        }
    }
    return *picked;
}

std::vector<BasisStatus> BasisStore::startFrom(const Entry& entry, Index num_cols,
                                               const LpProblem& work,
                                               std::span<const Index> col_map,
                                               std::span<const Index> row_map,
                                               BasisStoreResult& out) {
    // completeBasis moves each nonbasic status to a bound the reduced LP has.
    const Index wn = work.num_cols;
    const Index wm = work.num_rows;
    const auto n = static_cast<std::size_t>(num_cols);
    std::vector<BasisStatus> start(static_cast<std::size_t>(wn) + static_cast<std::size_t>(wm));
    for (Index j = 0; j < wn; ++j) {
        start[j] = entry.basis[col_map[j]];
    }
    for (Index i = 0; i < wm; ++i) {
        start[wn + i] = entry.basis[n + row_map[i]];
    }
    const auto candidates =
        static_cast<Index>(std::count(start.begin(), start.end(), BasisStatus::Basic));
    out.start_basics_kept = completeBasis(work, start);
    out.start_basics_dropped = candidates - out.start_basics_kept;
    return start;
}

namespace {

std::unique_ptr<DualSimplexSolver> loadedSolver(const DualSimplexOptions& options,
                                                const LpProblem& problem) {
    auto solver = std::make_unique<DualSimplexSolver>();
    solver->setVerbose(false);
    solver->setOptions(options);
    solver->load(problem);
    return solver;
}

/// A solve's presolve and its LP, its solver and the maps from that LP's ids to
/// the model's.
struct Run {
    Presolver presolver;
    LpProblem reduced;
    std::unique_ptr<DualSimplexSolver> solver;
    std::vector<Index> col_map;
    std::vector<Index> row_map;
};

/// `model` presolved as the CLI does under --dual, with no column marked in
/// `keep` substituted out (empty: none is marked), and loaded: an infeasible
/// verdict or no reduction loads the model as given.
Run presolvedRun(const LpProblem& model, std::vector<uint8_t> keep,
                 const DualSimplexOptions& options, BasisStoreResult& out) {
    Run run;
    run.presolver.setOptions(PresolveOptions::dualSimplex());
    run.presolver.setNoSubstitution(std::move(keep));
    run.reduced = run.presolver.presolve(model);
    const auto& stats = run.presolver.stats();
    out.presolved =
        !run.presolver.isInfeasible() && (stats.vars_removed > 0 || stats.rows_removed > 0);
    run.col_map = out.presolved ? run.presolver.colMapping() : identity(model.num_cols);
    run.row_map = out.presolved ? run.presolver.rowMapping() : identity(model.num_rows);
    run.solver = loadedSolver(options, out.presolved ? run.reduced : model);
    return run;
}

/// A cold solve's iterations and work count, for the guard's expectation.
struct ColdCost {
    Int iterations = 0;
    std::uint64_t work = 0;
};

/// A cold solve within `limit`, added to what `res` and `out` hold. Returns
/// its cost.
ColdCost coldSolve(DualSimplexSolver& solver, Int limit, LpResult& res, BasisStoreResult& out) {
    solver.setIterationLimit(limit);
    const LpResult cold = solver.solve();
    res.status = cold.status;
    res.objective = cold.objective;
    res.iterations += cold.iterations;
    res.work_units += cold.work_units;
    out.work += solver.solveWork();
    return {cold.iterations, solver.solveWork()};
}

/// The warm solve, capped at out.cap iterations and out.work_cap work. A
/// capped solve that ends without a verdict (on IterLimit, or on Error,
/// which a repair retry run out of the cap gives, #539) fires the guard: the
/// caller drops the start and solves cold within `limit`.
void warmSolve(DualSimplexSolver& solver, Int limit, LpResult& res, BasisStoreResult& out) {
    solver.setIterationLimit(out.cap);
    solver.setWorkLimit(out.work_cap);
    res = solver.solve();
    solver.setWorkLimit(0);
    out.warm_iterations = res.iterations;
    out.warm_work = solver.solveWork();
    out.warm_setup_work = solver.setupWork();
    out.work += out.warm_work;
    const bool verdict = res.status == Status::Optimal || res.status == Status::Infeasible ||
                         res.status == Status::Unbounded || res.status == Status::TimeLimit;
    // W includes post-loop work, so a stop on the caller's own iteration limit can pass
    // work_cap after the loop; only a stop before the iteration cap is the work cap's.
    const bool work_fired =
        out.work_cap > 0 && out.warm_work >= out.work_cap && out.warm_iterations < out.cap;
    if (verdict || (out.cap >= limit && !work_fired)) {
        return;
    }
    out.guard_fired = true;
    out.work_cap_fired = work_fired;
}

/// `basis`, of the reduced LP given by the maps and optimal there, on the
/// model, whose optimal point is `primals`. A column of `substituted` is basic
/// and its row nonbasic: the column's entry there is the pivot that extends
/// the basis. Any other variable presolve removed gets statusAt() its value,
/// which need not add up to one basic per row; completeBasis() mends that.
/// Empty when `basis` has not one status per mapped variable.
std::vector<BasisStatus> modelBasis(const LpProblem& model, std::span<const BasisStatus> basis,
                                    std::span<const Index> col_map, std::span<const Index> row_map,
                                    std::span<const Presolver::SubstitutedCol> substituted,
                                    std::span<const Real> primals) {
    if (basis.size() != col_map.size() + row_map.size()) {
        return {};
    }
    const auto n = static_cast<std::size_t>(model.num_cols);
    const auto m = static_cast<std::size_t>(model.num_rows);
    std::vector<BasisStatus> full(n + m);
    if (col_map.size() < n || row_map.size() < m) {
        for (Index j = 0; j < model.num_cols; ++j) {
            full[j] = statusAt(primals[j], model.col_lower[j], model.col_upper[j]);
        }
        std::vector<Real> activity(m);
        for (Index i = 0; i < model.num_rows; ++i) {
            const auto row = model.matrix.row(i);
            for (Index k = 0; k < row.size(); ++k) {
                activity[i] += row.values[k] * primals[row.indices[k]];
            }
            full[n + i] = statusAt(activity[i], model.row_lower[i], model.row_upper[i]);
        }
        for (const auto [col, row] : substituted) {
            full[col] = BasisStatus::Basic;
            // Set, not read off the activity, which rounding can leave short
            // of the side.
            const Real lower = model.row_lower[row];
            const Real upper = model.row_upper[row];
            const bool near_upper =
                std::abs(activity[row] - upper) < std::abs(activity[row] - lower);
            full[n + row] =
                nonbasicAt(near_upper ? BasisStatus::AtUpper : BasisStatus::AtLower, lower, upper);
        }
    }
    for (std::size_t j = 0; j < col_map.size(); ++j) {
        full[col_map[j]] = basis[j];
    }
    for (std::size_t i = 0; i < row_map.size(); ++i) {
        full[n + row_map[i]] = basis[col_map.size() + i];
    }
    return full;
}

/// `model` solved cold without presolve in place of `run`'s solve. Returns its
/// cost.
ColdCost solveAsLoaded(const LpProblem& model, const DualSimplexOptions& options, Int limit,
                       Run& run, LpResult& res, BasisStoreResult& out) {
    out.resolved_without_presolve = true;
    out.presolved = false;
    run.col_map = identity(model.num_cols);
    run.row_map = identity(model.num_rows);
    run.solver = loadedSolver(options, model);
    const ColdCost cost = coldSolve(*run.solver, limit, res, out);
    if (res.status == Status::Optimal) {
        out.primals = run.solver->getPrimalValues();
    }
    return cost;
}

/// After an Optimal of `run`: the point on `model`, postsolved when run's LP
/// is presolved, and checked there as the CLI checks it. Only a miss presolve
/// added, past the reduced point's own by more than 1e-6, sends `model` to
/// be solved again without presolve; `run` then holds that solve. Returns
/// the cost of that solve if one ran.
std::optional<ColdCost> liftAndCheck(const LpProblem& model, const DualSimplexOptions& options,
                                     Int limit, Run& run, LpResult& res, BasisStoreResult& out) {
    std::vector<Real> x = run.solver->getPrimalValues();
    if (!out.presolved) {
        out.primals = std::move(x);
        return std::nullopt;
    }
    std::vector<Real> lifted = run.presolver.postsolve(x);
    const Real loaded_miss = pointHoldsModel(model, lifted) ? 0.0 : pointViolation(model, lifted);
    const Real reduced_miss = loaded_miss > 0.0 ? pointViolation(run.reduced, x) : 0.0;
    if (loaded_miss <= reduced_miss + 1e-6) {
        out.primals = std::move(lifted);
        return std::nullopt;
    }
    return solveAsLoaded(model, options, limit, run, res, out);
}

}  // namespace

double BasisStore::guardShare(const Family& family) const {
    const bool large = family.misses == 0 ||
                       (options_.guard_retry > 0 && family.misses % options_.guard_retry == 0);
    return large ? options_.guard_share * options_.guard_proven_factor : options_.guard_share;
}

Int BasisStore::guardCap(const Family& family, Int iteration_limit) const {
    const double expected = family.cold_solves > 0 ? static_cast<double>(family.cold_iterations) /
                                                         static_cast<double>(family.cold_solves)
                                                   : 0.0;
    const double share_cap = std::ceil(guardShare(family) * expected);
    if (share_cap >= static_cast<double>(iteration_limit)) {
        return iteration_limit;
    }
    return std::min(iteration_limit,
                    std::max<Int>(options_.guard_floor, static_cast<Int>(share_cap)));
}

std::uint64_t BasisStore::guardWorkCap(const Family& family) const {
    if (family.cold_iterations <= 0 || family.cold_work == 0) {
        return 0;
    }
    const auto solves = static_cast<double>(family.cold_solves);
    const double mean_work = static_cast<double>(family.cold_work) / solves;
    const double mean_iterations = static_cast<double>(family.cold_iterations) / solves;
    const double cap =
        std::max(static_cast<double>(options_.guard_floor) * mean_work / mean_iterations,
                 std::ceil(guardShare(family) * mean_work));
    // 2^64, the first double past every uint64_t: a cap past it saturates.
    constexpr double kTwo64 = 18446744073709551616.0;
    if (cap >= kTwo64) {
        return std::numeric_limits<std::uint64_t>::max();
    }
    return std::max<std::uint64_t>(1, static_cast<std::uint64_t>(cap));
}

bool BasisStore::setupReachesCap(const Family& family, std::uint64_t work_cap) {
    if (work_cap == 0 || family.warm_setups <= 0) {
        return false;
    }
    return static_cast<double>(family.warm_setup_work) >=
           static_cast<double>(work_cap) * static_cast<double>(family.warm_setups);
}

void BasisStore::store(std::uint64_t key, Entry entry) {
    Family& family = families_[key];
    family.entries.push_back(std::move(entry));
    while (static_cast<Index>(family.entries.size()) > options_.capacity) {
        family.entries.pop_front();
    }
}

BasisStoreResult BasisStore::solve(const LpProblem& lp, const DualSimplexOptions& options,
                                   Int iteration_limit) {
    // The LP relaxation: presolve takes a model with integers as a MIP.
    const bool has_semi = std::any_of(lp.col_type.begin(), lp.col_type.end(), [](VarType t) {
        return t == VarType::SemiContinuous || t == VarType::SemiInteger;
    });
    if (has_semi || !lp.sos_constraints.empty() || lp.hasNativeSos() ||
        !lp.indicator_constraints.empty()) {
        throw std::invalid_argument(
            "BasisStore::solve: semi-continuous columns, SOS and indicators have no LP form");
    }
    LpProblem relaxed;
    if (lp.hasIntegers()) {
        relaxed = lp;
        relaxed.col_type.assign(relaxed.col_type.size(), VarType::Continuous);
    }
    const LpProblem& model = lp.hasIntegers() ? relaxed : lp;
    // One time budget for every solve below.
    DualSimplexOptions base = options;
    base.deadline = options.deadline.limitBy(Deadline::after(options.max_solve_seconds));
    base.max_solve_seconds = -1.0;
    // Every solve's work count W, for the guard's expectations (#651).
    base.actual_work_counter = true;

    BasisStoreResult out;
    const std::uint64_t key = structureKey(model);
    std::vector<Real> point = pointOf(model);
    Family* family = nullptr;
    if (auto it = families_.find(key); it != families_.end()) {
        family = &it->second;
        if (family->num_cols != model.num_cols || family->num_rows != model.num_rows) {
            *family = Family{};  // a hash collision: start the family again
            family->num_cols = model.num_cols;
            family->num_rows = model.num_rows;
        }
    }
    out.key_matched = family != nullptr && !family->entries.empty();

    const Entry* start = nullptr;
    if (out.key_matched) {
        out.work_cap = guardWorkCap(*family);
        out.warm_skipped = setupReachesCap(*family, out.work_cap);
        if (out.warm_skipped) {
            ++family->misses;
        } else {
            start = &pick(*family, point, model, out);
        }
    }

    // With a start, presolve substitutes out only columns that were
    // substituted out of the start's member (#866): a substituted column is
    // basic and its row nonbasic wherever the reduced LP's basis goes, and only
    // those columns are sure to be basic in the start. The row may be another
    // than before; if that row is basic in the start, the start comes out one
    // basic short, which its completion mends.
    std::vector<uint8_t> keep;
    if (start != nullptr) {
        keep.assign(static_cast<std::size_t>(model.num_cols), 1);
        for (const Index j : start->substituted) {
            keep[j] = 0;
        }
    }
    DualSimplexOptions warm = base;
    warm.warm_verdict_as_cold = out.key_matched;
    Run run = presolvedRun(model, std::move(keep), warm, out);
    auto loaded_cols = static_cast<Index>(run.col_map.size());
    auto loaded_rows = static_cast<Index>(run.row_map.size());

    // The cost of each cold solve that ran, for the guard's expectations: the
    // guard's or a keyless member's, and one without presolve.
    std::vector<ColdCost> cold_costs;
    LpResult res;
    if (start != nullptr) {
        run.solver->setBasis(startFrom(*start, model.num_cols, out.presolved ? run.reduced : model,
                                       run.col_map, run.row_map, out));
        out.warm_started = true;
        out.cap = guardCap(*family, iteration_limit);
        warmSolve(*run.solver, iteration_limit, res, out);
        if (out.guard_fired) {
            const double growth = options_.guard_presolve_growth;
            const bool larger = loaded_rows > growth * family->free_rows ||
                                loaded_cols > growth * family->free_cols;
            // Presolve does not read the deadline: none is left to spend on it.
            out.presolved_again = larger && !base.deadline.passed();
            if (out.presolved_again) {
                run = presolvedRun(model, {}, warm, out);
                loaded_cols = static_cast<Index>(run.col_map.size());
                loaded_rows = static_cast<Index>(run.row_map.size());
            } else {
                run.solver->clearBasis();
            }
            cold_costs.push_back(coldSolve(*run.solver, iteration_limit, res, out));
        }
        family->warm_setup_work += out.warm_setup_work;
        ++family->warm_setups;
        // A solve that ran out of time or of the caller's iterations says
        // nothing of the starts.
        if (out.guard_fired) {
            ++family->misses;
        } else if (res.status == Status::Optimal || res.status == Status::Infeasible ||
                   res.status == Status::Unbounded) {
            family->misses = 0;
        }
    } else {
        cold_costs.push_back(coldSolve(*run.solver, iteration_limit, res, out));
    }
    if (res.status == Status::Optimal) {
        if (const auto again = liftAndCheck(model, base, iteration_limit, run, res, out)) {
            cold_costs.push_back(*again);
        }
    } else if (out.presolved && run.solver->infeasibleAtFinalPrimalTol()) {
        // Presolve's rounding can be all of that infeasibility (#695).
        cold_costs.push_back(solveAsLoaded(model, base, iteration_limit, run, res, out));
    }
    if (res.status == Status::Optimal) {
        res.objective = model.obj_offset;
        for (Index j = 0; j < model.num_cols; ++j) {
            res.objective += model.obj[j] * out.primals[j];
        }
        out.violation =
            pointHoldsModel(model, out.primals) ? 0.0 : pointViolation(model, out.primals);
    }
    out.result = res;
    if (res.status != Status::Optimal) {
        return out;
    }

    if (family == nullptr) {
        family = &families_[key];
        family->num_cols = model.num_cols;
        family->num_rows = model.num_rows;
    }
    if (start == nullptr || out.presolved_again) {
        family->free_rows = loaded_rows;
        family->free_cols = loaded_cols;
    }
    for (const ColdCost& cost : cold_costs) {
        family->cold_iterations += cost.iterations;
        family->cold_work += cost.work;
        ++family->cold_solves;
    }
    if (options_.capacity > 0) {
        // No pairs after a solve without presolve: its maps are identities.
        const auto pairs = out.presolved ? run.presolver.substitutedCols()
                                         : std::vector<Presolver::SubstitutedCol>{};
        Entry entry;
        entry.basis =
            modelBasis(model, run.solver->getBasis(), run.col_map, run.row_map, pairs, out.primals);
        entry.point = std::move(point);
        entry.substituted.reserve(pairs.size());
        for (const auto& pair : pairs) {
            entry.substituted.push_back(pair.col);
        }
        if (!entry.basis.empty()) {
            store(key, std::move(entry));
        }
    }
    return out;
}

}  // namespace mipx
