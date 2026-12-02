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

BasisStore::BasisStore(BasisStoreOptions options) : options_(options) {}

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

std::vector<BasisStatus> BasisStore::startFrom(const Entry& entry, const LpProblem& work,
                                               std::span<const Index> col_map,
                                               std::span<const Index> row_map,
                                               BasisStoreResult& out) {
    // completeBasis moves each nonbasic status to a bound the reduced LP has
    // and leaves rows without a stored status to the completion.
    const Index wn = work.num_cols;
    const Index wm = work.num_rows;
    std::vector<BasisStatus> start(static_cast<std::size_t>(wn) + static_cast<std::size_t>(wm));
    for (Index j = 0; j < wn; ++j) {
        start[j] = entry.cols[col_map[j]].value_or(BasisStatus::AtLower);
    }
    for (Index i = 0; i < wm; ++i) {
        start[wn + i] = entry.rows[row_map[i]].value_or(BasisStatus::AtLower);
    }
    const auto candidates =
        static_cast<Index>(std::count(start.begin(), start.end(), BasisStatus::Basic));
    out.start_basics_kept = completeBasis(work, start);
    out.start_basics_dropped = candidates - out.start_basics_kept;
    return start;
}

Int BasisStore::guardCap(const Family& family, Int iteration_limit) const {
    const double expected = family.cold_solves > 0 ? static_cast<double>(family.cold_iterations) /
                                                         static_cast<double>(family.cold_solves)
                                                   : 0.0;
    const double share_cap = std::ceil(options_.guard_share * expected);
    if (share_cap >= static_cast<double>(iteration_limit)) {
        return iteration_limit;
    }
    return std::min(iteration_limit,
                    std::max<Int>(options_.guard_floor, static_cast<Int>(share_cap)));
}

void BasisStore::store(std::uint64_t key, const LpProblem& lp, std::vector<Real> point,
                       std::span<const BasisStatus> basis, std::span<const Index> col_map,
                       std::span<const Index> row_map) {
    const auto wn = static_cast<Index>(col_map.size());
    const auto wm = static_cast<Index>(row_map.size());
    if (basis.size() != col_map.size() + row_map.size()) {
        return;
    }
    Entry entry;
    entry.cols.resize(static_cast<std::size_t>(lp.num_cols));
    entry.rows.resize(static_cast<std::size_t>(lp.num_rows));
    for (Index j = 0; j < wn; ++j) {
        entry.cols[col_map[j]] = basis[j];
    }
    for (Index i = 0; i < wm; ++i) {
        entry.rows[row_map[i]] = basis[wn + i];
    }
    entry.point = std::move(point);
    Family& family = families_[key];
    family.entries.push_back(std::move(entry));
    while (static_cast<Index>(family.entries.size()) > options_.capacity) {
        family.entries.pop_front();
    }
}

BasisStoreResult BasisStore::solve(const LpProblem& lp, const DualSimplexOptions& options,
                                   Int iteration_limit) {
    BasisStoreResult out;
    const std::uint64_t key = structureKey(lp);
    std::vector<Real> point = pointOf(lp);
    Family* family = nullptr;
    if (auto it = families_.find(key); it != families_.end()) {
        family = &it->second;
        if (family->num_cols != lp.num_cols || family->num_rows != lp.num_rows) {
            *family = Family{};  // a hash collision: start the family again
            family->num_cols = lp.num_cols;
            family->num_rows = lp.num_rows;
        }
    }
    out.key_matched = family != nullptr && !family->entries.empty();

    // Presolve as the CLI does: an infeasible verdict or no reduction solves
    // the model as given.
    Presolver presolver;
    LpProblem reduced = presolver.presolve(lp);
    out.presolved = !presolver.isInfeasible() &&
                    (presolver.stats().vars_removed > 0 || presolver.stats().rows_removed > 0);
    const LpProblem& work = out.presolved ? reduced : lp;
    std::vector<Index> col_map = out.presolved ? presolver.colMapping() : identity(lp.num_cols);
    std::vector<Index> row_map = out.presolved ? presolver.rowMapping() : identity(lp.num_rows);

    DualSimplexOptions opts = options;
    opts.warm_verdict_as_cold = out.key_matched;
    auto solver = std::make_unique<DualSimplexSolver>();
    solver->setVerbose(false);
    solver->setOptions(opts);
    solver->load(work);

    // The iterations of a cold solve, the guard's expectation, if one ran.
    std::optional<Int> cold_iterations;
    LpResult res;
    if (out.key_matched) {
        const Entry& entry = pick(*family, point, lp, out);
        solver->setBasis(startFrom(entry, work, col_map, row_map, out));
        out.warm_started = true;
        out.cap = guardCap(*family, iteration_limit);
        solver->setIterationLimit(out.cap);
        res = solver->solve();
        out.warm_iterations = res.iterations;
        if (res.status == Status::IterLimit && out.cap < iteration_limit) {
            out.guard_fired = true;
            solver->clearBasis();
            solver->setIterationLimit(iteration_limit);
            const LpResult cold = solver->solve();
            cold_iterations = cold.iterations;
            res.status = cold.status;
            res.objective = cold.objective;
            res.iterations += cold.iterations;
            res.work_units += cold.work_units;
        }
    } else {
        solver->setIterationLimit(iteration_limit);
        res = solver->solve();
        cold_iterations = res.iterations;
    }

    // Postsolve and check on the model as given, as the CLI does: only a
    // miss presolve added, past the reduced point's own by more than 1e-6,
    // sends the model to be solved again without presolve.
    if (res.status == Status::Optimal && out.presolved) {
        std::vector<Real> x = solver->getPrimalValues();
        std::vector<Real> lifted = presolver.postsolve(x);
        const Real loaded_miss = pointHoldsModel(lp, lifted) ? 0.0 : pointViolation(lp, lifted);
        const Real reduced_miss = loaded_miss > 0.0 ? pointViolation(work, x) : 0.0;
        if (loaded_miss <= reduced_miss + 1e-6) {
            out.primals = std::move(lifted);
        } else {
            out.resolved_without_presolve = true;
            out.presolved = false;
            col_map = identity(lp.num_cols);
            row_map = identity(lp.num_rows);
            solver = std::make_unique<DualSimplexSolver>();
            solver->setVerbose(false);
            solver->setOptions(options);
            solver->load(lp);
            solver->setIterationLimit(iteration_limit);
            const LpResult again = solver->solve();
            res.status = again.status;
            res.iterations += again.iterations;
            res.work_units += again.work_units;
            if (again.status == Status::Optimal) {
                out.primals = solver->getPrimalValues();
            }
        }
    } else if (res.status == Status::Optimal) {
        out.primals = solver->getPrimalValues();
    }
    if (res.status == Status::Optimal) {
        res.objective = lp.obj_offset;
        for (Index j = 0; j < lp.num_cols; ++j) {
            res.objective += lp.obj[j] * out.primals[j];
        }
        out.violation = pointHoldsModel(lp, out.primals) ? 0.0 : pointViolation(lp, out.primals);
    }
    out.result = res;

    const bool keep = res.status == Status::Optimal && options_.capacity > 0;
    if (family == nullptr && keep) {
        family = &families_[key];
        family->num_cols = lp.num_cols;
        family->num_rows = lp.num_rows;
    }
    if (family != nullptr && cold_iterations) {
        family->cold_iterations += *cold_iterations;
        ++family->cold_solves;
    }
    if (keep) {
        store(key, lp, std::move(point), solver->getBasis(), col_map, row_map);
    }
    return out;
}

}  // namespace mipx
