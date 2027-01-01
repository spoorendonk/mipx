// Clique cuts from a search over a whole clique table, and the probing that
// fills it (#903), translated from HiGHS 1.16.1's
// HighsCliqueTable::separateCliques (highs/mip/HighsCliqueTable.cpp) and the
// probing of HighsImplications::separateImpliedBounds
// (highs/mip/HighsImplications.cpp). HiGHS's licence is in
// src/presolve/presolve_clique_table.h.
//
// Per call, as HiGHS's round: each fractional binary not probed before is
// probed at 1 and 0 over the rows and the table (runProbing), which adds the
// conflicts between binaries to the table; the table's cliques are merged once
// it has grown enough; and a Bron-Kerbosch search over the table's literals
// gives the cuts.
//
// Deviations from HiGHS:
// - The search also stops at the deadline, and the family's cut budget
//   (setMaxCutsPerFamily) caps the cuts of a call.
// - The table starts from the rows of the LpProblem passed in, extracted on
//   the first call. HiGHS carries presolve's table over, with the conflicts
//   presolve's own probing found.
// - Propagation runs over the model rows and the table, not over the cut pools
//   or the objective.
// - HiGHS fixes the columns that probing or the table's cliques fix, and
//   re-solves its LP. A separator cannot change bounds, so each such bound the
//   point violates is a cut of one column.

#include "../presolve/binary_prober.h"
#include "../presolve/presolve_clique_table.h"
#include "../presolve/presolve_probing.h"
#include "../presolve/propagator_domain.h"
#include "mipx/domain.h"
#include "mipx/lp_problem.h"
#include "mipx/separators.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <utility>
#include <vector>

namespace mipx {

struct SeparatorManager::CliqueSearch {
    explicit CliqueSearch(const LpProblem& problem)
        : table(problem.num_cols),
          lower(problem.col_lower),
          upper(problem.col_upper),
          next_cleanup(problem.matrix.numNonzeros()) {
        table.setMaxEntries(problem.matrix.numNonzeros());
    }

    PresolveCliqueTable table;
    // The global domain after the last call.
    std::vector<Real> lower;
    std::vector<Real> upper;
    // HiGHS's nextCleanupCall and numCliqueEntriesAfterFirstPresolve.
    Index next_cleanup;
    Index first_entries = 0;
    std::int64_t queries = 0;  // HiGHS's numNeighbourhoodQueries
    bool extracted = false;
    bool infeasible = false;
};

SeparatorManager::SeparatorManager() = default;
SeparatorManager::~SeparatorManager() = default;
SeparatorManager::SeparatorManager(SeparatorManager&&) noexcept = default;
SeparatorManager& SeparatorManager::operator=(SeparatorManager&&) noexcept = default;

bool SeparatorManager::probeWithCliques(const LpProblem& problem, std::span<const Real> primals) {
    const Index n = problem.num_cols;
    // The table's own size, as the caller may have resized probed_.
    if (clique_search_ == nullptr || static_cast<Index>(clique_search_->lower.size()) != n) {
        probed_.assign(n, 0);
        probing_implications_.assign(2 * static_cast<std::size_t>(n), {});
        clique_search_ = std::make_unique<CliqueSearch>(problem);
    }
    CliqueSearch& search = *clique_search_;
    if (search.infeasible) {
        return false;
    }
    if (cliques_probed_) {
        return true;
    }
    PresolveCliqueTable& table = search.table;

    DomainPropagator dp;
    dp.load(problem);
    if (!dp.prepareTimedPropagation(deadline_)) {
        return false;
    }
    for (Index j = 0; j < n; ++j) {
        const Real lo = std::max(dp.getLower(j), search.lower[j]);
        const Real up = std::min(dp.getUpper(j), search.upper[j]);
        if (lo > up + kProbeFeasTol) {
            search.infeasible = true;
            return false;
        }
        if (lo > up) {
            // The model's bounds and the last call's, derived apart, cross by
            // round-off only: the model's stand.
            continue;
        }
        if (lo > dp.getLower(j) || up < dp.getUpper(j)) {
            dp.setBound(j, lo, up);
        }
    }
    PropagatorDomain domain(dp, &table, problem.num_rows, deadline_);
    domain.recordCliqueRanges(true);
    const std::int64_t queries_before = table.numNeighbourhoodQueries();
    const std::int64_t hits_before = table.numSubsumptionHits();
    const auto nnz = static_cast<std::uint64_t>(problem.matrix.numNonzeros());
    // Walks over the columns (the bounds, cleanupFixed) and the nonzeros (the
    // propagator's load, the rows' extraction), beside the counted work.
    std::uint64_t walked = nnz + static_cast<std::uint64_t>(n);
    const auto charge = [&] {
        work_ += static_cast<std::uint64_t>(table.numNeighbourhoodQueries() - queries_before) +
                 static_cast<std::uint64_t>(table.numSubsumptionHits() - hits_before) +
                 kStepTicks * domain.rowVisits() + walked;
    };
    const auto fail = [&] {
        charge();
        search.infeasible = true;
        return false;
    };
    walked += static_cast<std::uint64_t>(n) + (search.extracted ? 0 : nnz);
    if (!prepareCliqueTable(
            domain, table, problem,
            search.extracted ? CliqueExtraction::kSetPacking : CliqueExtraction::kAllRows)) {
        return fail();
    }
    if (!search.extracted) {
        search.extracted = true;
        search.first_entries = table.getNumEntries();
    }

    const Index entries_before = table.getNumEntries();
    BinaryProbing found;
    BinaryProber prober(problem, dp, domain, table, found);
    for (Index j = 0; j < n && j < static_cast<Index>(primals.size()) && !table.isFull(); ++j) {
        if (problem.col_type[j] == VarType::Continuous || probed_[j] != 0 ||
            std::abs(primals[j] - std::round(primals[j])) <= kProbeFeasTol || !prober.isBinary(j)) {
            continue;
        }
        if (pastDeadline()) {
            break;
        }
        probed_[j] = 1;
        Index num_reductions = 0;
        if (!prober.runProbing(j, num_reductions)) {
            continue;
        }
        if (domain.infeasible()) {
            return fail();
        }
        if (domain.stoppedAtDeadline()) {
            // Cut short: what it found is valid, but the column is not done.
            probed_[j] = 0;
            break;
        }
        for (const Index val : {0, 1}) {
            if (!prober.probed(j, val)) {
                continue;
            }
            auto& kept = probing_implications_[2 * static_cast<std::size_t>(j) +
                                               static_cast<std::size_t>(val)];
            for (const ProbeImplied& c : prober.implied(val)) {
                kept.push_back({c.col, c.lower, c.upper});
            }
        }
    }
    search.next_cleanup -= std::max<Index>(0, table.getNumEntries() - entries_before);
    if (search.next_cleanup < 0 && !pastDeadline()) {
        if (!domain.propagate()) {
            return fail();
        }
        table.cleanupFixed(domain);
        walked += static_cast<std::uint64_t>(n);
        if (!domain.infeasible()) {
            table.runCliqueMerging(domain, problem.matrix.numNonzeros(),
                                   [this] { return deadline_.passed(); });
        }
        search.next_cleanup = std::min(search.first_entries, table.getNumEntries());
        // Presolve's record of the rows merging changes.
        table.getCliqueExtensions().clear();
    }
    table.getDeletedRows().clear();
    if (!domain.propagate()) {
        return fail();
    }
    table.cleanupFixed(domain);
    walked += static_cast<std::uint64_t>(n);
    if (domain.infeasible() || !domain.propagate()) {
        return fail();
    }
    charge();
    for (Index j = 0; j < n; ++j) {
        search.lower[j] = dp.getLower(j);
        search.upper[j] = dp.getUpper(j);
    }
    cliques_probed_ = true;
    return true;
}

void SeparatorManager::copyCliqueSearchBounds(std::vector<Real>& lower,
                                              std::vector<Real>& upper) const {
    lower = clique_search_->lower;
    upper = clique_search_->upper;
}

namespace {

/// The bounds a call left, as the domain the search's subsumption reads: it
/// asks only which columns are fixed.
class FixedBounds final : public CliqueDomain {
public:
    FixedBounds(std::vector<Real>& lower, std::vector<Real>& upper)
        : lower_(lower), upper_(upper) {}

    [[nodiscard]] Real lower(Index col) const override { return lower_[col]; }
    [[nodiscard]] Real upper(Index col) const override { return upper_[col]; }
    void changeLower(Index col, Real value) override {
        lower_[col] = value;
        infeasible_ = infeasible_ || value > upper_[col];
    }
    void changeUpper(Index col, Real value) override {
        upper_[col] = value;
        infeasible_ = infeasible_ || value < lower_[col];
    }
    void fixCol(Index col, Real value) override {
        changeLower(col, std::max(value, lower_[col]));
        changeUpper(col, std::min(value, upper_[col]));
    }
    [[nodiscard]] bool infeasible() const override { return infeasible_; }
    void markInfeasible() override { infeasible_ = true; }
    void propagate(std::vector<Index>& /*changed*/) override {}

private:
    std::vector<Real>& lower_;
    std::vector<Real>& upper_;
    bool infeasible_ = false;
};

}  // namespace

Int SeparatorManager::separateCliqueSearch(const LpProblem& problem, std::span<const Real> primals,
                                           CutPool& pool, CutFamilyStats& stats) {
    if (static_cast<Index>(primals.size()) < problem.num_cols ||
        !probeWithCliques(problem, primals)) {
        return 0;
    }
    CliqueSearch& search = *clique_search_;
    Int accepted = 0;
    const auto add = [&](std::vector<std::pair<Index, Real>>& entries, Real rhs) {
        std::ranges::sort(entries);
        Cut cut;
        cut.family = CutFamily::Clique;
        cut.lower = -kInf;
        cut.upper = rhs;
        for (const auto& [col, coef] : entries) {
            cut.indices.push_back(col);
            cut.values.push_back(coef);
        }
        ++stats.attempted;
        if (addViolatedCut(std::move(cut), primals, pool, stats)) {
            ++accepted;
        }
    };

    std::vector<std::pair<Index, Real>> entries;
    std::vector<Index> cols;
    for (Index j = 0; j < problem.num_cols; ++j) {
        if (problem.col_type[j] == VarType::Continuous) {
            continue;
        }
        cols.push_back(j);
        if (accepted >= max_cuts_per_family_) {
            continue;
        }
        if (primals[j] > search.upper[j] + kProbeFeasTol) {
            entries.assign({{j, 1.0}});
            add(entries, search.upper[j]);
        }
        if (primals[j] < search.lower[j] - kProbeFeasTol) {
            entries.assign({{j, -1.0}});
            add(entries, -search.lower[j]);
        }
    }

    const std::int64_t max_queries = 1000000 +
                                     100 * static_cast<std::int64_t>(problem.matrix.numNonzeros()) +
                                     1000 * lp_iterations_ - search.queries;
    if (max_queries < 0 || accepted >= max_cuts_per_family_ || pastDeadline()) {
        return accepted;
    }
    FixedBounds domain(search.lower, search.upper);
    std::int64_t queries = 0;
    const auto cliques =
        search.table.separateCliques(domain, primals, cols, kProbeFeasTol, max_queries, queries,
                                     [this] { return pastDeadline(); });
    search.queries += queries;
    work_ += static_cast<std::uint64_t>(queries);
    for (const auto& clique : cliques) {
        if (accepted >= max_cuts_per_family_) {
            break;
        }
        entries.clear();
        Real rhs = 1.0;
        for (const PresolveCliqueTable::CliqueVar v : clique) {
            entries.emplace_back(v.col, v.val != 0 ? 1.0 : -1.0);
            rhs -= v.val != 0 ? 0.0 : 1.0;
        }
        add(entries, rhs);
    }
    return accepted;
}

}  // namespace mipx
