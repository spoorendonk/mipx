// Translated from HiGHS 1.16: highs/presolve/HPresolveEnumeration.cpp
// (HPresolve::enumerateSolutions), with the probing score of
// HPresolveProbing.cpp (HPresolve::computeProbingScore). HiGHS's licence is
// in enumeration.h.

#include "enumeration.h"

#include "mipx/deadline.h"
#include "mipx/domain.h"
#include "mipx/lp_problem.h"
#include "presolve_clique_table.h"

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <span>
#include <tuple>
#include <utility>

namespace mipx {

namespace {

// HiGHS's limits: the most unfixed binaries in a row, the most rows checked,
// the overlap (percent of the shorter row) past which a row is too similar to
// a better one, and the consecutive rows without a tightening it tolerates.
constexpr std::size_t kMaxRowSize = 8;
constexpr Index kMaxNumRowsChecked = 400;
constexpr std::size_t kMaxPercentageRowOverlap = 50;
constexpr Index kMaxNumFails = 6;

// HiGHS's primal feasibility tolerance, for redundant rows and cliques.
constexpr Real kFeasTol = 1e-6;

// The score caps of HiGHS's computeProbingScore.
constexpr std::int64_t kMaxImplicationProduct = 5000;
constexpr std::int64_t kMaxImplicationSum = 100;

/// The DomainPropagator as the clique table's domain. HiGHS's changeBound
/// adds the clique table's implications of each binary it fixes; here
/// propagate() alternates the propagator's fixpoint with the table's
/// implications of the binaries fixed since mark(), until neither changes a
/// bound (HiGHS reaches the same fixpoint).
class PropagatorDomain final : public CliqueDomain {
public:
    PropagatorDomain(DomainPropagator& dp, const PresolveCliqueTable* table, Index num_rows)
        : dp_(dp),
          table_(table),
          mark_(dp.numChanges()),
          row_budget_(static_cast<Int>(std::min<std::int64_t>(
              std::int64_t{DomainPropagator::kMaxRowRounds} * std::max<Index>(num_rows, 1),
              std::numeric_limits<Int>::max()))) {}

    [[nodiscard]] Real lower(Index col) const override { return dp_.getLower(col); }
    [[nodiscard]] Real upper(Index col) const override { return dp_.getUpper(col); }
    void changeLower(Index col, Real value) override {
        if (value > dp_.getUpper(col) + DomainPropagator::kTol) {
            infeasible_ = true;
            return;
        }
        dp_.setBound(col, value, dp_.getUpper(col));
    }
    void changeUpper(Index col, Real value) override {
        if (value < dp_.getLower(col) - DomainPropagator::kTol) {
            infeasible_ = true;
            return;
        }
        dp_.setBound(col, dp_.getLower(col), value);
    }
    void fixCol(Index col, Real value) override {
        if (dp_.getLower(col) < value) {
            changeLower(col, value);
        }
        if (!infeasible_ && dp_.getUpper(col) > value) {
            changeUpper(col, value);
        }
    }
    [[nodiscard]] bool infeasible() const override { return infeasible_; }
    void markInfeasible() override { infeasible_ = true; }
    void propagate(std::vector<Index>& changed) override {
        while (!infeasible_) {
            // Past the first fixpoint every bound change queues its rows, so
            // with none queued there is nothing to propagate. The propagator
            // would sweep every row instead (#736: thousands of sweeps per
            // call on ex10, one per clique added); HiGHS's propagate visits
            // only the rows its changes marked.
            if (!at_fixpoint_ || dp_.hasQueuedRows()) {
                // DomainPropagator::propagate()'s own budget, with the
                // visits it spends counted.
                Int left = row_budget_;
                const bool feasible = dp_.propagateWithRowBudget(left);
                row_visits_ += static_cast<std::uint64_t>(row_budget_ - left);
                if (!feasible) {
                    infeasible_ = true;
                    return;
                }
                at_fixpoint_ = true;
            }
            const std::size_t end = dp_.numChanges();
            for (std::size_t i = mark_; i < end && !infeasible_; ++i) {
                const Index col = dp_.changedColumn(i);
                changed.push_back(col);
                const Real lo = dp_.getLower(col);
                if (table_ != nullptr && lo == dp_.getUpper(col) && (lo == 0.0 || lo == 1.0)) {
                    table_->addImplications(*this, col, static_cast<Index>(lo));
                }
            }
            mark_ = end;
            // Propagate again only if the implications changed a bound.
            if (dp_.numChanges() == end) {
                return;
            }
        }
    }
    /// propagate() without the changed columns; false when infeasible.
    bool propagate() {
        scratch_.clear();
        propagate(scratch_);
        return !infeasible_;
    }
    /// Start the changes propagate() reacts to at the trail's end (after a
    /// checkpoint push or pop).
    void mark() { mark_ = dp_.numChanges(); }
    void clearInfeasible() { infeasible_ = false; }
    /// Row visits of every propagate() so far.
    [[nodiscard]] std::uint64_t rowVisits() const { return row_visits_; }

private:
    DomainPropagator& dp_;
    const PresolveCliqueTable* table_;
    std::size_t mark_;
    Int row_budget_;
    std::uint64_t row_visits_ = 0;
    /// The first propagate() has run: the propagator's every row has been
    /// visited since load().
    bool at_fixpoint_ = false;
    bool infeasible_ = false;
    std::vector<Index> scratch_;
};

std::uint64_t mix64(std::uint64_t x) {
    // splitmix64's finalizer.
    x ^= x >> 30;
    x *= 0xbf58476d1ce4e5b9ULL;
    x ^= x >> 27;
    x *= 0x94d049bb133111ebULL;
    x ^= x >> 31;
    return x;
}

struct CandidateRow {
    // Negated scores, so that the best rows come first.
    double score = 0.0;
    double score2 = 0.0;
    std::uint64_t tie_breaker = 0;
    // Row index, -1 once the row is removed as too similar.
    Index row = -1;
    std::uint64_t signature = 0;
    Index num_binaries = 0;
    // Binaries less the distinct signature bits.
    Index num_coincidences = 0;

    bool operator<(const CandidateRow& other) const {
        return std::tie(score, score2, tie_breaker, row) <
               std::tie(other.score, other.score2, other.tie_breaker, other.row);
    }
};

/// The problem's rows read under bounds that the enumeration tightens.
class Rows {
public:
    explicit Rows(const LpProblem& problem) : problem_(problem) {}

    /// HiGHS's getBinaryRow: the row's unfixed columns into `vars`, sorted,
    /// if all of them are binary and there are one to kMaxRowSize of them.
    bool binaryRow(Index row, std::span<const Real> lower, std::span<const Real> upper,
                   std::vector<Index>& vars) const {
        vars.clear();
        const auto r = problem_.matrix.row(row);
        for (Index k = 0; k < r.size(); ++k) {
            const Index j = r.indices[k];
            if (lower[j] == upper[j]) {
                continue;
            }
            if (!isBinary(j, lower, upper) || vars.size() >= kMaxRowSize) {
                return false;
            }
            vars.push_back(j);
        }
        if (vars.empty()) {
            return false;
        }
        std::ranges::sort(vars);
        return true;
    }

    /// HiGHS's isRedundantRow: the row's activity range lies within its sides.
    [[nodiscard]] bool redundant(Index row, std::span<const Real> lower,
                                 std::span<const Real> upper) const {
        const auto r = problem_.matrix.row(row);
        Real min_activity = 0.0;
        Real max_activity = 0.0;
        for (Index k = 0; k < r.size(); ++k) {
            const Index j = r.indices[k];
            const Real a = r.values[k];
            if (a == 0.0) {
                continue;
            }
            min_activity += a * (a > 0.0 ? lower[j] : upper[j]);
            max_activity += a * (a > 0.0 ? upper[j] : lower[j]);
        }
        const Real lo = problem_.row_lower[row];
        const Real up = problem_.row_upper[row];
        // An infinite bound makes an activity infinite (or NaN, which fails
        // both tests), so the row is then redundant only on an infinite side.
        const bool lower_redundant = lo == -kInf || min_activity >= lo - kFeasTol;
        const bool upper_redundant = up == kInf || max_activity <= up + kFeasTol;
        return lower_redundant && upper_redundant;
    }

    /// For each literal (2j for x_j = 1, 2j + 1 for x_j = 0), the
    /// implications the cliques read off the rows give it: one for a clique
    /// of two, the clique's size less one for a larger one, twice that for an
    /// equation's (HiGHS's getNumImplications).
    [[nodiscard]] std::vector<std::int64_t> cliqueImplications(std::span<const Real> lower,
                                                               std::span<const Real> upper) const {
        std::vector<std::int64_t> implications(2 * static_cast<std::size_t>(problem_.num_cols), 0);
        struct Term {
            Index literal;
            Real weight;
        };
        std::vector<Term> terms;
        for (Index i = 0; i < problem_.num_rows; ++i) {
            const auto r = problem_.matrix.row(i);
            Real shift = 0.0;
            bool pure_binary = true;
            Index unfixed = 0;
            for (Index k = 0; k < r.size() && pure_binary; ++k) {
                const Index j = r.indices[k];
                if (lower[j] == upper[j]) {
                    shift += r.values[k] * lower[j];
                } else if (isBinary(j, lower, upper)) {
                    ++unfixed;
                } else {
                    pure_binary = false;
                }
            }
            if (!pure_binary || unfixed < 2) {
                continue;
            }
            const Real lo = problem_.row_lower[i];
            const Real up = problem_.row_upper[i];
            const bool equation = lo == up;
            // Each finite side as sum(sign * a_j x_j) <= rhs.
            for (const Real sign : {1.0, -1.0}) {
                const Real side = sign > 0.0 ? up : lo;
                if (!std::isfinite(side)) {
                    continue;
                }
                Real rhs = sign * (side - shift);
                terms.clear();
                for (Index k = 0; k < r.size(); ++k) {
                    const Index j = r.indices[k];
                    if (lower[j] == upper[j]) {
                        continue;
                    }
                    const Real t = sign * r.values[k];
                    if (t > 0.0) {
                        terms.push_back({2 * j, t});
                    } else if (t < 0.0) {
                        // t x = -t (1 - x) + t: the complement, with -t on the side.
                        terms.push_back({2 * j + 1, -t});
                        rhs -= t;
                    }
                }
                std::ranges::sort(terms,
                                  [](const Term& a, const Term& b) { return a.weight > b.weight; });
                // The largest weights whose every pair exceeds the side: with
                // the weights descending, it is enough that the last two do.
                std::size_t size = 0;
                for (std::size_t p = 1; p < terms.size(); ++p) {
                    if (terms[p - 1].weight + terms[p].weight <= rhs + kFeasTol) {
                        break;
                    }
                    size = p + 1;
                }
                if (size < 2) {
                    continue;
                }
                const bool exactly_one = equation && size == terms.size() &&
                                         std::ranges::all_of(terms, [&](const Term& t) {
                                             return std::abs(t.weight - rhs) <= kFeasTol;
                                         });
                const std::int64_t count =
                    size == 2 ? 1 : static_cast<std::int64_t>(size - 1) * (exactly_one ? 2 : 1);
                for (std::size_t p = 0; p < size; ++p) {
                    implications[static_cast<std::size_t>(terms[p].literal)] += count;
                }
            }
        }
        return implications;
    }

private:
    [[nodiscard]] bool isBinary(Index j, std::span<const Real> lower,
                                std::span<const Real> upper) const {
        return problem_.col_type[j] != VarType::Continuous && lower[j] == 0.0 && upper[j] == 1.0;
    }

    const LpProblem& problem_;
};

/// HiGHS's compileRows, sorted, then removeSimilarRows. The implication
/// counts are the clique table's when there is one (HiGHS's
/// computeProbingScore), else those of the cliques read off the rows.
std::vector<CandidateRow> candidateRows(const LpProblem& problem, const Rows& rows,
                                        std::span<const Real> lower, std::span<const Real> upper,
                                        const PresolveCliqueTable* table) {
    std::vector<std::int64_t> implications;
    if (table == nullptr) {
        implications = rows.cliqueImplications(lower, upper);
    }
    const auto num_implications = [&](Index j, bool val) -> std::int64_t {
        if (table != nullptr) {
            return table->getNumImplications(j, val);
        }
        return implications[2 * static_cast<std::size_t>(j) + (val ? 0 : 1)];
    };
    std::vector<CandidateRow> candidates;
    std::vector<Index> vars;
    for (Index i = 0; i < problem.num_rows; ++i) {
        if (rows.redundant(i, lower, upper) || !rows.binaryRow(i, lower, upper, vars)) {
            continue;
        }
        std::int64_t score = 0;
        std::int64_t score2 = 0;
        std::uint64_t signature = 0;
        for (const Index j : vars) {
            const std::int64_t up = num_implications(j, true);
            const std::int64_t down = num_implications(j, false);
            score += std::min(kMaxImplicationProduct, up * down);
            score2 += std::min(kMaxImplicationSum, up + down);
            signature |= std::uint64_t{1} << (mix64(static_cast<std::uint64_t>(j)) >> 58);
        }
        const auto n = static_cast<double>(vars.size());
        const auto num_binaries = static_cast<Index>(vars.size());
        candidates.push_back({-static_cast<double>(score) / n, -static_cast<double>(score2) / n,
                              mix64(static_cast<std::uint64_t>(i) ^ 0x9e3779b97f4a7c15ULL), i,
                              signature, num_binaries,
                              num_binaries - static_cast<Index>(std::popcount(signature))});
    }
    std::sort(candidates.begin(), candidates.end());
    if (candidates.size() <= 1) {
        return candidates;
    }

    // The smallest overlap that makes a row with `size` binaries too
    // similar to one at least as long.
    const auto required_overlap = [](std::size_t size) {
        return ((kMaxPercentageRowOverlap + 1) * size + 99) / 100;
    };
    // A column in both rows sets the same signature bit in both, so the
    // common bits are at least the overlap less the bits lost to coinciding
    // columns in either row: this never rejects a similar pair.
    const auto may_be_similar = [&](const CandidateRow& a, const CandidateRow& b) {
        const Index coincidences = std::min(a.num_coincidences, b.num_coincidences);
        const auto common = static_cast<Index>(std::popcount(a.signature & b.signature));
        return static_cast<std::size_t>(common + coincidences) >=
               required_overlap(static_cast<std::size_t>(std::min(a.num_binaries, b.num_binaries)));
    };

    std::vector<Index> vars2;
    Index accepted = 0;
    Index removed = 0;
    for (std::size_t i = 0; i + 1 < candidates.size(); ++i) {
        if (candidates[i].row == -1) {
            continue;
        }
        if (++accepted >= kMaxNumRowsChecked) {
            break;
        }
        rows.binaryRow(candidates[i].row, lower, upper, vars);
        Index active = 0;
        const Index removed_before = removed;
        for (std::size_t ii = i + 1; ii < candidates.size(); ++ii) {
            Index& row2 = candidates[ii].row;
            if (row2 == -1) {
                continue;
            }
            ++active;
            if (!may_be_similar(candidates[i], candidates[ii])) {
                continue;
            }
            rows.binaryRow(row2, lower, upper, vars2);
            std::size_t overlap = 0;
            for (std::size_t a = 0, b = 0; a < vars.size() && b < vars2.size();) {
                if (vars[a] < vars2[b]) {
                    ++a;
                } else if (vars[a] > vars2[b]) {
                    ++b;
                } else {
                    ++a;
                    ++b;
                    ++overlap;
                }
            }
            if ((100 * overlap) / std::min(vars.size(), vars2.size()) > kMaxPercentageRowOverlap) {
                ++removed;
                row2 = -1;
            }
        }
        // Stop once at most one of the rows after this one is left.
        if (active - removed + removed_before <= 1) {
            break;
        }
    }
    std::erase_if(candidates, [](const CandidateRow& c) { return c.row == -1; });
    if (candidates.size() > static_cast<std::size_t>(kMaxNumRowsChecked)) {
        candidates.resize(static_cast<std::size_t>(kMaxNumRowsChecked));
    }
    return candidates;
}

}  // namespace

RowEnumeration enumerateRowSolutions(const LpProblem& problem, const Deadline& deadline,
                                     PresolveCliqueTable* table, CliqueExtraction extraction,
                                     bool merge_cliques, std::uint64_t max_row_visits) {
    RowEnumeration result;
    result.lower = problem.col_lower;
    result.upper = problem.col_upper;
    const auto n = static_cast<std::size_t>(problem.num_cols);
    if (n == 0 || problem.num_rows == 0) {
        return result;
    }

    // The deadline is polled between assignments only: propagate() takes
    // none, so its false is always a proof of infeasibility.
    DomainPropagator dp;
    dp.load(problem);
    if (!dp.prepareTimedPropagation(deadline)) {
        result.stopped_at_deadline = true;
        return result;
    }
    PropagatorDomain domain(dp, table, problem.num_rows);
    if (!domain.propagate()) {
        result.infeasible = true;
        return result;
    }
    if (table != nullptr) {
        if (extraction == CliqueExtraction::kAllRows) {
            // HiGHS's prepareProbing on its first call: the formulation's
            // cliques, then propagation of what they fixed.
            table->extractCliques(domain, problem);
            if (domain.infeasible() || !domain.propagate()) {
                result.infeasible = true;
                return result;
            }
        }
        // HiGHS's prepareProbing ends with cleanupFixed.
        table->cleanupFixed(domain);
        if (domain.infeasible() || !domain.propagate()) {
            result.infeasible = true;
            return result;
        }
    }
    // The bounds of the base domain, kept in step with it.
    std::vector<Real>& lower = result.lower;
    std::vector<Real>& upper = result.upper;
    const auto sync = [&] {
        for (std::size_t j = 0; j < n; ++j) {
            lower[j] = dp.getLower(static_cast<Index>(j));
            upper[j] = dp.getUpper(static_cast<Index>(j));
        }
    };
    sync();

    const Rows rows(problem);
    const auto candidates = candidateRows(problem, rows, lower, upper, table);

    // Per column, the least lower and greatest upper bound over the feasible
    // assignments so far, for the columns every one of them tightened
    // (HiGHS's worst-case bounds).
    std::vector<Real> worst_lower(n, kInf);
    std::vector<Real> worst_upper(n, -kInf);
    std::vector<Index> worst_cols;
    // The assignment (numbered across rows) that last tightened each column.
    std::vector<Index> stamp(n, -1);
    std::vector<Index> vars;
    std::vector<Index> changed;
    // The assignments of the current row that propagation left feasible.
    std::vector<Index> feasible_masks;
    const auto reset = [&](Index j) {
        worst_lower[j] = kInf;
        worst_upper[j] = -kInf;
    };

    // The work limit first, so a run that reaches both reports the
    // deterministic one.
    const auto out_of_budget = [&] {
        if (domain.rowVisits() >= max_row_visits) {
            result.stopped_at_work_limit = true;
            return true;
        }
        if (deadline.passed()) {
            result.stopped_at_deadline = true;
            return true;
        }
        return false;
    };

    Index fails = 0;
    for (const CandidateRow& candidate : candidates) {
        if (out_of_budget()) {
            break;
        }
        const Index row = candidate.row;
        if (rows.redundant(row, lower, upper) || !rows.binaryRow(row, lower, upper, vars)) {
            continue;
        }

        const std::size_t k = vars.size();
        const Index num_assignments = Index{1} << k;
        Index solutions = 0;
        bool cut_short = false;
        worst_cols.clear();
        feasible_masks.clear();
        for (Index mask = 0; mask < num_assignments; ++mask) {
            if (out_of_budget()) {
                cut_short = true;
                break;
            }
            dp.pushCheckpoint();
            domain.mark();
            for (std::size_t b = 0; b < k; ++b) {
                const Real value = ((mask >> (k - 1 - b)) & 1) != 0 ? 1.0 : 0.0;
                dp.setBound(vars[b], value, value);
            }
            const Index assignment = result.assignments++;
            const bool feasible = domain.propagate();
            if (feasible) {
                feasible_masks.push_back(mask);
                dp.collectTightenedColumns(changed);
                if (solutions == 0) {
                    for (const Index j : changed) {
                        worst_cols.push_back(j);
                        worst_lower[j] = dp.getLower(j);
                        worst_upper[j] = dp.getUpper(j);
                    }
                } else {
                    for (const Index j : changed) {
                        stamp[j] = assignment;
                    }
                    std::size_t p = 0;
                    while (p < worst_cols.size()) {
                        const Index j = worst_cols[p];
                        bool drop = stamp[j] != assignment;
                        if (!drop) {
                            worst_lower[j] = std::min(worst_lower[j], dp.getLower(j));
                            worst_upper[j] = std::max(worst_upper[j], dp.getUpper(j));
                            drop = worst_lower[j] <= lower[j] && worst_upper[j] >= upper[j];
                        }
                        if (drop) {
                            reset(j);
                            worst_cols[p] = worst_cols.back();
                            worst_cols.pop_back();
                        } else {
                            ++p;
                        }
                    }
                }
                ++solutions;
            }
            dp.popCheckpoint();
            domain.mark();
            domain.clearInfeasible();
        }
        if (cut_short) {
            for (const Index j : worst_cols) {
                reset(j);
            }
            break;
        }
        ++result.rows_enumerated;
        if (solutions == 0) {
            result.infeasible = true;
            return result;
        }

        // HiGHS's numFails test counts bound changes, cliques and
        // substitutions alike.
        const std::size_t old_num_changes = dp.numChanges();
        const Index old_num_cliques = table != nullptr ? table->numCliques() : 0;
        const std::size_t old_num_substitutions =
            table != nullptr ? table->getSubstitutions().size() : 0;
        domain.mark();

        if (table != nullptr) {
            // All columns form a clique: at most one is 1 (or at most one is
            // 0) in every feasible assignment; an equation when the count is
            // the same in all of them.
            std::size_t min_active = k;
            std::size_t max_active = 0;
            for (const Index mask : feasible_masks) {
                const auto active =
                    static_cast<std::size_t>(std::popcount(static_cast<std::uint32_t>(mask)));
                min_active = std::min(min_active, active);
                max_active = std::max(max_active, active);
            }
            if (max_active == 1 || min_active == k - 1) {
                ++result.cliques_found;
                std::vector<PresolveCliqueTable::CliqueVar> clique(k);
                for (std::size_t b = 0; b < k; ++b) {
                    clique[b] = {vars[b], max_active == 1 ? 1 : 0};
                }
                table->addClique(domain, std::move(clique), min_active == max_active);
                if (domain.infeasible()) {
                    result.infeasible = true;
                    return result;
                }
            }
        }

        bool tightened = false;
        for (const Index j : worst_cols) {
            // DomainPropagator::setBound ignores a change within its kTol.
            if (worst_lower[j] > lower[j] + DomainPropagator::kTol ||
                worst_upper[j] < upper[j] - DomainPropagator::kTol) {
                dp.setBound(j, std::max(worst_lower[j], lower[j]),
                            std::min(worst_upper[j], upper[j]));
                tightened = true;
            }
            reset(j);
        }

        if (table != nullptr) {
            // Two columns equal (or complementary) in every feasible
            // assignment give the equation clique (1 - x) + y = 1 (or
            // (1 - x) + (1 - y) = 1).
            const auto bit = [&](Index mask, std::size_t b) { return (mask >> (k - 1 - b)) & 1; };
            for (std::size_t b = 0; b + 1 < k; ++b) {
                for (std::size_t bb = b + 1; bb < k; ++bb) {
                    bool identical = true;
                    bool complementary = true;
                    for (const Index mask : feasible_masks) {
                        identical = identical && bit(mask, b) == bit(mask, bb);
                        complementary = complementary && bit(mask, b) != bit(mask, bb);
                    }
                    if (!identical && !complementary) {
                        continue;
                    }
                    ++result.cliques_found;
                    table->addClique(domain, {{vars[b], 0}, {vars[bb], identical ? 1 : 0}}, true);
                    if (domain.infeasible()) {
                        result.infeasible = true;
                        return result;
                    }
                }
            }
        }

        if (!domain.propagate()) {
            result.infeasible = true;
            return result;
        }
        sync();
        const bool productive =
            tightened || dp.numChanges() != old_num_changes ||
            (table != nullptr && (table->numCliques() != old_num_cliques ||
                                  table->getSubstitutions().size() != old_num_substitutions));
        if (productive) {
            fails = 0;
        } else if (++fails > kMaxNumFails) {
            break;
        }
    }

    if (table != nullptr) {
        // HiGHS's finaliseProbing and the start of
        // applyConflictGraphSubstitutions: after a later call's set packing
        // rows are read in, the cliques are merged (#741), a fixing of one
        // column of a substitution fixes the other, and a substitution of a
        // fixed column is dropped, the fixing kept.
        table->cleanupFixed(domain);
        if (!domain.infeasible() && extraction == CliqueExtraction::kSetPacking) {
            table->extractCliques(domain, problem, false);
        }
        if (!domain.infeasible() && merge_cliques) {
            table->runCliqueMerging(domain, problem.matrix.numNonzeros());
            result.deleted_rows = std::move(table->getDeletedRows());
            table->getDeletedRows().clear();
            for (const auto& [row, v] : table->getCliqueExtensions()) {
                result.lifted.push_back({row, v.col, v.val == 0});
            }
            table->getCliqueExtensions().clear();
        }
        if (!domain.infeasible()) {
            table->fixSubstitutedCols(domain);
        }
        if (domain.infeasible() || !domain.propagate()) {
            result.infeasible = true;
            return result;
        }
        sync();
        for (const auto& s : table->getSubstitutions()) {
            if (dp.getLower(s.substcol) == dp.getUpper(s.substcol)) {
                continue;
            }
            result.substitutions.push_back({s.substcol, s.replace.col, s.replace.val == 0});
        }
        table->clearSubstitutions();
    }
    result.row_visits = domain.rowVisits();
    return result;
}

}  // namespace mipx
