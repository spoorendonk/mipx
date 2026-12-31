#pragma once

#include "mipx/core.h"
#include "mipx/cut_pool.h"
#include "mipx/deadline.h"
#include "mipx/dual_simplex.h"
#include "mipx/gomory.h"
#include "mipx/lp_problem.h"

#include <algorithm>
#include <array>
#include <cstdint>
#include <limits>
#include <memory>
#include <span>
#include <utility>
#include <vector>

namespace mipx {

class CliqueTable;
class VariableBoundStore;

struct CutFamilyStats {
    Int attempted = 0;
    Int generated = 0;
    Int accepted = 0;
    Real efficacy_sum = 0.0;
    Real lp_delta = 0.0;
    double time_seconds = 0.0;
    // Ticks (work_units.h), about a nanosecond each: what decisions read in
    // place of time_seconds, so that they repeat (#808). An estimate: Gomory,
    // path and the HiGHS-style cMIR and mod-k cuts count the entries they
    // visit, the other families their loops' steps. The tableau rows' BTRANs
    // are in the next LP solve's work units instead.
    std::uint64_t work = 0;
    // Coefficient strengthening (SeparatorManager::setStrengthenCuts): accepted
    // cuts with at least one coefficient tightened, the coefficients tightened,
    // and the efficacy those cuts gained over their unstrengthened form, summed.
    Int strengthened = 0;
    Int strengthened_coefs = 0;
    Real strengthen_efficacy_gain = 0.0;
    // Rows added by successful cut rounds and still present at the end of the cut loop.
    Int installed = 0;
};

/// Adds `count` to an attempted or generated counter, saturating at Int's
/// maximum: a long row's candidate pairs alone can pass its range (190k
/// binaries: 1.8e10).
inline void addSaturated(Int& counter, std::int64_t count) {
    const std::int64_t room = std::int64_t{std::numeric_limits<Int>::max()} - counter;
    counter += static_cast<Int>(std::min(count, room));
}

struct CutSeparationStats {
    std::array<CutFamilyStats, static_cast<std::size_t>(CutFamily::Count)> families{};

    [[nodiscard]] CutFamilyStats& at(CutFamily family) {
        return families[static_cast<std::size_t>(family)];
    }
    [[nodiscard]] const CutFamilyStats& at(CutFamily family) const {
        return families[static_cast<std::size_t>(family)];
    }
    /// The families' ticks, summed.
    [[nodiscard]] std::uint64_t work() const {
        std::uint64_t ticks = 0;
        for (const CutFamilyStats& s : families) {
            ticks += s.work;
        }
        return ticks;
    }
};

struct CutFamilyConfig {
    bool gomory = true;
    bool mir = true;
    bool cover = true;
    bool implied_bound = true;
    bool clique = true;
    bool zero_half = true;
    bool mixing = true;
    bool cmir = true;
    // CMIR's cut generation: HiGHS's cMIR heuristic (bound substitution, a
    // delta search, both row sides; #739) when on, the earlier single-row
    // rounding with no delta when off. Off until a #705 panel smoke shows it
    // better: it closes much of mik-250-20-75-4's gap, but its high-efficacy
    // cuts displace Gomory and clique cuts on roll3000, swath1, enlight_hard.
    bool cmir_delta_search = false;
    // Implied-bound cuts from probing fractional binaries during separation
    // (HiGHS's separateImpliedBounds, #754) in place of the row and
    // variable-bound scan when on. Root only; off until a #705 panel smoke
    // shows it better.
    bool implied_bound_probing = false;
    // Clique cuts from a search over every clique of a HiGHS clique table,
    // which holds the rows' cliques and the edges found by probing the
    // fractional binaries (HiGHS's separateCliques, #903), in place of the
    // row pairs and the stored cliques when on. Root only.
    bool clique_search = false;
    bool strong_cg = true;
    bool lifted_cover = true;
    bool mod_k = true;
    // Mod-k cuts from aggregations of several LP rows, found by solving the
    // tight rows' system over GF(k) (HiGHS's HighsModkSeparator, #755), in
    // place of the single-row rounding when on. Root only; off until a #705
    // panel smoke shows it better.
    bool mod_k_aggregation = false;
    // A lifted cover of each base inequality of the separators that take
    // HiGHS's cut generation, cmir_delta_search, mod_k_aggregation and path,
    // kept unless the CMIR cut is more efficacious (HiGHS's tryGenerateCut, #757).
    // No effect without one of them; off until a #705 panel smoke shows it
    // better.
    bool cut_generation_covers = false;
    // Off until benchmarked: before #219 these two families never built a
    // cut, so turning them on changes the default search. Both are dominated
    // by single-row cuts (see intersection_cut.cpp); #221 decides.
    bool intersection_cut = false;
    bool multi_row = false;
    // Root only. Separation needs globally valid rows and column bounds.
    bool flow_cover = false;
    bool aggregate = false;
    // CMIR and path mixing cuts of rows aggregated along paths of continuous
    // columns (HiGHS's HighsPathSeparator, #761). At the root, and at tree
    // nodes with MipSolver::setNodeCuts() (#946).
    bool path = false;
    // Lifted covers and CMIR cuts of the LP rows summed by rows of the basis
    // inverse (HiGHS's HighsTableauSeparator, #882). At the root, and at tree
    // nodes with MipSolver::setNodeTableauCuts() (#953).
    bool tableau = false;
};

class SeparatorManager {
public:
    SeparatorManager();
    ~SeparatorManager();
    SeparatorManager(const SeparatorManager&) = delete;
    SeparatorManager& operator=(const SeparatorManager&) = delete;
    SeparatorManager(SeparatorManager&&) noexcept;
    SeparatorManager& operator=(SeparatorManager&&) noexcept;

    void setConfig(const CutFamilyConfig& config) { config_ = config; }
    [[nodiscard]] const CutFamilyConfig& config() const { return config_; }
    void setMaxCutsPerFamily(Int value) { max_cuts_per_family_ = std::max<Int>(1, value); }
    void setMinViolation(Real value) { min_violation_ = std::max<Real>(1e-8, value); }
    void setVariableBoundStore(const VariableBoundStore* store) { vb_store_ = store; }
    /// Use retained global column bounds to derive conditional bounds from rows.
    void setImpliedBoundDomainFeedback(bool enabled) { implied_bound_domain_feedback_ = enabled; }
    /// Tighten each separated cut's coefficients with strengthenCut before it
    /// is scored and pooled, against the column bounds of the LpProblem passed
    /// to separate(), which must therefore hold wherever the cut is used.
    /// Applies to every family. Off by default until benchmarked.
    void setStrengthenCuts(bool enabled) { strengthen_cuts_ = enabled; }
    /// Continuous columns of the model passed to separate() that are whole in
    /// each of its solutions: every family then treats them as integer.
    void setImpliedIntegers(std::vector<Index> cols) { implied_integers_ = std::move(cols); }
    /// The solve's LP iterations so far, which the clique search's work limit
    /// grows with (HiGHS's total_lp_iterations).
    void setLpIterations(std::int64_t n) { lp_iterations_ = n; }
    /// LP iterations, a tenth of which adds to the tableau separator's limit on
    /// tries, as in HiGHS. Left at 0 at the root; see tableau_separator.cpp.
    void setTableauLpIterations(std::int64_t n) { tableau_lp_iterations_ = n; }
    /// Attach a persistent clique table. When set, the clique family also
    /// separates maximal-clique inequalities from the table in addition to the
    /// pairwise row scan. The table must outlive the manager.
    void setCliqueTable(const CliqueTable* table) { clique_table_ = table; }
    /// Declare how many leading LP rows are valid in the whole tree, for the
    /// families that substitute a row logical back into structural columns,
    /// and for singleton flow covers that require two global source rows.
    /// See GomorySeparator::setGlobalRowCount; negative means "only the rows of
    /// the LpProblem passed to separate()".
    void setGlobalRowCount(Index n) { global_row_count_ = n; }
    /// Declare rows inside that prefix as node-local; see
    /// GomorySeparator::setLocalRows. Applies to tableau families and flow covers.
    void setLocalRows(std::vector<Index> rows) {
        std::ranges::sort(rows);
        gomory_.setLocalRows(rows);
        local_rows_ = std::move(rows);
    }

    /// Separation stops at @p deadline, seen within 16 polls of passing it
    /// (pastDeadline()): no family starts once it is seen, and the row and
    /// candidate loops stop between rows (#336). A round cut short keeps the
    /// cuts it pooled. The default, an unset Deadline, never stops.
    void setDeadline(const Deadline& deadline) {
        gomory_.setDeadline(deadline);
        deadline_ = deadline;
        deadline_polls_ = 0;
        past_deadline_ = false;
    }

    /// An optional guide may steer families that use only model rows and
    /// bounds. LP-based families always use the point from the given basis.
    Int separate(DualSimplexSolver& lp, const LpProblem& problem, std::span<const Real> primals,
                 CutPool& pool, CutSeparationStats& stats, std::span<const Real> guide = {});

private:
    /// Reads the clock on the first call and every 16th after it: the row loops call it per row,
    /// and most rows are skipped by a filter that costs less than a clock
    /// read. The quadratic loops call it per inner step, so a long row still
    /// reaches the clock quickly. Once past, it stays past.
    /// Being called once a step, it also counts the steps as work.
    [[nodiscard]] bool pastDeadline() const {
        work_ += kStepTicks;
        if (!deadline_.isSet()) {
            return false;
        }
        if (!past_deadline_ && (deadline_polls_++ & 15U) == 0) {
            past_deadline_ = deadline_.passed();
        }
        return past_deadline_;
    }

    Int separateGomory(DualSimplexSolver& lp, const LpProblem& problem,
                       std::span<const Real> primals, CutPool& pool, CutFamilyStats& stats);
    Int separateMir(const LpProblem& problem, std::span<const Real> primals, CutPool& pool,
                    CutFamilyStats& stats);
    Int separateCover(const LpProblem& problem, std::span<const Real> primals, CutPool& pool,
                      CutFamilyStats& stats);
    Int separateImpliedBound(const LpProblem& problem, std::span<const Real> primals, CutPool& pool,
                             CutFamilyStats& stats);
    /// The implied-bound family while config_.implied_bound_probing is on
    /// (implied_bound_probing.cpp, #754).
    Int separateImpliedBoundProbing(const LpProblem& problem, std::span<const Real> primals,
                                    CutPool& pool, CutFamilyStats& stats);
    /// Probe the fractional binaries at `primals` not probed before, with the
    /// clique table, and keep their implications and edges; false when the
    /// problem is infeasible.
    bool probeWithCliques(const LpProblem& problem, std::span<const Real> primals);
    /// The global bounds probeWithCliques left.
    void copyCliqueSearchBounds(std::vector<Real>& lower, std::vector<Real>& upper) const;
    Int separateClique(const LpProblem& problem, std::span<const Real> primals, CutPool& pool,
                       CutFamilyStats& stats);
    /// The clique family while config_.clique_search is on
    /// (clique_separator.cpp, #903).
    Int separateCliqueSearch(const LpProblem& problem, std::span<const Real> primals, CutPool& pool,
                             CutFamilyStats& stats);
    /// Separate maximal-clique inequalities held in the attached clique table.
    /// @param already_accepted  cuts the pairwise scan already took from the
    ///                          per-family budget.
    Int separateCliqueTableCover(const LpProblem& problem, std::span<const Real> primals,
                                 CutPool& pool, CutFamilyStats& stats, Int already_accepted);
    Int separateZeroHalf(const LpProblem& problem, std::span<const Real> primals, CutPool& pool,
                         CutFamilyStats& stats);
    Int separateMixing(const LpProblem& problem, std::span<const Real> primals, CutPool& pool,
                       CutFamilyStats& stats);
    Int separateCmir(DualSimplexSolver& lp, const LpProblem& problem, std::span<const Real> primals,
                     CutPool& pool, CutFamilyStats& stats);
    /// CMIR before #739, the default while config_.cmir_delta_search is off.
    Int separateCmirLegacy(const LpProblem& problem, std::span<const Real> primals, CutPool& pool,
                           CutFamilyStats& stats);
    Int separateStrongCg(DualSimplexSolver& lp, const LpProblem& problem,
                         std::span<const Real> primals, CutPool& pool, CutFamilyStats& stats);
    Int separateLiftedCover(const LpProblem& problem, std::span<const Real> primals, CutPool& pool,
                            CutFamilyStats& stats);
    Int separateModK(const LpProblem& problem, std::span<const Real> primals, CutPool& pool,
                     CutFamilyStats& stats);
    /// The mod-k family while config_.mod_k_aggregation is on
    /// (mod_k_aggregation.cpp, #755).
    Int separateModKAggregation(DualSimplexSolver& lp, const LpProblem& problem,
                                std::span<const Real> primals, CutPool& pool,
                                CutFamilyStats& stats);
    Int separateIntersectionCut(DualSimplexSolver& lp, const LpProblem& problem,
                                std::span<const Real> primals, CutPool& pool,
                                CutFamilyStats& stats);
    Int separateMultiRow(DualSimplexSolver& lp, const LpProblem& problem,
                         std::span<const Real> primals, CutPool& pool, CutFamilyStats& stats);
    Int separateFlowCover(const LpProblem& problem, std::span<const Real> primals, CutPool& pool,
                          CutFamilyStats& stats);
    Int separateAggregates(const LpProblem& problem, std::span<const Real> primals, CutPool& pool,
                           CutFamilyStats& stats);
    /// Path separator (path_separator.cpp, #761).
    Int separatePath(DualSimplexSolver& lp, const LpProblem& problem, std::span<const Real> primals,
                     CutPool& pool, CutFamilyStats& stats);
    /// Tableau separator (tableau_separator.cpp, #882).
    Int separateTableau(DualSimplexSolver& lp, const LpProblem& problem,
                        std::span<const Real> primals, CutPool& pool, CutFamilyStats& stats);

    [[nodiscard]] bool isEnabled(CutFamily family) const;

    /// Common acceptance path for every separator. Applies the minimum-violation
    /// threshold, computes the efficacy and updates @p stats when the pool
    /// takes the cut. Every family SeparatorManager owns routes through this;
    /// separateCliqueTableCover re-offers its scratch pool's cuts here so their
    /// statistics flow through it too. The numerical-safety screen is enforced
    /// by CutPool::addCut; it is applied here first only to skip computing the
    /// efficacy of a cut the pool would reject.
    bool addViolatedCut(Cut cut, std::span<const Real> primals, CutPool& pool,
                        CutFamilyStats& stats) const;
    /// What maybeStrengthen did to one cut, recorded only once the pool
    /// takes it, so the statistics describe pooled cuts.
    struct Strengthening {
        Int coefs = 0;
        Real efficacy_gain = 0.0;
        void record(CutFamilyStats& stats) const;
    };
    /// Strengthen @p cut in place when strengthening is on, keeping the
    /// original if the result fails the numerical-safety screen. Expects a cut
    /// that already passed the screen.
    Strengthening maybeStrengthen(Cut& cut, std::span<const Real> primals) const;

    CutFamilyConfig config_{};
    GomorySeparator gomory_{};
    Int max_cuts_per_family_ = 50;
    Real min_violation_ = kDefaultCutMinViolation;
    Index global_row_count_ = -1;
    std::vector<Index> local_rows_;  // sorted
    const VariableBoundStore* vb_store_ = nullptr;
    bool implied_bound_domain_feedback_ = false;
    const CliqueTable* clique_table_ = nullptr;
    bool strengthen_cuts_ = false;
    std::vector<Index> implied_integers_;
    Deadline deadline_;
    // pastDeadline()'s poll counter and latch. A manager is used from one
    // thread at a time.
    mutable unsigned deadline_polls_ = 0;
    mutable bool past_deadline_ = false;
    // Ticks of every separate() so far, the pool's scans left out.
    static constexpr std::uint64_t kStepTicks = 32;
    static constexpr std::uint64_t kTableauTicks = 4;
    mutable std::uint64_t work_ = 0;
    const LpProblem* problem_ = nullptr;  // for maybeStrengthen, within separate() only

    /// A bound that fixing a binary to 0 or 1 propagates to a non-binary
    /// column: HiGHS's Implication, kept by separateImpliedBoundProbing
    /// across the calls one manager makes.
    struct ProbingImplication {
        Index col = -1;
        Real lower = -kInf;
        Real upper = kInf;
    };
    // Indexed 2 * column + value; filled once per column, when it is probed.
    std::vector<std::vector<ProbingImplication>> probing_implications_;
    std::vector<std::uint8_t> probed_;  // per column
    /// The clique table and the global domain config_.clique_search probes
    /// with, kept across the calls one manager makes (clique_separator.cpp).
    struct CliqueSearch;
    std::unique_ptr<CliqueSearch> clique_search_;
    // probeWithCliques ran to its end in this separate() call, whose
    // implied-bound and clique families share it.
    bool cliques_probed_ = false;
    std::int64_t lp_iterations_ = 0;
    // separateTableau()'s calls and the basis rows it tried, over the calls
    // one manager makes: HiGHS's getNumCalls() and numTries.
    std::int64_t tableau_calls_ = 0;
    std::int64_t tableau_tries_ = 0;
    std::int64_t tableau_lp_iterations_ = 0;
};

}  // namespace mipx
