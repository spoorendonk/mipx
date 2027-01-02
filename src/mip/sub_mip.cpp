// Parts of this file are translated from HiGHS 1.16; the rest is mipx's own.
// The translated parts: the RENS, RINS and reduced-cost sub-MIPs, from
// highs/mip/HighsPrimalHeuristics.cpp (RENS, RINS, rootReducedCost,
// solveSubMip), and the dive they share, from highs/mip/HighsSearch.cpp, with
// the deviations named at each. HiGHS's licence is in
// src/presolve/presolve_clique_table.h.

#include "sub_mip.h"

#include "../heuristics/common.h"
#include "lurking_bounds.h"
#include "mipx/deadline.h"
#include "mipx/domain.h"
#include "mipx/dual_simplex.h"
#include "mipx/heuristic_runtime.h"
#include "mipx/mip_solver.h"
#include "mipx/mip_stats.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <tuple>
#include <unordered_set>
#include <vector>

namespace mipx {

namespace {

/// Switch off the MipSolver defaults that were measured on whole solves only.
void dropWholeSolveDefaults(MipSolver& sub_solver, const SubMipSettings& settings) {
    sub_solver.setRootCutRemoval(false);
    sub_solver.setObjectivePropagationEnabled(false);
    sub_solver.setCliqueTableEnabled(false);
    // The root cut defaults of #778 were measured on whole solves only too.
    // A nested sub-MIP can take the orthogonal selection and the path cuts, under
    // a limit on the rounds (#977). It takes no share of the time: its time limit
    // is what the clock leaves it, which would make the loop's end irreproducible.
    const bool nested_cuts = settings.root_submip_level > 1 && settings.nested_cut_rounds > 0;
    sub_solver.setRootCutLimits({.rounds = nested_cuts ? settings.nested_cut_rounds : 0});
    sub_solver.setRootCutRecheck(false);
    // HiGHS also ends a sub-MIP's root loop by its stall rule, after at most 5
    // rounds. Here the loop keeps the effort mode's own end (#874), but for the
    // nested cut rounds.
    sub_solver.setRootCutOrthogonalSelection(nested_cuts);
    sub_solver.setRootCutRetryBackoff(false);
    sub_solver.setPathCuts(nested_cuts);
    sub_solver.setTableauCuts(false);
    sub_solver.setCliqueSearch(false);
    sub_solver.setRowVariableBounds(false);
    sub_solver.setLpObjectiveCutoffEnabled(false);  // So was #889's.
    // And so were the hybrid branching score and the probing budget (#915).
    sub_solver.setBranchScoreMode(BranchScoreMode::LargerGain);
    sub_solver.setStrongBranchLpBudgetEnabled(false);
    sub_solver.setInheritBoundsEnabled(false);         // So were the inherited bounds (#929).
    sub_solver.setObjectiveIntegralityEnabled(false);  // And the objective's step (#999).
}

}  // namespace

void loadSubMip(MipSolver& sub_solver, const LpProblem& sub, const SubMipSettings& settings) {
    sub_solver.setLpOptions(settings.lp_options);
    sub_solver.setRootLpWorkCap(settings.root_lp_work_cap);
    if (settings.retain_dse) {
        sub_solver.setDualRetainDseWeights(*settings.retain_dse);
    }
    sub_solver.setVerbose(false);
    sub_solver.setPresolve(settings.presolve);
    sub_solver.setCutsEnabled(settings.cuts);
    sub_solver.setNodeLimit(settings.node_limit);
    sub_solver.setGapTolerance(0.0);
    sub_solver.setNumThreads(1);
    sub_solver.setHeuristicMode(HeuristicRuntimeMode::Deterministic);
    sub_solver.setHeuristicSeed(settings.seed);
    sub_solver.setPreRootFeasibilityJumpEnabled(false);
    sub_solver.setPreRootLocalMipEnabled(false);
    sub_solver.setPreRootSetSearchEnabled(false);
    sub_solver.setGpuImproveEnabled(false);
    sub_solver.setFeasibilityJumpBeforePresolve(false);
    sub_solver.setSubMipRensEnabled(false);
    sub_solver.setRootSubMipsEnabled(settings.root_submip_level > 0);
    sub_solver.setRootSubMipLevel(settings.root_submip_level);
    sub_solver.setSubMipRinsEnabled(settings.submip_rins);
    sub_solver.setRootCentralRoundingEnabled(settings.central_rounding);
    sub_solver.setStallNodeLimit(settings.stall_nodes);
    sub_solver.setLpIterationLimit(settings.lp_iterations);
    // The limit ends there: in nested sub-MIPs it cost turia its incumbent (#881).
    sub_solver.setSubMipStallNodes(0);
    sub_solver.setPlungeControls(settings.plunge_depth, kSubMipPlungeBoundQuotient);
    sub_solver.setSubMipPlungeDepth(settings.plunge_depth);
    if (settings.cutoff < kInf) {
        sub_solver.setObjectiveCutoff(settings.cutoff);
    }
    sub_solver.setIncumbentDive(0);
    sub_solver.setNestedSubMipCutRounds(settings.nested_cut_rounds);
    sub_solver.setSubMipDefaultsShare(settings.defaults_share);
    // Measured on whole solves only, and never tried in a sub-MIP: #766, #988 and
    // #991. The root restart (#764) found no more points in one (#1094).
    sub_solver.setRootRestart(false);
    sub_solver.setRootCutCostPerturbation(false);
    sub_solver.setRootCutStallCostPerturbation(false);
    // The four tree switches of #1108 were measured with sub-MIPs that ran
    // without them, whatever settings.defaults_share is.
    sub_solver.setNodeCuts(false);
    sub_solver.setProbeUntilBestReliable(false);
    sub_solver.setBoundConflictLearningEnabled(false);
    sub_solver.setNodeCliquePropagation(false);
    sub_solver.setPreLpPropagationBoundsEnabled(false);  // Measured on whole solves only (#1121).
    sub_solver.setAutoOrbitalFixing(false);              // Likewise (#1216).
    sub_solver.setCliqueMaxBinaries(2000);
    const bool defaults = settings.defaults_share > 0.0;
    if (defaults) {
        // Under the work limit the tableau cuts brought no more points: their
        // separation takes the work of the other cuts' rounds (#1094).
        sub_solver.setTableauCuts(false);
        sub_solver.setRootCutWorkLimit(
            std::max(kSubMipCutWorkFloor, settings.defaults_share * settings.parent_work));
    } else {
        dropWholeSolveDefaults(sub_solver, settings);
    }
    sub_solver.load(sub);
    // Set after load(), which settles the defaults a sub-MIP without integers takes.
    PresolveOptions presolve_options = sub_solver.getRootPresolveOptions();
    // Both measured on the loaded model only (#1119, #1137).
    presolve_options.enable_aggregator_long_pass = false;
    presolve_options.enable_covering_dominated_columns = false;
    if (sub.hasIntegers()) {
        presolve_options.aggregator_fill_refusals = settings.aggregator_fill_refusals;
    }
    if (!defaults) {
        // Presolve probing was measured on whole solves only too (#874).
        presolve_options.enable_probing = false;
    }
    sub_solver.setRootPresolveOptions(presolve_options);
}

MipResult solveSubMip(const LpProblem& sub, const SubMipSettings& settings,
                      const Deadline& deadline, NestedSubMips* nested) {
    MipSolver sub_solver;
    loadSubMip(sub_solver, sub, settings);
    if (deadline.isSet()) {
        sub_solver.setTimeLimit(deadline.remainingSeconds());
    }
    MipResult result = sub_solver.solve();
    if (nested != nullptr) {
        *nested = {
            .deepest_level = sub_solver.getDeepestRootSubMipLevel(),
            .rins_ran = sub_solver.getSubMipRinsStats().ran,
            .stalled = sub_solver.getSearchStats().stall_limit_reached,
            .lp_limited = sub_solver.getSearchStats().lp_iteration_limit_reached,
            .nested_stalled = sub_solver.getRootReducedCostStats().sub_mips_stalled +
                              sub_solver.getSubMipRensStats().sub_mips_stalled +
                              sub_solver.getSubMipRinsStats().sub_mips_stalled,
            .nodes = sub_solver.getNestedSubMipNodes(),
            .plunge_nodes = sub_solver.getSearchStats().plunge_nodes,
            .nested_plunge_nodes = sub_solver.getRootReducedCostStats().sub_mip_plunge_nodes +
                                   sub_solver.getSubMipRensStats().sub_mip_plunge_nodes +
                                   sub_solver.getSubMipRinsStats().sub_mip_plunge_nodes,
            .root_lps_resolved = (sub_solver.getLpStats().root_lp_resolved ? 1 : 0) +
                                 sub_solver.getRootReducedCostStats().root_lps_resolved +
                                 sub_solver.getSubMipRensStats().root_lps_resolved +
                                 sub_solver.getSubMipRinsStats().root_lps_resolved};
    }
    return result;
}

namespace {

// HiGHS 1.16's RENS (HighsPrimalHeuristics::RENS and solveSubMip), at the
// root. Its constants, by their HiGHS names:
constexpr Real kFeasTol = 1e-6;                // mip_feasibility_tolerance
constexpr Real kTargetFixingRate = 0.6;        // determineTargetFixingRate, no observations yet
constexpr Real kMaxReducedCostRate = 0.5;      // rootReducedCost stops fixing here,
constexpr Real kMinReducedCostRate = 0.3;      // and solves no sub-MIP below this.
constexpr Real kMinSubMipFixingRate = 0.1;     // below it HiGHS dives depth-first instead
constexpr Real kMinRinsFixingRate = 0.25;      // minfixingrate
constexpr Int kMaxBacktracks = 10;             // nbacktracks
constexpr Int kSubMipNodeLimit = 200;          // 200 + num_nodes / 20, num_nodes = 0 at the root
constexpr Int kRetryLpIterationBase = 100000;  // subMipShouldRetry

// A deterministic tie-break, where HiGHS uses HighsHashHelpers::hash.
std::uint64_t mixHash(std::uint64_t x) {
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}

// HiGHS's calcFixVal: keep moving away from the root LP point when the dive
// moved at least 0.4, else round against the objective, else to nearest.
Real calcFixVal(Real rootchange, Real fracval, Real cost) {
    if (rootchange >= 0.4) {
        return std::ceil(fracval);
    }
    if (rootchange <= -0.4) {
        return std::floor(fracval);
    }
    if (cost > 0.0) {
        return std::ceil(fracval);
    }
    if (cost < 0.0) {
        return std::floor(fracval);
    }
    return std::floor(fracval + 0.5);
}

bool isIntegerColumn(VarType type) {
    return type == VarType::Integer || type == VarType::Binary;
}

/// HiGHS's intcols order (setupIntCols): most up-times-down locks first, then
/// most clique implications, then the hash.
std::vector<Index> orderedIntegerColumns(const LpProblem& problem, const CliqueTable* cliques) {
    const Index n = problem.num_cols;
    std::vector<Int> uplocks(n, 0);
    std::vector<Int> downlocks(n, 0);
    for (Index i = 0; i < problem.num_rows; ++i) {
        const bool has_upper = problem.row_upper[i] < kInf;
        const bool has_lower = problem.row_lower[i] > -kInf;
        const auto row = problem.matrix.row(i);
        for (Index k = 0; k < row.size(); ++k) {
            const Index j = row.indices[k];
            const Real a = row.values[k];
            if (a > 0.0) {
                uplocks[j] += has_upper ? 1 : 0;
                downlocks[j] += has_lower ? 1 : 0;
            } else if (a < 0.0) {
                uplocks[j] += has_lower ? 1 : 0;
                downlocks[j] += has_upper ? 1 : 0;
            }
        }
    }
    // HighsCliqueTable::getNumImplications(col, val): one per two-literal
    // clique, (size - 1) * (1 + equality) per larger one.
    const auto implications = [&](Index j, bool value) -> Real {
        if (cliques == nullptr) {
            return 0.0;
        }
        Real count = 0.0;
        for (const Index c : cliques->cliquesOf(Literal{j, !value})) {
            const auto& clique = cliques->clique(c);
            const auto size = static_cast<Real>(clique.literals.size());
            count += size <= 2.0 ? 1.0 : (size - 1.0) * (clique.is_equality ? 2.0 : 1.0);
        }
        return count;
    };

    struct Keyed {
        Real lock_score;
        Real clique_score;
        std::uint64_t hash;
        Index col;
    };
    std::vector<Keyed> keyed;
    for (Index j = 0; j < n; ++j) {
        if (!isIntegerColumn(problem.col_type[j])) {
            continue;
        }
        keyed.push_back({(kFeasTol + uplocks[j]) * (kFeasTol + downlocks[j]),
                         (kFeasTol + implications(j, true)) * (kFeasTol + implications(j, false)),
                         mixHash(static_cast<std::uint64_t>(j)), j});
    }
    std::ranges::sort(keyed, [](const Keyed& a, const Keyed& b) {
        if (a.lock_score != b.lock_score) {
            return a.lock_score > b.lock_score;
        }
        return std::tie(a.clique_score, a.hash, a.col) > std::tie(b.clique_score, b.hash, b.col);
    });
    std::vector<Index> order;
    order.reserve(keyed.size());
    for (const auto& k : keyed) {
        order.push_back(k.col);
    }
    return order;
}

/// HeuristicNeighbourhood: the share of the integer columns unfixed at the
/// start that the domain's changes since have fixed. Columns fixed before
/// count nowhere, as HiGHS drops them (removeFixedIndices).
class FixingRate {
public:
    FixingRate(const DomainPropagator& domain, std::span<const VarType> types)
        : domain_(domain), types_(types), start_(domain.numChanges()), checked_(start_) {
        for (Index j = 0; std::cmp_less(j, types.size()); ++j) {
            if (domain.getLower(j) < domain.getUpper(j)) {
                ++(isIntegerColumn(types[j]) ? num_integer_ : num_continuous_);
            }
        }
    }

    /// The integer columns unfixed at the start.
    [[nodiscard]] Index numInteger() const { return num_integer_; }

    /// getFixingRate.
    Real get() {
        while (checked_ < domain_.numChanges()) {
            const Index col = domain_.changedColumn(checked_++);
            if (isIntegerColumn(types_[col]) && domain_.getLower(col) == domain_.getUpper(col)) {
                fixed_.insert(col);
            }
        }
        return num_integer_ > 0 ? static_cast<Real>(fixed_.size()) / static_cast<Real>(num_integer_)
                                : 0.0;
    }

    /// solveSubMip's adjustmentfactor: the share of all the columns unfixed
    /// at the start that is left.
    Real unfixedShare() {
        const auto integer = static_cast<Real>(num_integer_);
        const auto continuous = static_cast<Real>(num_continuous_);
        return ((1.0 - get()) * integer + continuous) / std::max(1.0, integer + continuous);
    }

    /// backtracked: count again from the start.
    void restart() {
        checked_ = start_;
        fixed_.clear();
    }

private:
    const DomainPropagator& domain_;
    std::span<const VarType> types_;
    std::size_t start_;
    std::size_t checked_;
    Index num_integer_ = 0;
    Index num_continuous_ = 0;
    std::unordered_set<Index> fixed_;
};

/// HiGHS's HighsSearch, cut down to what RENS and RINS use: a stack of dive nodes,
/// each with the branching decision towards its child and how many of its
/// two children are still open. Every node but the first owns one domain
/// checkpoint, pushed when it was opened.
class RensDive {
public:
    explicit RensDive(DomainPropagator& domain) : domain_(domain) { stack_.push_back({}); }

    [[nodiscard]] bool hasNode() const { return !stack_.empty(); }
    [[nodiscard]] Int depth() const { return static_cast<Int>(stack_.size()); }
    [[nodiscard]] bool infeasible() const { return infeasible_; }
    void cutoffNode() { stack_.back().open = 0; }
    [[nodiscard]] bool currentNodePruned() const { return stack_.back().open == 0; }

    void branchUpwards(Index col, Real lower) { openChild({col, false, lower}); }
    void branchDownwards(Index col, Real upper) { openChild({col, true, upper}); }

    bool propagate() {
        if (!infeasible_) {
            infeasible_ = !domain_.propagate();
        }
        return !infeasible_;
    }

    /// HighsSearch::backtrack: flip the deepest decision with an open other
    /// child, skipping a flip propagation rejects. False once the dive root
    /// is closed, leaving no node.
    bool backtrack() {
        if (stack_.empty()) {
            return false;
        }
        while (true) {
            while (stack_.back().open == 0) {
                if (stack_.size() == 1) {
                    stack_.pop_back();
                    infeasible_ = false;
                    return false;
                }
                stack_.pop_back();
                domain_.popCheckpoint();
                infeasible_ = false;
            }
            Node& node = stack_.back();
            node.open = 0;
            const Decision flipped = flip(node.decision);
            domain_.pushCheckpoint();
            apply(flipped);
            if (infeasible_ || !propagate()) {
                domain_.popCheckpoint();
                infeasible_ = false;
                continue;
            }
            stack_.push_back({});
            return true;
        }
    }

    /// HighsSearch::backtrackUntilDepth: close every node at or below the
    /// target depth, then flip the deepest decision above it still open.
    bool backtrackUntilDepth(Int target) {
        if (stack_.empty()) {
            return false;
        }
        if (depth() >= target) {
            stack_.back().open = 0;
        }
        while (stack_.back().open == 0) {
            stack_.pop_back();
            if (stack_.empty()) {
                infeasible_ = false;
                return false;
            }
            domain_.popCheckpoint();
            infeasible_ = false;
            if (depth() >= target) {
                stack_.back().open = 0;
            }
        }
        Node& node = stack_.back();
        node.open = 0;
        const Decision flipped = flip(node.decision);
        domain_.pushCheckpoint();
        apply(flipped);
        stack_.push_back({});
        return true;
    }

private:
    struct Decision {
        Index col = -1;
        bool upper = false;  // The child's new bound is an upper bound.
        Real value = 0.0;
    };
    struct Node {
        Decision decision;
        Int open = 2;
    };

    static Decision flip(const Decision& d) {
        // HighsSearch::flipBranchingDecision.
        return d.upper ? Decision{d.col, false, std::ceil(d.value + 0.5)}
                       : Decision{d.col, true, std::floor(d.value - 0.5)};
    }

    void apply(const Decision& d) {
        if (d.upper) {
            domain_.setBound(d.col, domain_.getLower(d.col), d.value);
        } else {
            domain_.setBound(d.col, d.value, domain_.getUpper(d.col));
        }
        if (domain_.getLower(d.col) > domain_.getUpper(d.col) + DomainPropagator::kTol) {
            infeasible_ = true;
        }
    }

    void openChild(const Decision& d) {
        Node& node = stack_.back();
        node.open = 1;
        node.decision = d;
        domain_.pushCheckpoint();
        apply(d);
        stack_.push_back({});
    }

    DomainPropagator& domain_;
    std::vector<Node> stack_;
    bool infeasible_ = false;
};

}  // namespace

void addSubMipStats(MipRootSubMipStats& total, const MipRootSubMipStats& run) {
    total.ran = total.ran || run.ran;
    total.tree_calls += run.tree_calls;
    total.skipped_no_point += run.skipped_no_point;
    total.dive_nodes += run.dive_nodes;
    total.backtracks += run.backtracks;
    total.sub_mips += run.sub_mips;
    total.sub_mip_nodes += run.sub_mip_nodes;
    total.sub_mips_infeasible += run.sub_mips_infeasible;
    total.sub_mip_plunge_nodes += run.sub_mip_plunge_nodes;
    total.sub_mips_stalled += run.sub_mips_stalled;
    total.sub_mips_lp_limited += run.sub_mips_lp_limited;
    total.dive_lps_resolved += run.dive_lps_resolved;
    total.root_lps_resolved += run.root_lps_resolved;
    total.fixing_rate = run.fixing_rate;
    total.incumbents += run.incumbents;
    total.lp_iterations += run.lp_iterations;
    total.work_units += run.work_units;
    total.stopped_at_lp_allowance = total.stopped_at_lp_allowance || run.stopped_at_lp_allowance;
}

std::vector<Index> linkedIntegerColumns(const LpProblem& problem, const DomainPropagator& domain,
                                        Index count, std::uint64_t salt) {
    const Index n = problem.num_cols;
    // Where the search goes on: every open integer column, in a drawn order.
    std::vector<std::pair<std::uint64_t, Index>> starts;
    std::vector<bool> seen(n);
    for (Index j = 0; j < n; ++j) {
        seen[j] = domain.getLower(j) >= domain.getUpper(j);
        if (!seen[j] && isIntegerColumn(problem.col_type[j])) {
            starts.emplace_back(mixHash(salt ^ mixHash(static_cast<std::uint64_t>(j))), j);
        }
    }
    std::ranges::sort(starts);

    std::vector<Index> linked;
    std::vector<bool> row_seen(problem.num_rows);
    std::vector<Index> queue;
    std::vector<std::pair<std::uint64_t, Index>> layer;
    for (const auto& [draw, start] : starts) {
        if (seen[start]) {
            continue;
        }
        seen[start] = true;
        queue.assign(1, start);
        for (std::size_t head = 0; head < queue.size(); ++head) {
            const Index j = queue[head];
            if (isIntegerColumn(problem.col_type[j])) {
                if (std::cmp_greater_equal(linked.size(), count)) {
                    return linked;
                }
                linked.push_back(j);
            }
            // Its neighbours over all its rows, drawn together: a long row, as a
            // capacity over all items, does not go before the others.
            layer.clear();
            for (const Index i : problem.matrix.col(j).indices) {
                if (row_seen[i]) {
                    continue;
                }
                row_seen[i] = true;
                for (const Index k : problem.matrix.row(i).indices) {
                    if (!seen[k]) {
                        seen[k] = true;
                        layer.emplace_back(mixHash(salt + mixHash(static_cast<std::uint64_t>(k))),
                                           k);
                    }
                }
            }
            std::ranges::sort(layer);
            for (const auto& [key, k] : layer) {
                queue.push_back(k);
            }
        }
    }
    return linked;
}

LpProblem fixedSubMip(const LpProblem& problem, const DomainPropagator& domain) {
    LpProblem sub = problem;
    for (Index j = 0; j < sub.num_cols; ++j) {
        if (isIntegerColumn(sub.col_type[j])) {
            sub.col_lower[j] = domain.getLower(j);
            sub.col_upper[j] = domain.getUpper(j);
        }
    }
    return sub;
}

void addCutRows(LpProblem& sub, const DualSimplexSolver& lp) {
    std::vector<Index> indices;
    std::vector<Real> values;
    for (Index i = sub.num_rows; i < lp.numRows(); ++i) {
        Real lower = -kInf;
        Real upper = kInf;
        lp.getRowExternal(i, indices, values, lower, upper);
        sub.matrix.addRow(indices, values);
        sub.row_lower.push_back(lower);
        sub.row_upper.push_back(upper);
        if (!sub.row_names.empty()) {
            sub.row_names.emplace_back();
        }
    }
    sub.num_rows = sub.matrix.numRows();
}

bool MipSolver::subMipHeuristicsHandleModel() const {
    return !problem_.hasNativeSos() && std::ranges::none_of(problem_.col_type, [](VarType t) {
        return t == VarType::SemiContinuous || t == VarType::SemiInteger;
    });
}

bool MipSolver::loadRootDomain(const DualSimplexSolver& lp, DomainPropagator& domain,
                               std::vector<Real>& lower, std::vector<Real>& upper) const {
    if (!subMipHeuristicsHandleModel()) {
        return false;
    }
    const Index n = problem_.num_cols;
    lower.resize(n);
    upper.resize(n);
    domain.load(problem_);
    if (cliquePropagationActive()) {
        domain.setCliqueTable(&clique_table_);
        // A dive propagates after every fixing, too often to scan a large table.
        domain.setIncrementalCliques(node_clique_propagation_);
    }
    for (Index j = 0; j < n; ++j) {
        lp.getColBounds(j, lower[j], upper[j]);
        domain.setBound(j, lower[j], upper[j]);
    }
    return domain.propagate();
}

bool MipSolver::acceptRootSubMipPoint(std::vector<Real> point, const char* source,
                                      MipRootSubMipStats& stats, SolutionPool& solutions,
                                      Real& incumbent, std::vector<Real>& best_solution) {
    if (!heuristic_detail::isFeasiblePoint(problem_, point)) {
        return false;
    }
    const Real objective = heuristic_detail::computeObjective(problem_, point);
    if (!betterObjective(Sense::Minimize, objective, incumbent)) {
        return false;
    }
    incumbent = objective;
    best_solution = std::move(point);
    ++stats.incumbents;
    solutions.submit({best_solution, incumbent}, source, 0);
    return true;
}

MipResult MipSolver::solveRootSubMip(const DomainPropagator& domain, Real fixing_rate,
                                     Real unfixed_share, const char* source, std::uint64_t salt,
                                     MipRootSubMipStats& stats, SolutionPool& solutions,
                                     Real& incumbent, std::vector<Real>& best_solution,
                                     Int node_limit, Real lp_iterations,
                                     const DualSimplexSolver* cut_lp) {
    // Deviations: the sub-MIP takes neither the parent's pseudocosts nor its
    // cliques. It has no limit of 500 leaves beside its node limit, and the
    // sub-MIPs nested in it have none of HiGHS's 12 stalled nodes
    // (setSubMipStallNodes).
    LpProblem sub = fixedSubMip(problem_, domain);
    // The cuts took the root sub-MIPs of beasleyC3, h80x6320d and
    // neos-4413714-turia from 4-8% above the optimum to below 0.7% (#938).
    // Deviations: in HiGHS the reduced-cost sub-MIP does without them, which
    // left the last two where they were, and nested sub-MIPs take them too.
    if (cut_lp != nullptr && root_submip_level_ == 0) {
        addCutRows(sub, *cut_lp);
    }
    const Int level = root_submips_enabled_ ? root_submip_level_ + 1 : 0;
    constexpr auto kMaxInt = static_cast<Real>(std::numeric_limits<Int>::max());
    const auto lp_iteration_limit =
        lp_iterations < kInf
            ? std::optional<Int>(static_cast<Int>(std::clamp(lp_iterations, 0.0, kMaxInt)))
            : std::nullopt;
    NestedSubMips nested;
    MipResult result =
        solveSubMip(sub,
                    {.lp_options = lpOptions(),
                     .retain_dse = dual_retain_dse_weights_,
                     .seed = heuristic_seed_ ^ mixHash(salt),
                     .node_limit = node_limit,
                     .presolve = true,
                     .cuts = true,
                     .cutoff = incumbent,
                     .root_submip_level = level,
                     .submip_rins = submip_rins_enabled_,
                     .central_rounding = root_central_rounding_enabled_ && incumbent == kInf,
                     .stall_nodes = submip_stall_nodes_,
                     .lp_iterations = lp_iteration_limit,
                     .plunge_depth = submip_plunge_depth_,
                     .nested_cut_rounds = nested_submip_cut_rounds_,
                     .defaults_share = submip_defaults_share_,
                     .parent_work = work_before_submip_,
                     .root_lp_work_cap = getRootLpWorkCap(),
                     .aggregator_fill_refusals = presolveOptions().aggregator_fill_refusals},
                    Deadline::after(timeLeft()), &nested);
    // As in HiGHS, the nodes of the sub-MIPs nested in a sub-MIP are its own
    // too, scaled by what their fixings left open, at least one each.
    result.nodes += nested.nodes;
    if (root_submip_level_ > 0) {
        root_submip_history_.nodes +=
            std::max<Int>(1, static_cast<Int>(unfixed_share * static_cast<Real>(result.nodes)));
    }
    ++stats.sub_mips;
    stats.cut_rows = sub.num_rows - problem_.num_rows;
    stats.sub_mip_nodes += result.nodes;
    stats.sub_mip_plunge_nodes += nested.plunge_nodes;
    stats.sub_mips_stalled += nested.stalled ? 1 : 0;
    stats.sub_mips_lp_limited += nested.lp_limited ? 1 : 0;
    stats.root_lps_resolved += nested.root_lps_resolved;
    stats.lp_iterations += result.lp_iterations;
    stats.work_units += std::max(0.0, result.work_units);
    const Real budgeted = budgetedSubMipIterations(result.lp_iterations, unfixed_share);
    root_submip_history_.lp_iterations += budgeted;
    root_submip_history_.unscaled_excess += static_cast<Real>(result.lp_iterations) - budgeted;
    root_submip_history_.deepest_level =
        std::max({root_submip_history_.deepest_level, level, nested.deepest_level});

    if (result.status == Status::Infeasible) {
        root_submip_history_.infeasible_rates += fixing_rate;
        ++root_submip_history_.infeasible;
        ++stats.sub_mips_infeasible;
    } else if (!result.solution.empty() &&
               acceptRootSubMipPoint(result.solution, source, stats, solutions, incumbent,
                                     best_solution)) {
        root_submip_history_.success_rates += fixing_rate;
        ++root_submip_history_.successes;
    }
    return result;
}

Real MipSolver::targetFixingRate() {
    auto& history = root_submip_history_;
    Real low = kTargetFixingRate;
    Real high = kTargetFixingRate;
    if (history.infeasible > 0) {
        high = 0.9 * history.infeasible_rates / history.infeasible;
        low = std::min(low, high);
    }
    if (history.successes > 0) {
        const Real rate = history.success_rates / history.successes;
        low = std::min(low, 0.9 * rate);
        high = std::max(1.1 * rate, high);
    }
    // HiGHS draws from its random generator; a hash keeps this repeatable.
    const Real draw =
        std::ldexp(static_cast<Real>(mixHash(heuristic_seed_ + ++history.draws) >> 11), -53);
    return low + draw * (high - low);
}

void MipSolver::recordLurkingBounds(DualSimplexSolver& lp, Real objective) {
    if (!root_lurking_bounds_ || lp.getStatus() != Status::Optimal) {
        return;
    }
    std::vector<Real> lower(problem_.num_cols);
    std::vector<Real> upper(problem_.num_cols);
    for (Index j = 0; j < problem_.num_cols; ++j) {
        lp.getColBounds(j, lower[j], upper[j]);
    }
    // Cuts leave most columns at a bound basic, with no reduced cost of their
    // own: on beasleyC3, 290 of 853 against 51 nonbasic ones.
    auto reduced_costs = lp.getReducedCosts();
    std::vector<Index> integer_cols;
    for (Index j = 0; j < problem_.num_cols; ++j) {
        if (isIntegerColumn(problem_.col_type[j])) {
            integer_cols.push_back(j);
        }
    }
    WorkUnits work;
    work.count(lp.addBasicDegenerateReducedCosts(integer_cols, kFeasTol, reduced_costs));
    root_lurking_work_ += work.units();
    root_lurking_bounds_->record(problem_.col_type, lower, upper, reduced_costs, objective);
}

// HighsPrimalHeuristics::rootReducedCost. Deviation: where HiGHS learns a
// conflict from an infeasible fixing and backtracks, the undone fixing's
// opposite is set one level up, which the same proof gives.
void MipSolver::runRootReducedCostSubMip(const DualSimplexSolver& lp, Real root_bound,
                                         Int total_lp_iterations, SolutionPool& solutions,
                                         Real& incumbent, std::vector<Real>& best_solution) {
    auto& stats = root_reduced_cost_stats_;
    stats = {};
    std::vector<Real> lower;
    std::vector<Real> upper;
    DomainPropagator domain;
    if (!root_lurking_bounds_ || root_lurking_bounds_->empty() ||
        !loadRootDomain(lp, domain, lower, upper)) {
        return;
    }
    using Change = LurkingBounds::Change;
    const auto active = [&](const Change& c) {
        return c.is_upper ? domain.getUpper(c.col) <= c.bound : domain.getLower(c.col) >= c.bound;
    };
    // False when the bounds cross.
    const auto set = [&](const Change& c) {
        if (c.is_upper ? c.bound < domain.getLower(c.col) : c.bound > domain.getUpper(c.col)) {
            return false;
        }
        domain.setBound(c.col, c.is_upper ? -kInf : c.bound, c.is_upper ? c.bound : kInf);
        return true;
    };
    // False when the bounds cross or propagation finds the domain empty.
    const auto apply = [&](const Change& c) { return set(c) && domain.propagate(); };
    const auto flipped = [](const Change& c) {
        return Change{c.cutoff, c.col, c.is_upper ? c.bound + 1.0 : c.bound - 1.0, !c.is_upper};
    };

    // What the incumbent already implies holds for every better point: HiGHS
    // has it in its global domain, so it does not count as fixed here. All of
    // it holds at once, so one propagation does: one per change took 33 s on
    // nw04, with 36 rows and 87482 columns (#867).
    for (const auto& change : root_lurking_bounds_->collect(lower, upper)) {
        if (change.cutoff < incumbent) {
            break;
        }
        if (!active(change) && !set(change)) {
            return;
        }
    }
    if (!domain.propagate()) {
        return;
    }
    for (Index j = 0; j < problem_.num_cols; ++j) {
        lower[j] = domain.getLower(j);
        upper[j] = domain.getUpper(j);
    }
    const auto changes = root_lurking_bounds_->collect(lower, upper);
    FixingRate fixing_rate(domain, problem_.col_type);
    if (std::cmp_less(10 * changes.size(), fixing_rate.numInteger())) {
        return;
    }
    stats.ran = true;

    std::vector<Change> path;  // One domain checkpoint each.
    for (const auto& change : changes) {
        if (change.cutoff <= root_bound + kFeasTol) {
            break;
        }
        if (active(change)) {
            continue;
        }
        if (timeLeft() <= 0.0) {
            break;  // Each change costs a propagation; no sub-MIP starts below.
        }
        domain.pushCheckpoint();
        path.push_back(change);
        bool feasible = apply(change);
        while (!feasible) {
            if (path.empty()) {
                return;  // Nothing better than the incumbent is left.
            }
            if (timeLeft() <= 0.0) {
                return;
            }
            const Change undone = path.back();
            path.pop_back();
            domain.popCheckpoint();
            fixing_rate.restart();
            ++stats.backtracks;
            feasible = apply(flipped(undone));
        }
        if (fixing_rate.get() >= kMaxReducedCostRate) {
            break;
        }
    }
    stats.fixing_rate = fixing_rate.get();
    if (stats.fixing_rate >= kMinReducedCostRate && timeLeft() > 0.0) {
        (void)solveRootSubMip(domain, stats.fixing_rate, fixing_rate.unfixedShare(),
                              "root_reduced_cost", 0, stats, solutions, incumbent, best_solution,
                              kSubMipNodeLimit, lpIterationsLeft(total_lp_iterations), &lp);
    }
}

/// What RENS and RINS share (HighsPrimalHeuristics): a depth-first dive that
/// fixes integer columns node by node, then one sub-MIP on what is left,
/// retried with half the fixings when it is infeasible at its root. The two
/// differ in which columns a node fixes.
struct MipSolver::SubMipDive {
    struct Fractional {
        Index col;
        Real value;
    };

    MipSolver& solver;
    DualSimplexSolver& lp;
    MipRootSubMipStats& stats;
    SolutionPool& solutions;
    Real& incumbent;
    std::vector<Real>& best_solution;
    const char* source;  // Of the solutions found.
    std::uint64_t salt;  // Of the sub-MIPs' seeds.
    Int node_limit;      // Of a sub-MIP.
    /// subMipShouldRetry: the LP iterations not spent on sub-MIP heuristics.
    Real other_iterations;
    /// The dive solves no sub-MIP (HiGHS: in a sub-MIP with an improving
    /// solution, numImprovingSols != 0).
    bool dive_only = false;
    /// What MipSolver::setLpIterationLimit leaves this heuristic.
    Real lp_iterations = kInf;
    /// Where root_submip_history_.lp_iterations has to stop.
    Real charge_end = kInf;
    /// The LP whose cuts the sub-MIP takes, if any.
    const DualSimplexSolver* cut_lp = nullptr;
    /// The work at which a dive LP is solved again (solveNodeLp); 0 for none.
    std::uint64_t work_cap = 0;

    DomainPropagator domain{};
    std::vector<Real> global_lower{};
    std::vector<Real> global_upper{};
    std::vector<Real> lp_lower{};
    std::vector<Real> lp_upper{};
    std::vector<Index> intcols{};
    std::optional<RensDive> search{};
    std::optional<FixingRate> fixing_rate{};
    // The current node's LP point and its fractional columns, by index.
    std::vector<Real> relaxation{};
    std::vector<Fractional> fractional{};
    bool lp_failed = false;

    /// Start the dive from the bounds of `lp`, its global domain. False when
    /// they are infeasible or the model has columns the dive cannot fix.
    bool load() {
        if (!solver.loadRootDomain(lp, domain, global_lower, global_upper)) {
            return false;
        }
        const LpProblem& problem = solver.problem_;
        // The clique score only breaks ties. On larger models it is left out:
        // the one case known, neos-960392, was lost through the order it gave
        // (#1070).
        constexpr Int kMaxOrderBinaries = 2000;
        const bool score_cliques = solver.cliquePropagationActive() &&
                                   solver.clique_stats_.num_binaries <= kMaxOrderBinaries;
        intcols = orderedIntegerColumns(problem, score_cliques ? &solver.clique_table_ : nullptr);
        // With every integer column fixed, the dive's first LP settles it.
        std::erase_if(intcols, [&](Index j) { return domain.getLower(j) == domain.getUpper(j); });
        lp_lower = global_lower;
        lp_upper = global_upper;
        search.emplace(domain);
        fixing_rate.emplace(domain, problem.col_type);
        stats.ran = true;
        return true;
    }

    // HighsLpRelaxation::flushDomain: the dive LP takes the domain's bounds on
    // the integer columns. Propagation relaxes those of continuous ones by a
    // margin, and the LP's point would rest on them, just outside the rows.
    void flushDomain() {
        for (Index j = 0; j < solver.problem_.num_cols; ++j) {
            if (!isIntegerColumn(solver.problem_.col_type[j])) {
                continue;
            }
            const Real lo = domain.getLower(j);
            const Real up = domain.getUpper(j);
            if (lo != lp_lower[j] || up != lp_upper[j]) {
                lp.setColBounds(j, lo, up);
                lp_lower[j] = lo;
                lp_upper[j] = up;
            }
        }
    }

    void restoreLpBounds() {
        for (Index j = 0; j < solver.problem_.num_cols; ++j) {
            if (lp_lower[j] != global_lower[j] || lp_upper[j] != global_upper[j]) {
                lp.setColBounds(j, global_lower[j], global_upper[j]);
            }
        }
    }

    [[nodiscard]] bool iterationsUsedUp() const {
        return static_cast<Real>(stats.lp_iterations) >= lp_iterations ||
               solver.root_submip_history_.lp_iterations >= charge_end;
    }

    /// The LP iterations a sub-MIP at the dive's node may use: it is charged
    /// them times the share of the columns it leaves open.
    Real subMipIterations() {
        const Real charge = charge_end - solver.root_submip_history_.lp_iterations;
        const Real share = std::max(fixing_rate->unfixedShare(), 1e-9);
        return std::min(lp_iterations - static_cast<Real>(stats.lp_iterations), charge / share);
    }

    /// Solve the dive's LP and, if it is optimal, take its point. At work_cap
    /// it starts over as the root LP does (setRootLpWorkCap), but from the
    /// basis it started from: the search's LP options, or what `lp` keeps from
    /// earlier LPs, can stall where an LP's defaults do not (#1095). `lp` goes
    /// on from the basis that ends at.
    LpResult solveNodeLp() {
        std::vector<BasisStatus> start;
        if (work_cap > 0) {
            start = lp.getBasis();
        }
        lp.setWorkLimit(work_cap);
        LpResult result = lp.solve();
        lp.setWorkLimit(0);
        if (work_cap > 0 && result.status == Status::IterLimit && lp.solveWork() >= work_cap &&
            solver.timeLeft() > 0.0) {
            ++stats.dive_lps_resolved;
            const LpResult capped = result;
            LpProblem model = solver.problem_;
            model.col_lower = lp_lower;
            model.col_upper = lp_upper;
            addCutRows(model, lp);
            DualSimplexSolver fresh;
            solver.loadOnLpDefaults(fresh, lp, model);
            fresh.setVerbose(false);
            fresh.setBasis(start);
            result = fresh.solve();
            const bool ended =
                result.status == Status::Optimal || result.status == Status::Infeasible;
            if (ended) {
                lp.setBasis(fresh.getBasis());
            }
            if (result.status == Status::Optimal) {
                relaxation = fresh.getPrimalValues();
            }
            result.iterations += capped.iterations;
            result.work_units += capped.work_units;
            if (ended || solver.timeLeft() <= 0.0) {
                return result;
            }
            // The second solve failed: the first goes on from where it stopped.
            const LpResult both = result;
            result = lp.solve();
            result.iterations += both.iterations;
            result.work_units += both.work_units;
        }
        if (result.status == Status::Optimal) {
            relaxation = lp.getPrimalValues();
        }
        return result;
    }

    // HighsSearch::evaluateNode, for a heuristic search: propagate, solve the
    // LP, prune an infeasible node, one past the cutoff, or an integral one
    // after trying its point. Stops the dive (false) on an LP that neither
    // solves nor proves infeasible.
    bool evaluateNode() {
        ++stats.dive_nodes;
        if (!search->propagate()) {
            search->cutoffNode();
            return true;
        }
        flushDomain();
        const LpResult result = solveNodeLp();
        stats.lp_iterations += result.iterations;
        stats.work_units += result.work_units;
        solver.root_submip_history_.lp_iterations += static_cast<Real>(result.iterations);
        if (result.status == Status::Infeasible) {
            search->cutoffNode();
            return true;
        }
        if (result.status != Status::Optimal) {
            lp_failed = true;
            return false;
        }
        if (incumbent < kInf && result.objective >= incumbent - heuristic_detail::kObjectiveTol) {
            search->cutoffNode();
            return true;
        }
        fractional.clear();
        for (const Index j : intcols) {
            if (heuristic_detail::fractionality(relaxation[j]) > kFeasTol) {
                fractional.push_back({j, relaxation[j]});
            }
        }
        std::ranges::sort(fractional, {}, &Fractional::col);
        if (fractional.empty()) {
            std::vector<Real> point = relaxation;
            for (const Index j : intcols) {
                point[j] = std::round(point[j]);
            }
            solver.acceptRootSubMipPoint(std::move(point), source, stats, solutions, incumbent,
                                         best_solution);
            search->cutoffNode();
        }
        return true;
    }

    /// Branch `col` to `value` from both sides, counting the branchings.
    /// False once the dive node is known to be empty.
    bool fix(Index col, Real value, Int& num_branched, bool propagate) {
        const auto feasible = [&] {
            return propagate ? search->propagate() : !search->infeasible();
        };
        if (domain.getLower(col) < value) {
            ++num_branched;
            search->branchUpwards(col, value);
            if (!feasible()) {
                return false;
            }
        }
        if (domain.getUpper(col) > value) {
            ++num_branched;
            search->branchDownwards(col, value);
            if (!feasible()) {
                return false;
            }
        }
        return true;
    }

    /// Fix the columns `candidates` to `target`, the cheapest roundings
    /// first, until they have moved 0.5 in all or the rate is reached.
    template <typename Target>
    Int fixCheapest(std::span<const Fractional> candidates, Target&& target, Real max_rate,
                    bool propagate) {
        const auto value = [&](const Fractional& f) {
            return std::max(domain.getLower(f.col), std::min(domain.getUpper(f.col), target(f)));
        };
        const auto nfrac = static_cast<std::uint64_t>(fractional.size());
        struct Candidate {
            Real distance;
            std::uint64_t hash;
            Fractional fractional;
        };
        std::vector<Candidate> order;
        order.reserve(candidates.size());
        for (const auto& f : candidates) {
            order.push_back({std::abs(value(f) - f.value),
                             mixHash((static_cast<std::uint64_t>(f.col) << 32) + nfrac), f});
        }
        std::ranges::sort(order, [](const Candidate& a, const Candidate& b) {
            return std::tie(a.distance, a.hash, a.fractional.col) <
                   std::tie(b.distance, b.hash, b.fractional.col);
        });
        Int num_branched = 0;
        Real change = 0.0;
        for (const auto& c : order) {
            const Real fixval = value(c.fractional);
            if (!fix(c.fractional.col, fixval, num_branched, propagate) ||
                fixing_rate->get() >= max_rate) {
                break;
            }
            change += std::abs(fixval - c.fractional.value);
            if (change >= 0.5) {
                break;
            }
        }
        return num_branched;
    }

    /// Dive and solve. `fix_columns(rate, max_rate)` branches at an open node
    /// with a fractional point and returns how often; 0 ends the dive.
    /// `allowed(n)`: the LP iteration limit of the sub-MIP heuristics has room
    /// once this one has used n.
    ///
    /// Deviation: HiGHS lets the dive backtrack from pruned nodes for as long
    /// as there are open ones. Under an optimal incumbent every node gets
    /// pruned, and on hypothyroid-k1 that took RENS all the time left (#867).
    /// So a pruned node past the limit ends the heuristic.
    template <typename FixColumns, typename Allowed>
    void run(FixColumns&& fix_columns, Allowed&& allowed) {
        const auto& history = solver.root_submip_history_;
        Real maxfixingrate = solver.targetFixingRate();
        Int targetdepth = 1;
        Int nbacktracks = -1;

        // HiGHS's `goto retry` loop: each pass dives from the target depth,
        // then solves one sub-MIP.
        while (true) {
            ++nbacktracks;
            fixing_rate->restart();
            if (search->depth() > targetdepth && !search->backtrackUntilDepth(targetdepth)) {
                break;
            }

            while (evaluateNode()) {
                if (iterationsUsedUp()) {
                    stats.stopped_at_lp_allowance = true;
                    break;
                }
                if (search->currentNodePruned()) {
                    ++nbacktracks;
                    ++stats.backtracks;
                    if (incumbent < kInf && !allowed(stats.lp_iterations)) {
                        stats.stopped_at_lp_allowance = true;
                        break;
                    }
                    if (!search->backtrack()) {
                        break;
                    }
                    fixing_rate->restart();
                    continue;
                }
                const Real rate = fixing_rate->get();
                if (rate >= maxfixingrate || nbacktracks >= kMaxBacktracks ||
                    fix_columns(rate, maxfixingrate) == 0) {
                    break;
                }
            }

            // An LP the dive could not solve, or no node left (the dive closed
            // the whole neighbourhood), ends the heuristic.
            if (lp_failed || stats.stopped_at_lp_allowance || !search->hasNode()) {
                break;
            }
            const Real fixingrate = fixing_rate->get();
            stats.fixing_rate = fixingrate;
            // Deviation: below this fixing rate HiGHS goes on with a depth-first
            // search of the dive (solveDepthFirst); we stop.
            if (fixingrate < kMinSubMipFixingRate || solver.timeLeft() <= 0.0) {
                break;
            }
            // HiGHS dives depth-first instead in a sub-MIP that has found an
            // improving solution; we stop there too (the same deviation).
            if (dive_only) {
                break;
            }

            const MipResult sub_result = solver.solveRootSubMip(
                domain, fixingrate, fixing_rate->unfixedShare(), source,
                salt + static_cast<std::uint64_t>(stats.sub_mips + 1), stats, solutions, incumbent,
                best_solution, node_limit, subMipIterations(), cut_lp);
            // One proved infeasible at its root retries with half the fixings;
            // any other result is final. As in HiGHS, so is one that solved
            // sub-MIPs of its own first: `nodes` counts theirs too (#938).
            if (sub_result.status != Status::Infeasible || sub_result.nodes > 1) {
                break;
            }
            if (iterationsUsedUp()) {
                stats.stopped_at_lp_allowance = true;
                break;
            }
            // subMipShouldRetry.
            if (history.lp_iterations >
                static_cast<Real>(kRetryLpIterationBase) + other_iterations / 2.0) {
                break;
            }
            targetdepth = search->depth() / 2;
            if (targetdepth <= 1 || solver.timeLeft() <= 0.0) {
                break;
            }
            maxfixingrate = fixingrate * 0.5;
        }
    }
};

Real MipSolver::lpIterationsLeft(Int total_lp_iterations) const {
    if (!lp_iteration_limit_) {
        return kInf;
    }
    return std::max(0.0, static_cast<Real>(*lp_iteration_limit_) -
                             root_submip_history_.earlier_lp_iterations -
                             static_cast<Real>(total_lp_iterations));
}

Real MipSolver::rootSubMipLpAllowance(Int lp_iterations) const {
    return rootSubMipAllowance(
        root_submip_history_.earlier_lp_iterations + static_cast<Real>(lp_iterations),
        root_submip_history_.unscaled_excess, root_submip_level_ > 0);
}

void MipSolver::runRootSubMipRens(DualSimplexSolver& lp, std::span<const Real> root_primals,
                                  Int root_lp_iterations, Int total_lp_iterations,
                                  SolutionPool& solutions, Real& incumbent,
                                  std::vector<Real>& best_solution) {
    submip_rens_stats_ = {};
    if (std::cmp_less(root_primals.size(), problem_.num_cols)) {
        return;
    }
    SubMipDive dive{.solver = *this,
                    .lp = lp,
                    .stats = submip_rens_stats_,
                    .solutions = solutions,
                    .incumbent = incumbent,
                    .best_solution = best_solution,
                    .source = "submip_rens",
                    .salt = 0,
                    .node_limit = kSubMipNodeLimit,
                    .other_iterations = root_submip_history_.earlier_root_lp_iterations +
                                        static_cast<Real>(root_lp_iterations),
                    .lp_iterations = lpIterationsLeft(total_lp_iterations),
                    .cut_lp = &lp,
                    .work_cap = getRootLpWorkCap()};
    if (!dive.load()) {
        return;
    }
    const auto saved_basis = lp.getBasis();
    const DomainPropagator& domain = dive.domain;

    const auto allowed = [&](Int lp_iterations) {
        return root_submip_history_.lp_iterations <
               rootSubMipLpAllowance(total_lp_iterations + lp_iterations);
    };
    const auto fixColumns = [&](Real fixingrate, Real maxfixingrate) {
        // Branch every integer column to the floor and ceiling of its LP
        // value, until the fixing rate has gone a tenth of the way to 1.
        Int num_branched = 0;
        const Real stop_fixing_rate = std::min(1.0 - (1.0 - fixingrate) * 0.9, maxfixingrate);
        for (const Index i : dive.intcols) {
            if (domain.getLower(i) == domain.getUpper(i)) {
                continue;
            }
            const Real value = dive.relaxation[i];
            const Real downval = std::min(std::floor(value + kFeasTol), domain.getUpper(i));
            const Real upval = std::max(std::ceil(value - kFeasTol), domain.getLower(i));
            if (domain.getLower(i) < downval) {
                ++num_branched;
                dive.search->branchUpwards(i, downval);
                if (!dive.search->propagate()) {
                    break;
                }
            }
            if (domain.getUpper(i) > upval) {
                ++num_branched;
                dive.search->branchDownwards(i, upval);
                if (!dive.search->propagate()) {
                    break;
                }
            }
            if (dive.fixing_rate->get() >= stop_fixing_rate) {
                break;
            }
        }
        if (num_branched > 0) {
            return num_branched;
        }
        // Every column already sits within its floor and ceiling: fix
        // fractional ones.
        return dive.fixCheapest(
            dive.fractional,
            [&](const SubMipDive::Fractional& f) {
                return calcFixVal(f.value - root_primals[f.col], f.value, problem_.obj[f.col]);
            },
            maxfixingrate, true);
    };
    dive.run(fixColumns, allowed);

    dive.restoreLpBounds();
    lp.setBasis(saved_basis);
}

bool treeHeuristicAllowed(const TreeHeuristicEffort& effort) {
    return effort.heuristic < treeHeuristicLimit(effort);
}

Real treeHeuristicLimit(const TreeHeuristicEffort& effort) {
    const auto& [heuristic, total, tree, open_weight, leaves, nodes, sub_mip] = effort;
    if (sub_mip) {
        return 0.8 * total;
    }
    const Real pruned = std::clamp(1.0 - open_weight, 0.0, 1.0);
    if (pruned < 1e-3 && leaves < 10 && nodes < 1000) {
        return 0.05 * total + 10000.0;
    }
    const Real estimated_total = (total - tree) + tree / std::max(0.01, pruned);
    return std::min(100000.0 + (total - heuristic) / 2.0,
                    std::max(0.3 / 0.8, std::min(pruned, 0.8) / 0.8) * 0.05 * estimated_total);
}

TreeHeuristicEffort MipSolver::subMipRinsEffort(Int total_lp_iterations, Int node_lp_iterations,
                                                Int leaves, Int nodes, Real open_weight) const {
    // HiGHS's total, with each sub-MIP's iterations scaled as in the
    // heuristics' count. rootSubMipAllowed keeps them in full; a sub-MIP's
    // RINS would then never reach its 80%, as a sub-MIP with more than a fifth
    // of the columns fixed raises the limit by more than it uses.
    //
    // With an allowance of its own (#967) RINS is not charged for the root
    // sub-MIPs. A sub-MIP's RINS is: its 80% is for all it nests.
    const Real apart = submip_rins_own_allowance_ && root_submip_level_ == 0
                           ? root_submip_history_.root_lp_iterations
                           : 0.0;
    return {.heuristic = root_submip_history_.lp_iterations - apart,
            .total = root_submip_history_.earlier_lp_iterations +
                     static_cast<Real>(total_lp_iterations) - root_submip_history_.unscaled_excess -
                     apart,
            .tree = static_cast<Real>(node_lp_iterations),
            .open_weight = open_weight,
            .leaves = leaves,
            .nodes = nodes,
            .sub_mip = root_submip_level_ > 0};
}

void MipSolver::runSubMipRins(const DualSimplexSolver& node_lp, std::span<const Real> node_primals,
                              std::span<const Real> root_primals, Int nodes_explored,
                              Int total_lp_iterations, const std::function<bool(Int)>& allowed,
                              Real charge_limit, SolutionPool& solutions, Real& incumbent,
                              std::vector<Real>& best_solution) {
    last_submip_rins_stats_ = {};
    const Index n = problem_.num_cols;
    // Looked up anew: the dive can find the run's first point.
    const auto guide = [&]() -> const std::vector<Real>& {
        return best_solution.empty() ? restart_guide_ : best_solution;
    };
    if (std::cmp_less(node_primals.size(), n) || std::cmp_less(root_primals.size(), n) ||
        std::cmp_less(guide().size(), n)) {
        return;
    }
    // The tree goes on from the node LP, so the dive has its own.
    DualSimplexSolver lp = node_lp;
    for (Index j = 0; j < n; ++j) {
        lp.setColBounds(j, problem_.col_lower[j], problem_.col_upper[j]);
    }
    SubMipDive dive{.solver = *this,
                    .lp = lp,
                    .stats = last_submip_rins_stats_,
                    .solutions = solutions,
                    .incumbent = incumbent,
                    .best_solution = best_solution,
                    .source = "submip_rins",
                    .salt = mixHash(static_cast<std::uint64_t>(nodes_explored)),
                    .node_limit = kSubMipNodeLimit + nodes_explored / 20,
                    .other_iterations = root_submip_history_.earlier_lp_iterations +
                                        static_cast<Real>(total_lp_iterations) -
                                        root_submip_history_.unscaled_excess -
                                        root_submip_history_.lp_iterations,
                    // A sub-MIP starts from a cutoff, not a solution, so its
                    // incumbent is one it found: an improving solution.
                    // Deviation: HiGHS's RENS takes the same rule, ours does
                    // not yet (it runs on the default path; #908).
                    .dive_only = root_submip_level_ > 0,
                    .lp_iterations = lpIterationsLeft(total_lp_iterations),
                    .charge_end = root_submip_history_.lp_iterations + charge_limit};
    if (!dive.load()) {
        return;
    }
    const DomainPropagator& domain = dive.domain;

    const auto fixColumns = [&](Real fixingrate, Real maxfixingrate) {
        const std::vector<Real>& point = guide();
        // First the fractional columns on which the node's LP point and the
        // incumbent agree.
        std::vector<SubMipDive::Fractional> agreed;
        std::ranges::copy_if(dive.fractional, std::back_inserter(agreed), [&](const auto& f) {
            return std::abs(node_primals[f.col] - point[f.col]) <= kFeasTol;
        });
        if (!agreed.empty()) {
            return dive.fixCheapest(
                agreed,
                [&](const SubMipDive::Fractional& f) {
                    return std::floor(node_primals[f.col] + 0.5);
                },
                maxfixingrate, false);
        }
        // Then every integer column on which the dive's point and it agree.
        Int num_branched = 0;
        const Real stop_fixing_rate = std::min(maxfixingrate, 1.0 - (1.0 - fixingrate) * 0.9);
        for (const Index i : dive.intcols) {
            if (domain.getLower(i) == domain.getUpper(i) ||
                std::abs(dive.relaxation[i] - point[i]) > kFeasTol) {
                continue;
            }
            if (!dive.fix(i, std::round(dive.relaxation[i]), num_branched, true) ||
                dive.fixing_rate->get() >= stop_fixing_rate) {
                break;
            }
        }
        if (num_branched > 0 || fixingrate >= kMinRinsFixingRate) {
            return num_branched;
        }
        // Too few are fixed: round fractional ones as RENS does.
        return dive.fixCheapest(
            dive.fractional,
            [&](const SubMipDive::Fractional& f) {
                return calcFixVal(f.value - root_primals[f.col], f.value, problem_.obj[f.col]);
            },
            maxfixingrate, false);
    };
    dive.run(fixColumns, allowed);
}

bool MipSolver::subMipRowsDue(const RowSubMips& rows, Int nodes_explored) const {
    return !rows.last_node || nodes_explored - *rows.last_node >= kSubMipRinsNodeSpacing;
}

bool MipSolver::runSubMipRows(RowSubMips& rows, Int nodes_explored, Int& total_lp_iterations,
                              double& total_work, SolutionPool& solutions, Real& incumbent,
                              std::vector<Real>& best_solution,
                              const std::function<double()>& elapsed) {
    constexpr Real kFewestFree = 0.1;
    constexpr Real kMostFree = 0.9;
    constexpr Real kResize = 1.5;
    const Index n = problem_.num_cols;
    const std::vector<Real> point = best_solution.empty() ? restart_guide_ : best_solution;
    if (std::cmp_less(point.size(), n)) {
        return false;
    }
    DomainPropagator domain;
    domain.load(problem_);
    if (!domain.propagate()) {
        return false;
    }
    FixingRate fixing_rate(domain, problem_.col_type);
    const auto count = static_cast<Index>(
        std::ceil(rows.free_share * static_cast<Real>(fixing_rate.numInteger())));
    const std::uint64_t salt = mixHash(static_cast<std::uint64_t>(nodes_explored) + 0x1178U);
    std::vector<bool> free(n);
    for (const Index j : linkedIntegerColumns(problem_, domain, count, salt)) {
        free[j] = true;
    }
    MipRootSubMipStats run{.ran = true, .tree_calls = 1};
    rows.last_node = nodes_explored;
    for (Index j = 0; j < n; ++j) {
        const Real value = std::round(point[j]);
        // A point from before a restart can be outside the bounds of this run.
        if (!free[j] && isIntegerColumn(problem_.col_type[j]) &&
            domain.getLower(j) < domain.getUpper(j) && value >= domain.getLower(j) &&
            value <= domain.getUpper(j)) {
            domain.setBound(j, value, value);
        }
    }
    const Real before = incumbent;
    bool closed = !domain.propagate();  // Nothing is left, as after an infeasible sub-MIP.
    run.fixing_rate = fixing_rate.get();
    if (!closed) {
        // RINS sets its fixing rates by those of the sub-MIPs before it, which
        // these are not to move.
        const RootSubMipHistory history = root_submip_history_;
        work_before_submip_ = searchWork(total_work);
        const MipResult result = solveRootSubMip(
            domain, run.fixing_rate, fixing_rate.unfixedShare(), "submip_rows", salt, run,
            solutions, incumbent, best_solution, kSubMipNodeLimit + nodes_explored / 20,
            lpIterationsLeft(total_lp_iterations), nullptr);
        root_submip_history_.infeasible_rates = history.infeasible_rates;
        root_submip_history_.infeasible = history.infeasible;
        root_submip_history_.success_rates = history.success_rates;
        root_submip_history_.successes = history.successes;
        // Presolve alone can solve one, and then gives the incumbent back.
        closed = result.status == Status::Infeasible || result.status == Status::Optimal;
    }
    if (run.incumbents == 0) {
        rows.free_share = closed ? std::min(kMostFree, rows.free_share * kResize)
                                 : std::max(kFewestFree, rows.free_share / kResize);
    }
    const bool improved = incumbent < before;
    total_lp_iterations += run.lp_iterations;
    total_work += run.work_units;
    if (verbose_) {
        log_.log(
            "Sub-MIP rows: node=%d free=%d of=%d sub_mips=%d infeasible=%d stalled=%d "
            "sub_mip_nodes=%d fixing_rate=%.3f incumbents=%d lp_iters=%d work=%.3f "
            "incumbent=%.10g time=%.2f\n",
            nodes_explored, count, fixing_rate.numInteger(), run.sub_mips, run.sub_mips_infeasible,
            run.sub_mips_stalled, run.sub_mip_nodes, run.fixing_rate, run.incumbents,
            run.lp_iterations, run.work_units, log_obj_sign_ * incumbent, elapsed());
    }
    addSubMipStats(submip_rows_stats_, run);
    return improved;
}

}  // namespace mipx
