#include "mipx/mip_solver.h"

#include <algorithm>
#include <array>
#include <bit>
#include <cassert>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <functional>
#include <limits>
#include <numeric>
#include <random>
#include <stdexcept>
#include <thread>
#include <type_traits>
#include <unordered_map>
#include <utility>

#ifdef __linux__
#include <unistd.h>
#endif

#include "../heuristics/central_rounding.h"
#include "../heuristics/common.h"
#include "../heuristics/gpu_improve_worker.h"
#include "../heuristics/pre_root_feasibility_jump.h"
#include "../heuristics/pre_root_local_mip.h"
#include "../heuristics/set_local_search.h"
#include "../lp/lp_crossover.h"
#include "../presolve/set_rows.h"
#include "conflict_ray.h"
#include "conflict_watches.h"
#include "dropped_nodes_line.h"
#include "implied_integers.h"
#include "lurking_bounds.h"
#include "mipx/barrier.h"
#include "mipx/bound_conflict.h"
#include "mipx/cut_pool.h"
#include "mipx/heuristics.h"
#include "mipx/lp_folding.h"
#include "mipx/pdlp.h"
#include "mipx/symmetry.h"
#include "mipx/symmetry_detection.h"
#include "mipx/symmetry_fixing.h"
#include "mipx/work_units.h"
#include "node_cuts.h"
#include "root_cutoff_feedback.h"
#include "slack_cuts.h"
#include "sub_mip.h"
#include "subtree_history.h"
#include "tree_rows.h"

#ifdef MIPX_HAS_TBB
#include <tbb/parallel_for.h>
#include <tbb/task_arena.h>
#include <tbb/task_group.h>
#endif

namespace mipx {

namespace {

constexpr Real kConflictActivityDecay = 0.995;
constexpr Int kTreeCutPropagationVisits = 64;
/// The work of one pass of an LP conflict proof per row, column and matrix
/// entry, in the dual simplex's work units, so that the share of the node LPs'
/// work it is held to is about the share of their time: within a factor of two
/// on swath3, markshare_4_0 and rocII-5-11, one thread.
constexpr double kLpProofWorkPerEntry = 1e-5;

void addPropagationWork(PropagationWork& total, const PropagationWork& delta, bool retained) {
    total.visits += delta.visits;
    if (retained) {
        total.tightenings += delta.tightenings;
    }
}

void addPropagationWork(DomainPropagationWork& total, const DomainPropagationWork& delta,
                        bool retained) {
    addPropagationWork(total.rows, delta.rows, retained);
    addPropagationWork(total.cliques, delta.cliques, retained);
    addPropagationWork(total.implications, delta.implications, retained);
    addPropagationWork(total.inactive_cuts, delta.inactive_cuts, retained);
    addPropagationWork(total.objective, delta.objective, retained);
    addPropagationWork(total.reduced_cost, delta.reduced_cost, retained);
}

void logPropagationSchedule(Logger& log, const char* phase, const PropagationScheduleStats& stats) {
    constexpr std::array names{"implications",  "cliques",   "rows",
                               "inactive_cuts", "objective", "reduced_cost"};
    static_assert(names.size() == PropagationScheduleStats::kCount);
    for (std::size_t i = 0; i < names.size(); ++i) {
        const auto& producer = stats.producers[i];
        const auto exitCount = [&](PropagationExit exit) {
            return static_cast<unsigned long long>(producer.exits[static_cast<std::size_t>(exit)]);
        };
        if (producer.calls == 0 &&
            std::ranges::all_of(producer.exits, [](auto n) { return n == 0; })) {
            continue;
        }
        log.log(
            "Propagation scheduler %s %s calls=%llu work=%llu endpoints=%llu deferrals=%llu "
            "empty=%llu budget=%llu deadline=%llu contradiction=%llu\n",
            phase, names[i], static_cast<unsigned long long>(producer.calls),
            static_cast<unsigned long long>(producer.work),
            static_cast<unsigned long long>(producer.endpoints),
            static_cast<unsigned long long>(producer.deferrals), exitCount(PropagationExit::Empty),
            exitCount(PropagationExit::Budget), exitCount(PropagationExit::Deadline),
            exitCount(PropagationExit::Contradiction));
    }
}

// Gives the next solve of `lp` `seconds` at most; negative means no limit.
void setLpTimeLimit(DualSimplexSolver& lp, double seconds) {
    auto opts = lp.getOptions();
    opts.max_solve_seconds = seconds;
    lp.setOptions(opts);
}

// Every later solve of `lp` stops by `deadline` (#351): the tree's node,
// re-solve, branching and heuristic LPs share the MIP's time left.
void setLpDeadline(DualSimplexSolver& lp, Deadline deadline) {
    auto opts = lp.getOptions();
    opts.deadline = deadline;
    lp.setOptions(opts);
}

void setLpPricingOptions(DualSimplexSolver& lp, const DualSimplexOptions& lp_options,
                         std::optional<bool> retain_dse) {
    auto opts = lp_options;
    // Unless setDualRetainDseWeights was called, the options' own value: an
    // LP's defaults keep the weights (#666), the search's, mip(), do not.
    opts.retain_dse_weights = retain_dse.value_or(lp_options.retain_dse_weights);
    lp.setOptions(opts);
}

/// Get physical core count (linux only, falls back to hardware_concurrency).
unsigned getPhysicalCores() {
#ifdef __linux__
    long n = sysconf(_SC_NPROCESSORS_ONLN);
    if (n > 0) {
        return static_cast<unsigned>(n);
    }
#endif
    return std::thread::hardware_concurrency();
}

/// Node bounds read back from a DomainPropagator (#234). It accepts a column
/// crossed by up to its tolerance, so only a larger crossing is infeasible;
/// a smaller one keeps the swapped interval, which still holds every
/// feasible value up to rounding (as ObjectiveCutoffBounds does).
bool keepCrossingWithinTolerance(Real& lb, Real& ub) {
    if (lb > ub + DomainPropagator::kTol) {
        return false;
    }
    if (lb > ub) {
        std::swap(lb, ub);
    }
    return true;
}

void appendCertificateRow(LpProblem& model, std::span<const Index> indices,
                          std::span<const Real> values, Real lower, Real upper) {
    model.matrix.addRow(indices, values);
    model.row_lower.push_back(lower);
    model.row_upper.push_back(upper);
    model.row_names.emplace_back();
    model.num_rows = model.matrix.numRows();
}

#ifdef MIPX_HAS_TBB  // Only the parallel tree uses these three.
/// Admit tree workers' proposals to the shared tree cut pool (#796, #797):
/// a cut too parallel to a pooled row, or past the size cap, is dropped. An
/// admitted row also extends proof_rows when given. Clears the proposals and
/// returns how many were admitted.
Int admitTreeCutProposals(std::vector<Cut>& pool, std::vector<Cut>& proposals,
                          LpProblem* proof_rows) {
    constexpr std::size_t kTreeCutPoolCap = 128;
    constexpr Real kTreeCutPoolParallelism = 0.9;
    Int admitted = 0;
    for (auto& cut : proposals) {
        if (pool.size() >= kTreeCutPoolCap) {
            break;
        }
        const bool parallel_to_pooled = std::ranges::any_of(pool, [&](const Cut& pooled) {
            return CutPool::cosineSimilarity(cut.indices, cut.values, pooled.indices,
                                             pooled.values) > kTreeCutPoolParallelism;
        });
        if (parallel_to_pooled) {
            continue;
        }
        if (proof_rows != nullptr) {
            appendCertificateRow(*proof_rows, cut.indices, cut.values, cut.lower, cut.upper);
        }
        cut.age = 0;
        cut.activity = 0;
        pool.push_back(std::move(cut));
        ++admitted;
    }
    proposals.clear();
    return admitted;
}

/// Append pooled tree cuts to a worker's LP, after the rows it already
/// holds (#796, #797).
void appendTreeCutPoolRows(DualSimplexSolver& lp, std::span<const Cut> cuts) {
    std::vector<Index> starts;
    std::vector<Index> col_indices;
    std::vector<Real> values;
    std::vector<Real> lower;
    std::vector<Real> upper;
    for (const auto& cut : cuts) {
        starts.push_back(static_cast<Index>(col_indices.size()));
        col_indices.insert(col_indices.end(), cut.indices.begin(), cut.indices.end());
        values.insert(values.end(), cut.values.begin(), cut.values.end());
        lower.push_back(cut.lower);
        upper.push_back(cut.upper);
    }
    lp.addRows(starts, col_indices, values, lower, upper);
}

/// Rows in the form DualSimplexSolver::addRows takes.
struct LpRowBatch {
    std::vector<Index> starts;
    std::vector<Index> col_indices;
    std::vector<Real> values;
    std::vector<Real> lower;
    std::vector<Real> upper;
};

/// The LP's rows from first_row on, in the model's units.
LpRowBatch copyRowsFrom(const DualSimplexSolver& lp, Index first_row) {
    LpRowBatch rows;
    std::vector<Index> indices;
    std::vector<Real> values;
    for (Index row = first_row; row < lp.numRows(); ++row) {
        Real lower;
        Real upper;
        lp.getRowExternal(row, indices, values, lower, upper);
        rows.starts.push_back(static_cast<Index>(rows.col_indices.size()));
        rows.col_indices.insert(rows.col_indices.end(), indices.begin(), indices.end());
        rows.values.insert(rows.values.end(), values.begin(), values.end());
        rows.lower.push_back(lower);
        rows.upper.push_back(upper);
    }
    return rows;
}
#endif

/// Count binary, general-integer, and continuous variables.
/// An integer variable with bounds [0,1] is reported as binary.
void countVarTypes(const LpProblem& problem, Int& n_binary, Int& n_integer, Int& n_continuous) {
    n_binary = n_integer = n_continuous = 0;
    for (Index j = 0; j < problem.num_cols; ++j) {
        if (problem.col_type[j] == VarType::Continuous) {
            ++n_continuous;
        } else {
            if (isBinaryColumn(problem, j)) {
                ++n_binary;
            } else {
                ++n_integer;
            }
        }
    }
}

const char* rootPolicyName(RootLpPolicy p) {
    switch (p) {
        case RootLpPolicy::DualDefault:
            return "dual";
        case RootLpPolicy::BarrierRoot:
            return "barrier";
        case RootLpPolicy::PdlpRoot:
            return "pdlp";
        case RootLpPolicy::ConcurrentRootExperimental:
            return "concurrent";
        default:
            return "dual";
    }
}

const char* cutEffortName(CutEffortMode mode) {
    switch (mode) {
        case CutEffortMode::Off:
            return "off";
        case CutEffortMode::Conservative:
            return "conservative";
        case CutEffortMode::Aggressive:
            return "aggressive";
        case CutEffortMode::Auto:
            return "auto";
        default:
            return "auto";
    }
}

const char* parallelModeName(ParallelMode mode) {
    switch (mode) {
        case ParallelMode::Deterministic:
            return "deterministic";
        case ParallelMode::Opportunistic:
            return "opportunistic";
        default:
            return "deterministic";
    }
}

HeuristicRuntimeMode heuristicRuntimeMode(ParallelMode mode) {
    return mode == ParallelMode::Opportunistic ? HeuristicRuntimeMode::Opportunistic
                                               : HeuristicRuntimeMode::Deterministic;
}

const char* searchProfileName(SearchProfile profile) {
    switch (profile) {
        case SearchProfile::Stable:
            return "stable";
        case SearchProfile::Default:
            return "default";
        case SearchProfile::Aggressive:
            return "aggressive";
        default:
            return "default";
    }
}

NodePolicy selectSearchPolicy(SearchProfile profile, Int stagnation_nodes) {
    switch (profile) {
        case SearchProfile::Stable:
            return NodePolicy::BestFirst;
        case SearchProfile::Aggressive:
            if (stagnation_nodes >= 24) {
                return NodePolicy::DepthBiased;
            }
            return NodePolicy::BestEstimate;
        case SearchProfile::Default:
        default:
            if (stagnation_nodes >= 64) {
                return NodePolicy::DepthBiased;
            }
            if (stagnation_nodes >= 20) {
                return NodePolicy::BestEstimate;
            }
            return NodePolicy::BestFirst;
    }
}

#ifdef MIPX_HAS_TBB  // Only the parallel tree's portfolio logs it.
const char* nodePolicyName(NodePolicy policy) {
    switch (policy) {
        case NodePolicy::BestFirst:
            return "best-first";
        case NodePolicy::DepthFirst:
            return "depth-first";
        case NodePolicy::BestEstimate:
            return "best-estimate";
        case NodePolicy::DepthBiased:
            return "depth-biased";
        case NodePolicy::HybridEstimate:
            return "hybrid-estimate";
    }
    return "unknown";
}
#endif

Int computeStrongBranchBudget(SearchProfile profile, Int node_depth, Int stagnation_nodes,
                              Int restart_stagnation_nodes) {
    Int strong_budget = 8;
    switch (profile) {
        case SearchProfile::Stable:
            strong_budget = 4;
            break;
        case SearchProfile::Default:
            strong_budget = 8;
            break;
        case SearchProfile::Aggressive:
            strong_budget = 12;
            break;
    }
    if (node_depth >= 8) {
        strong_budget -= 2;
    }
    if (stagnation_nodes >= restart_stagnation_nodes / 2) {
        strong_budget += (profile == SearchProfile::Aggressive) ? 4 : 2;
    }
    return std::clamp<Int>(strong_budget, 4, 24);
}

/// Pick the child to dive into during a plunge: the one whose branch direction
/// matches the nearest rounding of the parent's LP value for the branch
/// variable. children[0] is the floor (down) child, children[1] the ceil (up)
/// child, as produced by createChildren().
Int selectPlungeChild(const std::vector<BnbNode>& children, std::span<const Real> primals) {
    if (children.empty()) {
        return -1;
    }
    if (children.size() < 2) {
        return 0;
    }
    // Only a side that a strong-branch probe closed has another bound than
    // its sibling (#889): dive into the open one.
    if (children[0].lp_bound != children[1].lp_bound) {
        return children[0].lp_bound < children[1].lp_bound ? 0 : 1;
    }
    const Index var = children.front().branch.variable;
    if (var < 0 || var >= static_cast<Index>(primals.size())) {
        return 0;
    }
    const Real value = primals[var];
    if (!std::isfinite(value)) {
        return 0;
    }
    const Real frac = value - std::floor(value);
    return (frac > 0.5) ? 1 : 0;
}

/// Pick the child a dive for a first incumbent goes on with: away from the
/// root LP's value of the branch variable, up on a tie. This is HiGHS's kRootSol
/// rule without its average-inference weights, which mipx does not collect by
/// default. children are as for selectPlungeChild.
Int selectDiveChild(const std::vector<BnbNode>& children, std::span<const Real> primals,
                    std::span<const Real> root_primals) {
    if (children.size() < 2) {
        return children.empty() ? -1 : 0;
    }
    const Index var = children.front().branch.variable;
    if (var < 0 || std::cmp_greater_equal(var, primals.size()) ||
        std::cmp_greater_equal(var, root_primals.size())) {
        return selectPlungeChild(children, primals);
    }
    constexpr Real kTie = 1e-9;  // A re-solved LP repeats a value only up to roundoff.
    return primals[var] >= root_primals[var] - kTie ? 1 : 0;
}

const char* exactRefinementModeName(ExactRefinementMode mode) {
    switch (mode) {
        case ExactRefinementMode::Off:
            return "off";
        case ExactRefinementMode::Auto:
            return "auto";
        case ExactRefinementMode::On:
            return "on";
        default:
            return "off";
    }
}

constexpr bool kLpLightCompiled =
#ifdef MIPX_HAS_LP_LIGHT
    true;
#else
    false;
#endif

const char* lpLightBackendName() {
    return kLpLightCompiled ? "dual" : "none";
}

uint64_t workUnitTicks(double work_units) {
    if (!std::isfinite(work_units) || work_units <= 0.0) {
        return 0;
    }
    return static_cast<uint64_t>(std::llround(work_units * 1e6));
}

enum class PreRootArm : int {
    FeasJump = 0,
    Fpr = 1,
    LocalMip = 2,
    LpLightFpr = 3,
    LpLightDiving = 4,
};

constexpr int kPreRootArmCount = 5;

constexpr std::size_t preRootArmIndex(PreRootArm arm) {
    return static_cast<std::size_t>(arm);
}

double sampleBeta(double alpha, double beta, std::mt19937_64& rng) {
    const double a = std::max(1e-6, alpha);
    const double b = std::max(1e-6, beta);
    std::gamma_distribution<double> ga(a, 1.0);
    std::gamma_distribution<double> gb(b, 1.0);
    const double x = ga(rng);
    const double y = gb(rng);
    if (x <= 0.0 && y <= 0.0) {
        return 0.5;
    }
    return x / (x + y);
}

Real sparseCosineSimilarity(std::span<const Index> ind_a, std::span<const Real> val_a,
                            std::span<const Index> ind_b, std::span<const Real> val_b) {
    Real dot = 0.0;
    Real norm_a = 0.0;
    Real norm_b = 0.0;

    for (Real v : val_a) {
        norm_a += v * v;
    }
    for (Real v : val_b) {
        norm_b += v * v;
    }
    if (norm_a <= 1e-30 || norm_b <= 1e-30) {
        return 0.0;
    }

    Index ia = 0;
    Index ib = 0;
    while (ia < static_cast<Index>(ind_a.size()) && ib < static_cast<Index>(ind_b.size())) {
        if (ind_a[ia] == ind_b[ib]) {
            dot += val_a[ia] * val_b[ib];
            ++ia;
            ++ib;
        } else if (ind_a[ia] < ind_b[ib]) {
            ++ia;
        } else {
            ++ib;
        }
    }

    return std::abs(dot) / (std::sqrt(norm_a) * std::sqrt(norm_b));
}

Real averageOrthogonality(const std::vector<const Cut*>& cuts) {
    if (cuts.size() < 2) {
        return 1.0;
    }
    const std::size_t pair_cap = 32;
    std::size_t pairs = 0;
    Real sim_sum = 0.0;
    for (std::size_t i = 0; i < cuts.size() && pairs < pair_cap; ++i) {
        for (std::size_t j = i + 1; j < cuts.size() && pairs < pair_cap; ++j) {
            sim_sum += sparseCosineSimilarity(cuts[i]->indices, cuts[i]->values, cuts[j]->indices,
                                              cuts[j]->values);
            ++pairs;
        }
    }
    if (pairs == 0) {
        return 1.0;
    }
    const Real avg_sim = sim_sum / static_cast<Real>(pairs);
    return std::clamp<Real>(1.0 - avg_sim, 0.0, 1.0);
}

Real cutLhs(const Cut& cut, std::span<const Real> primals) {
    Real lhs = 0.0;
    for (Index k = 0; k < static_cast<Index>(cut.indices.size()); ++k) {
        const Index j = cut.indices[k];
        if (j >= 0 && j < static_cast<Index>(primals.size())) {
            lhs += cut.values[k] * primals[j];
        }
    }
    return lhs;
}

Real cutDistanceToBinding(const Cut& cut, std::span<const Real> primals) {
    const Real lhs = cutLhs(cut, primals);
    Real dist = kInf;
    if (cut.lower > -kInf) {
        dist = std::min(dist, std::abs(lhs - cut.lower));
    }
    if (cut.upper < kInf) {
        dist = std::min(dist, std::abs(lhs - cut.upper));
    }
    return dist;
}

class ScopedRowRemoval {
public:
    ScopedRowRemoval(DualSimplexSolver& lp, std::vector<Index>& rows) : lp_(lp), rows_(rows) {}
    ~ScopedRowRemoval() {
        if (rows_.empty()) {
            return;
        }
        std::sort(rows_.begin(), rows_.end(), std::greater<Index>());
        lp_.removeRows(rows_);
        rows_.clear();
    }

private:
    DualSimplexSolver& lp_;
    std::vector<Index>& rows_;
};

/// The LP's objective cutoff for one scope; none outside it.
class ScopedObjectiveCutoff {
public:
    ScopedObjectiveCutoff(DualSimplexSolver& lp, std::optional<Real> cutoff) : lp_(lp) {
        lp_.setObjectiveCutoff(cutoff);
    }
    ~ScopedObjectiveCutoff() { lp_.setObjectiveCutoff(std::nullopt); }
    ScopedObjectiveCutoff(const ScopedObjectiveCutoff&) = delete;
    ScopedObjectiveCutoff& operator=(const ScopedObjectiveCutoff&) = delete;

private:
    DualSimplexSolver& lp_;
};

/// Adds warm_cost_perturbation (#988) and enable_stall_cost_perturbation
/// (#991) to the LP's options for one scope, each if asked for.
class ScopedRootCutCostPerturbation {
public:
    ScopedRootCutCostPerturbation(DualSimplexSolver& lp, bool warm, bool stall)
        : lp_(lp),
          warm_before_(lp.getOptions().warm_cost_perturbation),
          stall_before_(lp.getOptions().enable_stall_cost_perturbation) {
        set(warm_before_ || warm, stall_before_ || stall);
    }
    ~ScopedRootCutCostPerturbation() { set(warm_before_, stall_before_); }
    ScopedRootCutCostPerturbation(const ScopedRootCutCostPerturbation&) = delete;
    ScopedRootCutCostPerturbation& operator=(const ScopedRootCutCostPerturbation&) = delete;

private:
    void set(bool warm, bool stall) {
        auto options = lp_.getOptions();
        if (options.warm_cost_perturbation == warm &&
            options.enable_stall_cost_perturbation == stall) {
            return;  // setOptions can drop the pricing weights, changed or not.
        }
        options.warm_cost_perturbation = warm;
        options.enable_stall_cost_perturbation = stall;
        lp_.setOptions(options);
    }

    DualSimplexSolver& lp_;
    bool warm_before_;
    bool stall_before_;
};

constexpr Real kLpFreeFeasTol = 1e-6;

bool isDiscreteType(VarType t) {
    return t == VarType::Binary || t == VarType::Integer;
}

Real fallbackLowerBound(Real lb) {
    if (std::isfinite(lb)) {
        return lb;
    }
    return -16.0;
}

Real fallbackUpperBound(Real ub) {
    if (std::isfinite(ub)) {
        return ub;
    }
    return 16.0;
}

Real clampValue(Real v, Real lb, Real ub) {
    const Real lo = fallbackLowerBound(lb);
    const Real hi = std::max(lo, fallbackUpperBound(ub));
    return std::clamp(v, lo, hi);
}

bool improvesObjective(Sense sense, Real candidate, Real incumbent) {
    if (!std::isfinite(incumbent) || incumbent >= kInf) {
        return true;
    }
    if (sense == Sense::Minimize) {
        return candidate < incumbent - 1e-9;
    }
    return candidate > incumbent + 1e-9;
}

Real objectiveValue(const LpProblem& problem, std::span<const Real> x) {
    Real obj = problem.obj_offset;
    for (Index j = 0; j < problem.num_cols; ++j) {
        obj += problem.obj[j] * x[j];
    }
    return obj;
}

void canonicalizePoint(const LpProblem& problem, std::vector<Real>& x) {
    if (x.size() != static_cast<std::size_t>(problem.num_cols)) {
        x.assign(problem.num_cols, 0.0);
    }
    for (Index j = 0; j < problem.num_cols; ++j) {
        Real value = clampValue(x[j], problem.col_lower[j], problem.col_upper[j]);
        if (isBinaryColumn(problem, j)) {
            value = (value >= 0.5) ? 1.0 : 0.0;
        } else if (problem.col_type[j] == VarType::Integer) {
            value = std::round(value);
        }
        x[j] = clampValue(value, problem.col_lower[j], problem.col_upper[j]);
    }
}

void projectToBounds(const LpProblem& problem, std::vector<Real>& x) {
    if (x.size() != static_cast<std::size_t>(problem.num_cols)) {
        x.assign(problem.num_cols, 0.0);
    }
    for (Index j = 0; j < problem.num_cols; ++j) {
        x[j] = clampValue(x[j], problem.col_lower[j], problem.col_upper[j]);
    }
}

void randomInitializePoint(const LpProblem& problem, std::span<const Index> discrete_vars,
                           std::mt19937_64& rng, std::vector<Real>& x) {
    x.assign(problem.num_cols, 0.0);
    for (Index j = 0; j < problem.num_cols; ++j) {
        const Real lb = fallbackLowerBound(problem.col_lower[j]);
        const Real ub = std::max(lb, fallbackUpperBound(problem.col_upper[j]));
        if (problem.col_type[j] == VarType::Continuous) {
            x[j] = clampValue(0.5 * (lb + ub), problem.col_lower[j], problem.col_upper[j]);
        } else if (isBinaryColumn(problem, j)) {
            x[j] = std::uniform_int_distribution<int>(0, 1)(rng) ? 1.0 : 0.0;
        } else {
            const int lo = static_cast<int>(std::ceil(lb - 1e-9));
            const int hi = static_cast<int>(std::floor(ub + 1e-9));
            if (lo <= hi) {
                x[j] = static_cast<Real>(std::uniform_int_distribution<int>(lo, hi)(rng));
            } else {
                x[j] = std::round(clampValue(0.0, lb, ub));
            }
        }
    }
    // Add a small deterministic perturbation to diversify restarts.
    for (Index j : discrete_vars) {
        if (isBinaryColumn(problem, j) && std::uniform_int_distribution<int>(0, 7)(rng) == 0) {
            x[j] = 1.0 - x[j];
        }
    }
    canonicalizePoint(problem, x);
}

Real violationScore(const LpProblem& problem, std::span<const Real> x,
                    double* work_units = nullptr) {
    Real violation = 0.0;
    for (Index j = 0; j < problem.num_cols; ++j) {
        if (x[j] < problem.col_lower[j] - kLpFreeFeasTol) {
            violation += problem.col_lower[j] - x[j];
        }
        if (x[j] > problem.col_upper[j] + kLpFreeFeasTol) {
            violation += x[j] - problem.col_upper[j];
        }
        if (problem.col_type[j] != VarType::Continuous) {
            violation += std::abs(x[j] - std::round(x[j]));
        }
    }

    for (Index i = 0; i < problem.num_rows; ++i) {
        const auto row = problem.matrix.row(i);
        Real lhs = 0.0;
        for (Index k = 0; k < row.size(); ++k) {
            lhs += row.values[k] * x[row.indices[k]];
        }
        if (work_units != nullptr) {
            *work_units += static_cast<double>(row.size()) * 1e-6;
        }
        if (lhs < problem.row_lower[i] - kLpFreeFeasTol) {
            violation += problem.row_lower[i] - lhs;
        }
        if (lhs > problem.row_upper[i] + kLpFreeFeasTol) {
            violation += lhs - problem.row_upper[i];
        }
    }
    return violation;
}

bool isFeasiblePoint(const LpProblem& problem, std::span<const Real> x,
                     double* work_units = nullptr) {
    return violationScore(problem, x, work_units) <= 1e-7;
}

void greedyRepair(const LpProblem& problem, std::vector<Real>& x, Int max_passes,
                  double& work_units) {
    for (Int pass = 0; pass < max_passes; ++pass) {
        bool changed = false;
        for (Index i = 0; i < problem.num_rows; ++i) {
            const auto row = problem.matrix.row(i);
            Real lhs = 0.0;
            for (Index k = 0; k < row.size(); ++k) {
                lhs += row.values[k] * x[row.indices[k]];
            }
            work_units += static_cast<double>(row.size()) * 1e-6;

            auto applyAdjustment = [&](bool decrease_lhs, Real magnitude) {
                Index best_var = -1;
                Real best_coeff = 0.0;
                Real best_new_value = 0.0;
                for (Index k = 0; k < row.size(); ++k) {
                    const Index j = row.indices[k];
                    const Real coeff = row.values[k];
                    const bool discrete = isDiscreteType(problem.col_type[j]);
                    const Real lb = fallbackLowerBound(problem.col_lower[j]);
                    const Real ub = std::max(lb, fallbackUpperBound(problem.col_upper[j]));

                    Real candidate = x[j];
                    bool valid = false;
                    if (decrease_lhs) {
                        if (coeff > 1e-12 && x[j] > lb + kLpFreeFeasTol) {
                            const Real step =
                                discrete ? static_cast<Real>(std::max<Int>(
                                               1, static_cast<Int>(std::ceil(magnitude / coeff))))
                                         : magnitude / coeff;
                            candidate = std::max(lb, x[j] - step);
                            valid = true;
                        } else if (coeff < -1e-12 && x[j] < ub - kLpFreeFeasTol) {
                            const Real step = discrete ? static_cast<Real>(std::max<Int>(
                                                             1, static_cast<Int>(std::ceil(
                                                                    magnitude / std::abs(coeff)))))
                                                       : magnitude / std::abs(coeff);
                            candidate = std::min(ub, x[j] + step);
                            valid = true;
                        }
                    } else {
                        if (coeff > 1e-12 && x[j] < ub - kLpFreeFeasTol) {
                            const Real step =
                                discrete ? static_cast<Real>(std::max<Int>(
                                               1, static_cast<Int>(std::ceil(magnitude / coeff))))
                                         : magnitude / coeff;
                            candidate = std::min(ub, x[j] + step);
                            valid = true;
                        } else if (coeff < -1e-12 && x[j] > lb + kLpFreeFeasTol) {
                            const Real step = discrete ? static_cast<Real>(std::max<Int>(
                                                             1, static_cast<Int>(std::ceil(
                                                                    magnitude / std::abs(coeff)))))
                                                       : magnitude / std::abs(coeff);
                            candidate = std::max(lb, x[j] - step);
                            valid = true;
                        }
                    }
                    if (!valid) {
                        continue;
                    }

                    if (isBinaryColumn(problem, j)) {
                        candidate = (candidate >= 0.5) ? 1.0 : 0.0;
                    } else if (problem.col_type[j] == VarType::Integer) {
                        candidate = std::round(candidate);
                    }
                    candidate = clampValue(candidate, problem.col_lower[j], problem.col_upper[j]);
                    if (std::abs(candidate - x[j]) <= 1e-12) {
                        continue;
                    }

                    if (std::abs(coeff) > std::abs(best_coeff)) {
                        best_coeff = coeff;
                        best_var = j;
                        best_new_value = candidate;
                    }
                }

                if (best_var >= 0) {
                    x[best_var] = best_new_value;
                    changed = true;
                }
            };

            if (lhs > problem.row_upper[i] + kLpFreeFeasTol && problem.row_upper[i] < kInf) {
                applyAdjustment(true, lhs - problem.row_upper[i]);
            }
            if (lhs < problem.row_lower[i] - kLpFreeFeasTol && problem.row_lower[i] > -kInf) {
                applyAdjustment(false, problem.row_lower[i] - lhs);
            }
        }
        canonicalizePoint(problem, x);
        if (!changed) {
            break;
        }
    }
}

std::optional<HeuristicSolution> runLpFreeFeasJump(const LpProblem& problem,
                                                   std::span<const Index> discrete_vars,
                                                   std::mt19937_64& rng, Real incumbent,
                                                   double& work_units) {
    if (discrete_vars.empty()) {
        return std::nullopt;
    }

    std::vector<Real> x(problem.num_cols, 0.0);
    for (Int restart = 0; restart < 4; ++restart) {
        randomInitializePoint(problem, discrete_vars, rng, x);
        greedyRepair(problem, x, 6, work_units);
        if (isFeasiblePoint(problem, x, &work_units)) {
            const Real obj = objectiveValue(problem, x);
            if (improvesObjective(problem.sense, obj, incumbent)) {
                return HeuristicSolution{.values = x, .objective = obj};
            }
        }

        // Single-variable jump pass.
        for (Index j : discrete_vars) {
            const Real current = x[j];
            Real best_value = current;
            Real best_violation = violationScore(problem, x, &work_units);
            const std::array<Real, 2> candidates = {
                clampValue(current - 1.0, problem.col_lower[j], problem.col_upper[j]),
                clampValue(current + 1.0, problem.col_lower[j], problem.col_upper[j]),
            };
            for (Real c : candidates) {
                if (isBinaryColumn(problem, j)) {
                    c = (c >= 0.5) ? 1.0 : 0.0;
                }
                if (problem.col_type[j] == VarType::Integer) {
                    c = std::round(c);
                }
                if (std::abs(c - current) <= 1e-12) {
                    continue;
                }
                x[j] = c;
                canonicalizePoint(problem, x);
                const Real v = violationScore(problem, x, &work_units);
                if (v + 1e-12 < best_violation) {
                    best_violation = v;
                    best_value = c;
                }
            }
            x[j] = best_value;
            canonicalizePoint(problem, x);
        }
        greedyRepair(problem, x, 4, work_units);
        if (isFeasiblePoint(problem, x, &work_units)) {
            const Real obj = objectiveValue(problem, x);
            if (improvesObjective(problem.sense, obj, incumbent)) {
                return HeuristicSolution{.values = x, .objective = obj};
            }
        }
    }
    return std::nullopt;
}

std::optional<HeuristicSolution> runLpFreeFpr(const LpProblem& problem,
                                              std::span<const Index> discrete_vars,
                                              std::mt19937_64& rng, Real incumbent,
                                              double& work_units) {
    if (discrete_vars.empty()) {
        return std::nullopt;
    }

    std::vector<Real> x(problem.num_cols, 0.0);
    randomInitializePoint(problem, discrete_vars, rng, x);

    std::vector<std::pair<Real, Index>> ranked;
    ranked.reserve(discrete_vars.size());
    for (Index j : discrete_vars) {
        const Real degree = static_cast<Real>(problem.matrix.col(j).size());
        const Real score = std::abs(problem.obj[j]) * (1.0 + degree);
        ranked.push_back({score, j});
        work_units += degree * 1e-6;
    }
    std::sort(ranked.begin(), ranked.end(),
              [](const auto& a, const auto& b) { return a.first > b.first; });

    for (const auto& [score, j] : ranked) {
        (void)score;
        const Real lb =
            clampValue(problem.col_lower[j], problem.col_lower[j], problem.col_upper[j]);
        const Real ub =
            clampValue(problem.col_upper[j], problem.col_lower[j], problem.col_upper[j]);
        const bool prefer_upper =
            (problem.sense == Sense::Minimize) ? (problem.obj[j] < 0.0) : (problem.obj[j] > 0.0);
        const std::array<Real, 2> candidates =
            prefer_upper ? std::array<Real, 2>{ub, lb} : std::array<Real, 2>{lb, ub};
        Real best_choice = x[j];
        Real best_violation = kInf;
        for (Real c : candidates) {
            x[j] = c;
            canonicalizePoint(problem, x);
            greedyRepair(problem, x, 2, work_units);
            const Real v = violationScore(problem, x, &work_units);
            if (v < best_violation) {
                best_violation = v;
                best_choice = x[j];
            }
        }
        x[j] = best_choice;
        canonicalizePoint(problem, x);
    }

    greedyRepair(problem, x, 8, work_units);
    if (!isFeasiblePoint(problem, x, &work_units)) {
        return std::nullopt;
    }
    const Real obj = objectiveValue(problem, x);
    if (!improvesObjective(problem.sense, obj, incumbent)) {
        return std::nullopt;
    }
    return HeuristicSolution{.values = std::move(x), .objective = obj};
}

struct LpLightGuide {
    std::vector<Real> primals;
    std::vector<Real> reduced_costs;
    Int iterations = 0;
    double work_units = 0.0;
};

// `seconds` bounds the solve (the MIP deadline's time left, #336); negative
// means no limit.
std::optional<LpLightGuide> solveLpLightGuide(const LpProblem& problem, double seconds,
                                              const DualSimplexOptions& lp_options,
                                              std::optional<bool> retain_dse) {
#ifdef MIPX_HAS_LP_LIGHT
    DualSimplexSolver lp;
    setLpPricingOptions(lp, lp_options, retain_dse);
    lp.load(problem);
    lp.setVerbose(false);
    setLpTimeLimit(lp, seconds);
    const auto result = lp.solve();
    if (result.status != Status::Optimal) {
        return std::nullopt;
    }
    LpLightGuide guide;
    guide.primals = lp.getPrimalValues();
    guide.reduced_costs = lp.getReducedCosts();
    guide.iterations = result.iterations;
    guide.work_units = result.work_units;
    return guide;
#else
    (void)problem;
    (void)seconds;
    (void)lp_options;
    (void)retain_dse;
    return std::nullopt;
#endif
}

std::optional<HeuristicSolution> runLpLightFpr(
    const LpProblem& problem, std::span<const Index> discrete_vars,
    std::span<const Real> lp_primals, std::span<const Real> reduced_costs, std::mt19937_64& rng,
    Real incumbent, double& work_units, Deadline deadline, const DualSimplexOptions& lp_options,
    std::optional<bool> retain_dse) {
    // Scylla-style LP-light FPR: LP-fractionality ranking + fix/propagate/repair,
    // with an in-repo mipx sub-MIP neighborhood polish step. The sub-MIP gets
    // the smaller of its own budget and the time `deadline` leaves (#355).
    if (discrete_vars.empty() || lp_primals.empty()) {
        return std::nullopt;
    }

    constexpr Real kViolationTol = 1e-6;
    constexpr Real kBoundTol = 1e-9;
    constexpr double kSubMipPolishWorkBudget = 2.5e4;

    auto rowViolation = [&](Index i, Real lhs) -> Real {
        Real v = 0.0;
        if (problem.row_lower[i] > -kInf && lhs < problem.row_lower[i] - kViolationTol) {
            v += problem.row_lower[i] - lhs;
        }
        if (problem.row_upper[i] < kInf && lhs > problem.row_upper[i] + kViolationTol) {
            v += lhs - problem.row_upper[i];
        }
        return v;
    };

    auto fallbackDiscreteValue = [&](Index j, Real lb, Real ub, bool high) -> Real {
        Real v = high ? ub : lb;
        if (isBinaryColumn(problem, j)) {
            v = high ? 1.0 : 0.0;
        } else if (problem.col_type[j] == VarType::Integer) {
            v = std::round(v);
        }
        return clampValue(v, problem.col_lower[j], problem.col_upper[j]);
    };

    double submip_work_used = 0.0;
    auto localImproveWithMipSubproblem =
        [&](const HeuristicSolution& candidate) -> std::optional<HeuristicSolution> {
        if (candidate.values.empty() || discrete_vars.size() < 10) {
            return std::nullopt;
        }
        if (submip_work_used >= kSubMipPolishWorkBudget) {
            return std::nullopt;
        }
        const double time_left = deadline.remainingSeconds();
        if (deadline.isSet() && time_left <= 0.0) {
            return std::nullopt;
        }

        LpProblem sub = problem;
        struct FixRank {
            Real score = 0.0;
            Index var = -1;
        };
        std::vector<FixRank> ranked;
        ranked.reserve(discrete_vars.size());
        for (Index j : discrete_vars) {
            const Real frac = std::abs(lp_primals[j] - std::round(lp_primals[j]));
            const Real rc = (j >= 0 && j < static_cast<Index>(reduced_costs.size()))
                                ? std::abs(reduced_costs[j])
                                : 0.0;
            // Prefer fixing variables that look stable in LP.
            ranked.push_back({(1.0 - frac) + 0.05 * rc, j});
        }
        std::sort(ranked.begin(), ranked.end(),
                  [](const FixRank& a, const FixRank& b) { return a.score > b.score; });

        const Int fix_count = std::max<Int>(1, static_cast<Int>(ranked.size() * 7 / 10));
        for (Int k = 0; k < fix_count; ++k) {
            const Index j = ranked[static_cast<std::size_t>(k)].var;
            Real v = candidate.values[j];
            if (isBinaryColumn(problem, j)) {
                v = (v >= 0.5) ? 1.0 : 0.0;
            } else if (problem.col_type[j] == VarType::Integer) {
                v = std::round(v);
            }
            v = clampValue(v, problem.col_lower[j], problem.col_upper[j]);
            sub.col_lower[j] = v;
            sub.col_upper[j] = v;
        }

        const auto sub_result =
            solveSubMip(sub,
                        {.lp_options = lp_options,
                         .retain_dse = retain_dse,
                         .seed = static_cast<std::uint64_t>(rng() ^ 0x9e3779b97f4a7c15ULL),
                         .node_limit = 128},
                        deadline);
        const double sub_work = std::max(0.0, sub_result.work_units);
        submip_work_used += sub_work;
        work_units += sub_work;

        if (sub_result.solution.empty()) {
            return std::nullopt;
        }
        if (!isFeasiblePoint(problem, sub_result.solution, &work_units)) {
            return std::nullopt;
        }
        const Real obj = objectiveValue(problem, sub_result.solution);
        if (!improvesObjective(problem.sense, obj, candidate.objective)) {
            return std::nullopt;
        }
        return HeuristicSolution{.values = sub_result.solution, .objective = obj};
    };

    struct RankedVar {
        Real score = 0.0;
        Index var = -1;
    };

    std::vector<RankedVar> base_ranked;
    base_ranked.reserve(discrete_vars.size());
    for (Index j : discrete_vars) {
        const Real frac = std::abs(lp_primals[j] - std::round(lp_primals[j]));
        const Real rc = (j >= 0 && j < static_cast<Index>(reduced_costs.size()))
                            ? std::abs(reduced_costs[j])
                            : 0.0;
        const Real degree = static_cast<Real>(problem.matrix.col(j).size());
        base_ranked.push_back({frac * (1.0 + rc + 0.1 * degree), j});
        work_units += (1.0 + degree) * 1e-6;
    }
    std::sort(base_ranked.begin(), base_ranked.end(),
              [](const RankedVar& a, const RankedVar& b) { return a.score > b.score; });

    std::optional<HeuristicSolution> best_candidate;

    const Int attempts = 4;
    const Int repair_budget = std::max<Int>(128, static_cast<Int>(12 * discrete_vars.size()));
    for (Int attempt = 0; attempt < attempts; ++attempt) {
        std::vector<Real> x(lp_primals.begin(), lp_primals.end());
        projectToBounds(problem, x);

        std::vector<Real> implied_lb(problem.col_lower.begin(), problem.col_lower.end());
        std::vector<Real> implied_ub(problem.col_upper.begin(), problem.col_upper.end());
        std::vector<char> fixed(problem.num_cols, 0);

        auto chooseFixValue = [&](Index j) -> Real {
            const Real lb = clampValue(implied_lb[j], problem.col_lower[j], problem.col_upper[j]);
            const Real ub = clampValue(implied_ub[j], problem.col_lower[j], problem.col_upper[j]);
            if (ub <= lb + kBoundTol) {
                return fallbackDiscreteValue(j, lb, ub, true);
            }

            const Real hint = clampValue(lp_primals[j], lb, ub);
            Real down = std::floor(hint);
            Real up = std::ceil(hint);
            if (isBinaryColumn(problem, j)) {
                down = 0.0;
                up = 1.0;
            }
            down = clampValue(down, lb, ub);
            up = clampValue(up, lb, ub);
            const bool prefer_up = (problem.sense == Sense::Minimize) ? (problem.obj[j] < 0.0)
                                                                      : (problem.obj[j] > 0.0);
            Real value = prefer_up ? up : down;
            if (attempt > 0 && std::uniform_int_distribution<int>(0, 9)(rng) == 0) {
                value = prefer_up ? down : up;
            }
            if (problem.col_type[j] == VarType::Integer) {
                value = std::round(value);
            }
            if (isBinaryColumn(problem, j)) {
                value = (value >= 0.5) ? 1.0 : 0.0;
            }
            return clampValue(value, lb, ub);
        };

        auto propagateBounds = [&]() -> bool {
            bool changed = true;
            Int rounds = 0;
            while (changed && rounds < 24) {
                changed = false;
                ++rounds;
                for (Index i = 0; i < problem.num_rows; ++i) {
                    const auto row = problem.matrix.row(i);
                    Real fixed_sum = 0.0;
                    Real min_activity = 0.0;
                    Real max_activity = 0.0;
                    Index unfixed = 0;

                    for (Index k = 0; k < row.size(); ++k) {
                        const Index j = row.indices[k];
                        const Real a = row.values[k];
                        if (fixed[j]) {
                            fixed_sum += a * x[j];
                            continue;
                        }
                        ++unfixed;
                        const Real lb = implied_lb[j];
                        const Real ub = implied_ub[j];
                        if (a >= 0.0) {
                            min_activity += a * lb;
                            max_activity += a * ub;
                        } else {
                            min_activity += a * ub;
                            max_activity += a * lb;
                        }
                    }
                    work_units += static_cast<double>(row.size()) * 1e-6;
                    if (unfixed == 0) {
                        continue;
                    }

                    const Real row_lb = problem.row_lower[i];
                    const Real row_ub = problem.row_upper[i];
                    for (Index k = 0; k < row.size(); ++k) {
                        const Index j = row.indices[k];
                        const Real a = row.values[k];
                        if (fixed[j] || std::abs(a) <= 1e-15) {
                            continue;
                        }

                        const Real cur_lb = implied_lb[j];
                        const Real cur_ub = implied_ub[j];
                        Real new_lb = cur_lb;
                        Real new_ub = cur_ub;

                        const Real min_others = min_activity - (a >= 0.0 ? a * cur_lb : a * cur_ub);
                        const Real max_others = max_activity - (a >= 0.0 ? a * cur_ub : a * cur_lb);

                        if (row_ub < kInf) {
                            const Real rhs = row_ub - fixed_sum;
                            const Real b = (rhs - min_others) / a;
                            if (a > 0.0) {
                                new_ub = std::min(new_ub, b);
                            } else {
                                new_lb = std::max(new_lb, b);
                            }
                        }
                        if (row_lb > -kInf) {
                            const Real rhs = row_lb - fixed_sum;
                            const Real b = (rhs - max_others) / a;
                            if (a > 0.0) {
                                new_lb = std::max(new_lb, b);
                            } else {
                                new_ub = std::min(new_ub, b);
                            }
                        }

                        new_lb = std::max(new_lb, problem.col_lower[j]);
                        new_ub = std::min(new_ub, problem.col_upper[j]);
                        if (isDiscreteType(problem.col_type[j])) {
                            new_lb = std::ceil(new_lb - kViolationTol);
                            new_ub = std::floor(new_ub + kViolationTol);
                        }
                        if (new_lb > new_ub + kViolationTol) {
                            return false;
                        }
                        if (new_lb > implied_lb[j] + kBoundTol) {
                            implied_lb[j] = new_lb;
                            changed = true;
                        }
                        if (new_ub < implied_ub[j] - kBoundTol) {
                            implied_ub[j] = new_ub;
                            changed = true;
                        }
                        if (!fixed[j] && implied_ub[j] <= implied_lb[j] + kBoundTol) {
                            fixed[j] = 1;
                            x[j] = fallbackDiscreteValue(j, implied_lb[j], implied_ub[j], true);
                            changed = true;
                        }
                    }
                }
            }
            return true;
        };

        std::vector<Index> order;
        order.reserve(base_ranked.size());
        for (const auto& entry : base_ranked) {
            order.push_back(entry.var);
        }
        if (attempt > 0 && order.size() > 4) {
            const std::size_t prefix = std::max<std::size_t>(2, order.size() / 3);
            std::shuffle(order.begin(), order.begin() + static_cast<std::ptrdiff_t>(prefix), rng);
        }

        for (Index j : order) {
            if (fixed[j]) {
                continue;
            }
            const auto saved_lb = implied_lb;
            const auto saved_ub = implied_ub;
            const auto saved_fixed = fixed;
            const auto saved_x = x;

            const Real first = chooseFixValue(j);
            x[j] = first;
            fixed[j] = 1;
            if (!propagateBounds()) {
                implied_lb = saved_lb;
                implied_ub = saved_ub;
                fixed = saved_fixed;
                x = saved_x;
                const Real alt =
                    fallbackDiscreteValue(j, implied_lb[j], implied_ub[j], first <= 0.5);
                x[j] = alt;
                fixed[j] = 1;
                if (!propagateBounds()) {
                    implied_lb = saved_lb;
                    implied_ub = saved_ub;
                    fixed = saved_fixed;
                    x = saved_x;
                }
            }
        }

        for (Index j = 0; j < problem.num_cols; ++j) {
            if (fixed[j]) {
                continue;
            }
            if (problem.col_type[j] == VarType::Continuous) {
                const Real lb =
                    clampValue(implied_lb[j], problem.col_lower[j], problem.col_upper[j]);
                const Real ub =
                    clampValue(implied_ub[j], problem.col_lower[j], problem.col_upper[j]);
                if (problem.obj[j] > 0.0) {
                    x[j] = (problem.sense == Sense::Minimize) ? lb : ub;
                } else if (problem.obj[j] < 0.0) {
                    x[j] = (problem.sense == Sense::Minimize) ? ub : lb;
                } else {
                    x[j] = clampValue(lp_primals[j], lb, ub);
                }
            } else {
                x[j] = chooseFixValue(j);
            }
        }
        canonicalizePoint(problem, x);

        auto runWalksatRepair = [&]() -> bool {
            std::vector<Real> lhs(problem.num_rows, 0.0);
            std::vector<char> violated(problem.num_rows, 0);
            std::vector<Index> violated_rows;
            for (Index i = 0; i < problem.num_rows; ++i) {
                const auto row = problem.matrix.row(i);
                for (Index k = 0; k < row.size(); ++k) {
                    lhs[i] += row.values[k] * x[row.indices[k]];
                }
                work_units += static_cast<double>(row.size()) * 1e-6;
                if (rowViolation(i, lhs[i]) > kViolationTol) {
                    violated[i] = 1;
                    violated_rows.push_back(i);
                }
            }

            for (Int step = 0; step < repair_budget && !violated_rows.empty(); ++step) {
                const Index idx = std::uniform_int_distribution<Index>(
                    0, static_cast<Index>(violated_rows.size()) - 1)(rng);
                const Index row_id = violated_rows[static_cast<std::size_t>(idx)];
                const auto row = problem.matrix.row(row_id);
                if (row.size() == 0) {
                    continue;
                }

                Index best_var = -1;
                Real best_value = 0.0;
                Real best_delta = kInf;

                for (Index k = 0; k < row.size(); ++k) {
                    const Index j = row.indices[k];
                    if (!isDiscreteType(problem.col_type[j])) {
                        continue;
                    }
                    const Real cur = x[j];
                    std::array<Real, 2> candidates{};
                    if (isBinaryColumn(problem, j)) {
                        candidates = {0.0, 1.0};
                    } else if (problem.col_type[j] == VarType::Integer) {
                        const Real down = std::floor(cur);
                        const Real up = std::ceil(cur);
                        if (std::abs(up - down) <= kBoundTol) {
                            // If already integral, try neighboring lattice points.
                            candidates = {down - 1.0, up + 1.0};
                        } else {
                            candidates = {down, up};
                        }
                    } else {
                        candidates = {std::floor(cur), std::ceil(cur)};
                    }
                    for (Real cand : candidates) {
                        if (problem.col_type[j] == VarType::Integer) {
                            cand = std::round(cand);
                        }
                        if (isBinaryColumn(problem, j)) {
                            cand = (cand >= 0.5) ? 1.0 : 0.0;
                        }
                        cand = clampValue(cand, implied_lb[j], implied_ub[j]);
                        if (std::abs(cand - cur) <= kBoundTol) {
                            continue;
                        }

                        const Real delta_x = cand - cur;
                        Real delta_viol = 0.0;
                        const auto col = problem.matrix.col(j);
                        for (Index p = 0; p < col.size(); ++p) {
                            const Index i2 = col.indices[p];
                            const Real old_lhs = lhs[i2];
                            const Real new_lhs = old_lhs + col.values[p] * delta_x;
                            const Real old_v = rowViolation(i2, old_lhs);
                            const Real new_v = rowViolation(i2, new_lhs);
                            delta_viol += (new_v - old_v);
                        }
                        work_units += static_cast<double>(col.size()) * 1e-6;

                        if (delta_viol < best_delta) {
                            best_delta = delta_viol;
                            best_var = j;
                            best_value = cand;
                        }
                    }
                }

                if (best_var < 0) {
                    continue;
                }
                const Real delta_x = best_value - x[best_var];
                x[best_var] = best_value;

                const auto col = problem.matrix.col(best_var);
                for (Index p = 0; p < col.size(); ++p) {
                    const Index i2 = col.indices[p];
                    lhs[i2] += col.values[p] * delta_x;
                    const bool is_viol = rowViolation(i2, lhs[i2]) > kViolationTol;
                    if (violated[i2] && !is_viol) {
                        violated[i2] = 0;
                        const auto it = std::find(violated_rows.begin(), violated_rows.end(), i2);
                        if (it != violated_rows.end()) {
                            *it = violated_rows.back();
                            violated_rows.pop_back();
                        }
                    } else if (!violated[i2] && is_viol) {
                        violated[i2] = 1;
                        violated_rows.push_back(i2);
                    }
                }
                work_units += static_cast<double>(col.size()) * 1e-6;
            }

            return violated_rows.empty();
        };

        bool feasible = isFeasiblePoint(problem, x, &work_units);
        if (!feasible) {
            feasible = runWalksatRepair();
            if (feasible) {
                canonicalizePoint(problem, x);
                feasible = isFeasiblePoint(problem, x, &work_units);
            }
        }
        if (!feasible) {
            continue;
        }

        const Real obj = objectiveValue(problem, x);
        if (!improvesObjective(problem.sense, obj, incumbent)) {
            continue;
        }

        HeuristicSolution candidate{.values = x, .objective = obj};
        if (const auto polished = localImproveWithMipSubproblem(candidate); polished.has_value()) {
            candidate = *polished;
        }

        if (!best_candidate.has_value() ||
            improvesObjective(problem.sense, candidate.objective, best_candidate->objective)) {
            best_candidate = std::move(candidate);
        }
    }

    return best_candidate;
}

std::optional<HeuristicSolution> runLpLightDiving(const LpProblem& problem,
                                                  std::span<const Index> discrete_vars,
                                                  std::span<const Real> lp_primals,
                                                  std::span<const Real> reduced_costs,
                                                  Real incumbent, double& work_units) {
    if (discrete_vars.empty() || lp_primals.empty()) {
        return std::nullopt;
    }

    std::vector<Real> x(lp_primals.begin(), lp_primals.end());
    projectToBounds(problem, x);

    const Int max_steps =
        std::max<Int>(12, std::min<Int>(64, static_cast<Int>(discrete_vars.size())));
    for (Int step = 0; step < max_steps; ++step) {
        Index best_var = -1;
        Real best_frac = 0.0;
        for (Index j : discrete_vars) {
            const Real frac = std::abs(x[j] - std::round(x[j]));
            if (frac > best_frac + 1e-12) {
                best_frac = frac;
                best_var = j;
            }
        }
        if (best_var < 0 || best_frac <= 1e-9) {
            break;
        }

        const Real v = x[best_var];
        Real down = std::floor(v);
        Real up = std::ceil(v);
        down = clampValue(down, problem.col_lower[best_var], problem.col_upper[best_var]);
        up = clampValue(up, problem.col_lower[best_var], problem.col_upper[best_var]);
        if (isBinaryColumn(problem, best_var)) {
            down = (down >= 0.5) ? 1.0 : 0.0;
            up = (up >= 0.5) ? 1.0 : 0.0;
        }

        const Real rc = (best_var >= 0 && best_var < static_cast<Index>(reduced_costs.size()))
                            ? reduced_costs[best_var]
                            : 0.0;
        const bool prefer_up = (problem.sense == Sense::Minimize)
                                   ? ((problem.obj[best_var] - rc) < 0.0)
                                   : ((problem.obj[best_var] - rc) > 0.0);
        x[best_var] = prefer_up ? up : down;
        projectToBounds(problem, x);
        work_units += 1e-6;
    }

    canonicalizePoint(problem, x);
    greedyRepair(problem, x, 6, work_units);
    if (!isFeasiblePoint(problem, x, &work_units)) {
        return std::nullopt;
    }
    const Real obj = objectiveValue(problem, x);
    if (!improvesObjective(problem.sense, obj, incumbent)) {
        return std::nullopt;
    }
    return HeuristicSolution{.values = std::move(x), .objective = obj};
}

struct SosSplit {
    std::span<const Index> left_excluded;
    std::span<const Index> right_excluded;
};

std::optional<SosSplit> selectNativeSosSplit(const LpProblem& problem,
                                             std::span<const Real> values) {
    const auto choose = [&](const auto& sets, bool overlap) -> std::optional<SosSplit> {
        std::optional<SosSplit> split;
        std::size_t widest_span = overlap ? 1 : 0;
        // Prefer clear LP activity. A tiny second member can still need a branch.
        for (Real tolerance : {1e-7, 0.0}) {
            for (const auto& members : sets) {
                const auto [first, last] = sos2Support(problem, members, values, tolerance);
                const std::size_t span = last - first;
                if (span > widest_span) {
                    widest_span = span;
                    const std::size_t position = first + (overlap ? span / 2 : (span + 1) / 2);
                    const std::span ordered(members);
                    const std::size_t left_start = overlap ? position + 1 : position;
                    split = SosSplit{ordered.subspan(left_start), ordered.first(position)};
                }
            }
            if (split) {
                return split;
            }
        }
        return std::nullopt;
    };
    if (const auto split = choose(problem.native_sos2, true)) {
        return split;
    }
    return choose(problem.native_sos1, false);
}

bool normalizeSosFixedZeros(const LpProblem& problem, std::span<const Real> lower,
                            std::span<const Real> upper, std::span<Real> values) {
    bool changed = false;
    for (const auto* sets : {&problem.native_sos2, &problem.native_sos1}) {
        for (const auto& members : *sets) {
            for (Index j : members) {
                if (lower[j] == 0.0 && upper[j] == 0.0 && values[j] != 0.0 &&
                    std::abs(values[j]) <= heuristic_detail::kFeasTol) {
                    values[j] = 0.0;
                    changed = true;
                }
            }
        }
    }
    return changed;
}

Sos2PropagationStats propagateSos2(const LpProblem& problem, std::span<Real> lower,
                                   std::span<Real> upper, std::vector<Index>* tightened = nullptr) {
    Sos2PropagationStats stats;
    for (const auto& members : problem.native_sos2) {
        auto first = members.size();
        auto last = first;
        stats.member_visits += members.size();
        for (std::size_t p = 0; p < members.size(); ++p) {
            const Index j = members[p];
            // These are bounds, not an LP point. A tiny positive lower bound
            // (or negative upper bound) still rules out an exact zero.
            if (lower[j] > 0.0 || upper[j] < 0.0) {
                first = std::min(first, p);
                last = p;
            }
        }
        if (first == members.size()) {
            continue;
        }
        if (last - first > 1) {
            ++stats.prunes;
            break;
        }
        if (first == last) {
            first = first > 0 ? first - 1 : 0;
            last = std::min(last + 1, members.size() - 1);
        }
        const auto fixZero = [&](std::span<const Index> excluded) {
            stats.member_visits += excluded.size();
            for (Index j : excluded) {
                if (lower[j] == 0.0 && upper[j] == 0.0) {
                    continue;
                }
                lower[j] = upper[j] = 0.0;
                ++stats.fixings;
                if (tightened != nullptr) {
                    tightened->push_back(j);
                }
            }
        };
        const std::span ordered(members);
        fixZero(ordered.first(first));
        fixZero(ordered.subspan(last + 1));
    }
    // Zero fixings leave every set's forced nonzero members unchanged.
    // Thus the union of these fixings is already the SOS-only fixpoint,
    // even when columns occur in several sets.
    return stats;
}

void addSos2PropagationStats(Sos2PropagationStats& total, const Sos2PropagationStats& delta) {
    total.fixings += delta.fixings;
    total.member_visits += delta.member_visits;
    total.prunes += delta.prunes;
}

/// The presolved model's set packing, partitioning and covering rows (#1137),
/// if it has any.
void logSetRows(Logger& log, const LpProblem& problem) {
    const SetRowCounts counts = countSetRows(problem);
    const Index labelled = counts.packing + counts.partitioning + counts.covering;
    if (labelled == 0) {
        return;
    }
    const auto percent = [&](Index rows) { return 100.0 * rows / counts.rows; };
    log.log(
        "Set rows: %d of %d rows (%.1f%%): %d packing (%.1f%%), %d partitioning (%.1f%%), "
        "%d covering (%.1f%%)\n\n",
        labelled, counts.rows, percent(labelled), counts.packing, percent(counts.packing),
        counts.partitioning, percent(counts.partitioning), counts.covering,
        percent(counts.covering));
}

/// The line of --symmetry-detect (#1051).
void logSymmetryDetection(Logger& log, const LpProblem& problem) {
    const auto start = SolveClock::now();
    const SymmetryDetectionResult found = detectSymmetry(problem);
    const double seconds = std::chrono::duration<double>(SolveClock::now() - start).count();
    if (found.skipped) {
        log.log("Symmetry detection: not run, the model has SOS sets or indicator rows.\n");
        return;
    }
    Index orbitope_columns = 0;
    for (const auto& orbitope : found.orbitopes) {
        orbitope_columns += orbitope.rows * orbitope.cols;
    }
    log.log(
        "Symmetry detection: %zu generators, %zu column orbits, %d columns moved, %zu full "
        "orbitopes on %d columns, %.3f work, %.2f s, %d candidates given up%s.\n",
        found.generators.size(), found.orbits.size(), found.columns_moved, found.orbitopes.size(),
        orbitope_columns, static_cast<double>(found.work) * kSymmetryWorkUnit, seconds,
        found.candidates_given_up, found.work_limit_reached ? ", stopped at its work limit" : "");
}

}  // namespace

MipSolver::MipSolver() {
    // Measured together, on whole solves only (#915): loadSubMip() undoes both,
    // unless it keeps a whole solve's defaults (setSubMipDefaultsShare).
    branching_rule_.setScoreMode(BranchScoreMode::Hybrid);
    branching_rule_.setStrongBranchLpBudgetEnabled(true);
    // Part of #1108's package; loadSubMip() always undoes it.
    branching_rule_.setProbeUntilBestReliable(true);
}
MipSolver::~MipSolver() = default;

void MipSolver::load(const LpProblem& problem) {
    if (hasAdvancedModelFeatures(problem)) {
        auto formulation = Sos2Formulation::Pairwise;
        if (sos2_native_branching_) {
            formulation = Sos2Formulation::Native;
        } else if (sos2_adjacent_intervals_) {
            formulation = Sos2Formulation::AdjacentIntervals;
        }
        problem_ = linearizeModelFeatures(problem, formulation, sos1_native_branching_);
    } else {
        problem_ = problem;
    }
    loaded_input_columns_ = problem.num_cols;
    loaded_lp_ = !problem_.hasIntegers() && !problem_.hasNativeSos();
    // Every path below (presolve, the search when presolve is off or finds
    // nothing, heuristics reading the bounds) assumes integer columns have
    // integer bounds.
    integer_bounds_ok_ = roundIntegerBounds(problem_);
    refreshTreePresolveProfile();
    loaded_ = true;
}

void MipSolver::buildCliqueTable(std::span<const Clique> known) {
    clique_stats_ = {};
    clique_stats_.enabled = isCliqueTableEnabled();
    conflict_graph_ = ConflictGraph{};
    clique_table_ = CliqueTable{};
    if (!isCliqueTableEnabled()) {
        return;
    }

    // The table is global, so it is built on the model's bounds: a 0/1 column
    // here is one over the whole tree, typed Binary or Integer over [0, 1]
    // (issue #218: MIPLIB declares its 0/1 variables the second way).
    Index num_binaries = 0;
    for (Index j = 0; j < problem_.num_cols; ++j) {
        if (isBinaryColumn(problem_, j)) {
            ++num_binaries;
        }
    }
    clique_stats_.num_binaries = num_binaries;
    if (num_binaries < 2) {
        return;
    }
    if (num_binaries > clique_max_binaries_) {
        clique_stats_.skipped_too_large = true;
        if (verbose_) {
            log_.log("Clique table: skipped, %d binaries exceeds cap %d\n\n", num_binaries,
                     clique_max_binaries_);
        }
        return;
    }

    const auto t0 = SolveClock::now();
    conflict_graph_.build(problem_);
    if (!known.empty()) {
        conflict_graph_.addCliques(known);
    }
    clique_table_.build(problem_, conflict_graph_, known);
    clique_stats_.build_time_seconds =
        std::chrono::duration<double>(SolveClock::now() - t0).count();
    clique_stats_.num_conflict_edges = conflict_graph_.numEdges();
    clique_stats_.num_cliques = clique_table_.numCliques();
    clique_stats_.num_literals = clique_table_.numLiterals();
    clique_stats_.cliques_from_presolve = static_cast<Int>(known.size());
    clique_stats_.truncated = clique_table_.truncated();

    if (verbose_ && clique_stats_.num_cliques > 0) {
        log_.log(
            "Clique table: %d binaries, %d conflict edges, %d cliques, %lld literals, %d cliques "
            "from presolve%s (%.3fs)\n\n",
            clique_stats_.num_binaries, clique_stats_.num_conflict_edges, clique_stats_.num_cliques,
            static_cast<long long>(clique_stats_.num_literals), clique_stats_.cliques_from_presolve,
            clique_stats_.truncated ? ", stopped at its limit" : "",
            clique_stats_.build_time_seconds);
    }
}

void MipSolver::OverheadBudget::setLimit(std::optional<MipOverheadLimit> new_limit) {
    if (new_limit && (!std::isfinite(new_limit->time_fraction) || new_limit->time_fraction < 0.0 ||
                      new_limit->time_fraction > 1.0)) {
        throw std::invalid_argument("An overhead allowance fraction must be in [0, 1]");
    }
    limit = new_limit;
}

void MipSolver::OverheadBudget::reset(double solve_limit) {
    usage = {};
    timed = limit && std::isfinite(solve_limit);
    time_allowance = timed ? limit->time_fraction * std::max(0.0, solve_limit) : kInf;
}

double MipSolver::OverheadBudget::secondsLeft(double global_left) const {
    return std::min(global_left, std::max(0.0, time_allowance - usage.seconds));
}

MipSolver::OverheadBudget::Phase MipSolver::OverheadBudget::start(double global_left,
                                                                  Clock::time_point now) const {
    const double seconds = secondsLeft(global_left);
    const auto work = limit && !timed ? limit->work_limit - std::min(limit->work_limit, usage.work)
                                      : std::numeric_limits<std::uint64_t>::max();
    return {now, Deadline::after(seconds, now), work, timed && seconds < global_left};
}

void MipSolver::OverheadBudget::charge(const Phase& phase, Clock::time_point now,
                                       std::uint64_t work) {
    if (limit) {
        usage.seconds += std::chrono::duration<double>(now - phase.started).count();
        usage.work += std::min(work, std::numeric_limits<std::uint64_t>::max() - usage.work);
    }
}

Int MipSolver::searchThreads(Int requested) {
#ifdef MIPX_HAS_TBB
    return requested;
#else
    return std::min<Int>(requested, 1);
#endif
}

void MipSolver::setNumThreads(Int n) {
    num_threads_ = searchThreads(n);
    if (num_threads_ < n) {
        std::fprintf(stderr,
                     "Warning: the MIP search runs on one thread, not %d: "
                     "this build of mipx has no oneTBB\n",
                     n);
    }
}

void MipSolver::setRootLearningAllowance(std::optional<MipOverheadLimit> limit) {
    root_learning_overhead_.setLimit(limit);
}

void MipSolver::setRestartOverheadAllowance(std::optional<MipOverheadLimit> limit) {
    restart_overhead_.setLimit(limit);
}

double MipSolver::timeLeft(Deadline::Clock::time_point now) const {
    const double spent = std::chrono::duration<double>(now - solve_start_).count();
    return std::max(0.0, time_limit_ - spent);
}

// Work units per unit of ProbingStats::work, about the seconds it takes.
static constexpr double kProbingWorkUnit = 1e-8;

// Cutoff probing's passes over the root LP. Three took neos-860300's root bound
// from 2131 (one pass) to 2214 in 0.7 s (#763).
static constexpr Int kMaxCutoffProbingPasses = 3;

// HiGHS 1.16.1 restarts before its root separation at this share of inactive
// integer columns (HighsMipSolverData::evaluateRootNode).
static constexpr Real kEarlyRestartShare = 0.1;

std::optional<CutoffProbingStats> MipSolver::probeRootUnderCutoff(std::span<const Real> primals,
                                                                  Real cutoff,
                                                                  std::vector<Real>& lower,
                                                                  std::vector<Real>& upper,
                                                                  double& total_work) {
    std::vector<Index> candidates;
    for (Index j = 0; j < problem_.num_cols; ++j) {
        if (isBinaryColumn(problem_, j) && !isIntegral(primals[j], kIntTol)) {
            candidates.push_back(j);
        }
    }
    auto& sum = cutoff_probing_stats_.probing;
    const std::uint64_t spent = sum.work;
    if (candidates.empty() ||
        (cutoff_probing_work_limit_ > 0 && spent >= cutoff_probing_work_limit_)) {
        return std::nullopt;
    }
    const auto stats = probeUnderCutoff(
        problem_, candidates, cutoff, lower, upper,
        {.work_limit = cutoff_probing_work_limit_ > 0 ? cutoff_probing_work_limit_ - spent : 0,
         .deadline = Deadline::after(timeLeft())});
    ++cutoff_probing_stats_.passes;
    sum.variables_probed += stats.variables_probed;
    sum.infeasible_up += stats.infeasible_up;
    sum.infeasible_down += stats.infeasible_down;
    sum.columns_fixed += stats.columns_fixed;
    sum.implications += stats.implications;
    sum.work += stats.work;
    sum.stopped_at_work_limit = stats.stopped_at_work_limit;
    sum.stopped_at_deadline = stats.stopped_at_deadline;
    sum.infeasible = stats.infeasible;
    total_work += static_cast<double>(stats.work) * kProbingWorkUnit;
    return stats;
}

// The cutoff ObjectivePropagator takes, on a lattice of its own, as
// objective_lattice_ also changes how the tree prunes and can be turned off.
static Real probingCutoff(const ObjectiveLattice& lattice, Real incumbent) {
    return lattice.detected() ? lattice.pruneBound(incumbent) + ObjectivePropagator::kPruneTol
                              : incumbent;
}

ObjectiveLattice MipSolver::currentObjectiveLattice() const {
    const ObjectiveLattice lattice =
        detectObjectiveLattice(problem_, /*accept_implied=*/objective_integrality_enabled_);
    return lattice.detected() ? lattice : objective_lattice_;
}

void MipSolver::updateObjectiveLattice() {
    if (!objective_integrality_enabled_) {
        return;
    }
    const ObjectiveLattice before = objective_lattice_;
    objective_lattice_ = currentObjectiveLattice();
    if (verbose_ && objective_lattice_.scale != before.scale) {
        log_.log(
            "Objective integral: improvements by multiples of %g (implied integer columns: %d by "
            "an equation, %d at a best solution)\n",
            objective_lattice_.scale, objective_lattice_.implied_by_equation,
            objective_lattice_.implied_at_best);
    }
}

MipSolver::CutoffProbingOutcome MipSolver::runRootCutoffProbing(DualSimplexSolver& lp,
                                                                Real incumbent, RootRelaxation root,
                                                                double& total_work) {
    auto& total = cutoff_probing_stats_;
    const auto start = SolveClock::now();
    const auto finish = [&](CutoffProbingOutcome outcome) {
        total.time_seconds += std::chrono::duration<double>(SolveClock::now() - start).count();
        total.bound_after = root.bound;
        total.incumbent_optimal = outcome == CutoffProbingOutcome::IncumbentOptimal;
        return outcome;
    };
    if (total.bound_before == -kInf) {  // A pass before the cuts sets no bound.
        total.bound_before = root.bound;
    }

    const auto lattice = currentObjectiveLattice();
    std::vector<Real> lower;
    std::vector<Real> upper;
    const auto pass = probeRootUnderCutoff(root.primals, probingCutoff(lattice, incumbent), lower,
                                           upper, total_work);
    if (!pass) {
        return finish(CutoffProbingOutcome::Unchanged);
    }
    const CutoffProbingStats& stats = *pass;
    if (stats.infeasible) {
        return finish(CutoffProbingOutcome::IncumbentOptimal);
    }
    // A pass that fixes no column leaves the root as it was (#772). The
    // integer bounds such a pass only tightens did not move the root bound in
    // #763's held-out check, yet changed the tree's path there and lost.
    if (stats.columns_fixed == 0) {
        return finish(CutoffProbingOutcome::Unchanged);
    }

    std::vector<Index> tightened;
    for (Index j = 0; j < problem_.num_cols; ++j) {
        if (lower[j] > problem_.col_lower[j] || upper[j] < problem_.col_upper[j]) {
            tightened.push_back(j);
        }
    }
    if (tightened.empty()) {
        return finish(CutoffProbingOutcome::Unchanged);
    }
    const auto apply = [&] {
        for (const Index j : tightened) {
            std::swap(problem_.col_lower[j], lower[j]);
            std::swap(problem_.col_upper[j], upper[j]);
            lp.setColBounds(j, problem_.col_lower[j], problem_.col_upper[j]);
        }
    };
    apply();
    const auto result = lp.solve();
    total.lp_iterations += result.iterations;
    total_work += result.work_units;
    if (result.status == Status::Infeasible) {
        return finish(CutoffProbingOutcome::IncumbentOptimal);
    }
    if (result.status != Status::Optimal) {
        // The root point may lie outside the new bounds, so without its
        // successor go back to the old ones.
        apply();
        lp.setBasis(root.basis);
        return finish(CutoffProbingOutcome::Unchanged);
    }
    total.columns_tightened += static_cast<Int>(tightened.size());
    root.bound = result.objective;
    root.primals = lp.getPrimalValues();
    root.basis = lp.getBasis();
    root.reduced_costs = lp.getReducedCosts();
    return finish(result.objective >= lattice.pruneBound(incumbent)
                      ? CutoffProbingOutcome::IncumbentOptimal
                      : CutoffProbingOutcome::Refreshed);
}

bool MipSolver::runRootProbing(const OverheadBudget::Phase* phase) {
    probing_stats_ = {};
    probing_stats_.enabled = true;
    probing_stats_.systematic = systematic_probing_enabled_;

    ProbingConfig config;
    config.max_rounds = probing_max_rounds_;
    config.max_probes_per_round = probing_max_probes_per_round_;
    config.time_limit = std::min(probing_time_limit_, timeLeft());
    config.detect_equivalences = true;
    // Domination detection is O(n^2) and its output is not yet consumed by
    // branching/presolve, so leave it off by default.
    config.detect_dominated = false;
    config.learn_vubs = probing_variable_bounds_;
    config.learn_implications = probing_implications_;
    config.work_limit = probing_work_limit_;
    if (systematic_probing_enabled_) {
        config.max_probes_per_round = systematic_probing_max_pairs_;
        config.systematic_rows_per_branch = systematic_probing_rows_per_branch_;
        config.learn_implications = true;
        config.learn_vubs = false;
        config.work_limit = 0;
        if (phase != nullptr) {
            if (!phase->canStart()) {
                probing_stats_.stopped_by_learning_allowance =
                    phase->work_left == 0 || phase->allowance_deadline;
                return false;
            }
            config.deadline = phase->deadline;
            if (!root_learning_overhead_.timed) {
                config.time_limit = kInf;
            }
            config.max_probes_per_round = static_cast<Int>(
                std::min<std::uint64_t>(config.max_probes_per_round, phase->work_left));
        }
    }

    ProbingEngine engine;
    auto stats = engine.probe(problem_, implication_graph_, vb_store_, config);
    if (stats.skipped_unsupported_domains) {
        probing_stats_ = {};
        return false;
    }

    probing_stats_.variables_probed = stats.variables_probed;
    probing_stats_.stopped_by_learning_allowance =
        phase != nullptr &&
        ((phase->allowance_deadline && stats.stopped_at_deadline) ||
         (phase->work_left < static_cast<std::uint64_t>(systematic_probing_max_pairs_) &&
          stats.stopped_at_probe_limit));
    probing_stats_.branches_probed = stats.branches_probed;
    probing_stats_.row_visits = stats.row_visits;
    probing_stats_.implication_candidates = stats.implication_candidates;
    probing_stats_.fixings_found = stats.fixings_found;
    probing_stats_.implications_found = stats.implications_found;
    probing_stats_.vubs_found = stats.vubs_found;
    probing_stats_.vlbs_found = stats.vlbs_found;
    probing_stats_.equivalences_found = stats.equivalences_found;
    probing_stats_.rounds = stats.rounds;
    probing_stats_.time_seconds = stats.time_seconds;
    probing_stats_.work = stats.work;
    probing_stats_.stopped_at_work_limit = stats.stopped_at_work_limit;
    if (conflicts_enabled_ && num_threads_ <= 1) {
        // The pass visits each branch once, with an empty pool at the root.
        for (const auto& branch : engine.checkedConflicts()) {
            auto clause = acquireConflictClause();
            clause.literals.push_back(branch);
            clause.lbd = 1;
            ++probing_stats_.checked_conflicts_published;
            publishConflict(std::move(clause), ConflictSource::RootProbe);
        }
    }

    // Probing proved infeasibility (both branches of some probe were
    // infeasible). This deduction is sound because propagation only tightens
    // valid bounds, so report it to the caller.
    if (stats.infeasible) {
        if (verbose_) {
            log_.log("Probing detected infeasibility.\n");
        }
        return true;
    }

    // Apply fixings discovered by probing.
    Int fixings_applied = 0;
    for (const auto& [var, val] : engine.fixings()) {
        if (var >= 0 && var < problem_.num_cols) {
            problem_.col_lower[var] = val;
            problem_.col_upper[var] = val;
            ++fixings_applied;
        }
    }

    // Without a fixing, implications alone slowed or misled the tree on every
    // instance of #762's panel they changed, so leave the solve as it is
    // without probing.
    if (!systematic_probing_enabled_ && fixings_applied == 0) {
        implication_graph_ = {};
    }

    if (verbose_ && (stats.variables_probed > 0)) {
        log_.log(
            "Probing: %d vars probed, %d fixings, %d implications, "
            "%d VUBs, %d VLBs, %d equivalences, %d rounds, %.3fs, work=%llu%s\n",
            stats.variables_probed, fixings_applied, stats.implications_found, stats.vubs_found,
            stats.vlbs_found, stats.equivalences_found, stats.rounds, stats.time_seconds,
            static_cast<unsigned long long>(stats.work),
            stats.stopped_at_work_limit ? " (limit)" : "");
    }

    return false;
}

bool MipSolver::applyProbingImplications(DualSimplexSolver& lp, std::vector<Real>& lower,
                                         std::vector<Real>& upper, std::vector<Index>& touched,
                                         NodeWorkStats& stats) const {
    // The path bounds are already installed. New fixings extend the same
    // list, so they wake their own implications and are restored at the next node.
    for (std::size_t i = 0; i < touched.size(); ++i) {
        const Index col = touched[i];
        if (lower[col] < 1.0 && upper[col] > 0.0) {
            continue;
        }
        for (const auto& [target, value] : implication_graph_.implications(col, lower[col] >= 1)) {
            const Real bound = value ? 1.0 : 0.0;
            if (lower[target] > bound || upper[target] < bound) {
                ++stats.probing_implication_cutoffs;
                return false;
            }
            if (lower[target] == bound && upper[target] == bound) {
                continue;
            }
            lower[target] = bound;
            upper[target] = bound;
            lp.setColBounds(target, bound, bound);
            touched.push_back(target);
            ++stats.probing_implication_fixings;
        }
    }
    return true;
}

bool MipSolver::hasLpLightCapability() const {
    return kLpLightCompiled;
}

void MipSolver::refreshTreePresolveProfile() {
    countVarTypes(problem_, model_binary_vars_, model_general_integer_vars_,
                  model_continuous_vars_);
    tree_presolve_binary_lite_profile_active_ =
        tree_presolve_auto_tuning_enabled_ && model_binary_vars_ > 0 &&
        model_general_integer_vars_ == 0 && model_continuous_vars_ == 0 &&
        problem_.num_cols <= kTreePresolveBinaryLiteMaxCols &&
        problem_.num_rows <= kTreePresolveBinaryLiteMaxRows;
}

MipTreePresolveStats MipSolver::treePresolveStatsSnapshot() const {
    std::lock_guard<std::mutex> lock(tree_presolve_stats_mutex_);
    return tree_presolve_stats_;
}

void MipSolver::mergeTreePresolveStatsDelta(const MipTreePresolveStats& delta) {
    std::lock_guard<std::mutex> lock(tree_presolve_stats_mutex_);
    tree_presolve_stats_.attempts += delta.attempts;
    tree_presolve_stats_.runs += delta.runs;
    tree_presolve_stats_.skipped += delta.skipped;
    tree_presolve_stats_.infeasible += delta.infeasible;
    tree_presolve_stats_.activity_tightenings += delta.activity_tightenings;
    tree_presolve_stats_.reduced_cost_tightenings += delta.reduced_cost_tightenings;
    tree_presolve_stats_.lp_resolves += delta.lp_resolves;
    tree_presolve_stats_.lp_delta += delta.lp_delta;
}

void MipSolver::findCliqueSeeds() {
    clique_seeds_.clear();
    if (!node_clique_propagation_ || !cliquePropagationActive()) {
        return;
    }
    std::vector<Index> fixed;
    for (Index j = 0; j < problem_.num_cols; ++j) {
        if (problem_.col_lower[j] == problem_.col_upper[j] &&
            !(clique_table_.cliquesOf({j, false}).empty() &&
              clique_table_.cliquesOf({j, true}).empty())) {
            fixed.push_back(j);
        }
    }
    auto lower = problem_.col_lower;
    auto upper = problem_.col_upper;
    auto touched = fixed;
    CliquePropagation cliques;
    cliques.reset(clique_table_, problem_.num_cols);
    if (!cliques.propagate(clique_table_, lower, upper, touched) || !cliques.fixings().empty()) {
        clique_seeds_ = std::move(fixed);
    }
}

bool MipSolver::propagateNode(DomainPropagator& dp) {
    const Int before = dp.numObjectiveTightenings();
    const auto cliques_before = dp.numCliqueTightenings();
    const bool ok = dp.propagate();
    if (const auto tightened = dp.numCliqueTightenings() - cliques_before; tightened > 0) {
        clique_node_tightenings_.fetch_add(tightened, std::memory_order_relaxed);
    }
    const Int tightened = dp.numObjectiveTightenings() - before;
    if (tightened > 0) {
        obj_prop_node_tightenings_.fetch_add(tightened, std::memory_order_relaxed);
    }
    if (!ok && dp.objectiveInfeasible()) {
        obj_prop_node_infeasible_.fetch_add(1, std::memory_order_relaxed);
    }
    return ok;
}

void MipSolver::countProbeBudgetIterations(Int iterations) {
    if (!branching_rule_.strongBranchLpBudgetEnabled()) {
        return;
    }
    std::lock_guard<std::mutex> lock(branching_mutex_);
    probe_budget_iterations_ += iterations;
    branching_rule_.setSpentLpIterations(probe_budget_iterations_,
                                         branching_stats_.strong_branch_probe_iters);
    branching_rule_.stepBudgetShare(branching_stats_);
}

void MipSolver::mergeNodeWorkStats(const NodeWorkStats& stats) {
    lp_stats_.node_bound_apply_seconds += stats.bound_apply_seconds;
    lp_stats_.node_basis_set_seconds += stats.basis_set_seconds;
    lp_stats_.node_lp_solve_seconds += stats.lp_solve_seconds;
    lp_stats_.nodes_solved += stats.nodes_solved;
    lp_stats_.warm_starts += stats.warm_starts;
    lp_stats_.cold_starts += stats.cold_starts;
    lp_stats_.pre_lp_propagation_calls += stats.pre_lp_propagation_calls;
    lp_stats_.pre_lp_propagation_pruned += stats.pre_lp_propagation_pruned;
    lp_stats_.pre_lp_propagation_fixings += stats.pre_lp_propagation_fixings;
    lp_stats_.node_lp_iterations += stats.node_lp_iterations;
    lp_stats_.node_lp_cutoffs += stats.node_lp_cutoffs;
    lp_stats_.probe_closed_children += stats.probe_closed_children;
    lp_stats_.sides_refuted_by_propagation += stats.sides_refuted_by_propagation;
    lp_stats_.sides_refuted_by_lp += stats.sides_refuted_by_lp;
    lp_stats_.sides_refuted_by_cutoff += stats.sides_refuted_by_cutoff;
    lp_stats_.inherited_bound_nodes += stats.inherited_bound_nodes;
    lp_stats_.inherited_bound_columns += stats.inherited_bound_columns;
    probing_stats_.tree_implication_fixings += stats.probing_implication_fixings;
    probing_stats_.tree_implication_cutoffs += stats.probing_implication_cutoffs;
    clique_stats_.entry_fixings += stats.clique_fixings;
    clique_stats_.entry_cutoffs += stats.clique_cutoffs;
    clique_stats_.entry_cutoffs_explained += stats.clique_cutoffs_explained;
    clique_stats_.entry_literals_read += stats.clique_literals_read;
    addSos2PropagationStats(lp_stats_.tree_sos2_propagation, stats.sos2_propagation);
    const auto& cuts = stats.cuts;
    cut_stats_.tree_cuts_put_back += cuts.tree_cuts_put_back;
    cut_stats_.node_cut_calls += cuts.node_cut_calls;
    cut_stats_.node_cuts_pooled += cuts.node_cuts_pooled;
    cut_stats_.node_cuts_added += cuts.node_cuts_added;
    cut_stats_.node_cut_row_limit_reached |= cuts.node_cut_row_limit_reached;
    cut_stats_.tree_rows_removed += cuts.tree_rows_removed;
    cut_stats_.tree_rows_restored += cuts.tree_rows_restored;
    cut_stats_.tree_rows_violated_again += cuts.tree_rows_violated_again;
    cut_stats_.tree_nodes_with_cuts += cuts.tree_nodes_with_cuts;
    cut_stats_.tree_nodes_skipped += cuts.tree_nodes_skipped;
    cut_stats_.tree_rounds += cuts.tree_rounds;
    cut_stats_.tree_cuts_local += cuts.tree_cuts_local;
    cut_stats_.tree_cuts_global += cuts.tree_cuts_global;
    cut_stats_.tree_cut_pool_proposed += cuts.tree_cut_pool_proposed;
    cut_stats_.tree_cuts_purged += cuts.tree_cuts_purged;
    cut_stats_.tree_cuts_revived += cuts.tree_cuts_revived;
    cut_stats_.tree_lp_delta += cuts.tree_lp_delta;
    addPropagationWork(cut_stats_.tree_cut_propagation, cuts.tree_cut_propagation, true);
    cut_stats_.tree_cut_propagation_resolves += cuts.tree_cut_propagation_resolves;
    cut_stats_.tree_cut_propagation_backouts += cuts.tree_cut_propagation_backouts;
    cut_stats_.tree_cut_propagation_budget_exhaustions +=
        cuts.tree_cut_propagation_budget_exhaustions;
    if (propagation_scheduler_enabled_) {
        cut_stats_.tree_propagation_schedule.merge(cuts.tree_propagation_schedule);
    }
}

void MipSolver::mergeRcFixingStatsDelta(const RcFixingStats& delta) {
    if (delta.tree_local_fixings == 0 && delta.tree_local_tightenings == 0 &&
        delta.propagation_triggers == 0) {
        return;
    }
    std::lock_guard<std::mutex> lock(rc_fixing_stats_mutex_);
    rc_fixing_stats_.tree_local_fixings += delta.tree_local_fixings;
    rc_fixing_stats_.tree_local_tightenings += delta.tree_local_tightenings;
    rc_fixing_stats_.propagation_triggers += delta.propagation_triggers;
}

void MipSolver::setRootCutLimits(const RootCutLimits& limits) {
    if (limits.rounds < 0 || limits.cuts_per_round < 0 || limits.cuts_per_family < 0) {
        throw std::invalid_argument("Root cut limits must be nonnegative");
    }
    if (!(limits.time_share >= 0.0 && limits.time_share <= 1.0)) {
        throw std::invalid_argument("Root cut time share must be in [0, 1]");
    }
    root_cut_limits_ = limits;
    root_cut_limits_set_ = true;
}

void MipSolver::setRootCutPropagationRowBudget(Int visits) {
    if (visits < 0) {
        throw std::invalid_argument("Root cut propagation row budget must be nonnegative");
    }
    root_cut_propagation_row_budget_ = visits;
}

void MipSolver::setRootFeasibilityJumpRestarts(Int restarts) {
    if (restarts < 0 || restarts > HeuristicRuntimeConfig::kDefaultRootFeasibilityJumpRestarts) {
        throw std::invalid_argument(
            "Root feasibility-jump passes must be between 0 and " +
            std::to_string(HeuristicRuntimeConfig::kDefaultRootFeasibilityJumpRestarts));
    }
    root_feasjump_max_restarts_ = restarts;
}

HeuristicRuntimeConfig MipSolver::makeHeuristicRuntimeConfig() const {
    HeuristicRuntimeConfig config;
    config.mode = heuristicRuntimeMode(parallel_mode_);
    config.seed = heuristic_seed_;
    config.rins_node_frequency = kRinsNodeFrequency;
    config.rins_subproblem_iter_limit = kRinsSubproblemIterLimit;
    config.rins_agreement_tol = kRinsAgreementTol;
    config.rins_max_int_inf_for_run = kRinsMaxIntInfForRun;
    config.rins_min_fixed_vars = kRinsMinFixedVars;
    config.rins_min_fixed_rate = kRinsMinFixedRate;
    config.rins_max_relative_gap_for_run = kRinsMaxRelativeGapForRun;
    config.root_max_int_inf = root_heuristic_max_int_inf_;
    config.root_max_int_vars = root_heuristic_max_int_vars_;
    config.root_feaspump_max_iter = kRootFeasPumpMaxIter;
    config.root_feaspump_subproblem_iter_limit = kRootFeasPumpSubproblemIterLimit;
    config.root_auxobj_subproblem_iter_limit = kRootAuxObjSubproblemIterLimit;
    config.root_auxobj_min_active_integer_vars = kRootAuxObjMinActiveIntegerVars;
    config.root_zeroobj_subproblem_iter_limit = kRootZeroObjSubproblemIterLimit;
    config.root_rens_subproblem_iter_limit = kRootRensSubproblemIterLimit;
    config.root_rens_min_fixed_vars = kRootRensMinFixedVars;
    config.root_rens_min_fixed_rate = kRootRensMinFixedRate;
    config.root_local_branching_subproblem_iter_limit = kRootLocalBranchingSubproblemIterLimit;
    config.root_local_branching_neighborhood_small = kRootLocalBranchingNeighborhoodSmall;
    config.root_local_branching_neighborhood_medium = kRootLocalBranchingNeighborhoodMedium;
    config.root_local_branching_neighborhood_large = kRootLocalBranchingNeighborhoodLarge;
    config.root_local_branching_min_binary_vars = kRootLocalBranchingMinBinaryVars;
    config.root_feasjump_max_iterations = kRootFeasJumpMaxIterations;
    config.root_feasjump_max_restarts = root_feasjump_max_restarts_;
    config.root_lp_rounding_iter_limit = root_lp_rounding_iter_limit_;
    config.root_crossover_subproblem_iter_limit = kRootCrossoverSubproblemIterLimit;
    config.root_crossover_min_fixed_vars = kRootCrossoverMinFixedVars;
    config.root_proximity_subproblem_iter_limit = kRootProximitySubproblemIterLimit;
    config.root_proximity_min_binary_vars = kRootProximityMinBinaryVars;
    config.root_undercover_subproblem_iter_limit = kRootUncoverSubproblemIterLimit;
    config.root_undercover_min_free_vars = kRootUncoverMinFreeVars;
    config.root_reduced_cost_subproblem_iter_limit = kRootReducedCostSubproblemIterLimit;
    config.root_reduced_cost_rc_threshold = kRootReducedCostRcThreshold;
    config.root_reduced_cost_min_fixed_vars = kRootReducedCostMinFixedVars;
    config.budget_max_work_share = kHeurBudgetMaxWorkShare;
    config.budget_max_frequency_scale = kHeurBudgetMaxFrequencyScale;
    if (concurrent_root_heuristics_) {
        const auto hardware = static_cast<Int>(std::max(1U, std::thread::hardware_concurrency()));
        config.root_concurrent_threads = std::min(num_threads_, hardware);
    }
    return config;
}

MipSolver::ConflictClause MipSolver::acquireConflictClause(const DeferredConflicts* deferred) {
    // A batch task must not take from the shared free list.
    if (deferred != nullptr || conflict_clause_pool_.empty()) {
        return {};
    }
    ConflictClause clause = std::move(conflict_clause_pool_.back());
    conflict_clause_pool_.pop_back();
    clause.literals.clear();
    clause.age = 0;
    clause.hits = 0;
    clause.ray_shortened = false;
    clause.rapid_learning = false;
    clause.bound_scope.reset();
    clause.lbd = 0;
    return clause;
}

void MipSolver::recycleConflictClause(ConflictClause clause) {
    if (conflict_watches_ && !clause.bound_scope && !clause.literals.empty()) {
        conflict_watches_->remove(clause.watch_id);
    }
    clause.literals.clear();
    clause.age = 0;
    clause.hits = 0;
    if (clause.literals.capacity() == 0) {
        return;
    }
    if (clause.literals.capacity() > conflict_clause_capacity_limit_) {
        return;
    }
    if (conflict_clause_pool_.size() >= conflict_clause_pool_limit_) {
        return;
    }
    conflict_clause_pool_.push_back(std::move(clause));
}

void MipSolver::ageConflictPool(Int steps) {
    // One pass for several nodes' aging (#788); one step is the serial node's.
    const Real decay = steps == 1 ? kConflictActivityDecay
                                  : std::pow(kConflictActivityDecay, static_cast<Real>(steps));
    if (conflict_restart_threshold_ > 0) {
        conflict_restart_activity_ *= decay;
    }
    if (!conflict_pool_.empty() ||
        (conflict_activity_branching_enabled_ && conflict_stats_.learned > 0)) {
        for (auto& score : conflict_scores_) {
            score = std::max<Real>(0.0, score * decay);
        }
    }
    if (conflict_pool_.empty()) {
        return;
    }

    for (auto& clause : conflict_pool_) {
        clause.age += steps;
    }

    Int purged = 0;
    std::vector<ConflictClause> kept;
    kept.reserve(conflict_pool_.size());
    for (auto& clause : conflict_pool_) {
        if (clause.age > conflict_max_age_ || clause.literals.empty()) {
            recycleConflictClause(std::move(clause));
            ++purged;
            continue;
        }
        kept.push_back(std::move(clause));
    }
    conflict_pool_ = std::move(kept);
    conflict_stats_.purged += purged;
}

namespace {

void coalesceConflictPath(std::vector<BranchDecision>& literals) {
    std::sort(literals.begin(), literals.end(),
              [](const BranchDecision& a, const BranchDecision& b) {
                  if (a.variable != b.variable) {
                      return a.variable < b.variable;
                  }
                  if (a.is_upper != b.is_upper) {
                      return a.is_upper < b.is_upper;
                  }
                  return a.bound < b.bound;
              });

    std::size_t write = 0;
    for (const auto& lit : literals) {
        if (write > 0 && literals[write - 1].variable == lit.variable &&
            literals[write - 1].is_upper == lit.is_upper) {
            if (!lit.is_upper) {
                literals[write - 1] = lit;
            }
            continue;
        }
        literals[write++] = lit;
    }
    literals.resize(write);
}

}  // namespace

MipSolver::ConflictProofBox MipSolver::conflictProofBox() const {
    ConflictProofBox box{
        .lower = problem_.col_lower, .upper = problem_.col_upper, .scope = std::nullopt};
    std::vector<Index> tightened;
    Real cutoff = kInf;
    if (!objective_cutoff_bounds_.enforce(box.lower, box.upper, tightened, &cutoff)) {
        // No point improves on the incumbent, so every open node is about to
        // be pruned without a clause.
        box.lower = problem_.col_lower;
        box.upper = problem_.col_upper;
    } else if (!tightened.empty()) {
        box.scope = BoundReasonScope{.cutoff = cutoff};
    }
    return box;
}

void MipSolver::learnConflictFromNode(const std::vector<BranchDecision>& bound_changes,
                                      bool lp_infeasible, const DualSimplexSolver* lp,
                                      const LpProblem* global_rows,
                                      std::span<const Index> local_rows,
                                      std::optional<BoundReasonScope> scope,
                                      DeferredConflicts* deferred,
                                      const ClauseBoundTrail* clause_trail,
                                      DeferredFixings* reasons, Real cutoff, bool after_fixing) {
    if (bound_changes.empty()) {
        return;
    }
    MipConflictStats& stats = deferred != nullptr ? deferred->stats : conflict_stats_;
    ConflictClause clause = acquireConflictClause(deferred);
    clause.literals.assign(bound_changes.begin(), bound_changes.end());
    coalesceConflictPath(clause.literals);
    clause.bound_scope = scope;

    stats.minimized_literals += std::max<Int>(
        0, static_cast<Int>(bound_changes.size()) - static_cast<Int>(clause.literals.size()));
    if (lp != nullptr && global_rows != nullptr) {
        const auto before = clause.literals.size();
        const auto box = conflictProofBox();
        const auto ray = lp->getDualRay();
        bool qualified = shortenConflictWithRay(*global_rows, ray, local_rows, box.lower, box.upper,
                                                clause.literals);
        if (!qualified && clause_trail != nullptr) {
            // `scope` covers the clauses: the node applied them under its cutoff.
            qualified = shortenConflictWithClauseBounds(*global_rows, ray, local_rows, box.lower,
                                                        box.upper, *clause_trail, clause.literals);
            stats.ray_resolved += qualified;
        }
        if (!qualified && reasons != nullptr) {
            if (auto learned = shortenConflictWithReasons(
                    *global_rows, ray, local_rows, explainFixings(*reasons, stats), cutoff)) {
                qualified = true;
                ++stats.ray_explained;
                clause.literals = std::move(learned->literals);
                clause.bound_scope = learned->scope;
            }
        }
        if (after_fixing) {
            ++stats.ray_after_fixing;
            stats.ray_after_fixing_qualified += qualified;
        }
        if (qualified) {
            ++stats.ray_qualified;
            stats.ray_path_literals += static_cast<std::int64_t>(before);
            if (box.scope) {
                ++stats.ray_scoped;
                clause.bound_scope = BoundReasonScope{
                    .cutoff = clause.bound_scope
                                  ? std::min(clause.bound_scope->cutoff, box.scope->cutoff)
                                  : box.scope->cutoff};
            }
            const auto dropped = static_cast<Int>(before - clause.literals.size());
            if (dropped > 0) {
                clause.ray_shortened = true;
                ++stats.ray_shortened;
                stats.ray_literals_dropped += dropped;
            }
        }
    }
    publishConflict(std::move(clause),
                    lp_infeasible ? ConflictSource::LpInfeasible : ConflictSource::BoundInfeasible,
                    deferred);
}

const BoundReasonTrail& MipSolver::explainFixings(DeferredFixings& fixings,
                                                  MipConflictStats& stats) {
    const auto counts = fixings.explain();
    stats.rc_bounds_explained += counts.explained;
    stats.rc_bounds_unexplained += counts.unexplained;
    return fixings.trail();
}

bool MipSolver::learnCliqueConflict(const std::vector<BranchDecision>& path,
                                    const CliquePropagation::Conflict& conflict,
                                    const ClauseBoundTrail& trail,
                                    std::optional<BoundReasonScope> scope,
                                    DeferredConflicts* deferred) {
    if (path.empty()) {
        return false;
    }
    std::vector<BranchDecision> premises;
    CliquePropagation::appendPremises(clique_table_, conflict, premises);
    auto literals = path;
    coalesceConflictPath(literals);
    const auto box = conflictProofBox();
    if (!resolveThroughClauseBounds(premises, box.lower, box.upper, trail, literals)) {
        return false;
    }
    // Under the cutoff of the box, and of every clause that it may rest on.
    Real cutoff = scope ? scope->cutoff : kInf;
    if (box.scope) {
        cutoff = std::min(cutoff, box.scope->cutoff);
    }
    for (const auto& entry : trail.entries()) {
        cutoff = std::min(cutoff, entry.scope.cutoff);
    }
    if (std::isfinite(cutoff)) {
        scope = BoundReasonScope{.cutoff = cutoff};
    }
    ConflictClause clause = acquireConflictClause(deferred);
    clause.literals = std::move(literals);
    clause.bound_scope = scope;
    publishConflict(std::move(clause), ConflictSource::BoundInfeasible, deferred);
    return true;
}

void MipSolver::learnPropagationConflict(const std::vector<BranchDecision>& path,
                                         const DomainPropagator& dp, NodeScratch& scratch,
                                         std::optional<BoundReasonScope> fallback_scope,
                                         bool learn_nogood, DeferredConflicts* deferred,
                                         DeferredFixings* fixings) {
    const bool learn_clause = learn_nogood && boundConflictLearningActive();
    const bool derive_cut = scratch.reconvergence_model != nullptr;
    if ((learn_clause || derive_cut) && dp.boundReasons() != nullptr) {
        if (fixings != nullptr) {
            explainFixings(*fixings, deferred != nullptr ? deferred->stats : conflict_stats_);
        }
        if (auto learned = analyzeBoundConflict(*dp.boundReasons(), derive_cut)) {
            if (derive_cut) {
                auto& pool = scratch.reconvergence_pool;
                if (auto cut = checkedReconvergenceCut(learned->reconvergence,
                                                       *scratch.reconvergence_model)) {
                    const auto identical = [&](Index i) {
                        const auto& prior = pool[i];
                        return prior.indices == cut->indices && prior.values == cut->values &&
                               prior.upper == cut->upper;
                    };
                    if (std::ranges::none_of(std::views::iota(Index{0}, pool.size()), identical)) {
                        pool.addCut(std::move(*cut));
                    }
                }
            }
            if (learn_clause) {
                MipConflictStats& stats = deferred != nullptr ? deferred->stats : conflict_stats_;
                ConflictClause clause = acquireConflictClause(deferred);
                clause.literals.assign(learned->literals.begin(), learned->literals.end());
                clause.bound_scope = learned->scope;
                clause.lbd = learned->lbd;
                stats.bound_conflict_subsumed += static_cast<Int>(learned->removed_literals.size());
                ++stats.bound_conflicts_learned;
                stats.bound_conflict_literals += static_cast<std::int64_t>(clause.literals.size());
                auto path_literals = path;
                coalesceConflictPath(path_literals);
                stats.bound_conflict_path_literals +=
                    static_cast<std::int64_t>(path_literals.size());
                publishConflict(std::move(clause), ConflictSource::BoundInfeasible, deferred);
                return;
            }
        }
    }
    if (learn_nogood) {
        if (learn_clause && !path.empty()) {
            ++(deferred != nullptr ? deferred->stats : conflict_stats_).bound_conflict_fallbacks;
        }
        learnConflictFromNode(path, false, nullptr, nullptr, {}, fallback_scope, deferred);
    }
}

bool MipSolver::learnLpConflictProof(const std::vector<BranchDecision>& path,
                                     const DualSimplexSolver& lp, const LpProblem& global_rows,
                                     std::span<const Index> local_rows, Real cutoff, Status status,
                                     DeferredConflicts* deferred) {
    if (path.empty()) {
        return false;
    }
    MipConflictStats& stats = deferred != nullptr ? deferred->stats : conflict_stats_;
    const bool objective_proof = status == Status::Optimal;
    const auto weights = objective_proof ? lp.getDualValues() : lp.getDualRay();
    if (!objective_proof && weights.empty()) {
        return false;
    }
    if (!admitLpConflictProof(objective_proof, deferred)) {
        return false;
    }
    // Each pass below (a combination of the rows, or loading them into a
    // propagator) reads every row once and prices every column.
    auto& proof_work = (objective_proof ? stats.lp_bound_proofs : stats.lp_ray_proofs).work;
    const double pass_work =
        kLpProofWorkPerEntry *
        static_cast<double>(global_rows.matrix.numNonzeros() + global_rows.num_cols +
                            global_rows.num_rows + static_cast<Index>(local_rows.size()));
    // A promoted tree cut may depend on incumbent-restricted root bounds,
    // so a proof using the tree rows can be scoped even when it uses a ray.
    const BoundReasonScope scope{.cutoff = cutoff};
    if (objective_proof) {
        auto literals = path;
        coalesceConflictPath(literals);
        const auto box = conflictProofBox();
        const Real proof_cutoff = box.scope ? std::min(cutoff, box.scope->cutoff) : cutoff;
        proof_work += pass_work;
        if (shortenConflictWithCutoff(global_rows, weights, local_rows, box.lower, box.upper,
                                      proof_cutoff, literals)) {
            ConflictClause clause = acquireConflictClause(deferred);
            clause.literals = std::move(literals);
            clause.bound_scope = BoundReasonScope{.cutoff = proof_cutoff};
            ++stats.lp_cutoff_proofs_learned;
            publishConflict(std::move(clause), ConflictSource::LpCutoff, deferred);
            return true;
        }
    }

    // Use the persistent box from before incumbent-dependent fixings. Replay
    // the decisions, so bound changes made only in the node LP cannot silently
    // stand in as premises.
    proof_work += 2.0 * pass_work;  // the replay, then the combination
    DomainPropagator replay;
    replay.load(global_rows, true);
    if (implication_graph_.numImplications() > 0) {
        replay.setImplicationGraph(&implication_graph_);
    }
    if (cliquePropagationActive()) {
        replay.setCliqueTable(&clique_table_);
    }
    if (objective_propagator_.loaded() && std::isfinite(cutoff)) {
        replay.setObjectiveCutoff(&objective_propagator_, cutoff);
    }
    for (const auto& decision : path) {
        replay.setBranchBound(decision.variable, decision.is_upper, decision.bound, decision.level);
    }
    if (!replay.propagate()) {
        return false;
    }
    auto learned = checkCombinedLpConflict(global_rows, weights, local_rows, *replay.boundReasons(),
                                           scope, objective_proof);
    if (!learned) {
        return false;
    }
    ConflictClause clause = acquireConflictClause(deferred);
    clause.literals = std::move(learned->literals);
    clause.bound_scope = learned->scope;
    clause.lbd = learned->lbd;
    ++stats.lp_combined_proofs_learned;
    stats.lp_cutoff_proofs_learned += objective_proof;
    publishConflict(std::move(clause),
                    objective_proof ? ConflictSource::LpCutoff : ConflictSource::LpInfeasible,
                    deferred);
    return true;
}

bool MipSolver::admitLpConflictProof(bool objective_proof, DeferredConflicts* deferred) {
    MipConflictStats& stats = deferred != nullptr ? deferred->stats : conflict_stats_;
    auto& own = objective_proof ? stats.lp_bound_proofs : stats.lp_ray_proofs;
    if (conflict_lp_proof_budget_ < 0.0) {
        ++own.tried;
        return true;
    }
    // The counts so far: a serial node's own, a batch task's the live ones
    // (no one changes them during a batch) and its buffer's, an opportunistic
    // node's its snapshot's and its buffer's.
    MipConflictStats::LpProofWork kind = own;
    double lp_work = stats.lp_proof_node_lp_work;
    if (deferred != nullptr) {
        const auto& base_kind = deferred->view != nullptr
                                    ? (objective_proof ? deferred->view->lp_bound_proofs
                                                       : deferred->view->lp_ray_proofs)
                                    : (objective_proof ? conflict_stats_.lp_bound_proofs
                                                       : conflict_stats_.lp_ray_proofs);
        kind.tried += base_kind.tried;
        kind.work += base_kind.work;
        lp_work += deferred->view != nullptr ? deferred->view->lp_proof_node_lp_work
                                             : conflict_stats_.lp_proof_node_lp_work;
    }
    if (kind.tried >= conflict_lp_proof_free_attempts_ &&
        kind.work > conflict_lp_proof_budget_ * lp_work) {
        ++own.skipped;
        return false;
    }
    ++own.tried;
    return true;
}

void MipSolver::publishConflict(ConflictClause clause, ConflictSource source,
                                DeferredConflicts* deferred) {
    if (deferred != nullptr) {
        deferred->learned.push_back({std::move(clause), source});
        return;
    }
    clause.id = ++last_conflict_id_;
    ++conflict_stats_.learned;
    conflict_stats_.learned_literals += static_cast<std::int64_t>(clause.literals.size());
    conflict_stats_.lp_infeasible_conflicts += source == ConflictSource::LpInfeasible;
    conflict_stats_.bound_infeasible_conflicts += source == ConflictSource::BoundInfeasible;

    clause.rapid_learning = source == ConflictSource::RootRapidLearning;
    if (conflict_restart_threshold_ > 0 && !clause.literals.empty() &&
        source != ConflictSource::RootProbe && source != ConflictSource::RootLpLookahead &&
        !clause.rapid_learning) {
        // One event per learned clause. Reuse improves branch scores but
        // does not make the same clause fresh restart evidence again.
        conflict_restart_activity_ += 1.0;
    }
    const Real bump = conflict_activity_branching_enabled_ && clause.lbd > 0
                          ? 1.0 + 1.0 / static_cast<Real>(clause.lbd)
                          : 1.0;
    for (const auto& lit : clause.literals) {
        if (lit.variable >= 0 && lit.variable < static_cast<Index>(conflict_scores_.size())) {
            conflict_scores_[lit.variable] += bump;
        }
    }
    if (hybridBranchScore() && !clause.literals.empty()) {
        std::lock_guard<std::mutex> lock(branching_mutex_);
        branching_rule_.beginConflict();
        for (const auto& lit : clause.literals) {
            branching_rule_.addConflictBound(lit.variable, lit.is_upper);
        }
    }

    if (conflict_watches_ && !clause.bound_scope && !clause.literals.empty()) {
        // Moving the owning vector between pool entries preserves its buffer.
        static_assert(std::is_nothrow_move_constructible_v<ConflictClause>);
        static_assert(std::is_nothrow_move_assignable_v<ConflictClause>);
        clause.watch_id = conflict_watches_->add(clause.literals, clause.tolerance());
    }
    conflict_pool_.push_back(std::move(clause));
    while (static_cast<Int>(conflict_pool_.size()) > conflict_max_pool_size_) {
        auto victim = std::max_element(conflict_pool_.begin(), conflict_pool_.end(),
                                       [](const ConflictClause& a, const ConflictClause& b) {
                                           if (a.age != b.age) {
                                               return a.age < b.age;
                                           }
                                           return a.hits < b.hits;
                                       });
        if (victim == conflict_pool_.end()) {
            break;
        }
        recycleConflictClause(std::move(*victim));
        conflict_pool_.erase(victim);
        ++conflict_stats_.purged;
    }
}

bool MipSolver::isConflictTriggered(const NodeScratch& node_scratch, DeferredConflicts* deferred) {
    const auto& pool = readableConflictPool(deferred);
    if (pool.empty()) {
        return false;
    }
    MipConflictStats& stats = deferred != nullptr ? deferred->stats : conflict_stats_;
    // A watch query moves watches, so a parallel node, sharing the pool, scans.
    assert(deferred == nullptr || !conflict_watches_);

    const auto entails = [&](const ConflictLiteral& lit, Real tolerance) {
        if (lit.variable < 0 || lit.variable >= static_cast<Index>(node_scratch.var_epoch.size()) ||
            node_scratch.var_epoch[lit.variable] != node_scratch.current_epoch) {
            return false;
        }
        const Index pos = node_scratch.var_pos[lit.variable];
        return lit.is_upper ? !(node_scratch.node_ub[pos] > lit.bound + tolerance)
                            : !(node_scratch.node_lb[pos] < lit.bound - tolerance);
    };

    auto match = pool.end();
    if (conflict_watches_) {
        const auto query = conflict_watches_->findTriggered(node_scratch.vars, entails);
        stats.watch_candidates += query.candidates;
        stats.watch_body_scans += query.body_scans;
        stats.watch_literal_checks += query.literal_checks;
        if (query.triggered) {
            // Scoped clauses carry no watch id and can come from any path
            // fallback, so the pool is not ordered by it.
            match = std::ranges::find_if(pool, [&](const ConflictClause& clause) {
                return !clause.bound_scope && clause.watch_id == *query.triggered;
            });
            assert(match != pool.end() && !match->bound_scope &&
                   match->watch_id == *query.triggered);
        }
    } else {
        const auto triggers = [&](const ConflictClause& clause, const auto& check_literal) {
            return !clause.bound_scope &&
                   std::ranges::all_of(clause.literals, [&](const auto& lit) {
                       return check_literal(lit, clause.tolerance());
                   });
        };
        if (conflict_bench_stats_) {
            std::uint64_t clause_checks = 0;
            std::uint64_t literal_checks = 0;
            const auto count_literal = [&](const ConflictLiteral& lit, Real tolerance) {
                ++literal_checks;
                return entails(lit, tolerance);
            };
            match = std::ranges::find_if(pool, [&](const ConflictClause& clause) {
                clause_checks += !clause.bound_scope;
                return triggers(clause, count_literal);
            });
            stats.linear_clause_checks += clause_checks;
            stats.linear_literal_checks += literal_checks;
        } else {
            match = std::ranges::find_if(
                pool, [&](const ConflictClause& clause) { return triggers(clause, entails); });
        }
    }
    if (match == pool.end()) {
        return false;
    }

    recordConflictCutoff(static_cast<std::size_t>(match - pool.begin()), deferred);
    return true;
}

const std::vector<MipSolver::ConflictClause>& MipSolver::readableConflictPool(
    const DeferredConflicts* deferred) const {
    return deferred != nullptr && deferred->view ? deferred->view->pool : conflict_pool_;
}

std::span<const Real> MipSolver::readableConflictScores(const DeferredConflicts* deferred) const {
    return deferred != nullptr && deferred->view ? deferred->view->scores : conflict_scores_;
}

MipSolver::ConflictClause* MipSolver::findConflictClause(std::uint64_t id) {
    const auto it = std::ranges::lower_bound(conflict_pool_, id, {}, &ConflictClause::id);
    return it != conflict_pool_.end() && it->id == id ? &*it : nullptr;
}

void MipSolver::recordConflictCutoff(std::size_t index, DeferredConflicts* deferred) {
    const ConflictClause& clause = readableConflictPool(deferred)[index];
    MipConflictStats& stats = deferred != nullptr ? deferred->stats : conflict_stats_;
    ++stats.reused;
    stats.ray_reused += clause.ray_shortened;
    ++stats.pruned;
    if (deferred != nullptr) {
        deferred->rapid_tree_cutoffs += clause.rapid_learning;
        deferred->cutoffs.push_back(clause.id);
        return;
    }
    rapid_learning_stats_.tree_conflict_cutoffs += clause.rapid_learning;
    refreshCutoffClause(conflict_pool_[index]);
}

void MipSolver::refreshCutoffClause(ConflictClause& clause) {
    clause.age = 0;
    ++clause.hits;
    for (const auto& lit : clause.literals) {
        if (lit.variable >= 0 && lit.variable < static_cast<Index>(conflict_scores_.size())) {
            conflict_scores_[lit.variable] += 0.25;
        }
    }
}

namespace {

/// splitmix64's finalizer over a bound endpoint. A sum of these does not
/// depend on the order in which the clauses were scanned.
std::uint64_t endpointFingerprint(const BoundEndpoint& endpoint) {
    const auto mix = [](std::uint64_t x) {
        x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
        x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
        return x ^ (x >> 31);
    };
    const auto side = 2 * static_cast<std::uint64_t>(endpoint.col) + (endpoint.is_upper ? 1 : 0);
    // Adding 0.0 turns -0.0 into 0.0.
    return mix(mix(side + 0x9e3779b97f4a7c15ULL) +
               std::bit_cast<std::uint64_t>(endpoint.value + 0.0));
}

}  // namespace

bool MipSolver::propagateBoundConflicts(DualSimplexSolver& lp, Real cutoff,
                                        std::vector<Real>& lower, std::vector<Real>& upper,
                                        std::vector<Index>& touched, std::uint64_t& clause_bounds,
                                        DeferredConflicts* deferred,
                                        ClauseBoundTrail* clause_trail) {
    // A single scan at node entry. Interleaving clauses and the other
    // propagators on subsequent bound changes belongs to #119.
    MipConflictStats& stats = deferred != nullptr ? deferred->stats : conflict_stats_;
    const auto& pool = readableConflictPool(deferred);
    for (std::size_t index = 0; index < pool.size(); ++index) {
        const ConflictClause& clause = pool[index];
        if (!clause.bound_scope) {
            continue;
        }
        const auto inference = evaluateBoundConflict(clause.literals, *clause.bound_scope, lower,
                                                     upper, problem_.col_type, cutoff);
        if (!inference) {
            continue;
        }
        if (inference->tightening) {
            const auto [col, is_upper, value] = *inference->tightening;
            const Real lb = is_upper ? lower[col] : value;
            const Real ub = is_upper ? value : upper[col];
            if (lb <= ub) {
                // A unit inference keeps the clause useful in the pool.
                // Branch scores are updated on learning and cutoff.
                ++stats.bound_conflict_tightenings;
                stats.ray_tightenings += clause.ray_shortened;
                if (deferred != nullptr) {
                    deferred->rapid_tree_tightenings += clause.rapid_learning;
                    deferred->tightenings.push_back(clause.id);
                } else {
                    conflict_pool_[index].age = 0;
                    ++conflict_pool_[index].hits;
                    rapid_learning_stats_.tree_conflict_tightenings += clause.rapid_learning;
                }
                if (clause_trail != nullptr) {
                    clause_trail->record(*inference, is_upper ? upper[col] : lower[col]);
                }
                lower[col] = lb;
                upper[col] = ub;
                lp.setColBounds(col, lb, ub);
                clause_bounds += endpointFingerprint(*inference->tightening);
                touched.push_back(col);
                continue;
            }
        }
        recordConflictCutoff(index, deferred);
        ++stats.bound_conflict_cutoffs;
        return false;
    }
    return true;
}

void MipSolver::commitDeferredConflicts(DeferredConflicts& deferred) {
    // The serial node ages the pool on entry, before it reuses or learns; an
    // opportunistic buffer holds several nodes and ages it once per node.
    // A clause the buffer reused must survive that ageing, as it survives
    // the serial node's, so it is made fresh first and refreshed after.
    for (const auto* ids : {&deferred.tightenings, &deferred.cutoffs}) {
        for (const std::uint64_t id : *ids) {
            if (auto* clause = findConflictClause(id)) {
                clause->age = 0;
            }
        }
    }
    ageConflictPool(std::max<Int>(1, deferred.nodes));
    for (const std::uint64_t id : deferred.tightenings) {
        // An earlier task's commit may have aged the clause out.
        if (auto* clause = findConflictClause(id)) {
            clause->age = 0;
            ++clause->hits;
        }
    }
    for (const std::uint64_t id : deferred.cutoffs) {
        if (auto* clause = findConflictClause(id)) {
            refreshCutoffClause(*clause);
        }
    }
    for (auto& [clause, source] : deferred.learned) {
        publishConflict(std::move(clause), source);
    }
    const MipConflictStats& delta = deferred.stats;
    auto& s = conflict_stats_;
    s.reused += delta.reused;
    s.pruned += delta.pruned;
    s.minimized_literals += delta.minimized_literals;
    s.branch_score_overrides += delta.branch_score_overrides;
    s.ray_qualified += delta.ray_qualified;
    s.ray_shortened += delta.ray_shortened;
    s.ray_literals_dropped += delta.ray_literals_dropped;
    s.ray_reused += delta.ray_reused;
    s.ray_scoped += delta.ray_scoped;
    s.ray_resolved += delta.ray_resolved;
    s.ray_after_fixing += delta.ray_after_fixing;
    s.ray_after_fixing_qualified += delta.ray_after_fixing_qualified;
    s.ray_explained += delta.ray_explained;
    s.rc_bounds_deferred += delta.rc_bounds_deferred;
    s.rc_bounds_explained += delta.rc_bounds_explained;
    s.rc_bounds_unexplained += delta.rc_bounds_unexplained;
    s.bound_conflict_fallbacks += delta.bound_conflict_fallbacks;
    s.ray_path_literals += delta.ray_path_literals;
    s.ray_tightenings += delta.ray_tightenings;
    s.watch_candidates += delta.watch_candidates;
    s.watch_body_scans += delta.watch_body_scans;
    s.watch_literal_checks += delta.watch_literal_checks;
    s.bound_conflicts_learned += delta.bound_conflicts_learned;
    s.bound_conflict_literals += delta.bound_conflict_literals;
    s.bound_conflict_path_literals += delta.bound_conflict_path_literals;
    s.bound_conflict_subsumed += delta.bound_conflict_subsumed;
    s.bound_conflict_tightenings += delta.bound_conflict_tightenings;
    s.bound_conflict_cutoffs += delta.bound_conflict_cutoffs;
    s.lp_cutoff_proofs_learned += delta.lp_cutoff_proofs_learned;
    s.lp_combined_proofs_learned += delta.lp_combined_proofs_learned;
    for (auto [total, part] : {std::pair{&s.lp_bound_proofs, &delta.lp_bound_proofs},
                               std::pair{&s.lp_ray_proofs, &delta.lp_ray_proofs}}) {
        total->tried += part->tried;
        total->skipped += part->skipped;
        total->work += part->work;
    }
    s.lp_proof_node_lp_work += delta.lp_proof_node_lp_work;
    s.linear_clause_checks += delta.linear_clause_checks;
    s.linear_literal_checks += delta.linear_literal_checks;
    s.clause_pseudocost_updates += delta.clause_pseudocost_updates;
    // publishConflict and ageConflictPool count learned, its sources and
    // purged here; reconvergence cuts are serial-only and never deferred.
    assert(delta.learned == 0 && delta.learned_literals == 0 && delta.purged == 0 &&
           delta.lp_infeasible_conflicts == 0 && delta.bound_infeasible_conflicts == 0 &&
           delta.reconvergence_cuts_added == 0);
    rapid_learning_stats_.tree_conflict_cutoffs += deferred.rapid_tree_cutoffs;
    rapid_learning_stats_.tree_conflict_tightenings += deferred.rapid_tree_tightenings;
    deferred = {};
}

void MipSolver::commitOpportunisticConflicts(DeferredConflicts& deferred) {
    // Scores decay and grow on every commit; republishing them alone every
    // few commits keeps a worker's branching close to the pool's without a
    // copy per node.
    // A purge alone does not republish: a reader may keep an evicted clause,
    // which stays valid, and its refresh by id is skipped at commit.
    constexpr Int kScoreRefreshCommits = 16;
    std::lock_guard<std::mutex> lock(conflict_mutex_);
    const std::uint64_t last_id = last_conflict_id_;
    commitDeferredConflicts(deferred);
    if (last_conflict_id_ != last_id ||
        ++conflict_commits_since_snapshot_ >= kScoreRefreshCommits) {
        publishConflictSnapshot();
    }
}

void MipSolver::publishConflictSnapshot() {
    conflict_snapshot_ = std::make_shared<const ConflictSnapshot>(
        ConflictSnapshot{.pool = conflict_pool_,
                         .scores = conflict_scores_,
                         .lp_bound_proofs = conflict_stats_.lp_bound_proofs,
                         .lp_ray_proofs = conflict_stats_.lp_ray_proofs,
                         .lp_proof_node_lp_work = conflict_stats_.lp_proof_node_lp_work});
    conflict_commits_since_snapshot_ = 0;
}

std::shared_ptr<const MipSolver::ConflictSnapshot> MipSolver::currentConflictSnapshot() {
    std::lock_guard<std::mutex> lock(conflict_mutex_);
    return conflict_snapshot_;
}

Index MipSolver::selectConflictAwareBranchVariable(std::span<const Real> scores,
                                                   std::span<const Real> primals,
                                                   std::span<const Real> current_lower,
                                                   std::span<const Real> current_upper,
                                                   Index default_var,
                                                   BranchSelectionTrace* trace) const {
    if (default_var < 0 || default_var >= static_cast<Index>(scores.size())) {
        return default_var;
    }

    const Real default_score = scores[default_var];
    Index best_var = default_var;
    Real best_score = default_score;
    Real competing_score = -kInf;

    for (Index j = 0; j < problem_.num_cols; ++j) {
        if (problem_.col_type[j] == VarType::Continuous) {
            continue;
        }
        if (j >= static_cast<Index>(primals.size())) {
            continue;
        }
        if (j >= static_cast<Index>(current_lower.size()) ||
            j >= static_cast<Index>(current_upper.size())) {
            continue;
        }
        if (current_lower[j] >= current_upper[j] - 1e-9) {
            continue;
        }
        if (isIntegral(primals[j], kIntTol)) {
            continue;
        }
        Real score = (j < static_cast<Index>(scores.size())) ? scores[j] : 0.0;
        // Boost score for variables with rich implication structure.
        if (implication_graph_.numImplications() > 0) {
            const Int imp_score = implication_graph_.implicationScore(j);
            score += 0.01 * static_cast<Real>(imp_score);
        }
        if (score > best_score + 1e-12 || (std::abs(score - best_score) <= 1e-12 && j < best_var)) {
            if (trace != nullptr && j != best_var) {
                competing_score = std::max(competing_score, best_score);
            }
            best_var = j;
            best_score = score;
        } else if (trace != nullptr && j != best_var) {
            competing_score = std::max(competing_score, score);
        }
    }

    if (best_var != default_var && best_score > default_score + 0.25) {
        if (trace != nullptr) {
            *trace = {
                BranchDecisionReason::ConflictOverride, default_var,
                std::isfinite(best_score) ? std::optional{best_score} : std::nullopt,
                std::isfinite(competing_score) ? std::optional{competing_score} : std::nullopt};
        }
        return best_var;
    }
    return default_var;
}

bool MipSolver::wantSerialBranchScores() const {
    return serial_branch_observer_ && num_threads_ <= 1 &&
           serial_branch_events_delivered_ < serial_branch_max_events_;
}

void MipSolver::emitSerialBranch(Int depth, Index column, const BranchSelectionTrace& trace,
                                 std::span<const Index> original_columns) {
    if (!serial_branch_observer_ || num_threads_ > 1) {
        return;
    }
    if (serial_branch_events_delivered_ >= serial_branch_max_events_) {
        ++serial_branch_events_omitted_;
        return;
    }
    const auto original = [&](Index working) -> std::optional<Index> {
        if (working < 0) {
            return std::nullopt;
        }
        if (!original_columns.empty()) {
            if (std::cmp_greater_equal(working, original_columns.size())) {
                return std::nullopt;
            }
            working = original_columns[working];
        }
        return working >= 0 && working < loaded_input_columns_ ? std::optional{working}
                                                               : std::nullopt;
    };
    ++serial_branch_events_delivered_;
    serial_branch_observer_({depth, original(column), trace.reason,
                             original(trace.previous_variable), trace.winning_score,
                             trace.winning_score ? trace.competing_score : std::nullopt});
}

bool MipSolver::isFeasibleMip(const std::vector<Real>& primals) const {
    for (Index j = 0; j < problem_.num_cols; ++j) {
        if (problem_.col_type[j] == VarType::Continuous) {
            continue;
        }
        if (!isIntegral(primals[j], kIntTol)) {
            return false;
        }
    }
    return true;
}

bool MipSolver::isAcceptableIncumbent(std::span<const Real> x) const {
    return pointHoldsModel(problem_, x);
}

// The node LP holds rows and bounds to 1e-7 in its scaled space, which on a
// row of large coefficients or a column of tiny ones is looser than the
// gate's 1e-6 in model units. Fixing the integers at their values and
// solving what is left from scratch takes another path to the same optimum
// and usually lands inside the gate. The cap keeps a model that fails this
// at many nodes from spending its time limit here.
std::optional<HeuristicSolution> MipSolver::integralNodeIncumbent(std::span<const Real> x,
                                                                  Real node_obj, double& work_units,
                                                                  Deadline deadline,
                                                                  Status* completion_status,
                                                                  Int* lp_iterations) const {
    return completeIncumbent(problem_, x, node_obj, work_units, deadline, completion_status,
                             lp_iterations);
}

std::optional<HeuristicSolution> MipSolver::repairPostsolvedPoint(std::span<const Real> x, Real obj,
                                                                  Deadline deadline,
                                                                  double& work_units,
                                                                  Int& lp_iterations,
                                                                  Status& completion_status) const {
    const bool is_mip = problem_.hasIntegers() || problem_.hasNativeSos();
    return integralNodeIncumbent(x, obj, work_units, is_mip ? Deadline{} : deadline,
                                 &completion_status, &lp_iterations);
}

std::optional<HeuristicSolution> MipSolver::completeIncumbent(
    const LpProblem& model, std::span<const Real> x, Real node_obj, double& work_units,
    Deadline deadline, Status* completion_status, Int* lp_iterations) const {
    if (completion_status != nullptr) {
        *completion_status = Status::Optimal;
    }
    const auto acceptable = [&model](std::span<const Real> point) {
        return pointHoldsModel(model, point);
    };
    if (acceptable(x)) {
        return HeuristicSolution{{x.begin(), x.end()}, node_obj};
    }
    if (static_cast<Index>(x.size()) != model.num_cols) {
        return std::nullopt;
    }
    if (deadline.passed()) {
        if (completion_status != nullptr) {
            *completion_status = Status::TimeLimit;
        }
        return std::nullopt;
    }
    LpProblem fixed = model;
    std::vector<Real> point(x.begin(), x.end());
    bool any_continuous = false;
    for (Index j = 0; j < model.num_cols; ++j) {
        if (!heuristic_detail::isIntegerVar(model.col_type[j])) {
            any_continuous = true;
            continue;
        }
        point[j] = std::round(x[j]);
        fixed.col_lower[j] = point[j];
        fixed.col_upper[j] = point[j];
    }
    const auto constrainSupport = [&](const auto& sets, std::size_t max_span) {
        for (const auto& members : sets) {
            const auto [first, last] = sos2Support(model, members, point);
            if (last - first > max_span) {
                return false;
            }
            for (std::size_t p = 0; p < members.size(); ++p) {
                if (p < first || p > last) {
                    fixed.col_lower[members[p]] = fixed.col_upper[members[p]] = 0.0;
                }
            }
        }
        return true;
    };
    if (!constrainSupport(model.native_sos2, 1) || !constrainSupport(model.native_sos1, 0)) {
        return std::nullopt;
    }
    if (any_continuous) {
        DualSimplexSolver completion;
        setLpPricingOptions(completion, lpOptions(), dual_retain_dse_weights_);
        completion.setVerbose(false);
        setLpDeadline(completion, deadline);
        completion.setIterationLimit(std::max<Int>(1000, 2 * (model.num_rows + model.num_cols)));
        completion.load(fixed);
        const auto result = completion.solve();
        work_units += result.work_units;
        if (lp_iterations != nullptr) {
            *lp_iterations += result.iterations;
        }
        if (completion_status != nullptr) {
            *completion_status = result.status;
        }
        if (result.status != Status::Optimal) {
            return std::nullopt;
        }
        auto values = completion.getPrimalValues();
        normalizeSosFixedZeros(fixed, fixed.col_lower, fixed.col_upper, values);
        for (Index j = 0; j < model.num_cols; ++j) {
            if (!heuristic_detail::isIntegerVar(model.col_type[j])) {
                point[j] = values[j];
            }
        }
    }
    if (!acceptable(point)) {
        return std::nullopt;
    }
    const Real obj = heuristic_detail::computeObjective(model, point);
    return HeuristicSolution{std::move(point), obj};
}

bool MipSolver::isFeasibleLp(const std::vector<Real>& primals) const {
    if (static_cast<Index>(primals.size()) != problem_.num_cols) {
        return false;
    }
    const Real tol = 1e-6;
    for (Index j = 0; j < problem_.num_cols; ++j) {
        if (std::isfinite(problem_.col_lower[j]) && primals[j] < problem_.col_lower[j] - tol) {
            return false;
        }
        if (std::isfinite(problem_.col_upper[j]) && primals[j] > problem_.col_upper[j] + tol) {
            return false;
        }
    }

    if (problem_.num_rows == 0) {
        return true;
    }
    std::vector<Real> activity(static_cast<size_t>(problem_.num_rows), 0.0);
    problem_.matrix.multiply(primals, activity);
    for (Index i = 0; i < problem_.num_rows; ++i) {
        if (std::isfinite(problem_.row_lower[i]) && activity[i] < problem_.row_lower[i] - tol) {
            return false;
        }
        if (std::isfinite(problem_.row_upper[i]) && activity[i] > problem_.row_upper[i] + tol) {
            return false;
        }
    }
    return true;
}

Real MipSolver::computeGap(Real incumbent, Real best_bound) const {
    if (std::abs(incumbent) < 1e-10) {
        return std::abs(incumbent - best_bound);
    }
    return std::abs(incumbent - best_bound) / std::max(1.0, std::abs(incumbent));
}

void MipSolver::logProgress(Int nodes, Int open, Int lp_iters, Real incumbent, Real best_bound,
                            double elapsed, bool new_incumbent, Int int_inf) const {
    if (!verbose_) {
        return;
    }
    best_bound = reportedBound(best_bound, incumbent);

    const char* prefix = new_incumbent ? " *" : "  ";
    Int lpit_per_node = (nodes > 0) ? lp_iters / nodes : 0;

    char int_inf_buf[16];
    if (int_inf >= 0) {
        std::snprintf(int_inf_buf, sizeof(int_inf_buf), "%6d", int_inf);
    } else {
        std::snprintf(int_inf_buf, sizeof(int_inf_buf), "%6s", "-");
    }

    if (incumbent < kInf) {
        Real gap = computeGap(incumbent, best_bound) * 100.0;
        log_.log("%s%8d  %8d  %6d  %s  %14.6e  %14.6e  %7.2f%%  %5.1fs\n", prefix, nodes, open,
                 lpit_per_node, int_inf_buf, log_obj_sign_ * best_bound, log_obj_sign_ * incumbent,
                 gap, elapsed);
    } else {
        log_.log("%s%8d  %8d  %6d  %s  %14.6e  %14s  %7s  %5.1fs\n", prefix, nodes, open,
                 lpit_per_node, int_inf_buf, log_obj_sign_ * best_bound, "-", "-", elapsed);
    }
}

void MipSolver::logIncumbent(Real objective, const char* source) {
    if (!log_incumbents_ || !verbose_ || !(objective < logged_incumbent_)) {
        return;
    }
    logged_incumbent_ = objective;
    const std::chrono::duration<double> since = SolveClock::now() - incumbent_log_start_;
    log_.log("Incumbent: %.10e at %.3fs (%s)\n", log_obj_sign_ * objective, since.count(), source);
}

void MipSolver::withdrawIncumbentLog() {
    if (log_incumbents_ && verbose_ && logged_incumbent_ < kInf) {
        log_.log("Incumbents withdrawn: their points fail the loaded model\n");
    }
    logged_incumbent_ = kInf;
}

bool MipSolver::enforceSymmetryBounds(std::vector<Real>& lower, std::vector<Real>& upper,
                                      std::vector<Index>* tightened_vars,
                                      double* work_units) const {
    if (!legacySymmetryActive() || problem_.hasNativeSos()) {
        return true;
    }
    const auto& fixes = symmetry_manager_.orbitalFixes();
    if (fixes.empty()) {
        return true;
    }

    if (work_units != nullptr) {
        *work_units += static_cast<double>(fixes.size()) * kSymmetryWorkUnit;
    }

    std::vector<unsigned char> seen;
    if (tightened_vars != nullptr) {
        seen.assign(lower.size(), 0);
        tightened_vars->clear();
    }

    bool changed = true;
    const Index cols = static_cast<Index>(lower.size());
    while (changed) {
        changed = false;
        for (const auto& fix : fixes) {
            if (fix.canonical < 0 || fix.canonical >= cols || fix.variable < 0 ||
                fix.variable >= cols) {
                continue;
            }
            // A crossing within the propagator's tolerance is no conflict
            // (#236): clamp it rather than prune at 1e-12.
            const Real new_canon_lower =
                std::min(std::max(lower[fix.canonical], lower[fix.variable]), upper[fix.canonical]);
            if (lower[fix.variable] > upper[fix.canonical] + DomainPropagator::kTol) {
                return false;
            }
            if (new_canon_lower > lower[fix.canonical]) {
                lower[fix.canonical] = new_canon_lower;
                changed = true;
                if (tightened_vars != nullptr && !seen[static_cast<std::size_t>(fix.canonical)]) {
                    tightened_vars->push_back(fix.canonical);
                    seen[static_cast<std::size_t>(fix.canonical)] = 1;
                }
            }
            const Real new_var_upper =
                std::max(std::min(upper[fix.variable], upper[fix.canonical]), lower[fix.variable]);
            if (new_var_upper < upper[fix.variable]) {
                upper[fix.variable] = new_var_upper;
                changed = true;
                if (tightened_vars != nullptr && !seen[static_cast<std::size_t>(fix.variable)]) {
                    tightened_vars->push_back(fix.variable);
                    seen[static_cast<std::size_t>(fix.variable)] = 1;
                }
            }
        }
        if (work_units != nullptr && changed) {
            *work_units += static_cast<double>(fixes.size()) * kSymmetryWorkUnit;
        }
    }
    return true;
}

// A node LP that ends on Error, a limit, or Unbounded (the root LP was
// bounded, so a node's cannot be) proves nothing about the node. A warm
// start may have led it there, so it gets one cold start, which takes
// another path, before the caller gives the node up (#283). One the tree's
// deadline stopped has no time left for that (#351).
LpResult MipSolver::resolveNodeLpWithoutVerdict(DualSimplexSolver& lp, const LpResult& first,
                                                Int& node_iters_out, double& node_work_out) {
    if (first.status == Status::Optimal || first.status == Status::Infeasible ||
        first.status == Status::ObjectiveCutoff || first.status == Status::TimeLimit) {
        return first;
    }
    lp.clearBasis();
    LpResult cold = lp.solve();
    node_iters_out += cold.iterations;
    node_work_out += cold.work_units;
    const bool recovered = cold.status == Status::Optimal || cold.status == Status::Infeasible ||
                           cold.status == Status::ObjectiveCutoff;
    std::lock_guard<std::mutex> lock(no_verdict_mutex_);
    ++lp_stats_.node_lp_no_verdict;
    if (recovered) {
        ++lp_stats_.node_lp_no_verdict_recovered;
    }
    return cold;
}

LpResult MipSolver::separateSlackCuts(DualSimplexSolver& lp, NodeScratch& scratch,
                                      LpResult node_result, Real incumbent,
                                      std::span<const Real> lower, std::span<const Real> upper,
                                      MipCutStats& stats, Int& iterations, double& work) {
    auto& pool = *scratch.slack_cuts;
    const auto makesCuts = [&] {
        return scratch.node_cuts != nullptr && !scratch.node_cuts->atRowLimit() &&
               scratch.node_cuts->withinWorkBudget();
    };
    while (node_result.status == Status::Optimal && (!pool.empty() || makesCuts()) &&
           !(incumbent < kInf && node_result.objective >= pruneBound(incumbent))) {
        const auto primals = lp.getPrimalValues();
        if (isFeasibleMip(primals)) {
            break;
        }
        if (makesCuts()) {
            ++stats.node_cut_calls;
            for (const auto& cut : scratch.node_cuts->separate(lp, primals, work)) {
                if (pool.addNodeCut(cut)) {
                    ++stats.node_cuts_pooled;
                    if (node_cut_observer_) {
                        node_cut_observer_(cut);
                    }
                }
            }
        }
        const auto cuts = pool.separate(primals, lower, upper);
        if (cuts.empty()) {
            break;
        }
        auto& starts = scratch.row_starts;
        auto& col_indices = scratch.row_col_indices;
        auto& values = scratch.row_values;
        auto& row_lower = scratch.row_lower;
        auto& row_upper = scratch.row_upper;
        starts.clear();
        col_indices.clear();
        values.clear();
        row_lower.clear();
        row_upper.clear();
        for (const auto& cut : cuts) {
            starts.push_back(static_cast<Index>(col_indices.size()));
            col_indices.insert(col_indices.end(), cut->indices.begin(), cut->indices.end());
            values.insert(values.end(), cut->values.begin(), cut->values.end());
            row_lower.push_back(cut->lower);
            row_upper.push_back(cut->upper);
            if (scratch.conflict_global_rows != nullptr) {
                appendCertificateRow(*scratch.conflict_global_rows, cut->indices, cut->values,
                                     cut->lower, cut->upper);
            }
        }
        const Index keep_rows = lp.numRows();
        const auto basis = lp.getBasis();
        const Real before = node_result.objective;
        lp.addRows(starts, col_indices, values, row_lower, row_upper);
        node_result = lp.solve();
        iterations += node_result.iterations;
        work += node_result.work_units;
        node_result = resolveNodeLpWithoutVerdict(lp, node_result, iterations, work);
        if (node_result.status != Status::Optimal && node_result.status != Status::Infeasible) {
            // Without them the node had an optimum. They stay out for good.
            node_result =
                backOutRootCutRound(lp, keep_rows, basis, scratch.conflict_global_rows, {});
            iterations += node_result.iterations;
            work += node_result.work_units;
            break;
        }
        const Int new_cuts = pool.numNodeCutsTaken();
        stats.tree_cuts_put_back += static_cast<Int>(cuts.size()) - new_cuts - pool.numTakenAgain();
        stats.node_cuts_added += new_cuts;
        stats.tree_rows_violated_again += pool.numTakenAgain();
        if (new_cuts > 0) {
            scratch.node_cuts->countRows(new_cuts);
            if (scratch.node_cuts->atRowLimit()) {
                stats.node_cut_row_limit_reached = true;
                pool.dropNodeCuts();
            }
        }
        if (scratch.tree_rows != nullptr) {
            scratch.tree_rows->append(cuts);
        }
        // HiGHS goes on while the gain over the root bound grows by over 1%.
        if (node_result.objective - scratch.root_bound <=
            1.01 * std::max(before - scratch.root_bound, 1e-6)) {
            break;
        }
    }
    return node_result;
}

void MipSolver::recordNodeDroppedWithoutVerdict(const BnbNode& node, Real objective, Status status,
                                                NodeScratch& scratch) {
    // A worker's LP may lack rows behind the inherited bound, which a gap test
    // counted and which holds for the subtree, as for published children (#827).
    const Real bound = std::max(objective, node.lp_bound);
    scratch.dropped_bound = std::min(scratch.dropped_bound, bound);
    std::lock_guard<std::mutex> lock(no_verdict_mutex_);
    if (status == Status::TimeLimit) {
        ++lp_stats_.nodes_dropped_time_limit;
    } else {
        ++lp_stats_.nodes_dropped_no_verdict;
    }
    lp_stats_.dropped_node_bound = std::min(lp_stats_.dropped_node_bound, bound);
}

bool MipSolver::processNode(DualSimplexSolver& lp, BnbNode& node, Real incumbent_snapshot,
                            std::vector<BnbNode>& children_out, Real& node_obj_out,
                            std::vector<Real>& node_primals_out, Int& node_iters_out,
                            double& node_work_out, std::vector<Real>& current_lower,
                            std::vector<Real>& current_upper, std::vector<Index>& touched_vars,
                            NodeScratch& node_scratch, NodeWorkStats& node_stats, Int& int_inf_out,
                            Int strong_branch_budget_override,
                            DeferredBranching* deferred_branching,
                            const DeferredTreePresolve* deferred_tree_presolve,
                            DeferredConflicts* deferred_conflicts) {
    // Each round adds a bound strictly inside an integer column's domain. A
    // wide domain can take as many rounds as it has values, an unbounded one
    // has no end, and no node limit counts them. A node past this many
    // branches as usual.
    constexpr Int kMaxTightenings = 100;
    Int tightenings = 0;
    std::optional<BnbNode> tightened;
    const auto round = [&](bool first) {
        return processNodeRound(
            lp, node, incumbent_snapshot, children_out, node_obj_out, node_primals_out,
            node_iters_out, node_work_out, current_lower, current_upper, touched_vars, node_scratch,
            node_stats, int_inf_out, strong_branch_budget_override, deferred_branching,
            deferred_tree_presolve, deferred_conflicts, first,
            tighten_refuted_sides_ && tightenings < kMaxTightenings ? &tightened : nullptr);
    };
    bool branched = round(true);
    while (tightened) {
        ++tightenings;
        node = std::move(*tightened);
        tightened.reset();
        const Int iterations = node_iters_out;
        const double work = node_work_out;
        // A caller takes the point of a node without children for an
        // incumbent, and a pruned round must not leave it the last one's.
        node_primals_out.clear();
        node_obj_out = 0.0;
        branched = round(false);
        node_iters_out += iterations;
        node_work_out += work;
    }
    return branched;
}

bool MipSolver::processNodeRound(
    DualSimplexSolver& lp, BnbNode& node, Real incumbent_snapshot,
    std::vector<BnbNode>& children_out, Real& node_obj_out, std::vector<Real>& node_primals_out,
    Int& node_iters_out, double& node_work_out, std::vector<Real>& current_lower,
    std::vector<Real>& current_upper, std::vector<Index>& touched_vars, NodeScratch& node_scratch,
    NodeWorkStats& node_stats, Int& int_inf_out, Int strong_branch_budget_override,
    DeferredBranching* deferred_branching, const DeferredTreePresolve* deferred_tree_presolve,
    DeferredConflicts* deferred_conflicts, bool first_round, std::optional<BnbNode>* tightened) {
    children_out.clear();
    const bool stable_branching = deferred_branching != nullptr && deterministic_batch_branching_;
    const bool use_reconvergence_cuts = node_scratch.reconvergence_model != nullptr;
    node_iters_out = 0;
    node_work_out = 0.0;
    int_inf_out = -1;
    node_stats.nodes_solved += first_round;
    MipDirectionalInferenceStats* inference = nullptr;
    MipDirectionalInferenceStats* live_sample = nullptr;
    const auto history = node_scratch.branch_inference_history;
    const auto mapping = node_scratch.branch_history_col_mapping;
    if (node.branch.variable >= 0 &&
        (node_scratch.branch_inference != nullptr || !history.empty())) {
        const Index col = mapping.empty() ? node.branch.variable : mapping[node.branch.variable];
        const auto direction =
            node.branch.is_upper ? &MipBranchInferenceStats::down : &MipBranchInferenceStats::up;
        if (node_scratch.branch_inference != nullptr) {
            inference = &((*node_scratch.branch_inference)[col].*direction);
            ++inference->skipped;
        }
        if (!history.empty()) {
            live_sample = &(history[col].*direction);
        }
    }
    const auto recordOutcome = [&](bool closed, std::optional<Int> inferences) {
        const BranchOutcomeSample sample{node.branch.variable, !node.branch.is_upper, closed,
                                         inferences};
        if (deferred_branching != nullptr) {
            deferred_branching->outcomes.push_back(sample);
        } else {
            std::lock_guard<std::mutex> lock(branching_mutex_);
            branching_rule_.recordOutcome(sample);
        }
    };
    const bool record_outcomes =
        hybridBranchScore() && tree_pseudocosts_enabled_ && node.branch.variable >= 0;
    bool count_inferences = record_outcomes;
    const auto propagateChild = [&](DomainPropagator& dp, bool pre_lp = false) {
        auto& input = node_scratch.propagation_input_bounds;
        const bool measure = inference != nullptr || live_sample != nullptr;
        if (measure) {
            input.resize(problem_.num_cols);
            for (Index j = 0; j < problem_.num_cols; ++j) {
                input[j] = {dp.getLower(j), dp.getUpper(j)};
            }
        }
        const auto changes_before = dp.numChanges();
        const bool feasible = pre_lp ? dp.propagate(problem_.num_rows) : propagateNode(dp);
        if (count_inferences) {
            recordOutcome(false, static_cast<Int>(dp.numChanges() - changes_before));
            count_inferences = false;
        }
        if (inference != nullptr) {
            --inference->skipped;
            inference->cutoffs += !feasible;
        }
        if (measure && feasible) {
            uint64_t tightened = 0;
            for (Index j = 0; j < problem_.num_cols; ++j) {
                if (j != node.branch.variable &&
                    (dp.getLower(j) > input[j].first || dp.getUpper(j) < input[j].second)) {
                    ++tightened;
                }
            }
            for (auto* sample : {inference, live_sample}) {
                if (sample != nullptr) {
                    ++sample->samples;
                    sample->tightened_columns += tightened;
                }
            }
        }
        // Only the first pass at this child is measured.
        inference = live_sample = nullptr;
        return feasible;
    };
    // A batch task's conflict work goes through its deferred buffer (#787).
    const bool use_conflicts =
        conflicts_enabled_ && (num_threads_ <= 1 || deferred_conflicts != nullptr);
    // The propagation behind these only prunes and explains, unless the node
    // keeps the bounds it finds (setPreLpPropagationBoundsEnabled).
    const bool use_bound_conflicts = use_conflicts && boundConflictLearningActive();
    const LpProblem* proof_rows = node_scratch.conflict_proof_rows;
    const bool use_lp_proofs = use_conflicts && lpConflictProofsActive() && proof_rows != nullptr;
    // The work of the round, which the LP proofs' budget is a share of.
    struct ProofBudgetWork {
        double* total = nullptr;
        const double& node_work;
        double start = node_work;
        ~ProofBudgetWork() {
            if (total != nullptr) {
                *total += node_work - start;
            }
        }
    } proof_budget_work{.total = use_lp_proofs
                                     ? &(deferred_conflicts != nullptr ? deferred_conflicts->stats
                                                                       : conflict_stats_)
                                            .lp_proof_node_lp_work
                                     : nullptr,
                        .node_work = node_work_out};
    const Real conflict_cutoff = objectivePropagationCutoff(incumbent_snapshot);
    // What the path alone proves may also rest on bounds inherited from an
    // ancestor, which hold under the cutoff of their time.
    const Real fallback_cutoff = node.inherited_bounds
                                     ? std::min(conflict_cutoff, node.inherited_bounds->cutoff)
                                     : conflict_cutoff;
    std::optional<BoundReasonScope> fallback_scope;
    const bool record_reasons =
        bound_reasons_enabled_ || use_bound_conflicts || use_reconvergence_cuts;
    // The propagators that run after the node LP also record the reasons that a
    // conflict resting on a reduced-cost fixing is resolved through (#828).
    const bool explain_bounds = use_conflicts && proof_rows != nullptr &&
                                (conflictRayShorteningActive() || boundConflictLearningActive());
    const bool record_post_lp_reasons = record_reasons || explain_bounds;
    const auto reason_path = record_post_lp_reasons
                                 ? std::span<const BranchDecision>(node.bound_changes)
                                 : std::span<const BranchDecision>{};
    // Give dp the node's bounds that have a reason, before those that have none.
    const auto explainNodeBounds = [&](DomainPropagator& dp) {
        if (dp.boundReasons() == nullptr) {
            return;
        }
        // Bounds that follow from the cutoff at the root hold at every node, so
        // a conflict may use them under that cutoff.
        if (use_bound_conflicts || explain_bounds) {
            objective_cutoff_bounds_.explain(dp, current_lower, current_upper);
        }
        if (!explain_bounds) {
            return;
        }
        for (const auto& [col, bound, is_upper, level] : node.bound_changes) {
            if (level > 0 &&
                (is_upper ? current_upper[col] <= bound : current_lower[col] >= bound)) {
                dp.setBranchBound(col, is_upper, bound, level);
            }
        }
        explainClauseBounds(node_scratch.clause_trail, dp);
    };
    std::vector<Index> temp_local_rows;
    ScopedRowRemoval local_row_guard(lp, temp_local_rows);
    // Give dp the bounds that reduced-cost fixing has just set on these columns.
    // The duals it used explain them if a conflict asks. The LP still has its
    // local rows.
    const auto deferFixings = [&](DomainPropagator& dp, DeferredFixings& deferred_fixings,
                                  std::vector<Real> duals, std::span<const Index> columns) {
        if (!explain_bounds) {
            return;
        }
        const auto& trail = *dp.boundReasons();
        std::vector<BoundEndpoint> fixings;
        for (const Index j : columns) {
            const auto explained = [&](bool is_upper) {
                return trail.reason(trail.explained(j, is_upper)).endpoint.value;
            };
            if (current_lower[j] > explained(false) + 1e-9) {
                fixings.push_back({j, false, current_lower[j]});
            }
            if (current_upper[j] < explained(true) - 1e-9) {
                fixings.push_back({j, true, current_upper[j]});
            }
        }
        (deferred_conflicts != nullptr ? deferred_conflicts->stats : conflict_stats_)
            .rc_bounds_deferred +=
            deferred_fixings.set(std::move(duals), temp_local_rows, conflict_cutoff, fixings);
        for (const auto& [col, is_upper, value] : fixings) {
            // On a continuous column the bound set is a little weaker, to leave
            // room for safe rounding. The node takes that one, as the tighter
            // one would go to dp without a reason and pass that on to all that
            // follows.
            Real& bound = is_upper ? current_upper[col] : current_lower[col];
            const Real set = is_upper ? dp.getUpper(col) : dp.getLower(col);
            if (problem_.col_type[col] == VarType::Continuous &&
                (is_upper ? set > bound : set < bound)) {
                bound = set;
                lp.setColBounds(col, current_lower[col], current_upper[col]);
            }
        }
    };
    // A batch task's pool is aged when its conflicts are committed.
    if (first_round && use_conflicts && deferred_conflicts == nullptr) {
        ageConflictPool();
    }
    const auto learnPathConflict = [&]() {
        learnConflictFromNode(node.bound_changes, false, nullptr, nullptr, {}, fallback_scope,
                              deferred_conflicts);
    };
    const auto learnCheckedLpConflict = [&](Status status) {
        return use_lp_proofs &&
               learnLpConflictProof(node.bound_changes, lp, *proof_rows, temp_local_rows,
                                    conflict_cutoff, status, deferred_conflicts);
    };
    // `reasons` explains the bounds of an LP solved again at the node.
    const auto learnLpInfeasibility = [&](DeferredFixings* reasons = nullptr,
                                          bool after_fixing = false) {
        if (learnCheckedLpConflict(Status::Infeasible)) {
            return;
        }
        if (use_conflicts) {
            learnConflictFromNode(
                node.bound_changes, true, &lp, conflictRayShorteningActive() ? proof_rows : nullptr,
                temp_local_rows, fallback_scope, deferred_conflicts, &node_scratch.clause_trail,
                reasons, conflict_cutoff, after_fixing);
        }
    };
    const auto cutoffNodeLp = [&](Real objective) {
        if (!(incumbent_snapshot < kInf && objective >= pruneBound(incumbent_snapshot))) {
            return false;
        }
        if (objective > conflict_cutoff) {
            learnCheckedLpConflict(Status::Optimal);
        }
        return true;
    };
    // The objective at which the node LP and the probes may stop (#889): where
    // an optimum would be pruned. With LP proofs it is past the cutoff those
    // learn from, as a solve stopped short of it would teach nothing.
    std::optional<Real> lp_cutoff;
    if (lp_objective_cutoff_enabled_ && incumbent_snapshot < kInf) {
        lp_cutoff = pruneBound(incumbent_snapshot);
        if (use_lp_proofs) {
            lp_cutoff =
                std::max(*lp_cutoff,
                         conflict_cutoff + 1e-9 * std::max<Real>(1.0, std::abs(conflict_cutoff)));
        }
    }
    const auto solveNodeLp = [&](bool retry_without_verdict) {
        const ScopedObjectiveCutoff scope(lp, lp_cutoff);
        auto result = lp.solve();
        Int iterations = result.iterations;
        node_work_out += result.work_units;
        if (retry_without_verdict) {
            result = resolveNodeLpWithoutVerdict(lp, result, iterations, node_work_out);
        }
        node_iters_out += iterations;
        node_stats.node_lp_iterations += iterations;
        node_stats.node_lp_cutoffs += result.status == Status::ObjectiveCutoff;
        return result;
    };
    struct RestoreIterationLimit {
        DualSimplexSolver& lp;
        Int limit;
        ~RestoreIterationLimit() { lp.setIterationLimit(limit); }
    } restore_iter_limit{lp, lp.getIterationLimit()};
    if (node_lp_iter_limit_ >= 0) {
        lp.setIterationLimit(node_lp_iter_limit_);
    }

    // Skip if pruned by bound (might have changed since pop).
    if (incumbent_snapshot < kInf && node.lp_bound >= pruneBound(incumbent_snapshot)) {
        return false;
    }

    // Any return from here to the LP closes the node: a cutoff of its branching.
    struct ClosedBeforeLp {
        const decltype(recordOutcome)& record;
        bool armed;
        ~ClosedBeforeLp() {
            if (armed) {
                record(true, std::nullopt);
            }
        }
    } closed_before_lp{recordOutcome, record_outcomes};

    // Restore variables touched by the previous node to root bounds.
    auto t0 = SolveClock::now();
    for (Index j : touched_vars) {
        if (current_lower[j] != problem_.col_lower[j] ||
            current_upper[j] != problem_.col_upper[j]) {
            lp.setColBounds(j, problem_.col_lower[j], problem_.col_upper[j]);
            current_lower[j] = problem_.col_lower[j];
            current_upper[j] = problem_.col_upper[j];
        }
    }
    touched_vars.clear();
    node_scratch.clause_trail.clear();
    const bool node_cliques = node_clique_propagation_ && cliquePropagationActive();
    // A clique's own conflict is resolved through the trail without the LP's rows.
    const bool record_trail = explain_bounds || (node_cliques && use_conflicts);
    if (node_cliques) {
        node_scratch.cliques.reset(clique_table_, problem_.num_cols);
        touched_vars.insert(touched_vars.end(), clique_seeds_.begin(), clique_seeds_.end());
    }
    // Propagate the clique table from the columns touched since the last call.
    // False on a conflict, which it learns from.
    const auto applyCliques = [&]() {
        if (!node_cliques) {
            return true;
        }
        auto& cliques = node_scratch.cliques;
        const bool feasible =
            cliques.propagate(clique_table_, current_lower, current_upper, touched_vars);
        node_work_out += static_cast<double>(cliques.literalsRead()) * 1e-6;
        node_stats.clique_literals_read += static_cast<std::uint64_t>(cliques.literalsRead());
        node_stats.clique_fixings += cliques.fixings().size();
        for (const auto& fixing : cliques.fixings()) {
            const Index j = fixing.bound.variable;
            lp.setColBounds(j, current_lower[j], current_upper[j]);
            if (record_trail) {
                node_scratch.clause_trail.record(clique_table_, fixing);
            }
        }
        if (feasible) {
            return true;
        }
        ++node_stats.clique_cutoffs;
        if (use_conflicts) {
            if (learnCliqueConflict(node.bound_changes, cliques.conflict(),
                                    node_scratch.clause_trail, fallback_scope,
                                    deferred_conflicts)) {
                ++node_stats.clique_cutoffs_explained;
            } else {
                learnPathConflict();
            }
        }
        return false;
    };
    std::vector<Index> symmetry_tightened;
    if (!enforceSymmetryBounds(current_lower, current_upper, &symmetry_tightened, &node_work_out)) {
        if (use_conflicts) {
            learnPathConflict();
        }
        node_stats.bound_apply_seconds +=
            std::chrono::duration<double>(SolveClock::now() - t0).count();
        return false;
    }
    for (Index j : symmetry_tightened) {
        lp.setColBounds(j, current_lower[j], current_upper[j]);
        touched_vars.push_back(j);
    }

    // Apply this node's bound changes using deterministic reusable scratch maps.
    if (node_scratch.var_epoch.size() != static_cast<std::size_t>(problem_.num_cols)) {
        node_scratch.var_epoch.assign(static_cast<std::size_t>(problem_.num_cols), 0);
        node_scratch.var_pos.assign(static_cast<std::size_t>(problem_.num_cols), -1);
        node_scratch.current_epoch = 1;
    }
    if (node_scratch.current_epoch == std::numeric_limits<Int>::max()) {
        std::fill(node_scratch.var_epoch.begin(), node_scratch.var_epoch.end(), 0);
        node_scratch.current_epoch = 1;
    } else {
        ++node_scratch.current_epoch;
    }
    const Int epoch = node_scratch.current_epoch;

    auto& vars = node_scratch.vars;
    auto& node_lb = node_scratch.node_lb;
    auto& node_ub = node_scratch.node_ub;
    vars.clear();
    node_lb.clear();
    node_ub.clear();
    vars.reserve(node.bound_changes.size());
    node_lb.reserve(node.bound_changes.size());
    node_ub.reserve(node.bound_changes.size());

    for (const auto& bc : node.bound_changes) {
        if (bc.variable < 0 || bc.variable >= problem_.num_cols) {
            continue;
        }
        Index pos = -1;
        if (node_scratch.var_epoch[bc.variable] != epoch) {
            node_scratch.var_epoch[bc.variable] = epoch;
            pos = static_cast<Index>(vars.size());
            node_scratch.var_pos[bc.variable] = pos;
            vars.push_back(bc.variable);
            node_lb.push_back(problem_.col_lower[bc.variable]);
            node_ub.push_back(problem_.col_upper[bc.variable]);
        } else {
            pos = node_scratch.var_pos[bc.variable];
        }
        if (bc.is_upper) {
            node_ub[pos] = std::min(node_ub[pos], bc.bound);
        } else {
            node_lb[pos] = std::max(node_lb[pos], bc.bound);
        }
    }

    for (Index p = 0; p < static_cast<Index>(vars.size()); ++p) {
        Index j = vars[p];
        if (!keepCrossingWithinTolerance(node_lb[p], node_ub[p])) {
            if (use_conflicts) {
                learnPathConflict();
            }
            node_stats.bound_apply_seconds +=
                std::chrono::duration<double>(SolveClock::now() - t0).count();
            return false;
        }
        if (current_lower[j] != node_lb[p] || current_upper[j] != node_ub[p]) {
            lp.setColBounds(j, node_lb[p], node_ub[p]);
            current_lower[j] = node_lb[p];
            current_upper[j] = node_ub[p];
        }
        touched_vars.push_back(j);
    }
    symmetry_tightened.clear();
    if (!enforceSymmetryBounds(current_lower, current_upper, &symmetry_tightened, &node_work_out)) {
        if (use_conflicts) {
            learnPathConflict();
        }
        node_stats.bound_apply_seconds +=
            std::chrono::duration<double>(SolveClock::now() - t0).count();
        return false;
    }
    for (Index j : symmetry_tightened) {
        lp.setColBounds(j, current_lower[j], current_upper[j]);
        touched_vars.push_back(j);
    }

    // Orbital fixing (#1052), from this node's branching decisions alone. Its
    // fixings reach conflict analysis as bounds without a reason, so a
    // conflict falls back to the whole path. That clause holds only in this
    // tree: an in-tree restart keeps its open nodes, and a root restart
    // clears the clause pool and detects again on its own model.
    if (!orbital_fixing_.empty() && !node.bound_changes.empty()) {
        symmetry_tightened.clear();
        const OrbitalFixingPropagator::Result fixed =
            orbital_fixing_.apply(node.bound_changes, current_lower, current_upper,
                                  symmetry_tightened, node_scratch.orbital_fixing);
        node_work_out += static_cast<double>(fixed.work) * kSymmetryWorkUnit;
        for (Index j : symmetry_tightened) {
            lp.setColBounds(j, current_lower[j], current_upper[j]);
            touched_vars.push_back(j);
        }
        if (fixed.fixed > 0) {
            orbital_fixing_nodes_.fetch_add(1, std::memory_order_relaxed);
            orbital_fixing_columns_.fetch_add(fixed.fixed, std::memory_order_relaxed);
        }
        if (!fixed.feasible) {
            orbital_fixing_cutoffs_.fetch_add(1, std::memory_order_relaxed);
            if (use_conflicts) {
                learnPathConflict();
            }
            node_stats.bound_apply_seconds +=
                std::chrono::duration<double>(SolveClock::now() - t0).count();
            return false;
        }
    }

    // Orbitopal fixing (#1053), from this node's branching decisions alone and
    // on the orbitopes alone, whose generators orbital fixing does not use.
    // Its fixings reach conflict analysis as orbital fixing's do.
    if (!orbitopal_fixing_.empty() && !node.bound_changes.empty()) {
        symmetry_tightened.clear();
        const OrbitopalFixingPropagator::Result fixed =
            orbitopal_fixing_.apply(node.bound_changes, current_lower, current_upper,
                                    symmetry_tightened, node_scratch.orbitopal_fixing);
        node_work_out += static_cast<double>(fixed.work) * kSymmetryWorkUnit;
        for (Index j : symmetry_tightened) {
            lp.setColBounds(j, current_lower[j], current_upper[j]);
            touched_vars.push_back(j);
        }
        if (fixed.fixed > 0) {
            orbitopal_fixing_nodes_.fetch_add(1, std::memory_order_relaxed);
            orbitopal_fixing_columns_.fetch_add(fixed.fixed, std::memory_order_relaxed);
        }
        if (!fixed.feasible) {
            orbitopal_fixing_cutoffs_.fetch_add(1, std::memory_order_relaxed);
            if (use_conflicts) {
                learnPathConflict();
            }
            node_stats.bound_apply_seconds +=
                std::chrono::duration<double>(SolveClock::now() - t0).count();
            return false;
        }
    }

    // Carry the root-derived global reduced-cost fixings into this node's bound
    // vectors. This is a replay of recorded bound changes, not a recomputation:
    // no reduced costs are consulted here. Bounds looser than the global record
    // are tightened; a crossing means the node is infeasible.
    if (rc_fixer_.loaded()) {
        auto& rc_global_tightened = node_scratch.rc_tightened;
        rc_global_tightened.clear();
        const bool rc_global_ok =
            rc_fixer_.enforceGlobalFixings(current_lower, current_upper, rc_global_tightened);
        for (Index j : rc_global_tightened) {
            lp.setColBounds(j, current_lower[j], current_upper[j]);
            touched_vars.push_back(j);
        }
        if (!rc_global_ok) {
            if (use_conflicts) {
                learnPathConflict();
            }
            node_stats.bound_apply_seconds +=
                std::chrono::duration<double>(SolveClock::now() - t0).count();
            return false;
        }
    }

    // Objective propagation: the root domain re-propagated against the
    // incumbent cutoff, recomputed here the first time a node sees a lower
    // incumbent and replayed on every node like the global RC fixings.
    if (objective_propagator_.loaded()) {
        if (objective_cutoff_bounds_.refresh(objectivePropagationCutoff(incumbent_snapshot))) {
            obj_prop_repropagations_.fetch_add(1, std::memory_order_relaxed);
        }
        auto& obj_tightened = node_scratch.rc_tightened;
        obj_tightened.clear();
        const bool obj_ok =
            objective_cutoff_bounds_.enforce(current_lower, current_upper, obj_tightened);
        for (Index j : obj_tightened) {
            lp.setColBounds(j, current_lower[j], current_upper[j]);
            touched_vars.push_back(j);
        }
        if (!obj_ok) {
            node_stats.bound_apply_seconds +=
                std::chrono::duration<double>(SolveClock::now() - t0).count();
            return false;
        }
    }

    // Before what the children inherit is told apart, so that they derive again
    // what follows from their path, with its reason.
    if (!applyCliques()) {
        node_stats.bound_apply_seconds +=
            std::chrono::duration<double>(SolveClock::now() - t0).count();
        return false;
    }

    const bool use_root_learning = use_conflicts && root_learning_clauses_active_;
    // A clause from a ray rechecked under the cutoff bounds is scoped (#809).
    const bool use_ray_clauses =
        use_conflicts && conflictRayShorteningActive() && proof_rows != nullptr;
    const bool reads_scoped_clauses =
        use_bound_conflicts || use_lp_proofs || use_ray_clauses || use_root_learning;
    if (inherit_bounds_) {
        // The bounds any node on this path gets, and the inherited ones. Those
        // found beyond them are what the children inherit in addition.
        node_scratch.entry_lower = current_lower;
        node_scratch.entry_upper = current_upper;
    }
    if (node.inherited_bounds) {
        if (reads_scoped_clauses && std::isfinite(fallback_cutoff)) {
            fallback_scope = BoundReasonScope{.cutoff = fallback_cutoff};
        }
        std::int64_t columns = 0;
        node.inherited_bounds->tighten(node_scratch.entry_lower, node_scratch.entry_upper);
        for (Index col = 0; col < problem_.num_cols; ++col) {
            Real lb = node_scratch.entry_lower[col];
            Real ub = node_scratch.entry_upper[col];
            if (lb == current_lower[col] && ub == current_upper[col]) {
                continue;
            }
            if (!keepCrossingWithinTolerance(lb, ub)) {
                if (use_conflicts) {
                    learnPathConflict();
                }
                node_stats.bound_apply_seconds +=
                    std::chrono::duration<double>(SolveClock::now() - t0).count();
                return false;
            }
            lp.setColBounds(col, lb, ub);
            current_lower[col] = lb;
            current_upper[col] = ub;
            touched_vars.push_back(col);
            ++columns;
        }
        // A later round's list is what this same node found in the one before.
        if (first_round) {
            node_stats.inherited_bound_nodes += columns > 0;
            node_stats.inherited_bound_columns += columns;
        }
    }

    // Set once SOS2 fixes a column that the children do not inherit.
    bool sos2_fixed_uninherited = false;
    const auto applySos2Bounds = [&]() {
        if (!sos2_propagation_enabled_ || problem_.native_sos2.empty()) {
            return true;
        }
        auto& tightened = node_scratch.rc_tightened;
        tightened.clear();
        const auto stats = propagateSos2(problem_, current_lower, current_upper, &tightened);
        addSos2PropagationStats(node_stats.sos2_propagation, stats);
        node_work_out += static_cast<double>(stats.member_visits) * 1e-6;
        for (Index j : tightened) {
            lp.setColBounds(j, 0.0, 0.0);
            touched_vars.push_back(j);
            sos2_fixed_uninherited |=
                problem_.col_type[j] != VarType::Integer && problem_.col_type[j] != VarType::Binary;
        }
        if (stats.prunes > 0) {
            // A refresh can be pruned after the first LP populated these.
            node_primals_out.clear();
            int_inf_out = -1;
            return false;
        }
        return true;
    };

    const bool sos2_feasible = applySos2Bounds();
    node_stats.bound_apply_seconds += std::chrono::duration<double>(SolveClock::now() - t0).count();
    if (!sos2_feasible) {
        return false;
    }
    if (use_conflicts && isConflictTriggered(node_scratch, deferred_conflicts)) {
        return false;
    }
    bool bound_conflict_tightened = false;
    bool clause_sos2_tightened = false;
    std::uint64_t clause_bounds = 0;
    if (reads_scoped_clauses) {
        const auto before = touched_vars.size();
        if (!propagateBoundConflicts(lp, conflict_cutoff, current_lower, current_upper,
                                     touched_vars, clause_bounds, deferred_conflicts,
                                     record_trail ? &node_scratch.clause_trail : nullptr)) {
            return false;
        }
        const auto after = touched_vars.size();
        bound_conflict_tightened = after != before;
        if ((use_lp_proofs || use_ray_clauses || use_root_learning) && bound_conflict_tightened &&
            std::isfinite(conflict_cutoff)) {
            // A later path fallback may depend on a cutoff-scoped clause or antecedent.
            fallback_scope = BoundReasonScope{.cutoff = fallback_cutoff};
        }
        if (bound_conflict_tightened && !applySos2Bounds()) {
            return false;
        }
        // SOS2 may add deductions after the clause scan.
        clause_sos2_tightened = touched_vars.size() != after;
    }

    const bool binary_lite = tree_presolve_binary_lite_profile_active_;
    const Int tree_presolve_max_depth =
        binary_lite ? std::min(tree_presolve_max_depth_, kTreePresolveBinaryLiteMaxDepth)
                    : tree_presolve_max_depth_;
    const Int tree_presolve_depth_frequency =
        binary_lite
            ? std::max(tree_presolve_depth_frequency_, kTreePresolveBinaryLiteDepthFrequency)
            : tree_presolve_depth_frequency_;
    // Mixed continuous MIPs need additional hardening before activity bounds
    // of continuous columns are trusted in-tree.
    const bool tree_presolve_eligible =
        tree_presolve_enabled_ && model_continuous_vars_ == 0 &&
        (num_threads_ <= 1 || parallel_mode_ == ParallelMode::Opportunistic ||
         deferred_tree_presolve != nullptr) &&
        node.depth > 0 && node.depth <= tree_presolve_max_depth;
    const bool depth_gate =
        tree_presolve_eligible && node.depth % tree_presolve_depth_frequency == 0;
    const bool keep_pre_lp_bounds = pre_lp_propagation_bounds_enabled_;
    const bool prune_pre_lp =
        pre_lp_propagation_enabled_ || keep_pre_lp_bounds || use_bound_conflicts;
    Int pre_lp_tightenings = 0;
    bool pre_lp_moved_branching = false;
    // The propagator whose bounds the node keeps. It holds their reasons, and
    // the passes after the LP go on from it. Restored at the end of the round.
    struct KeptDomain {
        DomainPropagator* propagator = nullptr;
        ~KeptDomain() {
            if (propagator != nullptr) {
                propagator->setImplicationGraph(nullptr);
                propagator->setCliqueTable(nullptr);
                propagator->setObjectiveCutoff(nullptr, kInf);
                propagator->popCheckpoint();
            }
        }
    } kept_domain;
    if ((prune_pre_lp || use_reconvergence_cuts) && node.depth > 0 && problem_.num_rows > 0) {
        auto& propagator = node_scratch.pre_lp_propagator;
        if (!propagator) {
            propagator = std::make_unique<DomainPropagator>();
            loadTreeDomain(*propagator,
                           keep_pre_lp_bounds ? record_post_lp_reasons : record_reasons);
        }
        propagator->pushCheckpoint();
        propagator->setReasonLevel(node.depth);
        explainNodeBounds(*propagator);
        for (Index j : touched_vars) {
            propagator->setBound(j, current_lower[j], current_upper[j], reason_path);
        }
        const Int before_rows = propagator->numTightened();
        // Deductions made within the row visit budget hold even if the
        // propagator stops before reaching a fixpoint.
        // Cut-only exploration follows the full propagation chain. Only the
        // independently checked LP cut may influence the search in this mode.
        const bool feasible =
            prune_pre_lp ? propagateChild(*propagator, true) : propagator->propagate();
        if (feasible && keep_pre_lp_bounds && propagator->numTightened() > before_rows) {
            propagator->collectTightenedColumns(node_scratch.pre_lp_columns);
            for (const Index j : node_scratch.pre_lp_columns) {
                // Rounding makes an integer column's bound safe. That of a
                // continuous one only prunes and explains.
                if (problem_.col_type[j] != VarType::Integer &&
                    problem_.col_type[j] != VarType::Binary) {
                    continue;
                }
                const Real lb = std::max(current_lower[j], propagator->getLower(j));
                const Real ub = std::min(current_upper[j], propagator->getUpper(j));
                if (lb > ub || (lb <= current_lower[j] + 1e-9 && ub >= current_upper[j] - 1e-9)) {
                    continue;
                }
                if (lb == ub && current_lower[j] < current_upper[j]) {
                    ++node_stats.pre_lp_propagation_fixings;
                }
                pre_lp_moved_branching |=
                    j == node.branch.variable &&
                    (node.branch.is_upper ? ub < current_upper[j] : lb > current_lower[j]);
                lp.setColBounds(j, lb, ub);
                current_lower[j] = lb;
                current_upper[j] = ub;
                touched_vars.push_back(j);
                ++pre_lp_tightenings;
            }
        }
        ++node_stats.pre_lp_propagation_calls;
        if (!feasible) {
            if (use_conflicts) {
                learnPropagationConflict(node.bound_changes, *propagator, node_scratch,
                                         fallback_scope, prune_pre_lp, deferred_conflicts);
            }
            if (prune_pre_lp) {
                ++node_stats.pre_lp_propagation_pruned;
                propagator->popCheckpoint();
                return false;
            }
        }
        if (keep_pre_lp_bounds &&
            (!record_post_lp_reasons || propagator->boundReasons() != nullptr)) {
            kept_domain.propagator = propagator.get();
        } else {
            propagator->popCheckpoint();
        }
    }
    bool pre_lp_sos2_tightened = false;
    if (pre_lp_tightenings > 0) {
        const auto before = touched_vars.size();
        if (!applySos2Bounds()) {
            return false;
        }
        pre_lp_sos2_tightened = touched_vars.size() > before;
    }
    bool probing_implication_tightened = false;
    if (systematic_probing_enabled_ && implication_graph_.numImplications() > 0) {
        // Let the row propagation above record its own reasons before
        // importing fixings whose sources are not on the branch path.
        t0 = SolveClock::now();
        const auto before = touched_vars.size();
        const bool feasible =
            applyProbingImplications(lp, current_lower, current_upper, touched_vars, node_stats);
        node_stats.bound_apply_seconds +=
            std::chrono::duration<double>(SolveClock::now() - t0).count();
        // Antecedents may come from incumbent-dependent bounds at node entry.
        if (!feasible) {
            return false;
        }
        probing_implication_tightened = touched_vars.size() > before;
        if (probing_implication_tightened) {
            if (std::isfinite(conflict_cutoff)) {
                fallback_scope = BoundReasonScope{.cutoff = fallback_cutoff};
            }
            if (!applySos2Bounds()) {
                return false;
            }
        }
    }
    // The cliques of what the steps since the first call fixed.
    bool uninherited_clique_fixings = false;
    if (node_cliques) {
        t0 = SolveClock::now();
        const auto before = touched_vars.size();
        const bool feasible = applyCliques();
        node_stats.bound_apply_seconds +=
            std::chrono::duration<double>(SolveClock::now() - t0).count();
        if (!feasible) {
            return false;
        }
        if (touched_vars.size() > before) {
            uninherited_clique_fixings = !inherit_bounds_;
            if (!applySos2Bounds()) {
                return false;
            }
        }
    }
    // A node that inherits its parent's row bounds starts from them, so those
    // found here are part of what the branching does. But a sample is a gain per
    // unit that the branching moves its column, which does not hold if they move
    // it on.
    const bool uninherited_row_bounds = pre_lp_tightenings > 0 && !inherit_bounds_;
    const bool other_pre_lp_tightened = pre_lp_moved_branching || uninherited_row_bounds ||
                                        pre_lp_sos2_tightened || probing_implication_tightened ||
                                        uninherited_clique_fixings;
    const bool pre_lp_tightened =
        pre_lp_tightenings > 0 || other_pre_lp_tightened || bound_conflict_tightened;
    const bool local_pre_lp_tightened = other_pre_lp_tightened || clause_sos2_tightened;

    // Set basis for warm-start.
    t0 = SolveClock::now();
    // A pool worker's LP holds the rows it started from, then the pool's, so
    // any worker's basis covers a prefix of them (#796). So does the root's,
    // which the queue holds only if it fits the workers' first rows (#807).
    const bool pool_worker = node_scratch.tree_cut_proposals != nullptr;
    if (node_scratch.tree_rows != nullptr && !node.basis.empty()) {
        ++node_stats.warm_starts;
        const auto installed = node_scratch.tree_rows->install(lp, node, *node_scratch.slack_cuts,
                                                               node_scratch.conflict_global_rows);
        node_stats.cuts.tree_rows_removed += installed.removed;
        node_stats.cuts.tree_rows_restored += static_cast<Int>(installed.added.size());
        if (node_scratch.conflict_global_rows != nullptr) {
            for (const auto& cut : installed.added) {
                appendCertificateRow(*node_scratch.conflict_global_rows, cut->indices, cut->values,
                                     cut->lower, cut->upper);
            }
        }
    } else if (!node.basis.empty() && node.basis_rows == lp.numRows()) {
        ++node_stats.warm_starts;
        lp.setBasis(node.basis);
    } else if ((node_scratch.slack_cuts != nullptr || pool_worker) && !node.basis.empty() &&
               node.basis_rows < lp.numRows()) {
        // The tree only appends global rows, so the basis lacks the last ones:
        // put-back root cuts (#766), or the tree cut pool's rows (#796).
        ++node_stats.warm_starts;
        auto basis = node.basis;
        basis.resize(static_cast<std::size_t>(lp.numCols() + lp.numRows()), BasisStatus::Basic);
        lp.setBasis(basis);
    } else {
        ++node_stats.cold_starts;
    }
    node_stats.basis_set_seconds += std::chrono::duration<double>(SolveClock::now() - t0).count();

    if (!node.local_cuts.empty()) {
        auto& starts = node_scratch.row_starts;
        auto& col_indices = node_scratch.row_col_indices;
        auto& values = node_scratch.row_values;
        auto& lower = node_scratch.row_lower;
        auto& upper = node_scratch.row_upper;
        starts.clear();
        col_indices.clear();
        values.clear();
        lower.clear();
        upper.clear();
        starts.reserve(node.local_cuts.size());
        lower.reserve(node.local_cuts.size());
        upper.reserve(node.local_cuts.size());
        for (const auto& cut : node.local_cuts) {
            starts.push_back(static_cast<Index>(col_indices.size()));
            for (Index k = 0; k < static_cast<Index>(cut.indices.size()); ++k) {
                col_indices.push_back(cut.indices[k]);
                values.push_back(cut.values[k]);
            }
            lower.push_back(cut.lower);
            upper.push_back(cut.upper);
        }
        const Index base_row = lp.numRows();
        lp.addRows(starts, col_indices, values, lower, upper);
        for (Index i = 0; i < static_cast<Index>(lower.size()); ++i) {
            temp_local_rows.push_back(base_row + i);
        }
    }

    // Solve node LP.
    closed_before_lp.armed = false;
    t0 = SolveClock::now();
    node_iters_out = 0;
    auto node_result = solveNodeLp(true);
    if (node_scratch.node_cuts != nullptr) {
        node_scratch.node_cuts->countLpWork(node_result.work_units);
    }
    node_stats.lp_solve_seconds += std::chrono::duration<double>(SolveClock::now() - t0).count();

    const bool cutoff = node_result.status == Status::ObjectiveCutoff ||
                        (node_result.status == Status::Optimal && incumbent_snapshot < kInf &&
                         node_result.objective >= pruneBound(incumbent_snapshot));
    const auto cutoff_history = node_scratch.branch_cutoff_history;
    if (!cutoff_history.empty() && node.branch.variable >= 0 &&
        (cutoff || node_result.status == Status::Optimal ||
         node_result.status == Status::Infeasible)) {
        const Index col = mapping.empty() ? node.branch.variable : mapping[node.branch.variable];
        auto& branch = cutoff_history[col];
        auto& direction = node.branch.is_upper ? branch.down : branch.up;
        ++direction.qualified_attempts;
        direction.cutoffs += cutoff || node_result.status == Status::Infeasible;
    }

    // The gain this LP shows over its parent is the pseudocost signal for the
    // branching that created the node; recording it is what lets variables
    // become reliable without being strong-branched over and over (#199).
    // A child the incumbent cuts off is not recorded: its LP stops mattering
    // at the cutoff, so the gain says more about the incumbent than about
    // the branching. A caller that runs nodes concurrently but must stay
    // deterministic collects the sample instead and applies it in batch order.
    // A sample from a local deduction can include more than the effect of
    // the branch. Bounds that learned clauses set in both this LP and the
    // parent's are part of the common domain, so equal ones leave it usable.
    if (first_round && tree_pseudocosts_enabled_ && !local_pre_lp_tightened &&
        node.parent_clause_bounds == clause_bounds) {
        const auto sample = TreePseudocostSample::fromChild(node, node_result.status,
                                                            node_result.objective, cutoff);
        if (deferred_branching != nullptr) {
            deferred_branching->tree_sample = sample;
            deferred_branching->tree_sample_under_clauses = clause_bounds != 0;
        } else {
            std::lock_guard<std::mutex> lock(branching_mutex_);
            const bool updated = branching_rule_.updateFromChild(sample, branching_stats_);
            if (updated && clause_bounds != 0) {
                ++(deferred_conflicts != nullptr ? deferred_conflicts->stats : conflict_stats_)
                      .clause_pseudocost_updates;
            }
        }
    }

    // After the pseudocost sample, which is to show the branch's effect alone.
    // With local rows in the LP, a new global row would not be the last one.
    if (node_scratch.slack_cuts != nullptr && node_scratch.from_queue && temp_local_rows.empty()) {
        t0 = SolveClock::now();
        node_result =
            separateSlackCuts(lp, node_scratch, node_result, incumbent_snapshot, current_lower,
                              current_upper, node_stats.cuts, node_iters_out, node_work_out);
        node_stats.lp_solve_seconds +=
            std::chrono::duration<double>(SolveClock::now() - t0).count();
    }

    if (node_scratch.tree_rows != nullptr && node_result.status == Status::Optimal) {
        node_scratch.tree_rows->age(lp);
    }

    if (node_result.status == Status::Infeasible) {
        if (kept_domain.propagator != nullptr && explain_bounds) {
            // Cliques may have fixed columns since the row pass.
            explainClauseBounds(node_scratch.clause_trail, *kept_domain.propagator);
            DeferredFixings row_bounds(*kept_domain.propagator, proof_rows);
            learnLpInfeasibility(&row_bounds);
        } else {
            learnLpInfeasibility();
        }
        return false;
    }
    if (node_result.status == Status::ObjectiveCutoff) {
        cutoffNodeLp(node_result.objective);
        return false;
    }
    if (node_result.status != Status::Optimal) {
        // No verdict even cold, or the deadline stopped it: the subtree may
        // hold the optimum, so the search is not complete without it (#283).
        recordNodeDroppedWithoutVerdict(node, node.lp_bound, node_result.status, node_scratch);
        return false;
    }

    // Pruned by bound (check again with current incumbent).
    if (cutoffNodeLp(node_result.objective)) {
        return false;
    }

    node_obj_out = node_result.objective;
    // The children measure their gain against this objective, not the final
    // node_obj_out: tree presolve and reduced-cost fixing below tighten bounds
    // only in this node's working domain, which the children do not inherit,
    // so a refreshed objective could sit above what a child can reach (#199).
    // The branching value comes from the final LP, and tree cut rounds below
    // can raise the objective with cuts the children do inherit, so a sample
    // after such rounds overstates the gain a little; that is preferred to
    // understating it as zero, which would still count toward reliability.
    // Children that inherit the bounds start from the last LP before the cut
    // rounds instead, which replaces this one below.
    Real children_reference_objective = local_pre_lp_tightened ? -kInf : node_result.objective;
    node_primals_out = lp.getPrimalValues();

    // Count integer infeasibilities (fractional integer variables).
    Int frac_count = 0;
    for (Index j = 0; j < problem_.num_cols; ++j) {
        if (problem_.col_type[j] == VarType::Continuous) {
            continue;
        }
        if (!isIntegral(node_primals_out[j], kIntTol)) {
            ++frac_count;
        }
    }
    int_inf_out = frac_count;

    const Int tree_presolve_min_frac =
        binary_lite ? std::max(tree_presolve_min_frac_, kTreePresolveBinaryLiteMinFrac)
                    : tree_presolve_min_frac_;

    // Node-local reduced-cost fixing statistics are accumulated in this
    // stack-local delta and flushed once per node, mirroring the tree-presolve
    // stats pattern; nothing shared is touched on the hot path.
    RcFixingStats rc_delta{};
    // Set when the node-level RC pass has already run for this node's LP
    // solution inside the tree-presolve block below, so the standalone pass
    // does not repeat it (which would both double-count the tightenings and
    // trigger a second LP resolve for the same information).
    bool node_rc_pass_ran = false;
    // Cleared when the LP gave no optimum for the bounds fixed last.
    bool last_lp_has_bounds = true;
    // Flushing zeroes the delta, so calling it more than once (or out of order
    // with the tree-presolve flush) can never double-count.
    auto flushRcStats = [&]() {
        mergeRcFixingStatsDelta(rc_delta);
        rc_delta = {};
    };

    // The domain that a pass after the LP propagates: the one the node kept, or
    // else a new one, made in `fresh`.
    const auto postLpDomain = [&](std::optional<DomainPropagator>& fresh) -> DomainPropagator& {
        const bool kept = kept_domain.propagator != nullptr;
        if (!kept) {
            loadTreeDomain(fresh.emplace(), record_post_lp_reasons);
        }
        DomainPropagator& dp = kept ? *kept_domain.propagator : *fresh;
        if (implication_graph_.numImplications() > 0) {
            dp.setImplicationGraph(&implication_graph_);
        }
        if (cliquePropagationActive()) {
            dp.setCliqueTable(&clique_table_);
            dp.setIncrementalCliques(node_cliques);
            if (dp.hasCliqueTable()) {
                clique_node_attachments_.fetch_add(1, std::memory_order_relaxed);
            }
        }
        attachObjectiveCutoff(dp, incumbent_snapshot);
        dp.setReasonLevel(node.depth);
        if (!kept) {
            explainNodeBounds(dp);
        } else if (explain_bounds) {
            explainClauseBounds(node_scratch.clause_trail, dp);
        }
        return dp;
    };

    if (tree_presolve_eligible) {
        const auto tree_presolve_snapshot = deferred_tree_presolve != nullptr
                                                ? deferred_tree_presolve->snapshot
                                                : treePresolveStatsSnapshot();
        MipTreePresolveStats immediate_delta{};
        auto& tree_presolve_delta =
            deferred_tree_presolve != nullptr ? deferred_tree_presolve->delta : immediate_delta;
        tree_presolve_delta.attempts = 1;
        bool tree_presolve_stats_flushed = false;
        auto flushTreePresolveStats = [&]() {
            if (tree_presolve_stats_flushed) {
                return;
            }
            if (deferred_tree_presolve == nullptr) {
                mergeTreePresolveStatsDelta(tree_presolve_delta);
            }
            flushRcStats();
            tree_presolve_stats_flushed = true;
        };
        const bool frac_gate = !binary_lite && frac_count >= tree_presolve_min_frac;

        bool benefit_skip = false;
        const Int benefit_skip_runs = binary_lite ? 4 : 6;
        if (tree_presolve_snapshot.runs >= benefit_skip_runs) {
            const Real avg_tight =
                static_cast<Real>(tree_presolve_snapshot.activity_tightenings +
                                  tree_presolve_snapshot.reduced_cost_tightenings) /
                static_cast<Real>(std::max<Int>(1, tree_presolve_snapshot.runs));
            const bool binary_lite_cold = binary_lite && avg_tight < 4.0;
            if (binary_lite_cold ||
                (avg_tight < 0.5 && frac_count < tree_presolve_min_frac * 2 && !depth_gate)) {
                benefit_skip = true;
            }
        }

        if ((depth_gate || frac_gate) && !benefit_skip) {
            std::optional<DomainPropagator> fresh;
            DomainPropagator& dp = postLpDomain(fresh);
            for (Index j = 0; j < problem_.num_cols; ++j) {
                if (current_lower[j] > problem_.col_lower[j] + 1e-9 ||
                    current_upper[j] < problem_.col_upper[j] - 1e-9) {
                    dp.setBound(j, current_lower[j], current_upper[j], reason_path);
                }
            }

            if (!propagateChild(dp)) {
                ++tree_presolve_delta.infeasible;
                flushTreePresolveStats();
                if (use_conflicts) {
                    learnPropagationConflict(node.bound_changes, dp, node_scratch, fallback_scope,
                                             true, deferred_conflicts);
                }
                return false;
            }

            // Save the duals from the solve that produced the primal and
            // objective before installing any post-LP deductions.
            const bool run_rc_fixing = rc_fixer_.loaded() && incumbent_snapshot < kInf &&
                                       node_obj_out < pruneBound(incumbent_snapshot);
            const auto reduced = run_rc_fixing ? lp.getReducedCosts() : std::vector<Real>{};
            auto duals = run_rc_fixing && explain_bounds ? lp.getDualValues() : std::vector<Real>{};
            DeferredFixings fixings(dp, proof_rows);
            Int activity_tight = 0;
            Int rc_tight = 0;
            node_scratch.rc_tightened.clear();
            auto applyTightening = [&](Index j, Real new_lb, Real new_ub, bool from_rc) {
                Real lb = std::max(current_lower[j], new_lb);
                Real ub = std::min(current_upper[j], new_ub);
                if (!keepCrossingWithinTolerance(lb, ub)) {
                    ++tree_presolve_delta.infeasible;
                    return false;
                }
                if (lb > current_lower[j] + 1e-9 || ub < current_upper[j] - 1e-9) {
                    lp.setColBounds(j, lb, ub);
                    current_lower[j] = lb;
                    current_upper[j] = ub;
                    touched_vars.push_back(j);
                    if (from_rc) {
                        ++rc_tight;
                    } else {
                        ++activity_tight;
                    }
                }
                return true;
            };

            for (Index j = 0; j < problem_.num_cols; ++j) {
                if (!applyTightening(j, dp.getLower(j), dp.getUpper(j), false)) {
                    flushTreePresolveStats();
                    if (use_conflicts) {
                        learnPathConflict();
                    }
                    return false;
                }
            }

            symmetry_tightened.clear();
            if (!enforceSymmetryBounds(current_lower, current_upper, &symmetry_tightened,
                                       &node_work_out)) {
                ++tree_presolve_delta.infeasible;
                flushTreePresolveStats();
                if (use_conflicts) {
                    learnPathConflict();
                }
                return false;
            }
            for (Index j : symmetry_tightened) {
                lp.setColBounds(j, current_lower[j], current_upper[j]);
                touched_vars.push_back(j);
                ++activity_tight;
            }

            // Node-local reduced-cost fixing, owned by the standalone engine so
            // that tree-presolve nodes and plain nodes run exactly the same
            // rule (including integer rounding and the complementarity check).
            // The engine is the single producer of RC tightenings at a node;
            // the tree-presolve counter below records the subset produced while
            // inside this block, which is what the benefit heuristic reads.
            if (run_rc_fixing) {
                node_rc_pass_ran = true;
                auto& rc_tightened = node_scratch.rc_tightened;
                const bool rc_feasible = rc_fixer_.applyLocalFixing(
                    reduced, node_primals_out, node_obj_out, conflict_cutoff, current_lower,
                    current_upper, rc_tightened, rc_delta);
                // Register every touched column even on the infeasible path, so
                // the next node's restore loop puts these bounds back.
                for (Index j : rc_tightened) {
                    lp.setColBounds(j, current_lower[j], current_upper[j]);
                    touched_vars.push_back(j);
                    ++rc_tight;
                }
                if (!rc_feasible) {
                    ++tree_presolve_delta.infeasible;
                    flushTreePresolveStats();
                    if (use_conflicts) {
                        learnPathConflict();
                    }
                    return false;
                }

                if (!rc_tightened.empty()) {
                    // Reduced-cost fixing shrank at least one domain, so the
                    // propagator gets another pass over the new domains.
                    ++rc_delta.propagation_triggers;
                    deferFixings(dp, fixings, std::move(duals), rc_tightened);
                    for (Index j : rc_tightened) {
                        dp.setBound(j, current_lower[j], current_upper[j]);
                    }
                    if (!propagateNode(dp)) {
                        ++tree_presolve_delta.infeasible;
                        flushTreePresolveStats();
                        if (use_conflicts) {
                            learnPropagationConflict(node.bound_changes, dp, node_scratch,
                                                     fallback_scope, true, deferred_conflicts,
                                                     &fixings);
                        }
                        return false;
                    }
                    for (Index j = 0; j < problem_.num_cols; ++j) {
                        if (!applyTightening(j, dp.getLower(j), dp.getUpper(j), false)) {
                            flushTreePresolveStats();
                            if (use_conflicts) {
                                learnPathConflict();
                            }
                            return false;
                        }
                    }
                }

                symmetry_tightened.clear();
                if (!enforceSymmetryBounds(current_lower, current_upper, &symmetry_tightened,
                                           &node_work_out)) {
                    ++tree_presolve_delta.infeasible;
                    flushTreePresolveStats();
                    if (use_conflicts) {
                        learnPathConflict();
                    }
                    return false;
                }
                for (Index j : symmetry_tightened) {
                    lp.setColBounds(j, current_lower[j], current_upper[j]);
                    touched_vars.push_back(j);
                    ++rc_tight;
                }
            }

            ++tree_presolve_delta.runs;
            // Credit row deductions already installed before the first LP.
            // They count toward the benefit of this run and require no refresh.
            tree_presolve_delta.activity_tightenings += activity_tight + pre_lp_tightenings;
            tree_presolve_delta.reduced_cost_tightenings += rc_tight;
            const Int total_tight = activity_tight + rc_tight;
            if (total_tight > 0) {
                if (!applySos2Bounds()) {
                    ++tree_presolve_delta.infeasible;
                    flushTreePresolveStats();
                    return false;
                }
                const Real prev_obj = node_obj_out;
                const auto refresh = solveNodeLp(true);
                ++tree_presolve_delta.lp_resolves;

                if (refresh.status == Status::Infeasible) {
                    ++tree_presolve_delta.infeasible;
                    flushTreePresolveStats();
                    learnLpInfeasibility(explain_bounds ? &fixings : nullptr,
                                         !node_scratch.rc_tightened.empty());
                    return false;
                }
                if (refresh.status == Status::ObjectiveCutoff) {
                    flushTreePresolveStats();
                    cutoffNodeLp(refresh.objective);
                    return false;
                }
                if (refresh.status != Status::Optimal) {
                    // The node's LP optimum before the tightening still
                    // bounds its subtree (#283).
                    flushTreePresolveStats();
                    recordNodeDroppedWithoutVerdict(node, prev_obj, refresh.status, node_scratch);
                    return false;
                }
                node_obj_out = refresh.objective;
                node_primals_out = lp.getPrimalValues();
                tree_presolve_delta.lp_delta += std::abs(prev_obj - node_obj_out);
                if (cutoffNodeLp(node_obj_out)) {
                    flushTreePresolveStats();
                    return false;
                }

                frac_count = 0;
                for (Index j = 0; j < problem_.num_cols; ++j) {
                    if (problem_.col_type[j] == VarType::Continuous) {
                        continue;
                    }
                    if (!isIntegral(node_primals_out[j], kIntTol)) {
                        ++frac_count;
                    }
                }
                int_inf_out = frac_count;
            }
            flushTreePresolveStats();
        } else {
            ++tree_presolve_delta.skipped;
            flushTreePresolveStats();
        }
    }

    // Standalone node-local reduced-cost fixing. This runs at every node, in
    // serial and parallel alike: the only node where it is skipped is one whose
    // LP solution the tree-presolve block already ran the very same engine over.
    // Statistics go into the stack-local rc_delta and are flushed exactly once.
    if (!node_rc_pass_ran && rc_fixer_.loaded() && incumbent_snapshot < kInf &&
        node_obj_out < pruneBound(incumbent_snapshot)) {
        auto node_rc = lp.getReducedCosts();
        auto duals = explain_bounds ? lp.getDualValues() : std::vector<Real>{};
        auto& rc_local_tightened = node_scratch.rc_tightened;
        rc_local_tightened.clear();
        const bool rc_feasible =
            rc_fixer_.applyLocalFixing(node_rc, node_primals_out, node_obj_out, conflict_cutoff,
                                       current_lower, current_upper, rc_local_tightened, rc_delta);
        // Register every touched column even on the infeasible path, so the
        // next node's restore loop puts these bounds back.
        for (Index j : rc_local_tightened) {
            lp.setColBounds(j, current_lower[j], current_upper[j]);
            touched_vars.push_back(j);
        }
        if (!rc_feasible) {
            flushRcStats();
            if (use_conflicts) {
                learnPathConflict();
            }
            return false;
        }
        if (!rc_local_tightened.empty()) {
            // Reduced-cost fixing shrank at least one domain, so re-run domain
            // propagation for this node before the LP is re-solved.
            ++rc_delta.propagation_triggers;
            std::optional<DomainPropagator> fresh;
            DomainPropagator& rc_dp = postLpDomain(fresh);
            DeferredFixings fixings(rc_dp, proof_rows);
            deferFixings(rc_dp, fixings, std::move(duals), rc_local_tightened);
            for (Index j = 0; j < problem_.num_cols; ++j) {
                if (current_lower[j] > problem_.col_lower[j] + 1e-9 ||
                    current_upper[j] < problem_.col_upper[j] - 1e-9) {
                    rc_dp.setBound(j, current_lower[j], current_upper[j], reason_path);
                }
            }
            if (!propagateChild(rc_dp)) {
                flushRcStats();
                if (use_conflicts) {
                    learnPropagationConflict(node.bound_changes, rc_dp, node_scratch,
                                             fallback_scope, true, deferred_conflicts, &fixings);
                }
                return false;
            }
            for (Index j = 0; j < problem_.num_cols; ++j) {
                Real lb = std::max(current_lower[j], rc_dp.getLower(j));
                Real ub = std::min(current_upper[j], rc_dp.getUpper(j));
                if (!keepCrossingWithinTolerance(lb, ub)) {
                    flushRcStats();
                    if (use_conflicts) {
                        learnPathConflict();
                    }
                    return false;
                }
                if (lb > current_lower[j] + 1e-9 || ub < current_upper[j] - 1e-9) {
                    lp.setColBounds(j, lb, ub);
                    current_lower[j] = lb;
                    current_upper[j] = ub;
                    touched_vars.push_back(j);
                }
            }
            flushRcStats();

            // Re-solve LP with tightened bounds.
            if (!applySos2Bounds()) {
                return false;
            }
            const auto refresh = solveNodeLp(false);
            if (refresh.status == Status::Infeasible) {
                learnLpInfeasibility(explain_bounds ? &fixings : nullptr, true);
                return false;
            }
            if (refresh.status == Status::ObjectiveCutoff) {
                cutoffNodeLp(refresh.objective);
                return false;
            }
            if (refresh.status == Status::Optimal) {
                node_obj_out = refresh.objective;
                node_primals_out = lp.getPrimalValues();
                if (cutoffNodeLp(node_obj_out)) {
                    return false;
                }
                frac_count = 0;
                for (Index j = 0; j < problem_.num_cols; ++j) {
                    if (problem_.col_type[j] == VarType::Continuous) {
                        continue;
                    }
                    if (!isIntegral(node_primals_out[j], kIntTol)) {
                        ++frac_count;
                    }
                }
                int_inf_out = frac_count;
            } else {
                last_lp_has_bounds = false;
            }
        }
    }
    flushRcStats();
    if (inherit_bounds_) {
        // Fixings by SOS2 are not implied by the LP, so they can raise its
        // objective above what the children start from.
        children_reference_objective =
            last_lp_has_bounds && !sos2_fixed_uninherited ? node_obj_out : -kInf;
    }

    auto& tree_cut_stats = node_stats.cuts;
    std::vector<Cut> node_local_cuts = std::move(node.local_cuts);
    if (!node_local_cuts.empty()) {
        auto& kept = node_scratch.kept_cuts;
        kept.clear();
        kept.reserve(node_local_cuts.size());
        for (auto& cut : node_local_cuts) {
            const Real dist = cutDistanceToBinding(cut, node_primals_out);
            if (dist <= 1e-4) {
                cut.age = 0;
                ++cut.activity;
            } else {
                ++cut.age;
            }

            if (cut.age > 6) {
                if (dist <= 1e-2) {
                    cut.age = 0;
                    ++tree_cut_stats.tree_cuts_revived;
                    kept.push_back(std::move(cut));
                } else {
                    ++tree_cut_stats.tree_cuts_purged;
                }
            } else {
                kept.push_back(std::move(cut));
            }
        }
        node_local_cuts = std::move(kept);
    }

    // Deterministic workers may run the opt-in feedback on private LPs.
    // Only the serial LP can publish global rows across nodes; a worker with
    // the tree cut pool on proposes them to it instead (#796).
    const bool serial_cuts = num_threads_ <= 1;
    auto* const pool_proposals = node_scratch.tree_cut_proposals;
    const bool propagate_tree_cuts = tree_cut_propagation_enabled_;
    bool tree_cut_ran = false;
    if (tree_cuts_enabled_ && cuts_enabled_ && cut_effort_mode_ != CutEffortMode::Off &&
        (serial_cuts || pool_proposals != nullptr ||
         (propagate_tree_cuts && deferred_branching != nullptr)) &&
        node.depth > 0 && frac_count > 0 && problem_.num_cols <= 64) {
        const bool aggressive = (node.depth <= 2);
        const bool conservative = (node.depth <= 8);
        const bool run_tree_rounds = aggressive || (conservative && (node.depth % 2 == 0));
        if (run_tree_rounds) {
            SeparatorManager tree_separators;
            auto tree_config = cut_family_config_;
            tree_config.flow_cover = false;
            tree_config.aggregate = false;
            tree_config.path = false;                   // root only (#761)
            tree_config.tableau = false;                // root only (#882)
            tree_config.implied_bound_probing = false;  // root only (#754)
            tree_config.clique_search = false;          // root only (#903)
            tree_config.mod_k_aggregation = false;      // root only (#755)
            tree_separators.setConfig(tree_config);
            // problem_ carries the global bounds, so strengthened cuts stay
            // eligible for promotion.
            tree_separators.setStrengthenCuts(cut_strengthening_);
            tree_separators.setImpliedIntegers(implied_integers_);
            if (vb_store_.numVUBs() > 0 || vb_store_.numVLBs() > 0) {
                tree_separators.setVariableBoundStore(&vb_store_);
            }
            const Int max_tree_cuts = aggressive ? 8 : 4;
            tree_separators.setMaxCutsPerFamily(max_tree_cuts);
            const Int max_rounds = aggressive ? 2 : 1;
            const Deadline deadline = lp.getOptions().deadline;
            if (propagate_tree_cuts) {
                tree_separators.setDeadline(deadline);
            }
            Int visits_left = kTreeCutPropagationVisits;
            std::optional<LpProblem> propagation_model;
            const bool scheduled_tree = propagate_tree_cuts && propagation_scheduler_enabled_;
            const bool schedule_cutoff = scheduled_tree && std::isfinite(incumbent_snapshot) &&
                                         (objective_propagator_.loaded() || rc_fixer_.loaded());
            PropagationScheduler schedule_history;
            bool retained_cutoff_bounds = false;

            for (Int round = 0; round < max_rounds; ++round) {
                const Int round_start_visits = visits_left;
                CutPool tree_pool;
                CutSeparationStats tree_stats;
                // A cut that substitutes a node-local row's logical holds only
                // in this subtree. The local rows are named one by one rather
                // than by a watermark: once a round appends a mixed batch, the
                // rows promoted in later rounds sit after a local one and are
                // still global.
                tree_separators.setGlobalRowCount(lp.numRows());
                tree_separators.setLocalRows(temp_local_rows);
                const Int generated =
                    tree_separators.separate(lp, problem_, node_primals_out, tree_pool, tree_stats);
                if (generated == 0) {
                    break;
                }

                auto top_indices = tree_pool.topByEfficacy(max_tree_cuts);
                auto& starts = node_scratch.row_starts;
                auto& col_indices = node_scratch.row_col_indices;
                auto& values = node_scratch.row_values;
                auto& lower = node_scratch.row_lower;
                auto& upper = node_scratch.row_upper;
                starts.clear();
                col_indices.clear();
                values.clear();
                lower.clear();
                upper.clear();
                // The batch can interleave globally promoted and temporary rows.
                std::vector<bool> promoted;
                // Cuts a worker proposes to the pool: temporary rows here.
                std::vector<bool> proposed;

                for (Index idx : top_indices) {
                    const auto& cut = tree_pool[idx];
                    // A cut a separator marked local was derived from data that
                    // only holds in this subtree (a branched bound, a local cut
                    // row), so it can never be promoted however good it looks.
                    // A later tableau can also depend on retained cutoff bounds.
                    const bool promotable = !retained_cutoff_bounds &&
                                            cut.isUnconditionalGlobal() && node.depth <= 2 &&
                                            cut.efficacy >= 0.15;
                    promoted.push_back(serial_cuts && promotable);
                    proposed.push_back(pool_proposals != nullptr && promotable);

                    starts.push_back(static_cast<Index>(col_indices.size()));
                    for (Index k = 0; k < static_cast<Index>(cut.indices.size()); ++k) {
                        col_indices.push_back(cut.indices[k]);
                        values.push_back(cut.values[k]);
                    }
                    lower.push_back(cut.lower);
                    upper.push_back(cut.upper);
                }

                if (lower.empty()) {
                    break;
                }

                const Index base_row = lp.numRows();
                const auto before_basis =
                    propagate_tree_cuts ? lp.getBasis() : std::vector<BasisStatus>{};
                lp.addRows(starts, col_indices, values, lower, upper);
                const auto recordBatchProofRows = [&](LpProblem* global_rows,
                                                      std::vector<Index>& local_rows) {
                    for (Index i = 0; i < static_cast<Index>(top_indices.size()); ++i) {
                        if (!promoted[i]) {
                            local_rows.push_back(base_row + i);
                        } else if (global_rows != nullptr) {
                            const auto& cut = tree_pool[top_indices[i]];
                            appendCertificateRow(*global_rows, cut.indices, cut.values, cut.lower,
                                                 cut.upper);
                        }
                    }
                };
                const auto publishRows = [&] {
                    recordBatchProofRows(node_scratch.conflict_global_rows, temp_local_rows);
                    for (Index i = 0; i < static_cast<Index>(top_indices.size()); ++i) {
                        if (promoted[i]) {
                            ++tree_cut_stats.tree_cuts_global;
                        } else if (proposed[i]) {
                            // Not a local cut: once admitted, the pool's row
                            // reaches this node's children too.
                            pool_proposals->push_back(tree_pool[top_indices[i]]);
                            ++tree_cut_stats.tree_cut_pool_proposed;
                        } else {
                            Cut local_cut = tree_pool[top_indices[i]];
                            local_cut.local = true;
                            local_cut.age = 0;
                            local_cut.activity = 0;
                            node_local_cuts.push_back(std::move(local_cut));
                            ++tree_cut_stats.tree_cuts_local;
                        }
                    }
                };

                DomainPropagationWork propagation;
                std::optional<DomainPropagator> working_domain;
                std::vector<RootCutBound> staged_bounds;
                bool feasible = true;
                if (propagate_tree_cuts && visits_left > 0 && !deadline.passed()) {
                    if (!propagation_model) {
                        auto& model = propagation_model.emplace();
                        model.num_cols = problem_.num_cols;
                        model.num_rows = problem_.num_rows;
                        model.matrix = problem_.matrix;
                        model.col_type = problem_.col_type;
                        model.row_lower = problem_.row_lower;
                        model.row_upper = problem_.row_upper;
                    }
                    auto& domain_model = *propagation_model;
                    domain_model.col_lower = current_lower;
                    domain_model.col_upper = current_upper;
                    std::vector<Index> row_indices;
                    std::vector<Real> row_values;
                    for (Index row = domain_model.num_rows;
                         row < lp.numRows() && !deadline.passed(); ++row) {
                        Real row_lower;
                        Real row_upper;
                        lp.getRowExternal(row, row_indices, row_values, row_lower, row_upper);
                        appendCertificateRow(domain_model, row_indices, row_values, row_lower,
                                             row_upper);
                    }
                    if (!deadline.passed()) {
                        // Branch and cutoff deductions are already in the reconstructed
                        // domain. Keep new bounds in this node's LP and trail, outside
                        // the global model and the independently checked proof rows.
                        auto& dp = working_domain.emplace();
                        dp.load(domain_model);
                        if (cliquePropagationActive()) {
                            dp.setCliqueTable(&clique_table_);
                        }
                        if (implication_graph_.numImplications() > 0) {
                            dp.setImplicationGraph(&implication_graph_);
                        }
                        const Int before_visits =
                            visits_left - (schedule_cutoff ? visits_left / 2 : 0);
                        Int row_visits_left = before_visits;
                        feasible = scheduled_tree ? dp.propagateScheduled(
                                                        row_visits_left, propagation,
                                                        tree_cut_stats.tree_propagation_schedule,
                                                        {.inactive = {},
                                                         .sweep_rows = false,
                                                         .first_new_row = base_row,
                                                         .deadline = &deadline,
                                                         .history = &schedule_history})
                                                  : dp.propagateNewRows(base_row, row_visits_left,
                                                                        propagation, &deadline);
                        visits_left -= before_visits - row_visits_left;
                        node_work_out +=
                            1e-6 * (static_cast<double>(domain_model.matrix.numNonzeros()) +
                                    domain_model.num_rows + before_visits - row_visits_left);
                        if (feasible) {
                            for (Index j = 0; j < problem_.num_cols; ++j) {
                                const Real lb = dp.getLower(j);
                                const Real ub = dp.getUpper(j);
                                if (lb <= ub && (lb > current_lower[j] || ub < current_upper[j])) {
                                    lp.setColBounds(j, lb, ub);
                                    staged_bounds.push_back({j, lb, ub});
                                }
                            }
                        }
                    }
                } else if (!propagate_tree_cuts) {
                    publishRows();
                }

                const Real prev_obj = node_obj_out;
                const auto solveCutLp = [&] {
                    auto result = lp.solve();
                    node_iters_out += result.iterations;
                    node_work_out += result.work_units;
                    return result;
                };
                LpResult tree_result;
                tree_result.status = Status::Infeasible;
                if (feasible) {
                    tree_result = solveCutLp();
                    tree_cut_stats.tree_cut_propagation_resolves += !staged_bounds.empty();
                }
                DomainPropagationWork cutoff_work;
                bool cutoff_retained = false;
                if (schedule_cutoff && working_domain && visits_left > 0 && !deadline.passed() &&
                    tree_result.status == Status::Optimal &&
                    tree_result.objective < pruneBound(incumbent_snapshot)) {
                    // Hold the row worklist across the primary solve. The
                    // initial allowance reserved work for the fresh prices.
                    auto& dp = *working_domain;
                    attachObjectiveCutoff(dp, incumbent_snapshot);
                    const ScheduledReducedCostInput prices{lp, rc_fixer_, conflict_cutoff};
                    const Int before_visits = visits_left;
                    cutoff_retained = dp.propagateScheduled(
                        visits_left, cutoff_work, tree_cut_stats.tree_propagation_schedule,
                        {.sweep_rows = false,
                         .first_new_row = lp.numRows(),
                         .deadline = &deadline,
                         .reduced_cost = rc_fixer_.loaded() ? &prices : nullptr,
                         .history = &schedule_history});
                    node_work_out += 1e-6 * (before_visits - visits_left);
                    const auto bounds_before_cutoff = staged_bounds.size();
                    if (cutoff_retained) {
                        for (Index col = 0; col < problem_.num_cols; ++col) {
                            const Real lb = dp.getLower(col);
                            const Real ub = dp.getUpper(col);
                            Real lp_lower;
                            Real lp_upper;
                            lp.getColBounds(col, lp_lower, lp_upper);
                            if (lb <= ub && (lb > lp_lower || ub < lp_upper)) {
                                staged_bounds.push_back({col, lb, ub});
                            }
                        }
                        const auto cutoff_bounds =
                            std::span<const RootCutBound>{staged_bounds}.subspan(
                                bounds_before_cutoff);
                        if (!cutoff_bounds.empty()) {
                            const auto trial = tryScopedCutBounds(lp, cutoff_bounds);
                            ++tree_cut_stats.tree_cut_propagation_resolves;
                            node_iters_out += trial.iterations;
                            node_work_out += trial.work_units;
                            cutoff_retained = trial.status == Status::Optimal;
                            if (cutoff_retained) {
                                tree_result = trial;
                                retained_cutoff_bounds = true;
                            } else {
                                staged_bounds.resize(bounds_before_cutoff);
                            }
                        }
                    }
                }
                if (propagate_tree_cuts) {
                    tree_cut_stats.tree_cut_propagation_budget_exhaustions +=
                        round_start_visits > 0 && visits_left == 0;
                    const bool retained = tree_result.status == Status::Optimal;
                    auto& work = tree_cut_stats.tree_cut_propagation;
                    addPropagationWork(work, propagation, retained);
                    addPropagationWork(work, cutoff_work, cutoff_retained);
                    if (!retained) {
                        ++tree_cut_stats.tree_cut_propagation_backouts;
                        // A contradiction from a tentative domain has no checked proof.
                        // For an LP ray, replay the branch against a temporary row
                        // mirror with the existing cutoff scope and proof checker.
                        bool certified = false;
                        if (feasible && tree_result.status == Status::Infeasible && use_lp_proofs) {
                            auto local_rows = temp_local_rows;
                            if (serial_cuts) {
                                // Promoted rows extend a copy of the global rows.
                                auto batch_rows = *proof_rows;
                                recordBatchProofRows(&batch_rows, local_rows);
                                certified = learnLpConflictProof(
                                    node.bound_changes, lp, batch_rows, local_rows, conflict_cutoff,
                                    Status::Infeasible, deferred_conflicts);
                            } else {
                                // Off the serial tree nothing is promoted, so the
                                // shared rows serve as they are (#789).
                                recordBatchProofRows(nullptr, local_rows);
                                certified = learnLpConflictProof(
                                    node.bound_changes, lp, *proof_rows, local_rows,
                                    conflict_cutoff, Status::Infeasible, deferred_conflicts);
                            }
                        }
                        for (const auto& bound : staged_bounds) {
                            lp.setColBounds(bound.col, current_lower[bound.col],
                                            current_upper[bound.col]);
                        }
                        std::vector<Index> removed(top_indices.size());
                        std::iota(removed.begin(), removed.end(), base_row);
                        lp.removeRows(removed);
                        lp.setBasis(before_basis);
                        if (certified) {
                            tree_cut_stats.tree_nodes_with_cuts += tree_cut_ran;
                            return false;
                        }
                        auto restored = lp.solve();
                        node_iters_out += restored.iterations;
                        node_work_out += restored.work_units;
                        restored = resolveNodeLpWithoutVerdict(lp, restored, node_iters_out,
                                                               node_work_out);
                        if (restored.status != Status::Optimal) {
                            recordNodeDroppedWithoutVerdict(node, prev_obj, restored.status,
                                                            node_scratch);
                            tree_cut_stats.tree_nodes_with_cuts += tree_cut_ran;
                            return false;
                        }
                        node_obj_out = restored.objective;
                        node_primals_out = lp.getPrimalValues();
                        break;
                    }
                    publishRows();
                    for (const auto& bound : staged_bounds) {
                        current_lower[bound.col] = bound.lower;
                        current_upper[bound.col] = bound.upper;
                        touched_vars.push_back(bound.col);
                    }
                }
                if (tree_result.status != Status::Optimal) {
                    if (tree_result.status == Status::Infeasible &&
                        learnCheckedLpConflict(Status::Infeasible)) {
                        tree_cut_stats.tree_nodes_with_cuts += tree_cut_ran;
                        return false;
                    }
                    break;
                }

                node_obj_out = tree_result.objective;
                node_primals_out = lp.getPrimalValues();
                if (propagate_tree_cuts) {
                    frac_count = 0;
                    for (Index j = 0; j < problem_.num_cols; ++j) {
                        if (problem_.col_type[j] != VarType::Continuous &&
                            !isIntegral(node_primals_out[j], kIntTol)) {
                            ++frac_count;
                        }
                    }
                    int_inf_out = frac_count;
                }
                const Real improvement = std::abs(node_obj_out - prev_obj);
                tree_cut_stats.tree_lp_delta += improvement;
                ++tree_cut_stats.tree_rounds;
                tree_cut_ran = true;
                if ((propagate_tree_cuts && cutoffNodeLp(node_obj_out)) ||
                    (!propagate_tree_cuts && node_obj_out > conflict_cutoff &&
                     learnCheckedLpConflict(Status::Optimal))) {
                    ++tree_cut_stats.tree_nodes_with_cuts;
                    return false;
                }
                if (frac_count == 0 || (scheduled_tree && visits_left == 0) ||
                    (!scheduled_tree && improvement < kCutImprovementTol &&
                     staged_bounds.empty())) {
                    break;
                }
            }
        } else {
            ++tree_cut_stats.tree_nodes_skipped;
        }
    } else if (node.depth > 0 && frac_count > 0) {
        ++tree_cut_stats.tree_nodes_skipped;
    }
    if (tree_cut_ran) {
        ++tree_cut_stats.tree_nodes_with_cuts;
    }

    const bool normalized =
        normalizeSosFixedZeros(problem_, current_lower, current_upper, node_primals_out);
    const auto solvedNode = [&]() {
        BnbNode solved_node = std::move(node);
        solved_node.lp_bound = node_obj_out;
        const auto estimate = [&] {
            std::unique_lock lock(branching_mutex_, std::defer_lock);
            if (!stable_branching) {
                lock.lock();
            }
            return pseudocostNodeEstimate(branching_rule_, problem_, node_primals_out,
                                          node_obj_out);
        };
        solved_node.estimate = estimate();
        solved_node.basis_rows = lp.numRows() - static_cast<Index>(temp_local_rows.size());
        if (node_scratch.tree_rows != nullptr) {
            node_scratch.tree_rows->store(lp, solved_node);
        } else if (temp_local_rows.empty()) {
            solved_node.basis = lp.getBasis();
        } else {
            solved_node.basis.clear();
        }
        solved_node.local_cuts = std::move(node_local_cuts);
        if (inherit_bounds_) {
            solved_node.inherited_bounds = boundsForChildren(
                problem_, std::move(solved_node.inherited_bounds), node_scratch.entry_lower,
                node_scratch.entry_upper, current_lower, current_upper, fallback_cutoff);
        }
        return solved_node;
    };
    if (const auto split = selectNativeSosSplit(problem_, node_primals_out)) {
        const Int depth = node.depth;
        children_out = createSosChildren(solvedNode(), split->left_excluded, split->right_excluded,
                                         current_lower, current_upper);
        if (!children_out.empty()) {
            emitSerialBranch(depth, -1, {BranchDecisionReason::GeneralDisjunction}, mapping);
        }
        return !children_out.empty();
    }

    // Check integer feasibility after any in-tree separation.
    Index branch_var = -1;
    Real branch_value = 0.0;
    if (isFeasibleMip(node_primals_out)) {
        int_inf_out = 0;
        if (node_obj_out >= incumbent_snapshot || isAcceptableIncumbent(node_primals_out)) {
            if (normalized) {
                const Real obj = heuristic_detail::computeObjective(problem_, node_primals_out);
                if (node_obj_out < pruneBound(obj)) {
                    recordNodeDroppedWithoutVerdict(node, node_obj_out, Status::Error,
                                                    node_scratch);
                }
                node_obj_out = obj;
            }
            return false;  // Caller handles incumbent update.
        }
        // An integral point the incumbent gate rejects (#240). Its LP
        // completion replaces it when that passes; otherwise the node is not
        // done, as other assignments below it may still beat the incumbent:
        // split an unfixed integer column at its value so the point's value
        // is left in one child with a smaller domain. Once every integer is
        // fixed the completion is the node's whole answer, and the node is
        // fathomed as a tolerance call, unless the deadline stopped the
        // completion: that is no answer, and the node is dropped with its
        // bound kept (#351).
        Status completion_status = Status::Optimal;
        const auto repair = [&]() {
            const auto deadline = Deadline::after(timeLeft());
            if (!problem_.hasNativeSos()) {
                return integralNodeIncumbent(node_primals_out, node_obj_out, node_work_out,
                                             deadline, &completion_status);
            }
            LpProblem local = problem_;
            local.col_lower = current_lower;
            local.col_upper = current_upper;
            return completeIncumbent(local, node_primals_out, node_obj_out, node_work_out, deadline,
                                     &completion_status);
        };
        auto repaired = repair();
        if (repaired.has_value()) {
            node_scratch.subtree_proof_qualified = false;
            if (problem_.hasNativeSos() && node_obj_out < pruneBound(repaired->objective)) {
                recordNodeDroppedWithoutVerdict(node, node_obj_out, Status::Error, node_scratch);
            }
            node_primals_out = std::move(repaired->values);
            node_obj_out = repaired->objective;
            return false;
        }
        for (Index j = 0; j < problem_.num_cols && branch_var < 0; ++j) {
            if (problem_.col_type[j] != VarType::Continuous &&
                current_lower[j] < current_upper[j] - 0.5) {
                branch_var = j;
                const Real v = std::round(node_primals_out[j]);
                // createChildren splits at floor/ceil: v - 0.5 gives x <= v-1
                // and x >= v, v + 0.5 gives x <= v and x >= v+1.
                branch_value = v > current_lower[j] + 0.5 ? v - 0.5 : v + 0.5;
            }
        }
        if (branch_var < 0) {
            node_scratch.subtree_proof_qualified = false;
            if (completion_status == Status::TimeLimit) {
                recordNodeDroppedWithoutVerdict(node, node_obj_out, completion_status,
                                                node_scratch);
            } else if (problem_.hasNativeSos()) {
                recordNodeDroppedWithoutVerdict(node, node_obj_out, Status::Error, node_scratch);
            }
            return false;
        }
    } else {
        frac_count = 0;
        for (Index j = 0; j < problem_.num_cols; ++j) {
            if (problem_.col_type[j] == VarType::Continuous) {
                continue;
            }
            if (!isIntegral(node_primals_out[j], kIntTol)) {
                ++frac_count;
            }
        }
        int_inf_out = frac_count;
    }

    // Branch with reliability branching (strong-branch bootstrap + pseudocosts),
    // with optional sibling branch-variable reuse.
    const bool forced_branch = branch_var >= 0;
    BranchSelectionTrace branch_trace{forced_branch ? BranchDecisionReason::Forced
                                                    : BranchDecisionReason::Fallback};
    const bool use_sibling_cache = (num_threads_ <= 1);
    if (!forced_branch && use_sibling_cache && node.parent_id >= 0) {
        auto it = sibling_branch_cache_.find(node.parent_id);
        if (it != sibling_branch_cache_.end()) {
            const Index cached = it->second;
            if (cached >= 0 && cached < problem_.num_cols &&
                problem_.col_type[cached] != VarType::Continuous &&
                current_lower[cached] < current_upper[cached] - 1e-9 &&
                !isIntegral(node_primals_out[cached], kIntTol)) {
                branch_var = cached;
                branch_trace.reason = BranchDecisionReason::SiblingReuse;
                ++search_stats_.sibling_cache_hits;
            } else {
                ++search_stats_.sibling_cache_misses;
            }
        }
    }

    BranchingSelection selection;
    if (branch_var < 0) {
        const Real probe_reference = pre_lp_tightened ? node_obj_out : node_result.objective;
        const bool trace_scores = wantSerialBranchScores();
        const ScopedObjectiveCutoff probe_cutoff(lp, lp_cutoff);
        // The node's domain at its fixpoint, set up at the first side checked.
        // It only prunes: none of its deductions reach the LP.
        struct NodeDomain {
            DomainPropagator* propagator = nullptr;
            bool feasible = false;
            ~NodeDomain() {
                if (propagator != nullptr) {
                    propagator->popCheckpoint();
                }
            }
        } domain;
        const BranchSideCheck propagation_refutes = [&](Index col, bool up, Real bound) {
            if (problem_.num_rows == 0) {
                return false;
            }
            if (domain.propagator == nullptr) {
                auto& kept = node_scratch.probe_propagator;
                if (!kept) {
                    kept = std::make_unique<DomainPropagator>();
                    kept->load(problem_);
                }
                kept->pushCheckpoint();
                domain.propagator = kept.get();
                for (const Index j : touched_vars) {
                    kept->setBound(j, current_lower[j], current_upper[j]);
                }
                domain.feasible = kept->propagate(problem_.num_rows);
            }
            // Propagation rounds integer bounds, so it can find the node empty
            // where the LP has a fractional point. Then every side is empty.
            if (!domain.feasible) {
                return true;
            }
            auto& dp = *domain.propagator;
            const Real lower = dp.getLower(col);
            const Real upper = dp.getUpper(col);
            if (up ? bound <= lower : bound >= upper) {
                return false;
            }
            if (up ? bound > upper + kIntTol : bound < lower - kIntTol) {
                return true;
            }
            dp.pushCheckpoint();
            dp.setBound(col, up ? bound : lower, up ? upper : bound);
            const bool feasible = dp.propagate(problem_.num_rows);
            dp.popCheckpoint();
            return !feasible;
        };
        const auto* refutes = tightened != nullptr ? &propagation_refutes : nullptr;
        if (stable_branching) {
            const Int budget = strong_branching_enabled_ && strong_branch_budget_override >= 2
                                   ? strong_branch_budget_override
                                   : branching_rule_.strongBranchProbeBudget();
            auto deferred = branching_rule_.selectDeferred(
                lp, problem_, node_primals_out, current_lower, current_upper, probe_reference,
                budget, deferred_branching->telemetry, deferred_branching->probe_samples,
                node_scratch.strong_branch_probe_threads, refutes);
            branch_var = deferred.variable;
            selection.closed_sides = std::move(deferred.closed_sides);
            selection.refuted = deferred.refuted;
        } else {
            std::lock_guard<std::mutex> lock(branching_mutex_);
            const Int saved_budget = branching_rule_.strongBranchProbeBudget();
            if (strong_branching_enabled_ && strong_branch_budget_override >= 2 &&
                strong_branch_budget_override != saved_budget) {
                branching_rule_.setStrongBranchProbeBudget(strong_branch_budget_override);
            }
            const auto activity = use_conflicts && conflict_activity_branching_enabled_
                                      ? readableConflictScores(deferred_conflicts)
                                      : std::span<const Real>{};
            const BranchInferenceCoverage coverage{history, mapping,
                                                   branch_inference_coverage_stats_,
                                                   inference_branch_score_enabled_};
            const BranchCutoffComparison cutoff_comparison{
                cutoff_history, mapping, branch_cutoff_comparison_stats_,
                branch_cutoff_score_mode_ == BranchCutoffScoreMode::Score};
            // A portfolio arm past the first breaks near-ties among the
            // branching candidates as a restart phase does, under a seed of
            // its own (#800).
            const Int diversify_phase = node_scratch.restart_index + node_scratch.portfolio_arm;
            const std::uint64_t diversify_seed =
                heuristic_seed_ ^
                (static_cast<std::uint64_t>(node_scratch.portfolio_arm) * 0xd1b54a32d192ed03ULL);
            const BranchRestartDiversification diversification{diversify_seed, diversify_phase,
                                                               node.id};
            const BranchSelectionHistories branch_histories{
                history.empty() || node.depth == 0 ? nullptr : &coverage,
                cutoff_history.empty() || node.depth == 0 ||
                        branch_cutoff_score_mode_ == BranchCutoffScoreMode::Off
                    ? nullptr
                    : &cutoff_comparison,
                node_scratch.branch_dual_degeneracy,
                diversify_phase > 0 ? &diversification : nullptr,
                node.depth > 0 ? node_scratch.tree_branch_lookahead_probe_cap : 0};
            const Int saved_probe_threads = branching_rule_.strongBranchProbeThreads();
            if (node_scratch.strong_branch_probe_threads >= 0) {
                branching_rule_.setStrongBranchProbeThreads(
                    node_scratch.strong_branch_probe_threads);
            }
            // An earlier round of this node (#921) has spent probe iterations
            // that countProbeBudgetIterations() counts only after the node.
            branching_rule_.setSpentLpIterations(probe_budget_iterations_,
                                                 branching_stats_.strong_branch_probe_iters);
            selection = branching_rule_.selectWithBranchTrace(
                lp, problem_, node_primals_out, current_lower, current_upper, probe_reference,
                false, branching_stats_, activity, branch_histories,
                trace_scores ? &branch_trace : nullptr, refutes);
            branching_rule_.setStrongBranchProbeThreads(saved_probe_threads);
            if (strong_branching_enabled_ && strong_branch_budget_override >= 2 &&
                strong_branch_budget_override != saved_budget) {
                branching_rule_.setStrongBranchProbeBudget(saved_budget);
            }
            branch_var = selection.variable;
        }
        if (selection.refuted) {
            const auto [column, up, by] = *selection.refuted;
            switch (by) {
                case RefutedBy::Propagation:
                    ++node_stats.sides_refuted_by_propagation;
                    break;
                case RefutedBy::Lp:
                    ++node_stats.sides_refuted_by_lp;
                    break;
                case RefutedBy::Cutoff:
                    ++node_stats.sides_refuted_by_cutoff;
                    break;
            }
            const Int id = node.id;
            const Int parent_id = node.parent_id;
            const Real inherited_bound = node.lp_bound;
            auto [left, right] = createChildren(solvedNode(), column, node_primals_out[column]);
            BnbNode& live = up ? left : right;
            live.id = id;
            live.parent_id = parent_id;
            // This LP may lack rows behind the inherited bound (#827).
            live.lp_bound = std::max(node_obj_out, inherited_bound);
            // Its LP is no sample of a branching on this column.
            live.branch = {};
            live.parent_objective = -kInf;
            *tightened = std::move(live);
            return false;
        }
        Index baseline = selection.cutoff_baseline >= 0 ? selection.cutoff_baseline
                                                        : selection.inference_baseline;
        Index restart_baseline = selection.restart_baseline;
        if (use_conflicts && conflict_branch_override_enabled_ && !hybridBranchScore() &&
            !conflict_activity_branching_enabled_ && branch_var >= 0) {
            const auto scores = readableConflictScores(deferred_conflicts);
            const Index overridden = selectConflictAwareBranchVariable(
                scores, node_primals_out, current_lower, current_upper, branch_var,
                trace_scores ? &branch_trace : nullptr);
            (deferred_conflicts != nullptr ? deferred_conflicts->stats : conflict_stats_)
                .branch_score_overrides += overridden != branch_var;
            branch_var = overridden;
            if (baseline >= 0) {
                baseline = selectConflictAwareBranchVariable(
                    scores, node_primals_out, current_lower, current_upper, baseline);
            }
            if (restart_baseline >= 0) {
                restart_baseline = selectConflictAwareBranchVariable(
                    scores, node_primals_out, current_lower, current_upper, restart_baseline);
            }
        }
        // A portfolio arm's own tie-breaks are no restart's (#800).
        if (restart_baseline >= 0 && node_scratch.restart_index > 0) {
            ++search_stats_.restart_branch_eligible;
            search_stats_.restart_branch_last_phase = node_scratch.restart_index;
            if (branch_var != restart_baseline) {
                ++search_stats_.restart_branch_changes;
                if (search_stats_.restart_branch_changes == 1) {
                    search_stats_.first_restart_branch_phase = node_scratch.restart_index;
                    search_stats_.first_restart_branch_node_id = node.id;
                    search_stats_.first_restart_branch_baseline = restart_baseline;
                    search_stats_.first_restart_branch_variable = branch_var;
                }
            }
        }
        if (selection.inference_baseline >= 0) {
            branch_inference_coverage_stats_.recordArbitration(selection, branch_var, baseline);
        }
        if (selection.cutoff_baseline >= 0) {
            branch_cutoff_comparison_stats_.recordArbitration(selection, branch_var, baseline);
        }
    }
    if (branch_var < 0) {
        node_scratch.subtree_proof_qualified = false;
        return false;
    }
    if (!forced_branch) {
        branch_value = node_primals_out[branch_var];
    }

    const Int depth = node.depth;
    BnbNode solved_node = solvedNode();
    const Real estimate = solved_node.estimate;
    const Real child_bound = solved_node.lp_bound;
    auto [left, right] = createChildren(std::move(solved_node), branch_var, branch_value);
    left.lp_bound = child_bound;
    right.lp_bound = child_bound;
    // A side a probe closed is pruned on this bound without an LP. With LP
    // proofs it is solved, to learn from it.
    if (lp_cutoff && !use_lp_proofs) {
        for (auto* child : {&left, &right}) {
            const Real closed = selection.closedBound(branch_var, child == &right);
            node_stats.probe_closed_children += closed > -kInf;
            child->lp_bound = std::max(child->lp_bound, closed);
        }
    }
    left.parent_objective = children_reference_objective;
    right.parent_objective = children_reference_objective;
    // Children that inherit the clauses' bounds do not get them from the clauses
    // again, so any fingerprint at the child is of a new bound.
    left.parent_clause_bounds = right.parent_clause_bounds = inherit_bounds_ ? 0 : clause_bounds;
    left.estimate = right.estimate = estimate;

    children_out.push_back(std::move(left));
    children_out.push_back(std::move(right));
    emitSerialBranch(depth, branch_var, branch_trace, mapping);
    return true;
}

bool MipSolver::plungeBoundDegraded(Real child_bound, Real incumbent,
                                    const NodeQueue& queue) const {
    if (queue.empty()) {
        return false;
    }
    const Real best_bound = queue.bestBound();
    if (!std::isfinite(best_bound) || !std::isfinite(child_bound)) {
        return false;
    }
    const Real tolerance =
        plunge_gap_quotient_ && incumbent < kInf
            ? *plunge_gap_quotient_ * std::max<Real>(0.0, pruneBound(incumbent) - best_bound)
            : plunge_bound_quotient_ * std::max<Real>(1.0, std::abs(best_bound));
    return child_bound > best_bound + tolerance;
}

NodePolicy MipSolver::portfolioArmPolicy(Int arm, NodePolicy base) {
    // The tree's own policy first, then the others in turn; arms past the
    // list repeat it, told apart by their tie-break seeds.
    std::array<NodePolicy, 4> order{base, NodePolicy::DepthBiased, NodePolicy::BestEstimate,
                                    NodePolicy::BestFirst};
    std::size_t count = 1;
    for (std::size_t i = 1; i < order.size(); ++i) {
        if (order[i] != base) {
            order[count++] = order[i];
        }
    }
    return order[static_cast<std::size_t>(std::max<Int>(arm, 0)) % count];
}

void MipSolver::setSerialNodePolicyOverride(std::optional<NodePolicy> policy) {
    if (policy && *policy != NodePolicy::BestFirst && *policy != NodePolicy::BestEstimate &&
        *policy != NodePolicy::DepthBiased && *policy != NodePolicy::HybridEstimate) {
        throw std::invalid_argument("Unsupported serial node policy override");
    }
    serial_node_policy_override_ = policy;
}

void MipSolver::loadOnLpDefaults(DualSimplexSolver& fresh, const DualSimplexSolver& lp,
                                 const LpProblem& model) const {
    DualSimplexOptions options;
    options.stop_flag = lp.getOptions().stop_flag;
    options.deadline = lp.getOptions().deadline;
    options.final_primal_tolerance = 0.0;  // as in lpOptions()
    // Before load(), which scales by them.
    setLpPricingOptions(fresh, options, dual_retain_dse_weights_);
    fresh.load(model);
}

/// Add one run's counts to the total; the fixing rate is the last run's.
static void addSubMipStats(MipRootSubMipStats& total, const MipRootSubMipStats& run) {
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

void MipSolver::solveSerial(DualSimplexSolver& lp, NodeQueue& queue, Int& nodes_explored,
                            Int& total_lp_iters, double& total_work,
                            HeuristicRuntime& heuristic_runtime, SolutionPool& solution_pool,
                            Real& incumbent, std::vector<Real>& best_solution, Real root_bound,
                            const std::function<double()>& elapsed,
                            std::span<const Index> branch_history_col_mapping,
                            std::span<MipBranchInferenceStats> branch_inference_history,
                            LpProblem* conflict_global_rows, const LpProblem* reconvergence_model,
                            std::span<const Real> root_primals, SlackCutPool* slack_cuts,
                            NodeCutSeparator* node_cuts) {
    std::vector<Real> current_lower = problem_.col_lower;
    std::vector<Real> current_upper = problem_.col_upper;
    std::vector<Index> root_symmetry_tightened;
    double root_symmetry_work = 0.0;
    if (!enforceSymmetryBounds(current_lower, current_upper, &root_symmetry_tightened,
                               &root_symmetry_work)) {
        branch_subtree_history_.clear();
        if (verbose_) {
            log_.log("Symmetry propagation detected infeasible root bounds.\n");
        }
        return;
    }
    for (Index j : root_symmetry_tightened) {
        lp.setColBounds(j, current_lower[j], current_upper[j]);
    }
    total_work += root_symmetry_work;
    // Look-ahead work is reported but does not expand the tree heuristic budget.
    const auto reportedWork = [&] {
        return total_work + branching_stats_.tree_lookahead.lp_work_units;
    };
    const auto reportedIterations = [&] {
        return total_lp_iters + branching_stats_.tree_lookahead.lp_iterations;
    };
    std::vector<Index> touched_vars;
    double last_log_time = -kLogInterval;  // ensure first node is logged
    uint64_t det_log_next_tick = 1000000;
    touched_vars.reserve(problem_.num_cols);
    NodeWorkStats node_stats;
    NodeScratch node_scratch;
    if (directional_inference_enabled_) {
        if (branch_history_col_mapping.empty()) {
            branch_inference_stats_.resize(problem_.num_cols);
        }
        node_scratch.branch_inference = &branch_inference_stats_;
    }
    node_scratch.branch_inference_history = branch_inference_history;
    node_scratch.branch_cutoff_history = branch_cutoff_stats_;
    node_scratch.branch_dual_degeneracy =
        branch_dual_degeneracy_enabled_ ? &branch_dual_degeneracy_stats_ : nullptr;
    node_scratch.tree_branch_lookahead_probe_cap = tree_branch_lookahead_probe_cap_;
    node_scratch.branch_history_col_mapping = branch_history_col_mapping;
    node_scratch.conflict_global_rows = conflict_global_rows;
    node_scratch.conflict_proof_rows = conflict_global_rows;
    node_scratch.reconvergence_model = reconvergence_model;
    node_scratch.slack_cuts = slack_cuts;
    if (reconvergence_model != nullptr) {
        node_cuts = nullptr;  // Its rows are not among the TreeRows.
    }
    node_scratch.node_cuts = node_cuts;
    std::optional<TreeRows> tree_rows;
    if (node_cuts != nullptr) {
        node_scratch.tree_rows = &tree_rows.emplace(lp.numRows());
    }
    node_scratch.root_bound = root_bound;
    auto& reconvergence_pool = node_scratch.reconvergence_pool;
    if (reconvergence_model != nullptr) {
        // The proof arrives from an infeasible node, so there is no LP point
        // for efficacy ranking. Keep distinct checked rows, even parallel ones.
        reconvergence_pool.setMinEfficacy(0.0);
        reconvergence_pool.setParallelismThreshold(kInf);
    }
    Index reconvergence_installed = 0;
    const bool submip_rins = submip_rins_enabled_ && root_submips_enabled_ &&
                             root_submip_level_ < kMaxRootSubMipLevel &&
                             subMipHeuristicsHandleModel();
    root_submip_history_.root_lp_iterations = root_submip_history_.lp_iterations;
    Int tree_node_lp_iters = 0;
    Int tree_leaves = 0;
    std::optional<Int> last_submip_rins_node;
    Int submip_rins_failures = 0;  // Calls in a row without an incumbent.
    Int rins_calls = 0;
    Int rins_solves = 0;
    Int rins_found = 0;
    Int rins_skip_no_inc = 0;
    Int rins_skip_few_fix = 0;
    Int rins_fixed_sum = 0;
    Int nodes_since_incumbent = 0;
    Int last_restart_node = nodes_explored;
    Int restart_min_nodes = restart_stagnation_nodes_;
    Int last_bench_restart_node = nodes_explored;
    double restart_seconds = 0.0;
    const bool budget_restarts = restart_overhead_.limit.has_value();
    std::optional<Int> last_incumbent_node;
    if (budget_restarts && std::isfinite(incumbent)) {
        last_incumbent_node = nodes_explored;
    }

    auto* policy_stats =
        serial_node_policy_override_ && !queue.empty() ? &serial_node_policy_stats_ : nullptr;
    const Real initial_proof_bound = policy_stats ? queue.bestBound() : kInf;
    std::optional<SubtreeHistory> subtree_history;
    if (!branch_subtree_history_.empty()) {
        subtree_history.emplace(branch_subtree_history_, branch_history_col_mapping);
        // These entries come directly from the root. Their stored parent ID
        // can also be the first child's queue ID, so use no tracked parent.
        queue.visitQueuedNodes(
            [&](const BnbNode& node) { subtree_history->open(node.id, -1, node.branch); });
    }
    const bool observe_node_proofs = policy_stats || subtree_history;
    const auto pruneQueue = [&] {
        const Int previous_size = policy_stats ? queue.size() : 0;
        if (subtree_history) {
            for (Int id : queue.pruneWithIds(pruneBound(incumbent))) {
                subtree_history->pruned(id);
            }
        } else {
            queue.prune(pruneBound(incumbent));
        }
        if (policy_stats) {
            policy_stats->nodes_pruned_from_queue += previous_size - queue.size();
        }
    };
    const auto recordIncumbent = [&] {
        if (budget_restarts) {
            last_incumbent_node = nodes_explored;
        }
        if (policy_stats) {
            ++policy_stats->incumbents_accepted;
        }
        pruneQueue();
    };

    // Plunge (dive) state. Plunging mirrors the sibling-cache gate: it only
    // applies to the serial tree search. plunge_target_id is the queued child
    // to dive into next; plunge_depth counts consecutive dives.
    const bool plunge_enabled = (plunge_max_depth_ > 0 && num_threads_ <= 1);
    Int plunge_target_id = -1;
    Int plunge_depth = 0;
    // Picks from the queue since the last best-bound node (setBestBoundInterval).
    Int picks_since_best_bound = 0;
    // Dive for a first incumbent (setIncumbentDive): the dive's open nodes, the
    // next one last, and the nodes it has processed.
    const bool incumbent_dive_enabled = incumbent_dive_nodes_ > 0 && num_threads_ <= 1;
    std::vector<Int> dive_open;
    Int dive_nodes = 0;
    Int stalled_nodes = 0;  // In a row (setStallNodeLimit).

    while (!queue.empty()) {
        if (nodes_explored + root_submip_history_.nodes >= node_limit_) {
            if (subtree_history) {
                // The cap stops search before its next prune pass. Account
                // for the actual pending branches without changing the queue.
                subtree_history->recordNodeLimit();
            }
            if (verbose_) {
                log_.log("Node limit reached.\n");
            }
            break;
        }
        if (elapsed() >= time_limit_) {
            if (verbose_) {
                log_.log("Time limit reached.\n");
            }
            break;
        }

        if (takeGpuPoint(/*in_tree=*/true)) {
            recordIncumbent();
            nodes_since_incumbent = 0;
            stalled_nodes = 0;
        }
        if (incumbent < kInf) {
            pruneQueue();
            if (queue.empty()) {
                break;
            }
        }
        // After the pruning, so that a tree it closes still counts as searched.
        if (stall_node_limit_ > 0 && stalled_nodes >= stall_node_limit_) {
            search_stats_.stall_limit_reached = true;
            if (subtree_history) {
                subtree_history->recordNodeLimit();
            }
            if (verbose_) {
                log_.log("Stall limit reached.\n");
            }
            break;
        }

        if (lpIterationsLeft(total_lp_iters) <= 0.0) {
            search_stats_.lp_iteration_limit_reached = true;
            if (subtree_history) {
                subtree_history->recordNodeLimit();
            }
            if (verbose_) {
                log_.log("LP iteration limit reached.\n");
            }
            break;
        }

        Real best_bound = queue.bestBound();
        if (rapid_learning_bench_stats_ && (nodes_explored == 1 || nodes_explored % 128 == 0)) {
            const Real proof_bound =
                std::min({best_bound, incumbent, lp_stats_.dropped_node_bound});
            log_.log("Rapid bench bound: node=%d lp_iters=%d seconds=%.9g value=%.17g\n",
                     nodes_explored, total_lp_iters, elapsed(), log_obj_sign_ * proof_bound);
        }
        if (gapClosed(incumbent, best_bound)) {
            if (verbose_) {
                log_.log("Gap tolerance reached.\n");
            }
            break;
        }

        const NodePolicy target_policy = serial_node_policy_override_.value_or(
            selectSearchPolicy(search_profile_, nodes_since_incumbent));
        if (queue.policy() != target_policy) {
            queue.setPolicy(target_policy);
            ++search_stats_.policy_switches;
        }

        const bool allow_restarts =
            (search_profile_ == SearchProfile::Aggressive) || restarts_enabled_;
        const bool conflict_restart = conflict_restart_threshold_ > 0 &&
                                      conflict_restart_activity_ >= conflict_restart_threshold_;
        const bool stagnation_restart =
            allow_restarts && nodes_since_incumbent >= restart_stagnation_nodes_;
        const bool triggered =
            (stagnation_restart || conflict_restart) && search_profile_ != SearchProfile::Stable;
        const bool large_frontier = queue.size() > restart_keep_nodes_;
        const bool spaced =
            !geometric_restarts_enabled_ || nodes_explored - last_restart_node >= restart_min_nodes;
        if (budget_restarts && search_profile_ != SearchProfile::Stable) {
            if (triggered && !large_frontier) {
                ++restart_overhead_stats_.skipped_small_frontier;
            } else if (!triggered && allow_restarts && last_incumbent_node &&
                       nodes_explored - *last_incumbent_node < restart_stagnation_nodes_) {
                ++restart_overhead_stats_.skipped_recent_progress;
            }
        }

        Int incumbent_restart_id = -1;
        std::optional<OverheadBudget::Phase> restart_phase;
        std::uint64_t preparation_work = 0;
        bool prepared = triggered && large_frontier && spaced;
        const bool measure_restart = rapid_learning_bench_stats_ && prepared;
        const double restart_started = measure_restart ? elapsed() : 0.0;
        if (prepared && budget_restarts) {
            const auto now = Deadline::Clock::now();
            restart_phase = restart_overhead_.start(timeLeft(now), now);
            prepared = restart_phase->canStart();
            if (prepared) {
                preparation_work = 1;
            }
        }
        const bool has_incumbent = incumbent < kInf && !best_solution.empty();
        if (prepared && incumbent_guided_restarts_enabled_ && has_incumbent) {
            std::optional<NodeQueue::IncumbentScanBudget> scan;
            if (restart_phase) {
                scan.emplace(restart_phase->deadline, restart_phase->work_left - preparation_work);
            }
            incumbent_restart_id = queue
                                       .incumbentCompatibleId(best_solution, problem_.col_type,
                                                              scan ? &*scan : nullptr)
                                       .value_or(-1);
            if (scan) {
                preparation_work += scan->visits;
                prepared = !scan->stopped;
            }
        }
        const auto preparation_end =
            restart_phase ? Deadline::Clock::now() : Deadline::Clock::time_point{};
        const bool preparation_expired =
            restart_phase && restart_phase->deadline.passed(preparation_end);
        const bool solve_expired = restart_phase && timeLeft(preparation_end) <= 0.0;
        if (restart_phase && (!prepared || preparation_expired || solve_expired)) {
            prepared = false;
            incumbent_restart_id = -1;
            if (!solve_expired) {
                ++restart_overhead_stats_.skipped_budget;
            }
        }
        const Int required_spacing = geometric_restarts_enabled_ ? restart_min_nodes : 0;
        if (prepared) {
            // Exact-safe restart: reset the queue policy without discarding any
            // unexplored nodes. Dropping queued nodes would turn restart into a
            // heuristic truncation and can produce invalid "optimal" claims.
            const Int open = queue.size();
            queue.setPolicy(serial_node_policy_override_.value_or(NodePolicy::BestFirst));
            search_stats_.restart_nodes_dropped += open - queue.size();
            ++search_stats_.restarts;
            if (restart_branch_diversification_enabled_) {
                node_scratch.restart_index = search_stats_.restarts;
            }
            if (geometric_restarts_enabled_) {
                last_restart_node = nodes_explored;
                constexpr Int max_nodes = std::numeric_limits<Int>::max();
                restart_min_nodes += std::min(restart_min_nodes, max_nodes - restart_min_nodes);
            }
            if (conflict_restart) {
                ++search_stats_.conflict_restarts;
                search_stats_.last_conflict_restart_activity = conflict_restart_activity_;
            }
            conflict_restart_activity_ = 0.0;
            if (policy_stats) {
                ++policy_stats->restarts;
            }
            nodes_since_incumbent = 0;
            // A restart resets node selection, so abandon any pending dive. The
            // target child stays in the queue and is selected by policy again.
            plunge_target_id = -1;
            plunge_depth = 0;
            dive_open.clear();
            if (incumbent_guided_restarts_enabled_) {
                if (!has_incumbent) {
                    ++search_stats_.incumbent_restart_no_incumbent;
                } else if (incumbent_restart_id < 0) {
                    ++search_stats_.incumbent_restart_no_match;
                }
            }
        }
        if (restart_phase && preparation_work > 0) {
            restart_overhead_.charge(*restart_phase, Deadline::Clock::now(), preparation_work);
        }
        if (measure_restart) {
            restart_seconds += elapsed() - restart_started;
            if (prepared) {
                log_.log(
                    "Rapid bench restart: node=%d conflict=%d spacing=%d required=%d open=%d\n",
                    nodes_explored, conflict_restart, nodes_explored - last_bench_restart_node,
                    required_spacing, queue.size());
                last_bench_restart_node = nodes_explored;
            }
        }
        if (solve_expired) {
            if (verbose_) {
                log_.log("Time limit reached.\n");
            }
            break;
        }

        BnbNode node;
        bool plunged_into_node = false;
        const bool dive_for_incumbent = incumbent_dive_enabled && incumbent == kInf;
        bool continued_dive = false;
        if (dive_for_incumbent && !dive_open.empty()) {
            // Without an incumbent nothing prunes the queue, so it still holds
            // every open node of the dive.
            node = std::move(queue.popById(dive_open.back()).value());
            dive_open.pop_back();
            continued_dive = true;
        } else if (plunge_target_id >= 0) {
            auto plunge_node = queue.popById(plunge_target_id);
            plunge_target_id = -1;
            if (plunge_node.has_value()) {
                node = std::move(*plunge_node);
                plunged_into_node = true;
                ++plunge_depth;
                ++search_stats_.plunge_nodes;
            } else {
                // The child was pruned by an improved incumbent before we could
                // dive into it: backtrack to the queue.
                ++search_stats_.plunge_backtracks_infeasible;
                plunge_depth = 0;
            }
        }
        if (!plunged_into_node && !continued_dive) {
            // As HiGHS's prepareNodes: a pick as good as the best-bound node, in bound
            // and depth, counts as one.
            const BnbNode* const best = best_bound_interval_ > 0
                                            ? queue.find(queue.nextId(NodePolicy::BestFirst))
                                            : nullptr;
            const Int best_id = best != nullptr ? best->id : -1;
            const Int best_depth = best != nullptr ? best->depth : -1;
            if (incumbent_restart_id >= 0) {
                const Int policy_id = queue.nextId();
                node = std::move(queue.popById(incumbent_restart_id).value());
                ++search_stats_.incumbent_restart_selections;
                if (node.id != policy_id && search_stats_.incumbent_restart_promotions++ == 0) {
                    search_stats_.first_incumbent_restart_promoted_id = node.id;
                    search_stats_.first_incumbent_restart_policy_id = policy_id;
                    search_stats_.first_incumbent_restart_pool_objective =
                        solution_pool.bestObjective();
                }
            } else if (best != nullptr && picks_since_best_bound >= best_bound_interval_) {
                node = std::move(queue.popById(best_id).value());
                ++search_stats_.best_bound_picks;
            } else {
                node = queue.pop();
            }
            if (node.id == best_id || (node.lp_bound == best_bound && node.depth == best_depth)) {
                picks_since_best_bound = 0;
            }
            ++picks_since_best_bound;
        }
        if (dive_for_incumbent) {
            if (!continued_dive) {
                dive_nodes = 0;
                ++search_stats_.incumbent_dives;
            }
            ++dive_nodes;
            ++search_stats_.incumbent_dive_nodes;
        }
        const Int strong_budget = computeStrongBranchBudget(
            search_profile_, node.depth, nodes_since_incumbent, restart_stagnation_nodes_);
        // Install between nodes, after the previous node's local rows have
        // been removed. Existing open-node bounds remain valid lower bounds.
        for (; reconvergence_installed < reconvergence_pool.size(); ++reconvergence_installed) {
            const auto& cut = reconvergence_pool[reconvergence_installed];
            constexpr std::array<Index, 1> starts{0};
            lp.addRows(starts, cut.indices, cut.values, std::span(&cut.lower, 1),
                       std::span(&cut.upper, 1));
            if (conflict_global_rows != nullptr) {
                appendCertificateRow(*conflict_global_rows, cut.indices, cut.values, cut.lower,
                                     cut.upper);
            }
            ++conflict_stats_.reconvergence_cuts_added;
        }
        ++search_stats_.strong_budget_updates;
        ++nodes_explored;
        // As HiGHS, a node dived into is not counted either way.
        if (!plunged_into_node && !continued_dive) {
            const bool stalled = incumbent < kInf && node.estimate >= pruneBound(incumbent);
            stalled_nodes = stalled ? stalled_nodes + 1 : 0;
        }
        if (policy_stats) {
            ++policy_stats->nodes_selected;
        }

        std::vector<BnbNode> children;
        Real node_obj = 0.0;
        std::vector<Real> node_primals;
        Int node_iters = 0;
        double node_work = 0.0;
        Int node_int_inf = -1;

        const Int dropped_before = observe_node_proofs ? lp_stats_.nodes_dropped_no_verdict +
                                                             lp_stats_.nodes_dropped_time_limit
                                                       : 0;
        const Int retries_before = subtree_history ? lp_stats_.node_lp_no_verdict : 0;
        node_scratch.subtree_proof_qualified = true;
        node_scratch.from_queue = !plunged_into_node && !continued_dive;
        bool branched =
            processNode(lp, node, incumbent, children, node_obj, node_primals, node_iters,
                        node_work, current_lower, current_upper, touched_vars, node_scratch,
                        node_stats, node_int_inf, strong_budget);
        const bool dropped = observe_node_proofs && lp_stats_.nodes_dropped_no_verdict +
                                                            lp_stats_.nodes_dropped_time_limit !=
                                                        dropped_before;
        if (policy_stats && children.empty() && !dropped) {
            ++policy_stats->nodes_closed;
        }
        if (branched) {
            offerLpPoint(node_primals, /*in_tree=*/true);
        }
        total_lp_iters += node_iters;
        tree_node_lp_iters += node_iters;
        if (node_cuts != nullptr) {
            node_cuts->countLpIterations(node_iters);
        }
        countProbeBudgetIterations(node_iters);
        total_work += node_work;
        bool improved_this_node = false;
        // Until the node's children are in the queue, what is open is the queue
        // and them, or the node itself while its integral point is yet to be
        // taken: the queue alone can read as a closed gap (#887).
        const auto log_unqueued = [&](bool new_incumbent, double log_elapsed, Int int_inf) {
            Int open = queue.size() + static_cast<Int>(children.size());
            Real bound =
                std::min(queue.empty() ? kInf : queue.bestBound(), lp_stats_.dropped_node_bound);
            for (const auto& child : children) {
                bound = std::min(bound, child.lp_bound);
            }
            if (!branched && node_int_inf == 0 && !node_primals.empty() && node_obj < incumbent) {
                ++open;
                bound = std::min(bound, node_obj);
            }
            if (bound == kInf) {
                bound = incumbent < kInf ? incumbent : root_bound;
            }
            logProgress(nodes_explored, open, reportedIterations(), incumbent, bound, log_elapsed,
                        new_incumbent, int_inf);
        };

        WorkerHeuristicContext heur_ctx{
            .problem = problem_,
            .lp = lp,
            .primals = node_primals,
            .node_count = nodes_explored,
            .int_inf = node_int_inf,
            .node_objective = node_obj,
            .incumbent = incumbent,
            .incumbent_values = std::span<const Real>(best_solution.data(), best_solution.size()),
            .thread_id = 0,
            .total_work_units = total_work,
        };
        auto heur_outcome = heuristic_runtime.runTreeWorker(heur_ctx);
        if (heur_outcome.attempted) {
            ++rins_calls;
            if (heur_outcome.executed_solve) {
                ++rins_solves;
            }
            if (heur_outcome.skipped_no_incumbent) {
                ++rins_skip_no_inc;
            }
            if (heur_outcome.skipped_few_fixes) {
                ++rins_skip_few_fix;
            }
            rins_fixed_sum += heur_outcome.fixed_count;
        }
        total_lp_iters += heur_outcome.lp_iterations;
        total_work += heur_outcome.work_units;

        if (heur_outcome.improved && heur_outcome.solution.has_value() &&
            heur_outcome.solution->objective < incumbent &&
            isAcceptableIncumbent(heur_outcome.solution->values)) {
            incumbent = heur_outcome.solution->objective;
            best_solution = std::move(heur_outcome.solution->values);
            solution_pool.submit({best_solution, incumbent}, "rins", 0);
            ++rins_found;
            const double log_elapsed =
                (parallel_mode_ == ParallelMode::Deterministic)
                    ? static_cast<double>(workUnitTicks(reportedWork())) * 1e-6
                    : elapsed();
            log_unqueued(true, log_elapsed, node_int_inf);
            recordIncumbent();
            nodes_since_incumbent = 0;
            improved_this_node = true;
        }

        // HiGHS's RINS (#870), at nodes taken from the queue, not in a plunge.
        tree_leaves += children.empty() ? 1 : 0;
        const bool submip_rins_due =
            !last_submip_rins_node ||
            nodes_explored - *last_submip_rins_node >= subMipRinsSpacing(submip_rins_failures);
        if (submip_rins && submip_rins_due && branched && node_scratch.from_queue &&
            incumbent < kInf && timeLeft() > 0.0) {
            Real open_weight = queue.openWeight();
            for (const auto& child : children) {
                open_weight += std::ldexp(1.0, -child.depth);
            }
            const auto allowed = [&](Int rins_iterations) {
                return treeHeuristicAllowed(subMipRinsEffort(total_lp_iters + rins_iterations,
                                                             tree_node_lp_iters, tree_leaves,
                                                             nodes_explored, open_weight));
            };
            const bool has_room = allowed(0);
            if (has_room && best_solution.empty() && restart_guide_.empty()) {
                // A caller's cutoff has no point. Logged once, or it would be
                // at nearly every node.
                if (submip_rins_stats_.skipped_no_point++ == 0 && verbose_) {
                    log_.log("Sub-MIP RINS: skipped from node=%d, the incumbent has no point\n",
                             nodes_explored);
                }
            } else if (has_room) {
                const Real before = incumbent;
                Real charge_limit = kInf;
                if (submip_rins_iteration_limit_ && root_submip_level_ == 0) {
                    const auto effort = subMipRinsEffort(total_lp_iters, tree_node_lp_iters,
                                                         tree_leaves, nodes_explored, open_weight);
                    charge_limit = std::max(kSubMipRinsCallFloor,
                                            treeHeuristicLimit(effort) - effort.heuristic);
                }
                work_before_submip_ = searchWork(total_work);
                runSubMipRins(lp, node_primals, root_primals, nodes_explored, total_lp_iters,
                              allowed, charge_limit, solution_pool, incumbent, best_solution);
                auto& s = last_submip_rins_stats_;
                if (s.ran) {
                    last_submip_rins_node = nodes_explored;
                    submip_rins_failures = incumbent < before ? 0 : submip_rins_failures + 1;
                    s.tree_calls = 1;
                    addSubMipStats(submip_rins_stats_, s);
                }
                total_lp_iters += s.lp_iterations;
                total_work += s.work_units;
                if (verbose_ && s.ran) {
                    log_.log(
                        "Sub-MIP RINS: node=%d dive_nodes=%d backtracks=%d sub_mips=%d "
                        "stalled=%d lp_limited=%d sub_mip_nodes=%d plunge_nodes=%d "
                        "fixing_rate=%.3f incumbents=%d "
                        "lp_iters=%d "
                        "work=%.3f "
                        "incumbent=%.10g time=%.2f%s\n",
                        nodes_explored, s.dive_nodes, s.backtracks, s.sub_mips, s.sub_mips_stalled,
                        s.sub_mips_lp_limited, s.sub_mip_nodes, s.sub_mip_plunge_nodes,
                        s.fixing_rate, s.incumbents, s.lp_iterations, s.work_units,
                        log_obj_sign_ * incumbent, elapsed(),
                        s.stopped_at_lp_allowance ? " (LP allowance)" : "");
                }
                if (incumbent < before) {
                    recordIncumbent();
                    nodes_since_incumbent = 0;
                    improved_this_node = true;
                }
            }
        }

        if (verbose_) {
            if (parallel_mode_ == ParallelMode::Deterministic) {
                const uint64_t cur_ticks = workUnitTicks(reportedWork());
                if (cur_ticks >= det_log_next_tick || nodes_explored <= 1) {
                    while (cur_ticks >= det_log_next_tick) {
                        det_log_next_tick += 1000000;
                    }
                    log_unqueued(false, static_cast<double>(cur_ticks) * 1e-6, node_int_inf);
                }
            } else {
                // Log progress periodically (time-based).
                double now = elapsed();
                if (now - last_log_time >= kLogInterval || nodes_explored <= 1) {
                    log_unqueued(false, now, node_int_inf);
                    last_log_time = now;
                }
            }
        }

        if (!branched && !node_primals.empty() && node_int_inf == 0) {
            if (node_obj < incumbent && isAcceptableIncumbent(node_primals)) {
                incumbent = node_obj;
                best_solution = node_primals;
                solution_pool.submit({best_solution, incumbent}, "tree_integral", 0);
                const double log_elapsed =
                    (parallel_mode_ == ParallelMode::Deterministic)
                        ? static_cast<double>(workUnitTicks(reportedWork())) * 1e-6
                        : elapsed();
                log_unqueued(true, log_elapsed, 0);
                recordIncumbent();
                nodes_since_incumbent = 0;
                improved_this_node = true;
            }
        }

        if (branched && !children.empty()) {
            sibling_branch_cache_[node.id] = children.front().branch.variable;
            if (static_cast<Int>(sibling_branch_cache_.size()) > 4096) {
                sibling_branch_cache_.clear();
            }
        }
        // Decide whether to dive into one child next, or backtrack to the queue.
        Int plunge_child_slot = -1;
        bool plunge_leaf = false;
        Int dive_child_slot = -1;
        if (dive_for_incumbent && incumbent == kInf) {
            dive_child_slot = selectDiveChild(children, node_primals, root_primals);
            if (children.empty()) {
                if (dive_nodes >= incumbent_dive_nodes_) {
                    dive_open.clear();
                } else if (!dive_open.empty()) {
                    ++search_stats_.incumbent_dive_backtracks;
                }
            }
        } else if (plunge_enabled) {
            if (branched && !children.empty()) {
                const Int candidate = selectPlungeChild(children, node_primals);
                const Real candidate_bound =
                    children[static_cast<std::size_t>(std::max<Int>(0, candidate))].lp_bound;
                if (plunge_depth >= plunge_max_depth_) {
                    ++search_stats_.plunge_backtracks_depth;
                    plunge_leaf = true;
                } else if (plungeBoundDegraded(candidate_bound, incumbent, queue)) {
                    ++search_stats_.plunge_backtracks_bound;
                    plunge_leaf = true;
                } else {
                    plunge_child_slot = candidate;
                }
            } else if (plunged_into_node) {
                // Infeasible, pruned by the incumbent, or integral: no child to
                // dive into.
                ++search_stats_.plunge_backtracks_infeasible;
                plunge_leaf = true;
            }
            if (plunge_leaf) {
                plunge_depth = 0;
            }
        }

        Int dive_child_id = -1;
        for (std::size_t ci = 0; ci < children.size(); ++ci) {
            const auto branch = children[ci].branch;
            const Int child_id = queue.push(std::move(children[ci]));
            if (subtree_history) {
                subtree_history->open(child_id, node.id, branch);
            }
            if (static_cast<Int>(ci) == plunge_child_slot) {
                plunge_target_id = child_id;
            }
            if (static_cast<Int>(ci) == dive_child_slot) {
                dive_child_id = child_id;
            } else if (dive_child_slot >= 0) {
                dive_open.push_back(child_id);
            }
        }
        if (dive_child_id >= 0) {
            dive_open.push_back(dive_child_id);
        }
        if (subtree_history) {
            subtree_history->processed(node.id, node_iters,
                                       node_scratch.subtree_proof_qualified && !dropped &&
                                           retries_before == lp_stats_.node_lp_no_verdict);
        }

        // Plunge leaf: try the cheap rounding heuristic on this node's LP
        // solution before backtracking.
        if (plunge_leaf && node_int_inf > 0 && !node_primals.empty()) {
            ++search_stats_.plunge_rounding_calls;
            RoundingHeuristic rounding;
            auto rounded = rounding.run(problem_, lp, node_primals, incumbent);
            if (rounded.has_value() && rounded->objective < incumbent &&
                isAcceptableIncumbent(rounded->values)) {
                ++search_stats_.plunge_rounding_improvements;
                incumbent = rounded->objective;
                best_solution = std::move(rounded->values);
                solution_pool.submit({best_solution, incumbent}, "plunge_rounding", 0);
                const double log_elapsed =
                    (parallel_mode_ == ParallelMode::Deterministic)
                        ? static_cast<double>(workUnitTicks(reportedWork())) * 1e-6
                        : elapsed();
                logProgress(nodes_explored, queue.size(), reportedIterations(), incumbent,
                            std::min(queue.empty() ? incumbent : queue.bestBound(),
                                     lp_stats_.dropped_node_bound),
                            log_elapsed, true, node_int_inf);
                recordIncumbent();
                nodes_since_incumbent = 0;
                improved_this_node = true;
            }
        }

        if (!improved_this_node) {
            ++nodes_since_incumbent;
        }
    }

    if (rapid_learning_bench_stats_) {
        log_.log("Rapid bench phase: name=restart seconds=%.9g\n", restart_seconds);
    }
    if (policy_stats &&
        (policy_stats->nodes_selected > 0 || policy_stats->nodes_pruned_from_queue > 0)) {
        policy_stats->policy = serial_node_policy_override_;
        const Real dropped_bound = lp_stats_.dropped_node_bound;
        const bool dropped_open = dropped_bound < pruneBound(incumbent);
        const Real queued_bound = queue.empty() ? incumbent : queue.bestBound();
        const Real final_proof_bound =
            dropped_open ? std::min(queued_bound, dropped_bound) : queued_bound;
        if (std::isfinite(initial_proof_bound) && std::isfinite(final_proof_bound)) {
            policy_stats->proof_bound_improvement = final_proof_bound - initial_proof_bound;
        }
        policy_stats->proof_completed = queue.empty() && !dropped_open;
    }

    if (submip_rins) {
        submip_rins_effort_ = subMipRinsEffort(total_lp_iters, tree_node_lp_iters, tree_leaves,
                                               nodes_explored, queue.openWeight());
    }
    total_lp_iters = reportedIterations();
    total_work = reportedWork();
    mergeNodeWorkStats(node_stats);

    if (verbose_ && rins_calls > 0) {
        double avg_fixed = static_cast<double>(rins_fixed_sum) / static_cast<double>(rins_calls);
        log_.log(
            "RINS(serial): calls=%d solves=%d found=%d avg_fixed=%.1f "
            "skip_no_inc=%d skip_few_fix=%d\n",
            rins_calls, rins_solves, rins_found, avg_fixed, rins_skip_no_inc, rins_skip_few_fix);
    }
}

#ifdef MIPX_HAS_TBB
void MipSolver::solveParallel(const DualSimplexSolver& root_lp, NodeQueue& queue,
                              Int& nodes_explored, Int& total_lp_iters, double& total_work,
                              HeuristicRuntime& heuristic_runtime, SolutionPool& solution_pool,
                              Real& incumbent, std::vector<Real>& best_solution, Real root_bound,
                              const std::function<double()>& elapsed, const LpProblem* proof_rows) {
    // With parallel_root_cuts_ each worker's LP starts as the root LP the
    // queue's nodes come from: the model's rows, then the root cuts in the
    // root LP's order, and the root basis. Without it the workers hold the
    // model's rows only and search a weaker relaxation than the one the root
    // solved (#807); a root basis over cuts then fits no worker, and setBasis
    // ignores it.
    const LpRowBatch root_cut_rows =
        parallel_root_cuts_ ? copyRowsFrom(root_lp, problem_.num_rows) : LpRowBatch{};
    // The proof rows must match the workers' first rows.
    if (proof_rows != nullptr &&
        (proof_rows->num_rows !=
             problem_.num_rows + static_cast<Index>(root_cut_rows.starts.size()) ||
         proof_rows->num_cols != problem_.num_cols)) {
        assert(false && "parallel proof rows differ from the workers'");
        proof_rows = nullptr;
    }
    const auto root_lp_basis = root_lp.getBasis();
    const auto loadWorkerLp = [&](DualSimplexSolver& lp) {
        setLpPricingOptions(lp, lpOptions(), dual_retain_dse_weights_);
        lp.load(problem_);
        lp.addRows(root_cut_rows.starts, root_cut_rows.col_indices, root_cut_rows.values,
                   root_cut_rows.lower, root_cut_rows.upper);
        lp.setVerbose(false);
        setLpDeadline(lp, Deadline::after(timeLeft()));
        lp.setBasis(root_lp_basis);
    };
    // Shared state protected by mutexes.
    std::mutex incumbent_mutex;
    std::atomic<Int> atomic_nodes{nodes_explored};
    std::atomic<Int> atomic_lp_iters{total_lp_iters};
    AtomicWorkUnits atomic_work;
    atomic_work.count(workUnitTicks(total_work));
    std::atomic<bool> should_stop{false};
    constexpr uint64_t kDetHeurGateQuantumTicks = 50000;  // 5e-2 deterministic work units
    constexpr uint64_t kDetLogQuantumTicks = 1000000;     // 1.0 deterministic work units
    std::atomic<uint64_t> det_heur_next_tick{kDetHeurGateQuantumTicks};
    std::mutex stats_mutex;
    Int rins_calls = 0;
    Int rins_solves = 0;
    Int rins_found = 0;
    Int rins_skip_no_inc = 0;
    Int rins_skip_few_fix = 0;
    Int rins_fixed_sum = 0;

    // Each thread needs its own LP solver instance.
    Int requested_threads = num_threads_;
    Int actual_threads =
        std::min(requested_threads, static_cast<Int>(std::thread::hardware_concurrency()));
    if (actual_threads < 1) {
        actual_threads = 1;
    }

    if (parallel_mode_ == ParallelMode::Deterministic) {
        struct DeterministicWorkerContext {
            DualSimplexSolver lp;
            std::vector<Real> current_lower;
            std::vector<Real> current_upper;
            std::vector<Index> touched_vars;
            NodeScratch node_scratch;
            NodeWorkStats node_stats;
            Int rins_calls = 0;
            Int rins_solves = 0;
            Int rins_found = 0;
            Int rins_skip_no_inc = 0;
            Int rins_skip_few_fix = 0;
            Int rins_fixed_sum = 0;
        };

        struct DeterministicTask {
            Int arm = 0;
            Int worker_id = 0;
            Int node_num = 0;
            Int strong_branch_budget = -1;
            BnbNode node;
            bool branched = false;
            std::vector<BnbNode> children;
            Real node_obj = 0.0;
            std::vector<Real> node_primals;
            Int node_iters = 0;
            double node_work = 0.0;
            Int node_int_inf = -1;
            DeferredBranching branching;
            MipTreePresolveStats tree_presolve;
            DeferredConflicts conflicts;
            std::vector<Cut> tree_cut_proposals;
        };
        const bool parallel_conflicts = parallelConflictsActive();
        // The shared tree cut pool (#796): admitted in task order after each
        // batch, appended to every worker's LP before the next one, so all
        // workers' LPs hold their first rows and then the pool's, in order.
        const bool tree_cut_pool = parallelTreeCutsActive();
        std::vector<Cut> shared_tree_cuts;
        std::size_t synced_tree_cuts = 0;
        // A worker's LP proofs read rows matching its LP's global rows, so
        // with the pool they read a copy that the admitted rows extend.
        std::optional<LpProblem> pool_proof_rows;
        if (tree_cut_pool && parallel_conflicts && proof_rows != nullptr) {
            pool_proof_rows = *proof_rows;
        }
        const LpProblem* worker_proof_rows = !parallel_conflicts ? nullptr
                                             : pool_proof_rows   ? &*pool_proof_rows
                                                                 : proof_rows;
        const auto admitTreeCuts = [&](std::vector<Cut>& proposals) {
            cut_stats_.tree_cut_pool_admitted += admitTreeCutProposals(
                shared_tree_cuts, proposals, pool_proof_rows ? &*pool_proof_rows : nullptr);
        };

        if (verbose_) {
            log_.log("Parallel tree search with %d threads (deterministic)\n", actual_threads);
        }

        std::vector<DeterministicWorkerContext> workers(static_cast<std::size_t>(actual_threads));
        std::vector<Int> active_workers;
        active_workers.reserve(static_cast<std::size_t>(actual_threads));
        for (Int t = 0; t < actual_threads; ++t) {
            auto& worker_ctx = workers[static_cast<std::size_t>(t)];
            loadWorkerLp(worker_ctx.lp);
            worker_ctx.current_lower = problem_.col_lower;
            worker_ctx.current_upper = problem_.col_upper;
            worker_ctx.touched_vars.reserve(static_cast<std::size_t>(problem_.num_cols));
            worker_ctx.node_scratch.conflict_proof_rows = worker_proof_rows;
            std::vector<Index> root_symmetry_tightened;
            double root_symmetry_work = 0.0;
            if (!enforceSymmetryBounds(worker_ctx.current_lower, worker_ctx.current_upper,
                                       &root_symmetry_tightened, &root_symmetry_work)) {
                continue;
            }
            for (Index j : root_symmetry_tightened) {
                worker_ctx.lp.setColBounds(j, worker_ctx.current_lower[j],
                                           worker_ctx.current_upper[j]);
            }
            total_work += root_symmetry_work;
            active_workers.push_back(t);
        }
        if (active_workers.empty()) {
            return;
        }

        // A deterministic portfolio (#801): the workers split into arms, the
        // t-th active worker in arm t % arms, each arm a full tree search over
        // a copy of the root's frontier under its own node policy and
        // branching tie-break (see portfolioArmPolicy). The arms advance in
        // lockstep: each round, every arm still racing takes a batch from its
        // own queue for its own workers, all tasks run in one parallel_for,
        // and they commit in arm order, then task order. The incumbent,
        // conflicts and tree cuts so cross between arms only at the round's
        // boundary, the epoch's end, and in arm order, and the boundary
        // decides termination: the first arm in arm order whose search proved
        // the result wins. Arm 0 is the plain deterministic tree, its policy
        // switches and restarts included; off the portfolio it is the only
        // arm and runs on the caller's queue.
        struct DeterministicArm {
            NodeQueue* queue = nullptr;
            std::optional<NodeQueue> own_queue;
            std::vector<Int> workers;
            Int nodes_since_incumbent = 0;
            Int nodes = 0;
            NodePolicy policy = NodePolicy::BestFirst;
            bool finished = false;
        };
        const Int arm_count = portfolioArmCount(static_cast<Int>(active_workers.size()));
        const bool portfolio = arm_count > 1;
        std::vector<DeterministicArm> arms(static_cast<std::size_t>(arm_count));
        Real entry_dropped_bound = kInf;
        {
            std::lock_guard<std::mutex> lock(no_verdict_mutex_);
            entry_dropped_bound = lp_stats_.dropped_node_bound;
        }
        for (Int a = 0; a < arm_count; ++a) {
            auto& arm = arms[static_cast<std::size_t>(a)];
            if (a == 0) {
                arm.queue = &queue;
            } else {
                arm.own_queue.emplace(queue);
                arm.own_queue->setPolicy(portfolioArmPolicy(a, queue.policy()));
                arm.queue = &*arm.own_queue;
            }
            arm.policy = arm.queue->policy();
        }
        for (std::size_t j = 0; j < active_workers.size(); ++j) {
            const Int a = static_cast<Int>(j) % arm_count;
            arms[static_cast<std::size_t>(a)].workers.push_back(active_workers[j]);
            workers[static_cast<std::size_t>(active_workers[j])].node_scratch.portfolio_arm = a;
        }
        if (verbose_ && portfolio) {
            log_.log("Portfolio: %d arms in lockstep (deterministic)\n", arm_count);
        }
        // The lowest bound of a node the arm dropped without an LP verdict,
        // or the search had dropped before the tree began. Each worker's
        // scratch keeps its own drops, and a worker stays in one arm.
        const auto arm_dropped_bound = [&](const DeterministicArm& arm) {
            Real bound = entry_dropped_bound;
            for (const Int t : arm.workers) {
                bound = std::min(bound,
                                 workers[static_cast<std::size_t>(t)].node_scratch.dropped_bound);
            }
            return bound;
        };
        // A portfolio arm's bound covers its drops; off it the caller adds
        // them once the search ends.
        const auto arm_frontier_bound = [&](const DeterministicArm& arm) {
            const Real bound = arm.queue->bestBound();
            return portfolio ? std::min(bound, arm_dropped_bound(arm)) : bound;
        };
        // The arm whose search proved the result, by exhaustion or gap; -1 if none.
        Int proving_arm = -1;

        uint64_t det_heur_next_tick = kDetHeurGateQuantumTicks;
        uint64_t det_log_next_tick = kDetLogQuantumTicks;
        std::vector<Int> arm_batch(static_cast<std::size_t>(arm_count), 0);
        while (true) {
            if (nodes_explored >= node_limit_) {
                break;
            }
            if (elapsed() >= time_limit_) {
                break;
            }

            if (takeGpuPoint(/*in_tree=*/true)) {
                for (auto& arm : arms) {
                    arm.nodes_since_incumbent = 0;
                }
            }

            // The boundary: in arm order, each arm prunes its frontier and
            // checks whether its search has proved the result.
            bool racing = false;
            for (Int a = 0; a < arm_count && proving_arm < 0; ++a) {
                auto& arm = arms[static_cast<std::size_t>(a)];
                NodeQueue& arm_queue = *arm.queue;
                if (!arm.finished) {
                    if (incumbent < kInf) {
                        arm_queue.prune(pruneBound(incumbent));
                    }
                    arm.finished = arm_queue.empty();
                }
                if (arm.finished) {
                    // A tree run out proves the result, unless a node of it
                    // was dropped open, outside the gap: a later incumbent
                    // may close that.
                    const Real dropped = portfolio ? arm_dropped_bound(arm) : kInf;
                    if (!(dropped < kInf && dropped < pruneBound(incumbent)) ||
                        gapClosed(incumbent, dropped)) {
                        proving_arm = a;
                    }
                    continue;
                }
                if (gapClosed(incumbent, arm_frontier_bound(arm))) {
                    proving_arm = a;
                    break;
                }
                racing = true;
            }
            if (proving_arm >= 0 || !racing) {
                break;
            }

            if (auto& lead = arms.front(); !lead.finished) {
                NodeQueue& lead_queue = *lead.queue;
                const NodePolicy target_policy =
                    selectSearchPolicy(search_profile_, lead.nodes_since_incumbent);
                if (lead_queue.policy() != target_policy) {
                    lead_queue.setPolicy(target_policy);
                    ++search_stats_.policy_switches;
                }

                const bool allow_restarts =
                    (search_profile_ == SearchProfile::Aggressive) || restarts_enabled_;
                if (allow_restarts && search_profile_ != SearchProfile::Stable &&
                    lead.nodes_since_incumbent >= restart_stagnation_nodes_ &&
                    lead_queue.size() > restart_keep_nodes_) {
                    // Keep deterministic threaded restart exact-safe as well.
                    lead_queue.setPolicy(NodePolicy::BestFirst);
                    ++search_stats_.restarts;
                    lead.nodes_since_incumbent = 0;
                }
            }

            // Each arm's batch, in arm order, within the node limit.
            Int remaining_nodes = std::max<Int>(0, node_limit_ - nodes_explored);
            Int batch_size = 0;
            for (Int a = 0; a < arm_count; ++a) {
                const auto& arm = arms[static_cast<std::size_t>(a)];
                const Int take =
                    arm.finished
                        ? 0
                        : std::min<Int>(remaining_nodes,
                                        std::min<Int>(arm.queue->size(),
                                                      static_cast<Int>(arm.workers.size())));
                arm_batch[static_cast<std::size_t>(a)] = take;
                remaining_nodes -= take;
                batch_size += take;
            }
            if (batch_size <= 0) {
                break;
            }
            const Real batch_incumbent = incumbent;

            std::vector<DeterministicTask> tasks(static_cast<std::size_t>(batch_size));
            Int task_index = 0;
            for (Int a = 0; a < arm_count; ++a) {
                auto& arm = arms[static_cast<std::size_t>(a)];
                for (Int k = 0; k < arm_batch[static_cast<std::size_t>(a)]; ++k, ++task_index) {
                    auto& task = tasks[static_cast<std::size_t>(task_index)];
                    task.arm = a;
                    task.worker_id = arm.workers[static_cast<std::size_t>(k)];
                    task.node_num = ++nodes_explored;
                    task.node = arm.queue->pop();
                    ++arm.nodes;
                    task.strong_branch_budget = computeStrongBranchBudget(
                        search_profile_, task.node.depth, arm.nodes_since_incumbent + k,
                        restart_stagnation_nodes_);
                    ++search_stats_.strong_budget_updates;
                    // Parallel strong branching (#799): the worker threads
                    // this batch leaves idle go to its tasks by index, from
                    // the batch size alone, so the split repeats from run to
                    // run.
                    const Int probe_threads =
                        parallelStrongBranchingActive()
                            ? probeThreadsForTask(task_index, batch_size, actual_threads)
                            : -1;
                    workers[static_cast<std::size_t>(task.worker_id)]
                        .node_scratch.strong_branch_probe_threads = probe_threads;
                    task.strong_branch_budget =
                        scaledProbeBudget(task.strong_branch_budget, probe_threads);
                }
            }

            if (synced_tree_cuts < shared_tree_cuts.size()) {
                // Every worker takes the cuts admitted since the last batch,
                // so every task of this one sees the same pool.
                const auto fresh = std::span<const Cut>(shared_tree_cuts).subspan(synced_tree_cuts);
                for (const Int t : active_workers) {
                    appendTreeCutPoolRows(workers[static_cast<std::size_t>(t)].lp, fresh);
                    cut_stats_.tree_cut_pool_rows_synced += static_cast<Int>(fresh.size());
                }
                synced_tree_cuts = shared_tree_cuts.size();
            }

            // All tasks use the benefit history from completed batches only.
            const auto tree_presolve_snapshot =
                deterministic_tree_presolve_ ? treePresolveStatsSnapshot() : MipTreePresolveStats{};
            tbb::parallel_for(Int(0), batch_size, [&](Int i) {
                auto& task = tasks[static_cast<std::size_t>(i)];
                auto& worker_ctx = workers[static_cast<std::size_t>(task.worker_id)];
                worker_ctx.node_scratch.tree_cut_proposals =
                    tree_cut_pool ? &task.tree_cut_proposals : nullptr;
                const DeferredTreePresolve tree_presolve{tree_presolve_snapshot,
                                                         task.tree_presolve};
                task.branched = processNode(
                    worker_ctx.lp, task.node, batch_incumbent, task.children, task.node_obj,
                    task.node_primals, task.node_iters, task.node_work, worker_ctx.current_lower,
                    worker_ctx.current_upper, worker_ctx.touched_vars, worker_ctx.node_scratch,
                    worker_ctx.node_stats, task.node_int_inf, task.strong_branch_budget,
                    &task.branching, deterministic_tree_presolve_ ? &tree_presolve : nullptr,
                    parallel_conflicts ? &task.conflicts : nullptr);
                // The task's buffer ends with the batch.
                worker_ctx.node_scratch.tree_cut_proposals = nullptr;
            });

            for (Int i = 0; i < batch_size; ++i) {
                auto& task = tasks[static_cast<std::size_t>(i)];
                auto& worker_ctx = workers[static_cast<std::size_t>(task.worker_id)];
                if (task.tree_presolve.attempts > 0) {
                    mergeTreePresolveStatsDelta(task.tree_presolve);
                }
                if (parallel_conflicts) {
                    commitDeferredConflicts(task.conflicts);
                }
                admitTreeCuts(task.tree_cut_proposals);
                // Tree observations commit in task order. The opt-in also
                // defers probe observations, keeping every sample even if
                // another task probed the same column and direction.
                if (task.branching.tree_sample.has_value()) {
                    const bool updated = branching_rule_.updateFromChild(
                        *task.branching.tree_sample, branching_stats_);
                    conflict_stats_.clause_pseudocost_updates +=
                        updated && task.branching.tree_sample_under_clauses;
                }
                for (const auto& sample : task.branching.outcomes) {
                    branching_rule_.recordOutcome(sample);
                }
                if (deterministic_batch_branching_) {
                    for (const auto& sample : task.branching.probe_samples) {
                        branching_rule_.recordProbe(sample);
                    }
                    branching_stats_ += task.branching.telemetry;
                }
                total_lp_iters += task.node_iters;
                countProbeBudgetIterations(task.node_iters);
                total_work += task.node_work;

                bool found_incumbent = false;
                std::vector<Real> incumbent_values;
                Real heur_incumbent = kInf;
                if (incumbent < kInf && !best_solution.empty()) {
                    heur_incumbent = incumbent;
                    incumbent_values = best_solution;
                } else {
                    auto pooled = solution_pool.bestSolution();
                    if (pooled.has_value()) {
                        heur_incumbent = pooled->objective;
                        incumbent_values = std::move(pooled->values);
                    }
                }

                bool run_tree_heuristic = false;
                double heuristic_work_view = total_work;
                const uint64_t cur_ticks = workUnitTicks(total_work);
                if (cur_ticks >= det_heur_next_tick) {
                    run_tree_heuristic = true;
                    heuristic_work_view = static_cast<double>(det_heur_next_tick) * 1e-6;
                    det_heur_next_tick += kDetHeurGateQuantumTicks;
                }

                WorkerHeuristicOutcome heur_outcome;
                if (run_tree_heuristic) {
                    WorkerHeuristicContext heur_ctx{
                        .problem = problem_,
                        .lp = worker_ctx.lp,
                        .primals = task.node_primals,
                        .node_count = task.node_num,
                        .int_inf = task.node_int_inf,
                        .node_objective = task.node_obj,
                        .incumbent = heur_incumbent,
                        .incumbent_values =
                            std::span<const Real>(incumbent_values.data(), incumbent_values.size()),
                        .thread_id = task.worker_id,
                        .total_work_units = heuristic_work_view,
                    };
                    heur_outcome = heuristic_runtime.runTreeWorker(heur_ctx);
                }
                if (heur_outcome.attempted) {
                    ++worker_ctx.rins_calls;
                    total_lp_iters += heur_outcome.lp_iterations;
                    total_work += heur_outcome.work_units;
                    if (heur_outcome.executed_solve) {
                        ++worker_ctx.rins_solves;
                    }
                    if (heur_outcome.skipped_no_incumbent) {
                        ++worker_ctx.rins_skip_no_inc;
                    }
                    if (heur_outcome.skipped_few_fixes) {
                        ++worker_ctx.rins_skip_few_fix;
                    }
                    worker_ctx.rins_fixed_sum += heur_outcome.fixed_count;

                    if (heur_outcome.improved && heur_outcome.solution.has_value() &&
                        heur_outcome.solution->objective < incumbent &&
                        isAcceptableIncumbent(heur_outcome.solution->values)) {
                        incumbent = heur_outcome.solution->objective;
                        best_solution = std::move(heur_outcome.solution->values);
                        solution_pool.submit({best_solution, incumbent}, "rins", task.worker_id);
                        found_incumbent = true;
                        ++worker_ctx.rins_found;
                    }
                }

                if (task.branched) {
                    offerLpPoint(task.node_primals, /*in_tree=*/true);
                }
                if (!task.branched && !task.node_primals.empty() && task.node_int_inf == 0) {
                    if (task.node_obj < incumbent && isAcceptableIncumbent(task.node_primals)) {
                        incumbent = task.node_obj;
                        best_solution = task.node_primals;
                        solution_pool.submit({best_solution, incumbent}, "tree_integral",
                                             task.worker_id);
                        found_incumbent = true;
                    }
                }

                auto& task_arm = arms[static_cast<std::size_t>(task.arm)];
                for (auto& child : task.children) {
                    task_arm.queue->push(std::move(child));
                }

                if (verbose_) {
                    const uint64_t cur_ticks = workUnitTicks(total_work);
                    bool emit_log = found_incumbent;
                    if (!emit_log && cur_ticks >= det_log_next_tick) {
                        emit_log = true;
                        while (cur_ticks >= det_log_next_tick) {
                            det_log_next_tick += kDetLogQuantumTicks;
                        }
                    }
                    if (emit_log) {
                        Real log_best_bound = -kInf;
                        Int log_open = 0;
                        if (portfolio) {
                            // Each arm covers the whole tree, so the best
                            // arm bound holds; an arm's bound counts its
                            // tasks this batch has yet to commit.
                            for (Int a = 0; a < arm_count; ++a) {
                                const auto& arm = arms[static_cast<std::size_t>(a)];
                                Real bound = arm_frontier_bound(arm);
                                Int open = arm.queue->size();
                                for (Int j = i + 1; j < batch_size; ++j) {
                                    const auto& pending = tasks[static_cast<std::size_t>(j)];
                                    if (pending.arm == a) {
                                        bound = std::min(bound, pending.node.lp_bound);
                                        ++open;
                                    }
                                }
                                if (a == 0 || bound > log_best_bound) {
                                    log_best_bound = bound;
                                    log_open = open;
                                }
                            }
                        } else {
                            // The same for the one tree (#887).
                            log_best_bound =
                                std::min(queue.bestBound(), arm_dropped_bound(arms.front()));
                            log_open = queue.size() + batch_size - 1 - i;
                            for (Int j = i + 1; j < batch_size; ++j) {
                                log_best_bound =
                                    std::min(log_best_bound,
                                             tasks[static_cast<std::size_t>(j)].node.lp_bound);
                            }
                        }
                        if (log_best_bound >= kInf) {
                            log_best_bound = incumbent < kInf ? incumbent : root_bound;
                        }
                        logProgress(nodes_explored, log_open, total_lp_iters, incumbent,
                                    log_best_bound, static_cast<double>(cur_ticks) * 1e-6,
                                    found_incumbent, task.node_int_inf);
                    }
                }

                // Stagnation counts nodes since the shared incumbent improved.
                if (found_incumbent) {
                    for (auto& arm : arms) {
                        arm.nodes_since_incumbent = 0;
                    }
                } else {
                    ++task_arm.nodes_since_incumbent;
                }
            }
        }

        if (portfolio) {
            // The result is the proving arm's tree, else the one with the
            // best bound: each covers the whole tree. Its frontier becomes
            // the caller's queue and its drops the search's.
            for (auto& arm : arms) {
                arm.policy = arm.queue->policy();  // before a queue moves out
            }
            Int result_arm = proving_arm;
            if (result_arm < 0) {
                Real best = -kInf;
                for (Int a = 0; a < arm_count; ++a) {
                    const Real bound = arm_frontier_bound(arms[static_cast<std::size_t>(a)]);
                    if (result_arm < 0 || bound > best) {
                        best = bound;
                        result_arm = a;
                    }
                }
            }
            auto& result = arms[static_cast<std::size_t>(result_arm)];
            if (result_arm != 0) {
                queue = std::move(*result.own_queue);
            }
            {
                const Real result_dropped = arm_dropped_bound(result);
                std::lock_guard<std::mutex> lock(no_verdict_mutex_);
                lp_stats_.dropped_node_bound = result_dropped;
            }
            search_stats_.portfolio_arms = arm_count;
            search_stats_.portfolio_result_arm = result_arm;
            search_stats_.portfolio_proved = proving_arm >= 0;
            if (verbose_) {
                for (Int a = 0; a < arm_count; ++a) {
                    const auto& report = arms[static_cast<std::size_t>(a)];
                    log_.log("Portfolio arm %d (%s): %d nodes%s\n", a,
                             nodePolicyName(report.policy), report.nodes,
                             report.finished ? ", tree exhausted" : "");
                }
                if (proving_arm >= 0) {
                    log_.log("Portfolio: arm %d proved the result\n", result_arm);
                } else {
                    log_.log("Portfolio: no arm proved the result; arm %d holds the best bound\n",
                             result_arm);
                }
            }
        }

        search_stats_.det_heur_gate_openings = det_heur_next_tick / kDetHeurGateQuantumTicks - 1;
        for (const auto& worker_ctx : workers) {
            mergeNodeWorkStats(worker_ctx.node_stats);
            rins_calls += worker_ctx.rins_calls;
            rins_solves += worker_ctx.rins_solves;
            rins_found += worker_ctx.rins_found;
            rins_skip_no_inc += worker_ctx.rins_skip_no_inc;
            rins_skip_few_fix += worker_ctx.rins_skip_few_fix;
            rins_fixed_sum += worker_ctx.rins_fixed_sum;
        }

        if (verbose_) {
            if (rins_calls > 0) {
                const double avg_fixed =
                    static_cast<double>(rins_fixed_sum) / static_cast<double>(rins_calls);
                log_.log(
                    "RINS(parallel): calls=%d solves=%d found=%d avg_fixed=%.1f "
                    "skip_no_inc=%d skip_few_fix=%d\n",
                    rins_calls, rins_solves, rins_found, avg_fixed, rins_skip_no_inc,
                    rins_skip_few_fix);
            }
            if (nodes_explored >= node_limit_) {
                log_.log("Node limit reached.\n");
            } else if (elapsed() >= time_limit_) {
                log_.log("Time limit reached.\n");
            }
        }
        return;
    }

    if (verbose_) {
        log_.log("Parallel tree search with %d threads\n", actual_threads);
    }

    const bool persistent = persistent_tree_workers_;
    // A tree arm: a queue and its lock, which also protects the arm's
    // reservations and their inherited LP bounds. Off the portfolio one arm
    // runs on the caller's queue. A portfolio (#800) races arms over copies
    // of the root's frontier, worker t in arm t % arms, each arm under its
    // own node policy and branching tie-break; they share the incumbent and
    // the conflict and tree cut pools, all globally valid.
    struct TreeArm {
        NodeQueue* queue = nullptr;
        std::optional<NodeQueue> own_queue;
        std::mutex mutex;
        std::condition_variable changed;
        std::vector<Real> active_bounds;
        Int active_nodes = 0;
        Int running = 0;
        Int nodes = 0;
        // The lowest bound of a node the arm dropped without an LP verdict,
        // or the search had dropped before the tree began.
        Real dropped_bound = kInf;
        NodePolicy policy = NodePolicy::BestFirst;
        bool finished = false;
    };
    const Int arm_count = portfolioArmCount(actual_threads);
    const bool portfolio = arm_count > 1;
    std::vector<TreeArm> arms(static_cast<std::size_t>(arm_count));
    Real entry_dropped_bound = kInf;
    {
        std::lock_guard<std::mutex> lock(no_verdict_mutex_);
        entry_dropped_bound = lp_stats_.dropped_node_bound;
    }
    for (Int a = 0; a < arm_count; ++a) {
        auto& arm = arms[static_cast<std::size_t>(a)];
        if (a == 0) {
            arm.queue = &queue;
        } else {
            arm.own_queue.emplace(queue);
            arm.own_queue->setPolicy(portfolioArmPolicy(a, queue.policy()));
            arm.queue = &*arm.own_queue;
        }
        arm.policy = arm.queue->policy();
        arm.dropped_bound = entry_dropped_bound;
        arm.active_bounds.assign(static_cast<std::size_t>(actual_threads), kInf);
        arm.running = actual_threads / arm_count + (a < actual_threads % arm_count ? 1 : 0);
    }
    if (verbose_ && portfolio) {
        log_.log("Portfolio: %d racing arms\n", arm_count);
    }
    // The arm whose tree proved the result, by exhaustion or gap; -1 if none.
    std::atomic<Int> proving_arm{-1};
    // The most nodes one arm held at once.
    std::atomic<Int> peak_active{0};
    std::atomic<uint64_t> idle_waits{0};
    // Workers with no node: waiting on an empty queue, or returned (#799).
    // Parallel strong branching hands their threads to a node's probes. Racy
    // by nature, which the opportunistic search accepts.
    std::atomic<Int> idle_workers{0};
    const bool parallel_strong_branching = parallelStrongBranchingActive();
    // Read before the workers start: selection overrides the rule's budget
    // under branching_mutex_ while it runs.
    const Int serial_probe_budget = branching_rule_.strongBranchProbeBudget();
    // Under the arm's lock.
    auto active_bound = [](const TreeArm& arm) {
        return *std::min_element(arm.active_bounds.begin(), arm.active_bounds.end());
    };
    // Under the arm's lock: the lowest bound of its open and reserved nodes.
    // A gap test on the queue alone would stop the search while a worker
    // holds a node of a lower bound, whose children then leave it open (#827).
    auto frontier_bound = [&](const TreeArm& arm) {
        Real bound = std::min(arm.queue->bestBound(), active_bound(arm));
        // A portfolio arm's bound covers its dropped nodes too; off it the
        // caller adds them once the search ends.
        if (portfolio) {
            bound = std::min(bound, arm.dropped_bound);
        }
        return bound;
    };
    // A stop called under one arm's lock cannot take another's, so a
    // portfolio's idle workers wait with a timeout rather than rely on this
    // notification alone.
    auto stop_dispatch = [&] {
        should_stop.store(true, std::memory_order_relaxed);
        if (persistent) {
            for (auto& arm : arms) {
                arm.changed.notify_all();
            }
        }
    };
    // Under the arm's lock: end an arm whose tree ran out. With no node of
    // it dropped open, the arm has proved the result, and stops the race.
    auto finish_arm = [&](Int arm_index, Real inc) {
        auto& arm = arms[static_cast<std::size_t>(arm_index)];
        if (arm.finished) {
            return;
        }
        arm.finished = true;
        // A drop open but within the gap still leaves the result proved.
        if (arm.dropped_bound < kInf && arm.dropped_bound < pruneBound(inc) &&
            !gapClosed(inc, arm.dropped_bound)) {
            return;
        }
        Int none = -1;
        proving_arm.compare_exchange_strong(none, arm_index, std::memory_order_relaxed);
        if (portfolio) {
            stop_dispatch();
        }
    };
    auto read_incumbent = [&] {
        std::lock_guard<std::mutex> lock(incumbent_mutex);
        return incumbent;
    };
    std::mutex progress_mutex;
    double last_log_time = -kLogInterval;
    // Workers read a published snapshot of the pool and commit what each node
    // learned and reused under conflict_mutex_ when it ends (#788).
    const bool parallel_conflicts = parallelConflictsActive();
    if (parallel_conflicts) {
        publishConflictSnapshot();
    }
    // The shared tree cut pool (#797): a node's proposals are admitted under
    // the pool's lock when it ends, and a worker appends the rows admitted
    // since its last sync when it takes a node. The pool only grows, so
    // every worker's LP holds its first rows and then a prefix of the
    // pool's, in pool order, and a node's basis covers a prefix of the rows
    // of whichever worker takes it.
    const bool tree_cut_pool = parallelTreeCutsActive();
    std::mutex tree_cut_pool_mutex;
    std::vector<Cut> pooled_tree_cuts;

    // Worker function.
    auto worker = [&](Int thread_id) {
        // A worker that returns, as one does on an empty queue when not
        // persistent, leaves its thread to the others' probes.
        struct IdleOnReturn {
            std::atomic<Int>& count;
            ~IdleOnReturn() { count.fetch_add(1, std::memory_order_relaxed); }
        } idle_on_return{idle_workers};
        const Int arm_index = thread_id % arm_count;
        TreeArm& arm = arms[static_cast<std::size_t>(arm_index)];
        NodeQueue& arm_queue = *arm.queue;
        DualSimplexSolver local_lp;
        loadWorkerLp(local_lp);
        std::vector<Real> current_lower = problem_.col_lower;
        std::vector<Real> current_upper = problem_.col_upper;
        std::vector<Index> root_symmetry_tightened;
        double root_symmetry_work = 0.0;
        if (!enforceSymmetryBounds(current_lower, current_upper, &root_symmetry_tightened,
                                   &root_symmetry_work)) {
            return;
        }
        for (Index j : root_symmetry_tightened) {
            local_lp.setColBounds(j, current_lower[j], current_upper[j]);
        }
        atomic_work.count(workUnitTicks(root_symmetry_work));
        std::vector<Index> touched_vars;
        touched_vars.reserve(problem_.num_cols);
        NodeWorkStats local_node_stats;
        NodeScratch local_node_scratch;
        local_node_scratch.conflict_proof_rows = parallel_conflicts ? proof_rows : nullptr;
        local_node_scratch.portfolio_arm = arm_index;
        std::vector<Cut> local_tree_cut_proposals;
        local_node_scratch.tree_cut_proposals = tree_cut_pool ? &local_tree_cut_proposals : nullptr;
        std::size_t synced_tree_cuts = 0;
        // The worker's LP proofs read its own copy of the proof rows once its
        // LP holds pool rows, extended as it syncs.
        std::optional<LpProblem> local_proof_rows;
        Int local_tree_cuts_admitted = 0;
        Int local_tree_cut_rows_synced = 0;
        const auto syncTreeCutPool = [&] {
            std::vector<Cut> fresh;
            {
                std::lock_guard<std::mutex> lock(tree_cut_pool_mutex);
                if (synced_tree_cuts == pooled_tree_cuts.size()) {
                    return;
                }
                fresh.assign(
                    pooled_tree_cuts.begin() + static_cast<std::ptrdiff_t>(synced_tree_cuts),
                    pooled_tree_cuts.end());
                synced_tree_cuts = pooled_tree_cuts.size();
            }
            appendTreeCutPoolRows(local_lp, fresh);
            local_tree_cut_rows_synced += static_cast<Int>(fresh.size());
            if (local_node_scratch.conflict_proof_rows != nullptr) {
                if (!local_proof_rows) {
                    local_proof_rows = *proof_rows;
                    local_node_scratch.conflict_proof_rows = &*local_proof_rows;
                }
                for (const auto& cut : fresh) {
                    appendCertificateRow(*local_proof_rows, cut.indices, cut.values, cut.lower,
                                         cut.upper);
                }
            }
        };
        DeferredConflicts local_conflicts;
        Int local_rins_calls = 0;
        Int local_rins_solves = 0;
        Int local_rins_found = 0;
        Int local_rins_skip_no_inc = 0;
        Int local_rins_skip_few_fix = 0;
        Int local_rins_fixed_sum = 0;
        // This worker left on its arm's empty tree, not on a stop.
        bool exhausted = false;

        while (!should_stop.load(std::memory_order_relaxed)) {
            if (!persistent && (atomic_nodes.load(std::memory_order_relaxed) >= node_limit_ ||
                                elapsed() >= time_limit_)) {
                stop_dispatch();
                break;
            }
            if (take_gpu_point_) {
                std::lock_guard<std::mutex> lock(incumbent_mutex);
                takeGpuPoint(/*in_tree=*/true);
            }

            std::optional<BnbNode> node;
            Int node_num = 0;
            {
                std::unique_lock lock(arm.mutex);
                while (!persistent || !should_stop.load(std::memory_order_relaxed)) {
                    if (atomic_nodes.load(std::memory_order_relaxed) >= node_limit_ ||
                        elapsed() >= time_limit_) {
                        stop_dispatch();
                        break;
                    }

                    // Under the arm's lock: a node released since an earlier
                    // read may have brought an incumbent far below the bounds
                    // left, and a gap closed on the old one is open (#827).
                    const Real inc = read_incumbent();
                    if (inc < kInf) {
                        arm_queue.prune(pruneBound(inc));
                    }
                    if (arm_queue.empty()) {
                        if (!persistent || arm.active_nodes == 0) {
                            exhausted = true;
                            break;
                        }
                        // Publish what this worker holds before it idles, outside
                        // the queue lock, then look at the queue again.
                        if (local_conflicts.nodes > 0) {
                            lock.unlock();
                            commitOpportunisticConflicts(local_conflicts);
                            lock.lock();
                            continue;
                        }
                        idle_waits.fetch_add(1, std::memory_order_relaxed);
                        idle_workers.fetch_add(1, std::memory_order_relaxed);
                        if (portfolio) {
                            arm.changed.wait_for(lock, std::chrono::milliseconds(1));
                        } else {
                            arm.changed.wait(lock);
                        }
                        idle_workers.fetch_sub(1, std::memory_order_relaxed);
                        continue;
                    }

                    if (gapClosed(inc, frontier_bound(arm))) {
                        Int none = -1;
                        proving_arm.compare_exchange_strong(none, arm_index,
                                                            std::memory_order_relaxed);
                        stop_dispatch();
                        break;
                    }
                    node.emplace(arm_queue.pop());
                    node_num = atomic_nodes.fetch_add(1, std::memory_order_relaxed) + 1;
                    ++arm.nodes;
                    arm.active_bounds[static_cast<std::size_t>(thread_id)] = node->lp_bound;
                    ++arm.active_nodes;
                    if (persistent) {
                        Int peak = peak_active.load(std::memory_order_relaxed);
                        while (arm.active_nodes > peak &&
                               !peak_active.compare_exchange_weak(peak, arm.active_nodes,
                                                                  std::memory_order_relaxed)) {
                        }
                    }
                    break;
                }
            }
            if (!node) {
                break;
            }
            if (tree_cut_pool) {
                // After the pop: the node's basis was taken on a worker LP
                // that synced no later than the pool this sync reaches.
                syncTreeCutPool();
            }
            // Get current incumbent for pruning.
            const Real inc_snapshot = read_incumbent();

            // Process node.
            std::vector<BnbNode> children;
            Real node_obj = 0.0;
            std::vector<Real> node_primals;
            Int node_iters = 0;
            double node_work = 0.0;
            Int node_int_inf = -1;

            if (parallel_conflicts) {
                local_conflicts.view = currentConflictSnapshot();
            }
            Int strong_branch_budget = -1;
            if (parallel_strong_branching) {
                // This worker's thread plus the idle ones probe the node.
                const Int probe_threads =
                    std::min<Int>(1 + idle_workers.load(std::memory_order_relaxed), actual_threads);
                local_node_scratch.strong_branch_probe_threads =
                    probe_threads > 1 ? probe_threads : 0;
                if (probe_threads > 1 && serial_probe_budget >= 2) {
                    strong_branch_budget = scaledProbeBudget(serial_probe_budget, probe_threads);
                }
            }
            bool branched = processNode(
                local_lp, *node, inc_snapshot, children, node_obj, node_primals, node_iters,
                node_work, current_lower, current_upper, touched_vars, local_node_scratch,
                local_node_stats, node_int_inf, strong_branch_budget, nullptr, nullptr,
                parallel_conflicts ? &local_conflicts : nullptr);
            if (branched) {
                offerLpPoint(node_primals, /*in_tree=*/true);
            }
            if (!local_tree_cut_proposals.empty()) {
                // Before the children are published, so a worker taking one
                // can sync the node's admitted cuts.
                std::lock_guard<std::mutex> lock(tree_cut_pool_mutex);
                local_tree_cuts_admitted +=
                    admitTreeCutProposals(pooled_tree_cuts, local_tree_cut_proposals, nullptr);
            }
            // A worker's own clauses wait for its commit too, so it commits
            // every few nodes rather than once per node or per long batch.
            constexpr Int kConflictCommitNodes = 4;
            if (parallel_conflicts && ++local_conflicts.nodes >= kConflictCommitNodes) {
                commitOpportunisticConflicts(local_conflicts);
            }
            atomic_lp_iters.fetch_add(node_iters, std::memory_order_relaxed);
            countProbeBudgetIterations(node_iters);
            atomic_work.count(workUnitTicks(node_work));

            bool found_incumbent = false;
            std::vector<Real> incumbent_values;
            Real heur_incumbent = kInf;
            {
                std::lock_guard<std::mutex> lock(incumbent_mutex);
                if (incumbent < kInf && !best_solution.empty()) {
                    heur_incumbent = incumbent;
                    incumbent_values = best_solution;
                }
            }
            if (incumbent_values.empty()) {
                auto pooled = solution_pool.bestSolution();
                if (pooled.has_value()) {
                    heur_incumbent = pooled->objective;
                    incumbent_values = std::move(pooled->values);
                }
            }

            bool run_tree_heuristic = true;
            double heuristic_work_view = atomic_work.units();
            if (parallel_mode_ == ParallelMode::Deterministic) {
                run_tree_heuristic = false;
                const uint64_t cur_ticks = workUnitTicks(heuristic_work_view);
                uint64_t gate_tick = det_heur_next_tick.load(std::memory_order_relaxed);
                while (cur_ticks >= gate_tick) {
                    if (det_heur_next_tick.compare_exchange_weak(
                            gate_tick, gate_tick + kDetHeurGateQuantumTicks,
                            std::memory_order_relaxed)) {
                        run_tree_heuristic = true;
                        heuristic_work_view = static_cast<double>(gate_tick) * 1e-6;
                        break;
                    }
                }
            }

            WorkerHeuristicOutcome heur_outcome;
            if (run_tree_heuristic) {
                WorkerHeuristicContext heur_ctx{
                    .problem = problem_,
                    .lp = local_lp,
                    .primals = node_primals,
                    .node_count = node_num,
                    .int_inf = node_int_inf,
                    .node_objective = node_obj,
                    .incumbent = heur_incumbent,
                    .incumbent_values =
                        std::span<const Real>(incumbent_values.data(), incumbent_values.size()),
                    .thread_id = thread_id,
                    .total_work_units = heuristic_work_view,
                };
                heur_outcome = heuristic_runtime.runTreeWorker(heur_ctx);
            }
            if (heur_outcome.attempted) {
                ++local_rins_calls;
                atomic_lp_iters.fetch_add(heur_outcome.lp_iterations, std::memory_order_relaxed);
                if (parallel_mode_ == ParallelMode::Deterministic) {
                    // Keep deterministic-mode heuristic gate cadence invariant to
                    // sub-MIP solve variability across worker interleavings.
                    atomic_work.count(kDetHeurGateQuantumTicks);
                } else {
                    atomic_work.count(workUnitTicks(heur_outcome.work_units));
                }

                if (heur_outcome.executed_solve) {
                    ++local_rins_solves;
                }
                if (heur_outcome.skipped_no_incumbent) {
                    ++local_rins_skip_no_inc;
                }
                if (heur_outcome.skipped_few_fixes) {
                    ++local_rins_skip_few_fix;
                }
                local_rins_fixed_sum += heur_outcome.fixed_count;

                if (heur_outcome.improved && heur_outcome.solution.has_value() &&
                    isAcceptableIncumbent(heur_outcome.solution->values)) {
                    bool accepted = false;
                    std::lock_guard<std::mutex> lock(incumbent_mutex);
                    if (heur_outcome.solution->objective < incumbent) {
                        incumbent = heur_outcome.solution->objective;
                        best_solution = std::move(heur_outcome.solution->values);
                        solution_pool.submit({best_solution, incumbent}, "rins", thread_id);
                        found_incumbent = true;
                        accepted = true;
                    }
                    if (accepted) {
                        ++local_rins_found;
                    }
                }
            }

            // Check for new incumbent.
            if (!branched && !node_primals.empty() && node_int_inf == 0) {
                std::lock_guard<std::mutex> lock(incumbent_mutex);
                if (node_obj < incumbent && isAcceptableIncumbent(node_primals)) {
                    incumbent = node_obj;
                    best_solution = node_primals;
                    solution_pool.submit({best_solution, incumbent}, "tree_integral", thread_id);
                    found_incumbent = true;
                }
            }

            // Publish children and release their parent's bound in one frontier update.
            // A portfolio arm's drops go with it, so that the arm that runs
            // out last reads every one of its nodes' (#800).
            bool wake_workers = false;
            {
                std::lock_guard<std::mutex> lock(arm.mutex);
                // The gap test counted the node's inherited bound while this
                // worker held it, so its children must not fall below it. They
                // can where the worker's LP lacks rows behind that bound: root
                // cuts the workers do not hold (#827), proposals the tree cut
                // pool rejected, or purged local cuts (#797). The inherited
                // bound stays valid for the subtree.
                const Real held_bound =
                    std::exchange(arm.active_bounds[static_cast<std::size_t>(thread_id)], kInf);
                for (auto& child : children) {
                    child.lp_bound = std::max(child.lp_bound, held_bound);
                    arm_queue.push(std::move(child));
                }
                arm.dropped_bound = std::min(arm.dropped_bound, local_node_scratch.dropped_bound);
                --arm.active_nodes;
                wake_workers = persistent && (!children.empty() || arm.active_nodes == 0);
            }
            if (wake_workers) {
                arm.changed.notify_all();
            }

            // Log progress: new incumbent or periodic heartbeat (time-based).
            if (verbose_) {
                std::lock_guard<std::mutex> log_lock(progress_mutex);
                const double now = elapsed();
                if (!found_incumbent && now - last_log_time < kLogInterval) {
                    continue;
                }
                last_log_time = now;
                // Every arm searches the whole tree, so the best arm's bound
                // holds; the open count is all arms'.
                Int open_nodes = 0;
                Real best_bound = -kInf;
                for (auto& log_arm : arms) {
                    std::lock_guard<std::mutex> lock(log_arm.mutex);
                    open_nodes += log_arm.queue->size() + log_arm.active_nodes;
                    // Off a portfolio, frontier_bound leaves the drops out.
                    best_bound = std::max(best_bound,
                                          std::min(frontier_bound(log_arm), log_arm.dropped_bound));
                }
                // Read after the frontier: a worker stores its incumbent before it
                // releases the node, so one or the other holds the node's value.
                const Real log_incumbent = read_incumbent();
                if (best_bound == -kInf) {
                    best_bound = root_bound;
                } else if (best_bound == kInf) {
                    best_bound = log_incumbent < kInf ? log_incumbent : root_bound;
                }
                logProgress(atomic_nodes.load(), open_nodes, atomic_lp_iters.load(), log_incumbent,
                            best_bound, elapsed(), found_incumbent, node_int_inf);
            }
        }
        if (local_conflicts.nodes > 0) {
            commitOpportunisticConflicts(local_conflicts);
        }
        {
            // The arm's tree ran out once its last worker left on an empty
            // queue (the persistent frontier knows it at once, from its
            // reservations).
            const Real exit_incumbent = read_incumbent();
            std::lock_guard<std::mutex> lock(arm.mutex);
            arm.dropped_bound = std::min(arm.dropped_bound, local_node_scratch.dropped_bound);
            --arm.running;
            if (exhausted && arm_queue.empty() && arm.active_nodes == 0 &&
                (persistent || arm.running == 0)) {
                finish_arm(arm_index, exit_incumbent);
            }
        }

        std::lock_guard<std::mutex> lock(stats_mutex);
        mergeNodeWorkStats(local_node_stats);
        cut_stats_.tree_cut_pool_admitted += local_tree_cuts_admitted;
        cut_stats_.tree_cut_pool_rows_synced += local_tree_cut_rows_synced;
        rins_calls += local_rins_calls;
        rins_solves += local_rins_solves;
        rins_found += local_rins_found;
        rins_skip_no_inc += local_rins_skip_no_inc;
        rins_skip_few_fix += local_rins_skip_few_fix;
        rins_fixed_sum += local_rins_fixed_sum;
    };

    // Launch worker threads.
    tbb::task_group tg;
    for (Int t = 0; t < actual_threads; ++t) {
        tg.run([&, t]() {
            try {
                if (persistent) {
                    // Nested TBB work must not run a peer task that could wait for this node.
                    tbb::this_task_arena::isolate([&] { worker(t); });
                } else {
                    worker(t);
                }
            } catch (...) {
                // A failing worker may own a node that would otherwise keep
                // peers asleep, or their gap test open.
                std::lock_guard<std::mutex> lock(
                    arms[static_cast<std::size_t>(t % arm_count)].mutex);
                stop_dispatch();
                throw;
            }
        });
    }
    tg.wait();
    conflict_snapshot_.reset();

    // Sync back.
    nodes_explored = atomic_nodes.load();
    total_lp_iters = atomic_lp_iters.load();
    total_work = atomic_work.units();

    if (portfolio) {
        // The result is the proving arm's tree, else the one with the best
        // bound: each covers the whole tree. Its frontier becomes the
        // caller's queue and its drops the search's.
        Int result_arm = proving_arm.load();
        if (result_arm < 0) {
            Real best = -kInf;
            for (Int a = 0; a < arm_count; ++a) {
                const Real bound = frontier_bound(arms[static_cast<std::size_t>(a)]);
                if (result_arm < 0 || bound > best) {
                    best = bound;
                    result_arm = a;
                }
            }
        }
        auto& result = arms[static_cast<std::size_t>(result_arm)];
        if (result_arm != 0) {
            queue = std::move(*result.own_queue);
        }
        {
            std::lock_guard<std::mutex> lock(no_verdict_mutex_);
            lp_stats_.dropped_node_bound = result.dropped_bound;
        }
        search_stats_.portfolio_arms = arm_count;
        search_stats_.portfolio_result_arm = result_arm;
        search_stats_.portfolio_proved = proving_arm.load() >= 0;
        if (verbose_) {
            for (Int a = 0; a < arm_count; ++a) {
                const auto& report = arms[static_cast<std::size_t>(a)];
                log_.log("Portfolio arm %d (%s): %d nodes%s\n", a, nodePolicyName(report.policy),
                         report.nodes, report.finished ? ", tree exhausted" : "");
            }
            if (proving_arm.load() >= 0) {
                log_.log("Portfolio: arm %d proved the result\n", result_arm);
            } else {
                log_.log("Portfolio: no arm proved the result; arm %d holds the best bound\n",
                         result_arm);
            }
        }
    }

    if (verbose_) {
        if (persistent) {
            log_.log("Persistent frontier: peak_active=%d idle_waits=%llu\n", peak_active.load(),
                     static_cast<unsigned long long>(idle_waits.load()));
        }
        if (rins_calls > 0) {
            double avg_fixed =
                static_cast<double>(rins_fixed_sum) / static_cast<double>(rins_calls);
            log_.log(
                "RINS(parallel): calls=%d solves=%d found=%d avg_fixed=%.1f "
                "skip_no_inc=%d skip_few_fix=%d\n",
                rins_calls, rins_solves, rins_found, avg_fixed, rins_skip_no_inc,
                rins_skip_few_fix);
        }
        if (nodes_explored >= node_limit_) {
            log_.log("Node limit reached.\n");
        } else if (elapsed() >= time_limit_) {
            log_.log("Time limit reached.\n");
        }
    }
}
#else
void MipSolver::solveParallel(const DualSimplexSolver& /*root_lp*/, NodeQueue& queue,
                              Int& nodes_explored, Int& total_lp_iters, double& total_work,
                              HeuristicRuntime& heuristic_runtime, SolutionPool& solution_pool,
                              Real& incumbent, std::vector<Real>& best_solution, Real root_bound,
                              const std::function<double()>& elapsed,
                              const LpProblem* /*proof_rows*/) {
    // Fallback to serial when TBB is not available.
    if (verbose_) {
        log_.log("TBB not available, falling back to serial.\n");
    }
    // Need a mutable LP solver for serial path.
    DualSimplexSolver lp;
    setLpPricingOptions(lp, lpOptions(), dual_retain_dse_weights_);
    lp.load(problem_);
    auto root_result = lp.solve();
    total_lp_iters += root_result.iterations;
    total_work += root_result.work_units;
    solveSerial(lp, queue, nodes_explored, total_lp_iters, total_work, heuristic_runtime,
                solution_pool, incumbent, best_solution, root_bound, elapsed, {});
}
#endif

namespace {

constexpr Int kMaxRootRestarts = 10;

struct FixedIntegers {
    Int fixed = 0;
    Int integers = 0;
};

FixedIntegers countFixedIntegers(const LpProblem& problem) {
    FixedIntegers count;
    for (Index j = 0; j < problem.num_cols; ++j) {
        if (problem.col_type[j] != VarType::Continuous) {
            ++count.integers;
            count.fixed += problem.col_lower[j] == problem.col_upper[j] ? 1 : 0;
        }
    }
    return count;
}

/// Turns a maximization into the minimization of its negated objective, in
/// place. Negation is exact, so applying it twice restores the model.
void negateObjective(LpProblem& problem) {
    for (auto& c : problem.obj) {
        c = -c;
    }
    problem.obj_offset = -problem.obj_offset;
    problem.sense = (problem.sense == Sense::Maximize) ? Sense::Minimize : Sense::Maximize;
}

}  // namespace

MipResult MipSolver::solve() {
    logged_incumbent_ = kInf;
    incumbent_log_start_ = SolveClock::now();
    serial_branch_events_delivered_ = serial_branch_events_omitted_ = 0;
    branch_inference_stats_.clear();
    branch_subtree_history_.clear();
    branch_inference_coverage_stats_ = {};
    branch_cutoff_stats_.clear();
    branch_cutoff_comparison_stats_ = {};
    branch_dual_degeneracy_stats_ = {};
    serial_node_policy_stats_ = {};
    search_stats_ = {};
    cut_share_seconds_ = time_limit_;
    root_learning_overhead_.reset(time_limit_);
    restart_overhead_.reset(time_limit_);
    restart_overhead_stats_ = {};
    rapid_learning_stats_ = {};
    root_lp_lookahead_stats_ = {};
    branching_stats_ = {};
    root_restart_stats_ = {};
    restart_cuts_.clear();
    restart_point_.clear();
    root_submip_history_ = {};
    if (!loaded_) {
        return {};
    }
    if (problem_.sense == Sense::Minimize) {
        return solveAfterLoadedJump(objective_cutoff_.value_or(kInf));
    }
    // The search solves minimizations only, so a maximization is solved as
    // min -c'x - offset and its objective values are negated back.
    struct RestoreSense {
        MipSolver& solver;
        ~RestoreSense() {
            negateObjective(solver.problem_);
            solver.log_obj_sign_ = 1.0;
        }
    } restore{*this};
    negateObjective(problem_);
    log_obj_sign_ = -1.0;
    MipResult result = solveAfterLoadedJump(objective_cutoff_ ? -*objective_cutoff_ : kInf);
    // 0.0 - x rather than -x, so an objective never set stays 0.0, not -0.0.
    result.objective = 0.0 - result.objective;
    result.best_bound = -result.best_bound;
    pre_root_stats_.incumbent_at_root = -pre_root_stats_.incumbent_at_root;
    return result;
}

MipResult MipSolver::solveAfterLoadedJump(Real cutoff) {
    if (!feasibility_jump_before_presolve_ || !pre_root_feasibility_jump_enabled_ || !presolve_ ||
        pre_root_lp_free_enabled_ || pre_root_lp_light_enabled_ || !integer_bounds_ok_ ||
        !problem_.hasIntegers() || problem_.hasNativeSos() || node_limit_ <= 0 ||
        time_limit_ <= 0.0) {
        return solveBelowCutoff(cutoff);
    }
    // One search with its own work cap, and no retries: the jump on the
    // reduced model, which is smaller, has those.
    const auto start = Deadline::Clock::now();
    const auto deadline = Deadline::after(std::min(1.0, 0.1 * time_limit_), start);
    auto jump = heuristic_detail::runPreRootFeasibilityJump(problem_, heuristic_seed_, deadline, 0);
    HeuristicSolution point;
    bool accepted = false;
    if (jump.solution) {
        point = std::move(*jump.solution);
        jump.work += static_cast<std::uint64_t>(problem_.matrix.numNonzeros()) + problem_.num_rows +
                     problem_.num_cols;
        point.objective = heuristic_detail::computeObjective(problem_, point.values);
        accepted = std::isfinite(point.objective) && isAcceptableIncumbent(point.values);
    }
    // A point that misses the caller's cutoff is no answer.
    const bool use_point = accepted && point.objective < cutoff;
    if (verbose_) {
        const char* stop = use_point           ? "feasible"
                           : accepted          ? "cutoff"
                           : jump.solution     ? "rejected"
                           : deadline.passed() ? "guard"
                                               : "search";
        log_.log("Pre-root feasibility jump (loaded model): work=%llu stop=%s objective=%.10e\n",
                 static_cast<unsigned long long>(jump.work), stop,
                 log_obj_sign_ * (use_point ? point.objective : kInf));
    }
    const double jump_work = static_cast<double>(jump.work) * 1e-6;

    struct RestoreRun {
        MipSolver& solver;
        double time_limit;
        IncumbentObserver observer;
        ~RestoreRun() {
            solver.time_limit_ = time_limit;
            solver.restart_cutoff_ = kInf;
            solver.loaded_jump_point_ = nullptr;
            solver.incumbent_observer_ = std::move(observer);
        }
    } restore{*this, time_limit_, incumbent_observer_};
    constexpr const char* kSource = "loaded_feasibility_jump";
    if (use_point) {
        logIncumbent(point.objective, kSource);
    }
    if (use_point && incumbent_observer_) {
        incumbent_observer_(point.values, kSource);
        // The solve can find worse points on its way to a better one. The
        // costs are copied: problem_ is the reduced model while it runs.
        incumbent_observer_ = [outer = incumbent_observer_, costs = problem_.obj,
                               offset = problem_.obj_offset, cutoff = point.objective](
                                  const std::vector<Real>& x, const std::string& source) {
            Real objective = offset;
            for (std::size_t j = 0; j < costs.size(); ++j) {
                objective += costs[j] * x[j];
            }
            if (objective < cutoff) {
                outer(x, source);
            }
        };
    }
    const double jump_seconds =
        std::chrono::duration<double>(Deadline::Clock::now() - start).count();
    time_limit_ = std::max(0.0, time_limit_ - jump_seconds);
    MipResult result;
    if (use_point) {
        restart_cutoff_ = point.objective;
        loaded_jump_point_ = &point.values;
        result = solveMinimization();
    } else {
        result = solveBelowCutoff(cutoff);
    }
    result.work_units += jump_work;
    result.time_seconds += jump_seconds;
    if (!use_point || result.status == Status::Unbounded ||
        (!result.solution.empty() && result.objective < point.objective)) {
        return result;
    }
    // Nothing better than the jump's point turned up. That point holds the
    // loaded model, so a withdrawal of the solve's points did not mean it.
    logIncumbent(point.objective, kSource);
    result.solution = std::move(point.values);
    result.objective = point.objective;
    if (result.status == Status::Infeasible) {
        result.status = Status::Optimal;
        result.best_bound = point.objective;
    }
    result.best_bound = std::min(result.best_bound, point.objective);
    result.gap = result.best_bound > -kInf ? computeGap(point.objective, result.best_bound) : kInf;
    const bool at_limit = result.status == Status::NodeLimit || result.status == Status::TimeLimit;
    if (at_limit && result.gap < gap_tol_) {
        result.status = Status::Optimal;
    }
    result.gap_limit_reached = result.status == Status::Optimal && result.gap > 0.0;
    return result;
}

MipResult MipSolver::solveBelowCutoff(Real cutoff) {
    if (cutoff == kInf) {
        return solveMinimization();
    }
    struct RestoreCutoff {
        MipSolver& solver;
        ~RestoreCutoff() { solver.restart_cutoff_ = kInf; }
    } restore{*this};
    // A native SOS model is also solved for its recession rays, under another
    // objective (confirmNativeSosUnbounded), so there the cutoff only filters.
    restart_cutoff_ = problem_.hasNativeSos() ? kInf : cutoff;
    MipResult result = solveMinimization();
    // The point of a model without columns is empty.
    const bool has_point =
        !result.solution.empty() || (problem_.num_cols == 0 && result.status == Status::Optimal);
    if (result.status == Status::Unbounded || (has_point && result.objective < cutoff)) {
        return result;
    }
    const MipResult none;
    result.solution.clear();
    result.objective = none.objective;
    result.gap = none.gap;
    result.gap_limit_reached = false;
    if (result.status == Status::Optimal) {
        result.status = Status::Infeasible;
        result.best_bound = kInf;
    }
    return result;
}

// Presolve's reductions hold to tolerances, and the reduced model's answer
// to the LP's; postsolved, a point that holds both can still miss a row of
// the model as loaded by far more (#244: a row removed as redundant at its
// bounds, with a coefficient of 4e6 on a column 1.3e-8 past one). Check the
// final point there, the gate every incumbent passes. A failing point is
// re-solved with its integers fixed. If that fails too, or moves a MIP's
// optimum off its bound, the model is solved again without presolve in the
// limits left, and that answer stands as it would with presolve off. So is
// an LP whose presolved LP only the final primal tolerance calls
// Infeasible (#695): presolve's rounding can be all of that infeasibility.
MipResult MipSolver::solveMinimization(bool allow_subtree_history) {
    const bool native_sos = problem_.hasNativeSos();
    if (native_sos && (node_limit_ <= 0 || time_limit_ <= 0.0)) {
        lp_stats_ = {};
        probing_stats_ = {};
        implication_graph_ = {};
        vb_store_ = {};
        MipResult stopped;
        stopped.status = time_limit_ <= 0.0 ? Status::TimeLimit : Status::NodeLimit;
        stopped.best_bound = -kInf;
        return stopped;
    }
    const auto t0 = SolveClock::now();
    const auto repair_deadline = Deadline::after(time_limit_);
    MipResult result = solveMinimizationOnce(allow_subtree_history);
    if (result.status == Status::Unbounded && native_sos) {
        return confirmNativeSosUnbounded(std::move(result));
    }
    // Without presolve the answer was never postsolved: every incumbent
    // already passed the gate, and an LP answer holds what the LP holds.
    const bool infeasible_unsure =
        result.status == Status::Infeasible && presolved_infeasible_unsure_;
    if (!infeasible_unsure &&
        (!presolve_ || result.solution.empty() || isAcceptableIncumbent(result.solution))) {
        return result;
    }
    branch_subtree_history_.clear();
    double repair_work = 0.0;
    Int repair_iterations = 0;
    Status repair_status = Status::Optimal;
    std::optional<HeuristicSolution> repaired;
    if (!infeasible_unsure) {
        repaired = repairPostsolvedPoint(result.solution, result.objective, repair_deadline,
                                         repair_work, repair_iterations, repair_status);
    }
    result.work_units += repair_work;
    result.lp_iterations += repair_iterations;
    const double elapsed = std::chrono::duration<double>(SolveClock::now() - t0).count();
    result.time_seconds = std::max(result.time_seconds, elapsed);
    if (repaired.has_value()) {
        const bool is_mip = problem_.hasIntegers() || problem_.hasNativeSos();
        result.solution = std::move(repaired->values);
        result.objective = repaired->objective;
        if (!is_mip && result.status == Status::Optimal) {
            // An LP's repair is a cold solve of the whole model.
            result.best_bound = result.objective;
        }
        result.best_bound = std::min(result.best_bound, result.objective);
        if (result.best_bound > -kInf) {
            result.gap = computeGap(result.objective, result.best_bound);
        }
        // A MIP's repair keeps the integers, which were optimal only for the
        // reduced model: its optimum stands only within the gap of the bound.
        if (result.status != Status::Optimal || result.gap < gap_tol_) {
            // A repair that only rounds leaves the logged values true.
            if (result.objective - logged_incumbent_ >
                1e-6 * std::max(1.0, std::abs(result.objective))) {
                withdrawIncumbentLog();
            }
            if (result.status == Status::Optimal && result.gap > 0.0) {
                result.gap_limit_reached = true;
            }
            return result;
        }
    } else {
        // No point of this run holds: report it as one without an incumbent.
        result.solution.clear();
        result.objective = kInf;
        result.gap = kInf;
        result.gap_limit_reached = false;
    }
    withdrawIncumbentLog();
    // An LP repair the deadline stopped used the time left (#675). It ends
    // as an LP stopped on time does (#336), with no bound: the first run's
    // came from the reduced model, whose answer missed the model as loaded.
    const bool repair_timed_out = repair_status == Status::TimeLimit;
    if (repair_timed_out || infeasible_unsure) {
        result.best_bound = -kInf;
    }
    const double time_left = repair_timed_out ? 0.0 : time_limit_ - elapsed;
    const Int nodes_left = node_limit_ - result.nodes;
    if (time_left <= 0.0 || nodes_left <= 0) {
        result.status = time_left <= 0.0 ? Status::TimeLimit : Status::NodeLimit;
        return result;
    }
    struct RestoreLimits {
        MipSolver& solver;
        double time_limit;
        Int node_limit;
        ~RestoreLimits() {
            solver.presolve_ = true;
            solver.time_limit_ = time_limit;
            solver.node_limit_ = node_limit;
        }
    } restore{*this, time_limit_, node_limit_};
    presolve_ = false;
    time_limit_ = time_left;
    node_limit_ = nodes_left;
    const auto first_gate_openings = search_stats_.det_heur_gate_openings;
    const auto root_sos2_stats = lp_stats_.root_sos2_propagation;
    const auto tree_sos2_stats = lp_stats_.tree_sos2_propagation;
    const auto first_probing_stats = probing_stats_;
    MipResult again = solveMinimizationOnce(false);
    search_stats_.det_heur_gate_openings += first_gate_openings;
    addSos2PropagationStats(lp_stats_.root_sos2_propagation, root_sos2_stats);
    addSos2PropagationStats(lp_stats_.tree_sos2_propagation, tree_sos2_stats);
    probing_stats_.tree_implication_fixings += first_probing_stats.tree_implication_fixings;
    probing_stats_.tree_implication_cutoffs += first_probing_stats.tree_implication_cutoffs;
    again.nodes += result.nodes;
    again.lp_iterations += result.lp_iterations;
    again.work_units += result.work_units;
    again.time_seconds += result.time_seconds;
    // The repaired point is feasible for the model as loaded; keep it when
    // the re-solve found none, or a worse one, in the limits left. Its bound
    // is the re-solve's: the first run's came from the reduced model.
    if (!result.solution.empty() &&
        (again.solution.empty() || result.objective < again.objective)) {
        again.solution = std::move(result.solution);
        again.objective = result.objective;
        if (again.status == Status::Infeasible) {
            again.status = Status::Error;
        }
        again.gap = again.best_bound > -kInf ? computeGap(again.objective, again.best_bound) : kInf;
        again.gap_limit_reached = again.status == Status::Optimal && again.gap > 0.0;
    }
    return again;
}

MipResult MipSolver::confirmNativeSosUnbounded(MipResult relaxation) {
    branch_subtree_history_.clear();
    // The unbounded LP ray is zero on every SOS member, since they all have
    // finite lower and upper bounds. An SOS-feasible MIP point can follow it
    // (scaling the rational ray to keep integer columns integral), but the
    // relaxation can also be unbounded when no such point exists.
    const Int nodes_left = node_limit_ - relaxation.nodes;
    const double time_left = time_limit_ - relaxation.time_seconds;
    if (nodes_left <= 0 || time_left <= 0.0) {
        relaxation.status = nodes_left <= 0 ? Status::NodeLimit : Status::TimeLimit;
        relaxation.best_bound = -kInf;
        return relaxation;
    }
    if (std::ranges::all_of(problem_.obj, [](Real c) { return c == 0.0; })) {
        relaxation.status = Status::Error;
        return relaxation;
    }
    struct RestoreObjectiveAndLimits {
        MipSolver& solver;
        std::vector<Real> objective;
        Real offset;
        Int node_limit;
        double time_limit;
        ~RestoreObjectiveAndLimits() {
            solver.problem_.obj = std::move(objective);
            solver.problem_.obj_offset = offset;
            solver.node_limit_ = node_limit;
            solver.time_limit_ = time_limit;
        }
    } restore{*this, problem_.obj, problem_.obj_offset, node_limit_, time_limit_};
    std::ranges::fill(problem_.obj, 0.0);
    problem_.obj_offset = 0.0;
    node_limit_ = nodes_left;
    time_limit_ = time_left;
    const auto root_sos2_stats = lp_stats_.root_sos2_propagation;
    const auto tree_sos2_stats = lp_stats_.tree_sos2_propagation;
    const MipResult feasibility = solveMinimization(false);
    addSos2PropagationStats(lp_stats_.root_sos2_propagation, root_sos2_stats);
    addSos2PropagationStats(lp_stats_.tree_sos2_propagation, tree_sos2_stats);
    relaxation.status = feasibility.solution.empty() ? feasibility.status : Status::Unbounded;
    relaxation.nodes += feasibility.nodes;
    relaxation.lp_iterations += feasibility.lp_iterations;
    relaxation.work_units += feasibility.work_units;
    relaxation.time_seconds += feasibility.time_seconds;
    relaxation.best_bound = feasibility.status == Status::Infeasible ? kInf : -kInf;
    return relaxation;
}

MipSolver::EarlyFixingOutcome MipSolver::fixBeforeCuts(Real incumbent, const RootPoint& root,
                                                       double& total_work) {
    const auto start = SolveClock::now();
    const Int fixed_before = countFixedIntegers(problem_).fixed;
    std::vector<Real> lower = problem_.col_lower;
    std::vector<Real> upper = problem_.col_upper;
    ReducedCostFixer fixer;
    fixer.load(problem_);
    std::vector<Index> tightened;
    // Into problem_'s own bounds, which the probing reads.
    bool feasible = !withinObjectiveStep(root.bound, incumbent) &&
                    fixer.applyGlobalFixing(root.reduced_costs, root.primals, root.bound,
                                            objectivePropagationCutoff(incumbent),
                                            problem_.col_lower, problem_.col_upper, tightened);
    const Int fixed_by_costs = countFixedIntegers(problem_).fixed;
    if (feasible && cutoff_probing_enabled_) {
        std::vector<Real> probed_lower;
        std::vector<Real> probed_upper;
        const Real cutoff = probingCutoff(currentObjectiveLattice(), incumbent);
        const auto stats =
            probeRootUnderCutoff(root.primals, cutoff, probed_lower, probed_upper, total_work);
        if (stats) {
            feasible = !stats->infeasible;
            if (feasible && stats->columns_fixed > 0) {
                problem_.col_lower = std::move(probed_lower);
                problem_.col_upper = std::move(probed_upper);
            }
        }
    }
    const double seconds = std::chrono::duration<double>(SolveClock::now() - start).count();
    cutoff_probing_stats_.time_seconds += seconds;
    cutoff_probing_stats_.incumbent_optimal = !feasible;
    const auto [fixed, integers] = countFixedIntegers(problem_);
    root_restart_stats_.columns_fixed_before_cuts += fixed - fixed_before;
    if (verbose_) {
        log_.log(
            "Fixing before the cuts: %d of %d integer columns by reduced costs, %d with probing, "
            "%.3fs%s\n",
            fixed_by_costs - fixed_before, integers, fixed - fixed_before, seconds,
            feasible ? "" : ", nothing better left");
    }
    if (!feasible) {
        return EarlyFixingOutcome::IncumbentOptimal;
    }
    if (fixed > fixed_before &&
        static_cast<Real>(fixed) >= kEarlyRestartShare * static_cast<Real>(integers)) {
        return EarlyFixingOutcome::Restart;
    }
    problem_.col_lower = std::move(lower);
    problem_.col_upper = std::move(upper);
    return EarlyFixingOutcome::TooFew;
}

bool MipSolver::rootRestartAllowed(Real incumbent, Real root_bound, bool presolved) const {
    // The per-column branch data and events are in the loaded model's
    // columns, which a restarted run cannot name.
    const bool per_column_data = serial_branch_observer_ || directional_inference_enabled_ ||
                                 inference_branch_coverage_enabled_ ||
                                 inference_branch_score_enabled_ || branch_cutoff_stats_enabled_ ||
                                 branch_cutoff_score_mode_ != BranchCutoffScoreMode::Off ||
                                 branch_subtree_history_enabled_;
    if (!root_restart_enabled_ || !presolve_ || per_column_data || problem_.hasNativeSos() ||
        incumbent == kInf || gapClosed(incumbent, root_bound) || timeLeft() <= 0.0 ||
        node_limit_ <= 1 || root_restart_stats_.restarts >= kMaxRootRestarts) {
        return false;
    }
    // A presolve that gave up leaves the fixed columns in, to count again.
    return root_restart_stats_.restarts == 0 || presolved;
}

bool MipSolver::wantRootRestart(Real incumbent, Real root_bound, bool presolved) const {
    if (!rootRestartAllowed(incumbent, root_bound, presolved)) {
        return false;
    }
    const auto [fixed, integers] = countFixedIntegers(problem_);
    // HiGHS 1.16.1 restarts after its root cut loop at 2.5% of the integer
    // columns, or at any of them the first time. Here the first needs 2.5%
    // too: with 0.6% fixed neos-860300 got worse, and a second root costs time.
    return fixed > 0 && static_cast<Real>(fixed) >= 0.025 * static_cast<Real>(integers);
}

void MipSolver::logClosingLine(const MipResult& result) {
    const Real objective = log_obj_sign_ * result.objective;
    if (result.status == Status::Optimal && !result.gap_limit_reached) {
        log_.log("Optimal: %.10e\n", objective);
        return;
    }
    log_.log("%s: %.10e (gap %.2f%%)\n",
             result.status == Status::Optimal ? "Gap-limited" : "Best solution", objective,
             result.gap * 100.0);
}

MipResult MipSolver::runRootRestart(Real incumbent, std::vector<Real> best_solution,
                                    double root_work, Real root_bound, IncumbentObserver observer) {
    const auto [fixed, integers] = countFixedIntegers(problem_);
    ++root_restart_stats_.restarts;
    root_restart_stats_.columns_fixed += fixed;
    if (verbose_) {
        log_.log(
            "\nRoot restart %d: %d of %d integer columns fixed (%.1f%%), presolving "
            "%d rows, %d cols again (times below count from here)\n",
            root_restart_stats_.restarts, fixed, integers,
            100.0 * static_cast<double>(fixed) / static_cast<double>(integers), problem_.num_rows,
            problem_.num_cols);
    }
    struct RestoreRun {
        MipSolver& solver;
        double time_limit;
        double cut_share_seconds;
        Int node_limit;
        SolveClock::time_point solve_start;
        Real cutoff;
        IncumbentObserver observer;
        ~RestoreRun() {
            solver.time_limit_ = time_limit;
            solver.cut_share_seconds_ = cut_share_seconds;
            solver.node_limit_ = node_limit;
            solver.solve_start_ = solve_start;
            solver.restart_cutoff_ = cutoff;
            solver.incumbent_observer_ = std::move(observer);
        }
    } restore{*this,
              time_limit_,
              cut_share_seconds_,
              node_limit_,
              solve_start_,
              restart_cutoff_,
              std::move(incumbent_observer_)};
    time_limit_ = std::max(0.0, timeLeft());
    cut_share_seconds_ = std::max(0.0, cut_share_seconds_ - root_work / kWorkUnitsPerSecond);
    node_limit_ -= 1;  // This run's root.
    restart_cutoff_ = incumbent;
    incumbent_observer_ = std::move(observer);

    MipResult result = solveMinimizationOnce(false);
    result.nodes += 1;
    if (result.solution.empty() || result.objective >= incumbent) {
        result.solution = std::move(best_solution);
        result.objective = incumbent;
    }
    if (result.status == Status::Infeasible) {
        if (verbose_) {
            log_.log("Nothing better than the incumbent is left after the restart.\n");
        }
        result.status = Status::Optimal;
        result.best_bound = incumbent;
        result.gap_limit_reached = false;
    } else if (result.status == Status::Unbounded) {
        // This run's root LP had an optimum.
        result.status = Status::Error;
        result.best_bound = root_bound;
    }
    // Left open by a limit, or an Error: by dropped nodes, or without an
    // optimum of its root LP. The first root's bound rests on none of these.
    const bool left_open = result.status == Status::NodeLimit ||
                           result.status == Status::TimeLimit || result.status == Status::Error;
    // The run logged its gap without the first root's bound, or none where a
    // limit came in its root LP and that had no bound (#929).
    const bool logged_gap_is_weaker =
        (left_open || result.gap_limit_reached) && root_bound > result.best_bound;
    result.best_bound = std::min(std::max(result.best_bound, root_bound), result.objective);
    // The first root's bound can close the gap of a run its own left open, or
    // prove the point optimal, whatever the gap tolerance.
    const bool proved = result.best_bound >= pruneBound(result.objective);
    if (proved) {
        result.best_bound = result.objective;
    }
    result.gap = computeGap(result.objective, result.best_bound);
    if (left_open && (proved || result.gap < gap_tol_)) {
        result.status = Status::Optimal;
        result.gap_limit_reached = true;
    }
    result.gap_limit_reached = result.gap_limit_reached && !proved;
    if (verbose_ && logged_gap_is_weaker) {
        logClosingLine(result);
    }
    return result;
}

MipResult MipSolver::solveMinimizationOnce(bool allow_subtree_history) {
    lp_stats_ = {};
    cut_stats_ = {};
    root_cut_family_stats_ = {};
    conflict_stats_ = {};
    pre_root_stats_ = {};
    branch_inference_coverage_stats_ = {};
    branch_cutoff_stats_.clear();
    branch_cutoff_comparison_stats_ = {};
    branch_dual_degeneracy_stats_ = {};
    branching_stats_ = {};
    search_stats_ = {};
    // A retry keeps work counters, but only the last attempt supplies a proof bound.
    serial_node_policy_stats_.proof_bound_improvement = 0.0;
    serial_node_policy_stats_.proof_completed = false;
    tree_presolve_stats_ = {};
    symmetry_stats_ = {};
    orbital_fixing_.clear();
    orbital_fixing_nodes_.store(0, std::memory_order_relaxed);
    orbital_fixing_columns_.store(0, std::memory_order_relaxed);
    orbital_fixing_cutoffs_.store(0, std::memory_order_relaxed);
    orbitopal_fixing_.clear();
    orbitopal_fixing_nodes_.store(0, std::memory_order_relaxed);
    orbitopal_fixing_columns_.store(0, std::memory_order_relaxed);
    orbitopal_fixing_cutoffs_.store(0, std::memory_order_relaxed);
    exact_refinement_stats_ = {};
    probing_stats_ = {};
    cutoff_probing_stats_ = {};
    root_learning_clauses_active_ = false;
    implication_graph_ = {};
    vb_store_ = {};
    clique_stats_ = {};
    conflict_graph_ = ConflictGraph{};
    clique_table_ = CliqueTable{};
    clique_node_attachments_.store(0, std::memory_order_relaxed);
    clique_node_tightenings_.store(0, std::memory_order_relaxed);
    rc_fixing_stats_ = {};
    rc_fixer_.reset();
    objective_cutoff_bounds_.reset();
    root_fixings_ = {};
    objective_propagator_.reset();
    // A lattice is detected per solve, and only with the option on: one left
    // from an earlier solve or model would prune on this one.
    objective_lattice_ = {};
    obj_prop_node_tightenings_.store(0, std::memory_order_relaxed);
    obj_prop_node_infeasible_.store(0, std::memory_order_relaxed);
    obj_prop_repropagations_.store(0, std::memory_order_relaxed);
    const bool root_submips = root_submips_enabled_ && root_submip_level_ < kMaxRootSubMipLevel;
    root_lurking_bounds_ = root_submips ? std::make_unique<LurkingBounds>() : nullptr;
    root_lurking_work_ = 0.0;
    root_reduced_cost_stats_ = {};
    submip_rens_stats_ = {};
    submip_rins_stats_ = {};
    submip_rins_effort_ = {};
    conflict_watches_.reset();
    for (auto& clause : conflict_pool_) {
        recycleConflictClause(std::move(clause));
    }
    conflict_pool_.clear();
    if (conflict_watches_enabled_ && conflicts_enabled_ && num_threads_ <= 1) {
        conflict_watches_ = std::make_unique<ConflictWatchIndex>();
    }
    conflict_scores_.assign(problem_.num_cols, 0.0);
    conflict_restart_activity_ = 0.0;
    sibling_branch_cache_.clear();
    lp_stats_.root_policy = root_lp_policy_;
    exact_refinement_stats_.mode = exact_refinement_mode_;
    exact_refinement_stats_.rational_verification_enabled = exact_refinement_rational_check_;

    std::vector<SparseRow> restart_cuts = std::exchange(restart_cuts_, {});
    const std::vector<Real> restart_point = std::exchange(restart_point_, {});
    restart_guide_.clear();

    auto start_time = SolveClock::now();
    solve_start_ = start_time;
    auto elapsed = [&]() -> double {
        auto now = SolveClock::now();
        return std::chrono::duration<double>(now - start_time).count();
    };
    if (rapid_learning_bench_stats_) {
        log_.log("Rapid bench attempt: start\n");
    }
    const auto bench_phase_start = [&] { return rapid_learning_bench_stats_ ? elapsed() : 0.0; };
    const auto bench_phase_end = [&](const char* name, double start) {
        if (rapid_learning_bench_stats_) {
            log_.log("Rapid bench phase: name=%s seconds=%.9g\n", name, elapsed() - start);
        }
    };
    bool bench_incumbent_seen = false;
    // The final result still goes through the loaded-model checks after postsolve.
    const auto record_incumbent = [&](Real objective, const char* source) {
        logIncumbent(objective, source);
        if (rapid_learning_bench_stats_ && !bench_incumbent_seen && restart_cutoff_ == kInf) {
            bench_incumbent_seen = true;
            log_.log("Rapid bench working incumbent: source=%s seconds=%.9g value=%.17g\n", source,
                     elapsed(), log_obj_sign_ * objective);
        }
    };
    const auto observe_bench_incumbents = [&](SolutionPool& pool) {
        if (rapid_learning_bench_stats_) {
            pool.setObserver([&](const HeuristicSolution& point, const std::string& source) {
                record_incumbent(point.objective, source.c_str());
            });
        }
    };
    auto canonicalReportedWork = [&](double work_units) -> double { return work_units; };

    // Print banner before presolve (uses original problem dimensions).
    const bool restarted = restart_cutoff_ < kInf;
    const std::vector<Real>* const loaded_jump_point = std::exchange(loaded_jump_point_, nullptr);
    if (verbose_ && problem_.hasIntegers() && (!restarted || loaded_jump_point != nullptr)) {
        log_.log("mipx v%s\n", MIPX_VERSION);

        // Thread count and platform capabilities.
        unsigned logical = std::thread::hardware_concurrency();
        unsigned physical = getPhysicalCores();
        const char* tbb_str = "";
        const char* simd_str = "";
#ifdef MIPX_HAS_TBB
        tbb_str = ", TBB";
#endif
#ifdef __AVX512F__
        simd_str = ", AVX-512";
#elif defined(__AVX2__)
        simd_str = ", AVX2";
#elif defined(__AVX__)
        simd_str = ", AVX";
#elif defined(__SSE4_2__)
        simd_str = ", SSE4.2";
#elif defined(MIPX_SIMD_NEON)
        simd_str = ", NEON";
#endif
        log_.log(
            "Thread count: %u physical cores, %u logical processors, using up to %d threads%s%s\n",
            physical, logical, num_threads_, tbb_str, simd_str);

        // Build type string.
        char type_buf[128] = "";
        if (model_binary_vars_ > 0 || model_general_integer_vars_ > 0) {
            char* p = type_buf;
            p += std::snprintf(p, sizeof(type_buf), " (");
            bool first = true;
            if (model_binary_vars_ > 0) {
                p += std::snprintf(p, sizeof(type_buf) - (p - type_buf), "%d binary",
                                   model_binary_vars_);
                first = false;
            }
            if (model_general_integer_vars_ > 0) {
                if (!first) {
                    p += std::snprintf(p, sizeof(type_buf) - (p - type_buf), ", ");
                }
                p += std::snprintf(p, sizeof(type_buf) - (p - type_buf), "%d integer",
                                   model_general_integer_vars_);
                first = false;
            }
            if (model_continuous_vars_ > 0) {
                if (!first) {
                    p += std::snprintf(p, sizeof(type_buf) - (p - type_buf), ", ");
                }
                p += std::snprintf(p, sizeof(type_buf) - (p - type_buf), "%d continuous",
                                   model_continuous_vars_);
            }
            std::snprintf(p, sizeof(type_buf) - (p - type_buf), ")");
        }
        log_.log("Solving MIP with:\n  %d rows, %d cols%s, %d nonzeros\n", problem_.num_rows,
                 problem_.num_cols, type_buf, problem_.matrix.numNonzeros());

        // Settings line: only non-default values.
        char settings[2048] = "";  // room for every entry at once, "%.0f" of any double too
        char* sp = settings;
        if (time_limit_ != kDefaultTimeLimit) {
            sp += std::snprintf(sp, sizeof(settings) - (sp - settings), "time=%.0fs ", time_limit_);
        }
        if (SolveClock::usesCpuTime()) {
            sp += std::snprintf(sp, sizeof(settings) - (sp - settings), "clock=cpu ");
        }
        if (gap_tol_ != 1e-4) {
            sp += std::snprintf(sp, sizeof(settings) - (sp - settings), "gap=%.2f%% ",
                                gap_tol_ * 100.0);
        }
        if (node_limit_ != kDefaultNodeLimit) {
            sp += std::snprintf(sp, sizeof(settings) - (sp - settings), "nodes=%d ", node_limit_);
        }
        if (!presolve_) {
            sp += std::snprintf(sp, sizeof(settings) - (sp - settings), "presolve=off ");
        }
        const PresolveOptions presolve_options = presolveOptions();
        if (presolve_options.enable_forcing_rows) {
            sp += std::snprintf(sp, sizeof(settings) - (sp - settings), "presolve_forcing=on ");
        }
        if (presolve_options.enable_dual_fixing) {
            sp += std::snprintf(sp, sizeof(settings) - (sp - settings), "presolve_dual_fixing=on ");
        }
        if (presolve_options.enable_coefficient_tightening) {
            sp += std::snprintf(sp, sizeof(settings) - (sp - settings),
                                "presolve_coeff_tightening=on ");
        }
        if (presolve_options.aggregator_fill_refusals !=
            PresolveOptions::mip().aggregator_fill_refusals) {
            sp += std::snprintf(sp, sizeof(settings) - (sp - settings),
                                "presolve_aggregator_refusals=%d ",
                                presolve_options.aggregator_fill_refusals);
        }
        if (!tree_presolve_enabled_) {
            sp += std::snprintf(sp, sizeof(settings) - (sp - settings), "tree_presolve=off ");
        } else if (tree_presolve_binary_lite_profile_active_) {
            sp += std::snprintf(sp, sizeof(settings) - (sp - settings),
                                "tree_presolve_profile=binary-lite ");
        }
        if (!tree_cuts_enabled_) {
            sp += std::snprintf(sp, sizeof(settings) - (sp - settings), "tree_cuts=off ");
        }
        if (!cuts_enabled_) {
            sp += std::snprintf(sp, sizeof(settings) - (sp - settings), "cuts=off ");
        }
        if (max_cut_rounds_ != 20) {
            sp += std::snprintf(sp, sizeof(settings) - (sp - settings), "cut_rounds=%d ",
                                max_cut_rounds_);
        }
        if (cut_effort_mode_ != CutEffortMode::Auto) {
            sp += std::snprintf(sp, sizeof(settings) - (sp - settings), "cut_mode=%s ",
                                cutEffortName(cut_effort_mode_));
        }
        if (root_lp_policy_ != RootLpPolicy::DualDefault) {
            sp += std::snprintf(sp, sizeof(settings) - (sp - settings), "root_lp=%s ",
                                rootPolicyName(root_lp_policy_));
        }
        if (parallel_mode_ != ParallelMode::Deterministic) {
            sp += std::snprintf(sp, sizeof(settings) - (sp - settings),
                                "parallel_mode=opportunistic ");
        }
        if (heuristic_seed_ != 1) {
            sp += std::snprintf(sp, sizeof(settings) - (sp - settings), "heur_seed=%llu ",
                                static_cast<unsigned long long>(heuristic_seed_));
        }
        if (search_profile_ != SearchProfile::Default) {
            sp += std::snprintf(sp, sizeof(settings) - (sp - settings), "search=%s ",
                                searchProfileName(search_profile_));
        }
        if (pre_root_lp_free_enabled_) {
            sp += std::snprintf(sp, sizeof(settings) - (sp - settings),
                                "pre_root_lpfree=on pre_root_work=%.0f pre_root_rounds=%d ",
                                pre_root_lp_free_work_budget_, pre_root_lp_free_max_rounds_);
        }
        if (pre_root_lp_light_enabled_) {
            sp += std::snprintf(sp, sizeof(settings) - (sp - settings),
                                "pre_root_lplight=on lplight_backend=%s ", lpLightBackendName());
        }
        if (!pre_root_portfolio_enabled_) {
            sp += std::snprintf(sp, sizeof(settings) - (sp - settings), "pre_root_sched=fixed ");
        }
        if (sp > settings) {
            // Trim trailing space.
            if (sp > settings && *(sp - 1) == ' ') {
                *(sp - 1) = '\0';
            }
            log_.log("  Settings  : %s\n", settings);
        }
        log_.log("\n");
    }

    // Presolve.
    Presolver presolver;
    const bool native_sos = problem_.hasNativeSos();
    const bool propagate_native_sos2 = sos2_propagation_enabled_ && !problem_.native_sos2.empty();
    if (native_sos) {
        presolver.setDeadline(Deadline::after(timeLeft()));
    }
    {
        // Presolve probing (#336) and the enumeration (#715) run against the
        // solve's deadline too.
        presolver.setPassDeadline(Deadline::after(timeLeft()));
        auto presolve_options = presolveOptions();
        // The dependent equations' factorization too (#609), on HiGHS's
        // formula as PresolveOptions asks: at its own 100 s it could outlive
        // the solve's limit.
        presolve_options.dependent_equations_time_limit =
            std::min({presolve_options.dependent_equations_time_limit,
                      std::max(1.0, std::min(0.01 * time_limit_, 100.0)), timeLeft()});
        // The late rounds (#982) and the aggregator's long pass (#1119) were
        // measured on the loaded model only.
        if (root_restart_stats_.restarts > 0) {
            presolve_options.enable_late_rounds = false;
            presolve_options.enable_aggregator_long_pass = false;
        }
        presolve_options.keep_cliques = clique_table_probing_;
        presolver.setOptions(presolve_options);
        if (loaded_jump_point != nullptr) {
            presolver.setObjectiveCutoff(restart_cutoff_);
        }
    }
    LpProblem working_problem;
    bool did_presolve = false;
    presolved_infeasible_unsure_ = false;
    double symmetry_pre_work = 0.0;
    double restart_cut_work = 0.0;
    Index symmetry_cuts_added = 0;

    if (presolve_) {
        working_problem = presolver.presolve(problem_);
        if (native_sos && timeLeft() <= 0.0) {
            MipResult stopped;
            stopped.status = Status::TimeLimit;
            stopped.best_bound = -kInf;
            stopped.time_seconds = elapsed();
            return stopped;
        }
        const auto& stats = presolver.stats();
        if (stats.vars_removed > 0 || stats.rows_removed > 0 ||
            (native_sos && stats.bounds_tightened > 0)) {
            did_presolve = true;
            if (verbose_) {
                log_.log(
                    "Presolve: %d vars removed, %d rows removed, "
                    "%d bounds tightened, %d rounds (%d changed), %.3fs "
                    "[rules: %s] [examined: %d rows, %d cols]\n\n",
                    stats.vars_removed, stats.rows_removed, stats.bounds_tightened, stats.rounds,
                    stats.rounds_with_changes, stats.time_seconds,
                    formatPresolveRuleChanges(stats).c_str(), stats.rows_examined,
                    stats.cols_examined);
            }
            if (!restart_cuts.empty() && !presolver.isInfeasible()) {
                std::uint64_t visits = 0;
                restart_cuts = presolver.mapRowsForward(restart_cuts, working_problem, visits);
                restart_cut_work = static_cast<double>(visits) * 1e-6;
            }
        } else {
            if (verbose_ && stats.gave_up_emptied_row) {
                log_.log(
                    "Presolve: gave up, a miss is too small to tell from its own rounding "
                    "(#679, #942)\n\n");
            }
            working_problem = problem_;
        }
    } else {
        working_problem = problem_;
    }

    // As HiGHS's getReducedPrimalSolution. Symmetry cuts below add rows only.
    if (const auto& point = loaded_jump_point != nullptr ? *loaded_jump_point : restart_point;
        !point.empty() && !presolver.isInfeasible()) {
        restart_guide_ = did_presolve ? presolver.mapForward(point) : point;
    }

    if (verbose_ && !presolver.isInfeasible()) {
        logSetRows(log_, working_problem);
    }

    // Report-only (#1051): nothing below reads what it finds, and its work is
    // not charged to the solve.
    if (symmetry_detection_report_ && verbose_ && !presolver.isInfeasible()) {
        logSymmetryDetection(log_, working_problem);
    }

    // Fixing by symmetry (#1135) hands on bounds only. What detects below
    // reads the model they leave, so it needs no order of the columns shared
    // with this.
    bool symmetry_infeasible = false;
    if (symmetry_fixing_enabled_ && !presolver.isInfeasible() && integer_bounds_ok_) {
        const auto start = SolveClock::now();
        const SymmetryFixingResult fixing = fixBySymmetry(working_problem);
        symmetry_infeasible = fixing.infeasible;
        symmetry_pre_work += static_cast<double>(fixing.work) * kSymmetryWorkUnit;
        symmetry_stats_.symmetry_fixing_rounds = fixing.rounds;
        symmetry_stats_.symmetry_fixing_columns = fixing.columns_fixed;
        if (verbose_ && fixing.rounds > 0) {
            log_.log(
                "Symmetry fixing: %d integer columns fixed on %d orbits in %d rounds, "
                "%.3fs%s\n",
                fixing.columns_fixed, fixing.orbits, fixing.rounds,
                std::chrono::duration<double>(SolveClock::now() - start).count(),
                fixing.infeasible           ? ", infeasible"
                : fixing.work_limit_reached ? ", stopped at its work limit"
                                            : "");
        }
    }

    // Orbital (#1052) and orbitopal (#1053) fixing read the group of the
    // model the tree solves. The rows added later are cuts valid for it, so
    // the group stays one of the tree's symmetries.
    if ((orbital_fixing_enabled_ || orbitopal_fixing_enabled_) && !working_problem.hasNativeSos() &&
        !presolver.isInfeasible()) {
        SymmetryDetectionResult found = detectSymmetry(working_problem);
        const double detect_work = static_cast<double>(found.work) * kSymmetryWorkUnit;
        symmetry_pre_work += detect_work;
        symmetry_stats_.detect_work_units += detect_work;
        if (orbitopal_fixing_enabled_ && !found.skipped && !found.orbitopes.empty()) {
            orbitopal_fixing_.load(found.orbitopes, working_problem.col_lower,
                                   working_problem.col_upper, working_problem.col_type);
            // An orbitope is a component of the generators: orbital fixing
            // takes the others, so each part of the group is handled once. A
            // generator that moves columns both in and out of the orbitopes
            // would break that product, so then orbitopal fixing stands down.
            const auto handled = [&](const ColumnPermutation& gen) {
                return std::ranges::count_if(gen.cols,
                                             [&](Index j) { return orbitopal_fixing_.handles(j); });
            };
            const bool split = std::ranges::all_of(found.generators, [&](const auto& gen) {
                const auto in = handled(gen);
                return in == 0 || in == std::ssize(gen.cols);
            });
            if (split) {
                std::erase_if(found.generators, [&](const ColumnPermutation& gen) {
                    return !gen.cols.empty() && handled(gen) == std::ssize(gen.cols);
                });
            } else {
                orbitopal_fixing_.clear();
            }
        }
        if (orbital_fixing_enabled_ && !found.skipped && !found.generators.empty()) {
            orbital_fixing_.load(found.generators, working_problem.col_lower,
                                 working_problem.col_upper, working_problem.col_type);
        }
        symmetry_stats_.orbital_fixing_generators = orbital_fixing_.numGenerators();
        symmetry_stats_.orbitopal_fixing_orbitopes = orbitopal_fixing_.numOrbitopes();
        if (verbose_ && !orbital_fixing_.empty()) {
            log_.log("Orbital fixing: %d generators on the presolved model.\n",
                     orbital_fixing_.numGenerators());
        }
        if (verbose_ && !orbitopal_fixing_.empty()) {
            log_.log("Orbitopal fixing: %d orbitopes on the presolved model.\n",
                     orbitopal_fixing_.numOrbitopes());
        }
    }

    // The linear automorphism detector does not include native SOS support.
    if (legacySymmetryActive() && !working_problem.hasNativeSos()) {
        symmetry_manager_.detect(working_problem);
        const double detect_work = symmetry_manager_.detectWorkUnits();
        symmetry_pre_work += detect_work;
        symmetry_stats_.detect_work_units = detect_work;
        const SymmetryManager* ptr = symmetry_manager_.hasSymmetry() ? &symmetry_manager_ : nullptr;
        symmetry_stats_.orbits = static_cast<Int>(symmetry_manager_.orbits().size());
        branching_rule_.setSymmetryManager(ptr);
        if (ptr) {
            symmetry_cuts_added = symmetry_manager_.addSymmetryCuts(working_problem);
            symmetry_stats_.cuts_added = symmetry_cuts_added;
            const double cut_work = symmetry_manager_.cutWorkUnits();
            symmetry_pre_work += cut_work;
            symmetry_stats_.cut_work_units = cut_work;
            if (verbose_) {
                const auto& orbits = symmetry_manager_.orbits();
                log_.log(
                    "Symmetry detected %zu orbit%s ("
                    "%d symmetry cut%s added).\n",
                    orbits.size(), orbits.size() == 1 ? "" : "s", symmetry_cuts_added,
                    symmetry_cuts_added == 1 ? "" : "s");
            }
        }
    } else {
        branching_rule_.setSymmetryManager(nullptr);
    }

    if (presolver.isInfeasible() || symmetry_infeasible || !integer_bounds_ok_) {
        MipResult result;
        result.status = Status::Infeasible;
        result.nodes = 0;
        result.lp_iterations = 0;
        result.work_units = canonicalReportedWork(symmetry_pre_work);
        result.time_seconds = elapsed();
        if (verbose_) {
            log_.log(!integer_bounds_ok_   ? "An integer column has no integer value in its "
                                             "bounds.\n"
                     : symmetry_infeasible ? "Symmetry fixing detected infeasibility.\n"
                     : loaded_jump_point != nullptr
                         ? "Presolve found nothing better than the jump's point.\n"
                         : "Presolve detected infeasibility.\n");
        }
        return result;
    }

    if (working_problem.num_cols == 0) {
        // Presolve drops or refutes every row it empties, or gives up
        // (#659, #679), so a row here is one it left as it was, e.g. past
        // its deadline; with no columns left, 0 must satisfy it.
        bool rows_hold = true;
        for (Index i = 0; i < working_problem.num_rows; ++i) {
            rows_hold = rows_hold && working_problem.row_lower[i] <= kLpFreeFeasTol &&
                        working_problem.row_upper[i] >= -kLpFreeFeasTol;
        }
        if (!rows_hold) {
            MipResult result;
            result.status = Status::Infeasible;
            result.work_units = canonicalReportedWork(symmetry_pre_work);
            result.time_seconds = elapsed();
            return result;
        }
        MipResult result;
        result.status = Status::Optimal;
        result.objective = working_problem.obj_offset;
        result.best_bound = working_problem.obj_offset;
        result.gap = 0.0;
        result.nodes = 0;
        result.lp_iterations = 0;
        result.work_units = canonicalReportedWork(symmetry_pre_work);
        result.time_seconds = elapsed();
        if (did_presolve) {
            result.solution = presolver.postsolve({});
        }
        // problem_ is still the model as loaded here; a point that fails it
        // is repaired, or replaced, by solveMinimization() (#244).
        if (incumbent_observer_ && isAcceptableIncumbent(result.solution)) {
            incumbent_observer_(result.solution, "presolve");
        }
        record_incumbent(result.objective, "presolve");
        return result;
    }

    // Native propagation restricts the root bounds for this solve only.
    const bool using_transformed_problem = did_presolve || symmetry_cuts_added > 0 ||
                                           propagate_native_sos2 ||
                                           symmetry_stats_.symmetry_fixing_columns > 0;
    symmetry_stats_.cuts_applied = (symmetry_cuts_added > 0) && using_transformed_problem;
    LpProblem original_problem;
    // Root cut propagation and root reduced-cost fixing can both tighten
    // problem_ in place. Restore the loaded bounds before a repeated solve.
    std::vector<Real> saved_root_lower;
    std::vector<Real> saved_root_upper;

    bool problem_restored = false;
    auto restoreProblem = [&]() {
        if (problem_restored) {
            return;
        }
        problem_restored = true;
        // The two snapshots can allocate separately. Bounds have not changed
        // if copying the second snapshot fails.
        if (!saved_root_lower.empty() && !saved_root_upper.empty()) {
            problem_.col_lower = std::move(saved_root_lower);
            problem_.col_upper = std::move(saved_root_upper);
        }
        if (!using_transformed_problem) {
            return;
        }
        problem_ = std::move(original_problem);
        refreshTreePresolveProfile();
    };
    struct RestoreProblemOnExit {
        decltype(restoreProblem)& restore;
        ~RestoreProblemOnExit() { restore(); }
    } restore_problem_on_exit{restoreProblem};
    if (using_transformed_problem) {
        original_problem = std::move(problem_);
        problem_ = std::move(working_problem);
        refreshTreePresolveProfile();
    }

    auto applyPostsolve = [&](MipResult& result) {
        if (did_presolve) {
            // LP/MIP subsolvers already report values in the transformed space
            // including transformed obj_offset. Postsolve reconstructs primal
            // variables only; objective/bound offsets must not be added again.
            // A restarted run can end on its cutoff, whose point the caller
            // holds. Only a model presolve emptied has an empty point.
            if (!result.solution.empty() ||
                (result.status == Status::Optimal && (!restarted || problem_.num_cols == 0))) {
                result.solution = presolver.postsolve(result.solution);
            }
        }
    };

    // The GPU's search beside this run (#1105), if there is one. Its thread uses nothing of
    // the run, and ends with it on any way out.
    std::optional<heuristic_detail::GpuImproveWorker> gpu_search;
    const bool gpu_turns = gpu_improve_repeatable_ && parallel_mode_ == ParallelMode::Deterministic;
    auto observeIncumbents = [&](SolutionPool& pool) {
        if (!incumbent_observer_ && !log_incumbents_ && !gpu_search) {
            return;
        }
        // The pool checks its points against the reduced model, and a
        // postsolved point can still miss the model as loaded (#245). Report
        // it checked there, repaired with its integers fixed, or not at all.
        // The repair's work is the observer's, not the search's. It finishes
        // a point already found, so it runs to its iteration cap (#351, #675).
        // The log line has the pool's objective, without that check.
        pool.setObserver([&](const HeuristicSolution& solution, const std::string& source) {
            record_incumbent(solution.objective, source.c_str());
            if (gpu_search) {
                gpu_search->offer(solution);
            }
            if (!incumbent_observer_) {
                return;
            }
            const LpProblem& loaded =
                using_transformed_problem && !problem_restored ? original_problem : problem_;
            std::vector<Real> x =
                did_presolve ? presolver.postsolve(solution.values) : solution.values;
            double observer_work = 0.0;
            auto checked = completeIncumbent(loaded, x, solution.objective, observer_work);
            if (checked.has_value()) {
                incumbent_observer_(checked->values, source);
            }
        });
    };

    // For the root (#999); the tree looks again at what the root leaves.
    updateObjectiveLattice();

    // If no integers, solve as LP directly.
    if (!problem_.hasIntegers() && !problem_.hasNativeSos()) {
        if (verbose_) {
            log_.log("mipx v%s\n", MIPX_VERSION);
            unsigned logical = std::thread::hardware_concurrency();
            const char* tbb_str = "";
#ifdef MIPX_HAS_TBB
            tbb_str = ", TBB";
#endif
            log_.log("Thread count: %u logical processors, using up to 1 thread%s\n", logical,
                     tbb_str);
            log_.log("Solving LP with:\n  %d rows, %d cols, %d nonzeros\n\n", problem_.num_rows,
                     problem_.num_cols, problem_.matrix.numNonzeros());
        }

        std::vector<Real> point;
        auto solveLp = [&](const LpProblem& model) {
            DualSimplexSolver lp;
            setLpPricingOptions(lp, lpOptions(), dual_retain_dse_weights_);
            lp.load(model);
            lp.setVerbose(verbose_);
            setLpTimeLimit(lp, timeLeft());
            const auto solved = lp.solve();
            presolved_infeasible_unsure_ = did_presolve && lp.infeasibleAtFinalPrimalTol();
            point = solved.status == Status::Optimal ? lp.getPrimalValues() : std::vector<Real>{};
            return solved;
        };
        // As mipx-solve folds an LP (#612, #826). What a MIP's presolve left
        // without integers is not folded, there as here.
        std::optional<LpFold> fold;
        if (lp_folding_ && loaded_lp_) {
            const auto fold_start = Deadline::Clock::now();
            fold = foldLp(problem_);
            if (verbose_) {
                const double seconds =
                    std::chrono::duration<double>(Deadline::Clock::now() - fold_start).count();
                if (fold) {
                    log_.log("Folding: %d rows, %d cols, %d nonzeros, %.4fs\n\n",
                             fold->problem.num_rows, fold->problem.num_cols,
                             fold->problem.matrix.numNonzeros(), seconds);
                } else {
                    log_.log("Folding: none, %.4fs\n\n", seconds);
                }
            }
        }
        auto lr = solveLp(fold ? fold->problem : problem_);
        if (fold && lr.status != Status::TimeLimit) {
            // The folded LP's verdict is the LP's own, but for tolerances: only
            // a lifted point that holds the unfolded LP is taken, and any other
            // verdict than a time limit comes from the unfolded LP.
            bool holds = false;
            if (lr.status == Status::Optimal) {
                point = fold->lift(point);
                holds = pointHoldsModel(problem_, point);
            }
            if (!holds) {
                if (verbose_) {
                    std::fflush(stdout);
                    log_.log("The folded model %s; solving again without folding\n",
                             lr.status == Status::Optimal
                                 ? "gave a point that misses the unfolded one"
                                 : "has no optimum");
                }
                const auto folded = lr;
                if (timeLeft() > 0.0) {
                    lr = solveLp(problem_);
                    lr.iterations += folded.iterations;
                    lr.work_units += folded.work_units;
                } else {
                    presolved_infeasible_unsure_ = false;
                    lr.status = Status::TimeLimit;
                }
            }
        }

        MipResult result;
        result.status = lr.status;
        result.objective = lr.objective;
        result.best_bound = lr.objective;
        result.gap = 0.0;
        if (lr.status == Status::TimeLimit) {
            // Stopped by the deadline (#336): no point and no bound.
            result.objective = kInf;
            result.best_bound = -kInf;
            result.gap = kInf;
        }
        if (restarted && lr.status != Status::Optimal) {
            result.best_bound = -kInf;  // The caller falls back on its own.
        }
        result.nodes = 0;
        result.lp_iterations = lr.iterations;
        result.work_units = canonicalReportedWork(lr.work_units + symmetry_pre_work);
        result.time_seconds = elapsed();
        if (lr.status == Status::Optimal) {
            result.solution = std::move(point);
            record_incumbent(result.objective, "presolve_lp");
            if (verbose_) {
                std::fflush(stdout);
                log_.log("\nOptimal: %.10e (%d iterations)\n", log_obj_sign_ * result.objective,
                         lr.iterations);
            }
        }
        applyPostsolve(result);
        restoreProblem();
        // After a restart the observer has seen this solve's other incumbents.
        if (restarted && incumbent_observer_ && result.status == Status::Optimal &&
            isAcceptableIncumbent(result.solution)) {
            incumbent_observer_(result.solution, "presolve_lp");
        }
        return result;
    }

    branching_rule_.reset(problem_.num_cols);
    if (conflict_activity_branching_enabled_ && conflicts_enabled_ && num_threads_ <= 1) {
        conflict_scores_.resize(problem_.num_cols, 0.0);
    }
    // Set every solve, so turning strong branching back on takes effect.
    branching_rule_.setStrongBranchProbeBudget(
        strong_branching_enabled_ ? ReliabilityBranching::kDefaultStrongBranchProbeBudget : 0);
    Real incumbent = kInf;
    std::vector<Real> best_solution;
    Int total_lp_iters = 0;
    double total_work = symmetry_pre_work + restart_cut_work;

    std::vector<Index> discrete_vars;
    discrete_vars.reserve(problem_.num_cols);
    for (Index j = 0; j < problem_.num_cols; ++j) {
        if (isDiscreteType(problem_.col_type[j])) {
            discrete_vars.push_back(j);
        }
    }

    // Root conflict graph and clique table over the presolved problem. Built
    // before probing so both root separation and node propagation see it.
    // Presolve's cliques hold for its reduced model, so they go with it.
    buildCliqueTable(clique_table_probing_ && did_presolve ? std::span(presolver.cliques())
                                                           : std::span<const Clique>{});
    // Charge what the build produced, not its wall-clock time: total_work is
    // deterministic, and replays compare it exactly.
    // Over the unlimited size the edges are too many to stand for the work.
    const auto clique_reads = conflict_graph_.numBinaries() > ConflictGraph::kUnlimitedBinaries
                                  ? conflict_graph_.numReads() + clique_table_.numReads()
                                  : std::int64_t{clique_stats_.num_conflict_edges};
    total_work += static_cast<double>(clique_reads + clique_stats_.num_cliques) * 1e-6;

    // Root probing: discover implications, variable bounds, and fixings.
    if ((probing_enabled_ || systematic_probing_enabled_) && !discrete_vars.empty()) {
        const double bench_start = bench_phase_start();
        std::optional<OverheadBudget::Phase> phase;
        if (systematic_probing_enabled_ && root_learning_overhead_.limit) {
            const auto now = Deadline::Clock::now();
            phase = root_learning_overhead_.start(timeLeft(now), now);
        }
        const bool can_probe = !phase || phase->canStart();
        if (can_probe && !using_transformed_problem) {
            saved_root_lower = problem_.col_lower;
            saved_root_upper = problem_.col_upper;
        }
        const bool probing_infeasible = runRootProbing(phase ? &*phase : nullptr);
        if (phase && can_probe) {
            root_learning_overhead_.charge(*phase, Deadline::Clock::now(),
                                           probing_stats_.variables_probed);
        }
        bench_phase_end("probing", bench_start);
        total_work += systematic_probing_enabled_
                          ? static_cast<double>(probing_stats_.row_visits +
                                                probing_stats_.implication_candidates) *
                                1e-6
                          : static_cast<double>(probing_stats_.work) * kProbingWorkUnit;
        if (probing_infeasible) {
            MipResult result;
            result.status = Status::Infeasible;
            result.nodes = 0;
            result.lp_iterations = total_lp_iters;
            result.work_units = canonicalReportedWork(total_work);
            result.time_seconds = elapsed();
            restoreProblem();
            return result;
        }
    }

    if (propagate_native_sos2) {
        auto& stats = lp_stats_.root_sos2_propagation;
        stats = propagateSos2(problem_, problem_.col_lower, problem_.col_upper);
        total_work += static_cast<double>(stats.member_visits) * 1e-6;
        if (verbose_) {
            log_.log("Root SOS2 propagation: fixings=%llu prunes=%d\n",
                     static_cast<unsigned long long>(stats.fixings), stats.prunes);
        }
        if (stats.prunes > 0) {
            MipResult result;
            result.status = Status::Infeasible;
            result.work_units = canonicalReportedWork(total_work);
            result.time_seconds = elapsed();
            restoreProblem();
            return result;
        }
    }

    SolutionPool solution_pool(problem_.sense);
    observe_bench_incumbents(solution_pool);
    if (root_rapid_learning_enabled_ && !discrete_vars.empty() &&
        rapid_learning_stats_.stop == RapidLearningStop::NotRun) {
        const double bench_start = bench_phase_start();
        const auto now = Deadline::Clock::now();
        const auto phase = root_learning_overhead_.start(timeLeft(now), now);
        const bool can_learn = root_rapid_learning_max_nodes_ > 0 &&
                               root_rapid_learning_row_budget_ > 0 && phase.canStart();
        if (can_learn && !using_transformed_problem && saved_root_lower.empty()) {
            saved_root_lower = problem_.col_lower;
            saved_root_upper = problem_.col_upper;
        }
        const bool infeasible = runRootRapidLearning(
            solution_pool, using_transformed_problem ? &original_problem : nullptr,
            did_presolve ? &presolver : nullptr, phase);
        if (root_learning_overhead_.limit && can_learn) {
            root_learning_overhead_.charge(phase, Deadline::Clock::now(),
                                           rapid_learning_stats_.nodes);
        }
        bench_phase_end("rapid_learning", bench_start);
        root_learning_clauses_active_ = rapid_learning_stats_.conflicts_imported > 0;
        total_work +=
            (static_cast<double>(rapid_learning_stats_.row_visits) + rapid_learning_stats_.nodes) *
            1e-6;
        if (infeasible) {
            MipResult result;
            result.status = Status::Infeasible;
            result.work_units = canonicalReportedWork(total_work);
            result.time_seconds = elapsed();
            restoreProblem();
            return result;
        }
        if (auto best = solution_pool.bestSolution()) {
            incumbent = best->objective;
            best_solution = std::move(best->values);
            logIncumbent(incumbent, "root_rapid_learning");
        }
    }
    if (gpu_improve_enabled_ && root_submip_level_ == 0 && !discrete_vars.empty() &&
        !problem_.hasNativeSos()) {
        heuristic_detail::GpuImproveOptions options{.seed = heuristic_seed_};
        if (gpu_improve_test_mode_) {
            options.device = heuristic_detail::JumpDevice::CpuLanes;
            options.searches = 32;
            options.steps_per_call = 200;
            options.calls_per_start = 1;  // A test's solve ends before many calls.
        }
        if (gpu_turns) {
            // Of an M5 Pro's calls, about as long as kGpuTurnWork takes the solve, and as much
            // again for the LPs.
            options.lp_work_per_call = 10.0;
            options.lp_iterations = 2000;
        }
        const Int calls_per_turn = gpu_improve_test_mode_ ? 1 : 5;
        gpu_search.emplace(problem_, options, Deadline::after(timeLeft()),
                           gpu_turns ? calls_per_turn : 0);
        for (const auto* point : {&best_solution, &restart_guide_}) {
            if (!point->empty()) {
                gpu_search->offer({*point, heuristic_detail::computeObjective(problem_, *point)});
            }
        }
    }
    observeIncumbents(solution_pool);

    const bool pre_root_stage_enabled =
        (pre_root_lp_free_enabled_ || pre_root_lp_light_enabled_) && !discrete_vars.empty();
    // Takes a point of a heuristic before the root LP when it beats the incumbent and holds
    // both the reduced and the loaded model. Adds the checks to `work`. A cutoff can stand
    // without a point: with `below_cutoff` the point has to beat that too.
    auto acceptPreRootPoint = [&](HeuristicSolution& candidate, const char* source,
                                  std::uint64_t& work, bool below_cutoff = false) {
        auto validationWork = [](const LpProblem& model) {
            return static_cast<std::uint64_t>(model.matrix.numNonzeros()) + model.num_rows +
                   model.num_cols;
        };
        work += validationWork(problem_);
        bool valid = isAcceptableIncumbent(candidate.values);
        if (valid && using_transformed_problem) {
            const auto checkLoaded = [&](std::span<const Real> point) {
                work += validationWork(original_problem);
                if (!pointHoldsModel(original_problem, point)) {
                    return false;
                }
                work += original_problem.num_cols;
                const Real loaded_objective =
                    heuristic_detail::computeObjective(original_problem, point);
                // Like rapid learning, use the more conservative objective
                // for the cutoff if presolve changed the arithmetic.
                candidate.objective = std::max(candidate.objective, loaded_objective);
                return std::isfinite(loaded_objective);
            };
            // load() has already linearized model features in original_problem.
            // Postsolve restores those columns too. Symmetry cuts only add rows.
            valid = did_presolve ? checkLoaded(presolver.postsolve(candidate.values))
                                 : checkLoaded(candidate.values);
        }
        if (!valid ||
            ((below_cutoff || !best_solution.empty()) && candidate.objective >= incumbent)) {
            return false;
        }
        incumbent = candidate.objective;
        best_solution = candidate.values;
        solution_pool.submit(std::move(candidate), source, 0);
        return true;
    };
    Int gpu_points = 0;
    Int gpu_points_refused = 0;
    Int gpu_test_waits = 0;
    constexpr double kGpuTurnWork = 100.0;
    double next_gpu_turn = -1.0;  // Of total_work; below 0 before the search starts.
    // Called where the run can take a new incumbent, by one thread at a time.
    struct DropGpuPointsOnExit {
        std::function<bool(bool)>& take;
        std::function<void(std::span<const Real>, bool)>& offer_lp;
        ~DropGpuPointsOnExit() {
            take = nullptr;
            offer_lp = nullptr;
        }
    } drop_gpu_points_on_exit{take_gpu_point_, offer_lp_point_};
    if (gpu_search) {
        take_gpu_point_ = [&](bool in_tree) {
            if (gpu_improve_test_mode_) {
                if (gpu_improve_tree_only_ && !in_tree) {
                    return false;
                }
                if (!gpu_turns && gpu_points == 0 && gpu_test_waits < 20) {
                    ++gpu_test_waits;
                    gpu_search->waitForCall();
                }
            }
            std::optional<HeuristicSolution> point;
            if (!gpu_turns) {
                point = gpu_search->take(incumbent);
            } else if (gpu_search->started()) {
                const double turn_work = gpu_improve_test_mode_ ? 0.2 : kGpuTurnWork;
                if (next_gpu_turn < 0.0) {
                    next_gpu_turn = total_work + turn_work;
                }
                if (total_work >= next_gpu_turn) {
                    point = gpu_search->nextTurn(incumbent);
                    next_gpu_turn = total_work + turn_work;
                }
            }
            if (!point) {
                return false;
            }
            std::uint64_t checks = 0;  // Not the solve's work, as the search's own is not.
            const bool taken = acceptPreRootPoint(*point, "gpu_search", checks, true);
            ++(taken ? gpu_points : gpu_points_refused);
            return taken;
        };
        if (gpu_improve_lp_points_enabled_) {
            // The root's last point replaces the one before; a node's waits for its turn.
            offer_lp_point_ = [&](std::span<const Real> point, bool in_tree) {
                gpu_search->offerLpPoint(point, /*replace=*/!in_tree);
            };
        }
    }
    // Ends the search, and takes what it found last.
    const auto finishGpuSearch = [&] {
        if (!gpu_search) {
            return;
        }
        gpu_search->stop();
        if (!gpu_turns) {  // Else the clock has decided how far the last turn came.
            takeGpuPoint();
        }
        take_gpu_point_ = nullptr;
        offer_lp_point_ = nullptr;
        gpu_improve_lp_starts_ += gpu_search->result().lp_starts;
        if (verbose_) {
            const auto& found = gpu_search->result();
            if (!gpu_search->error().empty()) {
                log_.log("GPU search: failed: %s\n", gpu_search->error().c_str());
            } else if (!gpu_search->started()) {
                log_.log("GPU search: no point to start from\n");
            } else if (found.device.empty()) {
                log_.log("GPU search: no device\n");
            } else {
                log_.log(
                    "GPU search: device=%s searches=%d calls=%lld points=%lld lps=%lld "
                    "improvements=%d taken=%d refused=%d\n",
                    found.device.c_str(), found.searches, static_cast<long long>(found.calls),
                    static_cast<long long>(found.points), static_cast<long long>(found.lp_solves),
                    static_cast<Int>(found.improvements.size()), gpu_points, gpu_points_refused);
                if (found.lp_starts > 0) {
                    log_.log(
                        "GPU search: %lld starts from LP points gave %lld improvements\n",
                        static_cast<long long>(found.lp_starts),
                        static_cast<long long>(std::ranges::count_if(
                            found.improvements, [](const auto& i) { return i.from_lp_point; })));
                }
            }
        }
        gpu_search.reset();
    };
    if (pre_root_feasibility_jump_enabled_ && !pre_root_stage_enabled && best_solution.empty() &&
        !discrete_vars.empty() && !problem_.hasNativeSos() &&
        (!restarted || loaded_jump_point != nullptr)) {
        const auto now = Deadline::Clock::now();
        const auto deadline = Deadline::after(std::min(3.0, 0.25 * timeLeft(now)), now);
        std::vector<Real> start;
        if (loaded_jump_point != nullptr) {
            start = did_presolve ? presolver.mapForward(*loaded_jump_point) : *loaded_jump_point;
        }
        auto jump = heuristic_detail::runPreRootFeasibilityJump(
            problem_, heuristic_seed_, deadline, pre_root_feasibility_jump_fresh_retries_,
            pre_root_feasibility_jump_fresh_work_, start,
            pre_root_feasibility_jump_objective_work_);
        bool accepted = false;
        // The better points sit closer to the rows' tolerances, which postsolve can
        // magnify, so the first one is the fallback when the best is refused (#965).
        for (auto* point : {&jump.solution, &jump.first}) {
            accepted = accepted || (*point && acceptPreRootPoint(
                                                  **point, "pre_root_feasibility_jump", jump.work));
        }
        total_work += static_cast<double>(jump.work) * 1e-6;
        if (verbose_) {
            log_.log("Pre-root feasibility jump: work=%llu stop=%s objective=%.10e%s%s\n",
                     static_cast<unsigned long long>(jump.work),
                     accepted
                         ? "feasible"
                         : (jump.solution ? "rejected" : (deadline.passed() ? "guard" : "search")),
                     log_obj_sign_ * incumbent, start.empty() ? "" : " start=loaded",
                     accepted && jump.timed_out ? " cut_short=guard" : "");
        }
    }
    // LocalMIP (#1083) after the jump: from nothing when there is no point, and when asked
    // to, from the best one.
    if (pre_root_local_mip_enabled_ && !pre_root_stage_enabled && !restarted &&
        !discrete_vars.empty() && !problem_.hasNativeSos() &&
        (best_solution.empty() || pre_root_local_mip_improve_) && timeLeft() > 0.0) {
        const auto now = Deadline::Clock::now();
        const auto deadline = Deadline::after(std::min(5.0, 0.25 * timeLeft(now)), now);
        const bool improve = !best_solution.empty();
        // So that a tiny model without a point does not take the whole limit, which is
        // seconds: no first point of the #1083 runs took this many visits a nonzero.
        constexpr std::uint64_t kVisitsPerNonzero = 200000;
        const auto nonzeros =
            std::max<std::uint64_t>(1, static_cast<std::uint64_t>(problem_.matrix.numNonzeros()));
        const auto limit = std::min(static_cast<std::uint64_t>(pre_root_local_mip_work_) * 1000000,
                                    kVisitsPerNonzero * nonzeros);
        auto search = heuristic_detail::runPreRootLocalMip(problem_, heuristic_seed_, deadline,
                                                           limit, 256 * nonzeros, best_solution);
        bool accepted = false;
        for (auto* point : {&search.solution, &search.first}) {
            accepted = accepted ||
                       (*point && acceptPreRootPoint(**point, "pre_root_local_mip", search.work));
        }
        total_work += static_cast<double>(search.work) * 1e-6;
        if (verbose_) {
            log_.log(
                "Pre-root LocalMIP: work=%llu first=%llu stop=%s objective=%.10e%s spent=%.2fs "
                "time=%.2fs\n",
                static_cast<unsigned long long>(search.work),
                static_cast<unsigned long long>(search.first_work),
                accepted
                    ? "feasible"
                    : (search.timed_out ? "guard"
                                        : (search.solution && !improve ? "rejected" : "search")),
                log_obj_sign_ * incumbent, improve ? " start=incumbent" : "",
                std::chrono::duration<double>(Deadline::Clock::now() - now).count(), elapsed());
        }
    }
    // A local search of its own for covering and partitioning models (#1142), on the
    // solve's thread before there are others.
    if (pre_root_set_search_enabled_ && !pre_root_stage_enabled && !restarted &&
        !discrete_vars.empty() && !problem_.hasNativeSos() && timeLeft() > 0.0 &&
        heuristic_detail::setLocalSearchApplies(problem_, symmetry_cuts_added)) {
        const auto now = Deadline::Clock::now();
        // So that a tiny model does not take the whole limit. Both limits are from #1147.
        constexpr std::uint64_t kVisitsPerNonzero = 30000;
        const auto limit =
            std::min(static_cast<std::uint64_t>(pre_root_set_search_work_) * 1000000,
                     kVisitsPerNonzero * static_cast<std::uint64_t>(problem_.matrix.numNonzeros()));
        auto search = heuristic_detail::runSetLocalSearch(
            problem_, Deadline::after(0.1 * timeLeft(now), now), limit, incumbent);
        const bool accepted =
            search.solution &&
            acceptPreRootPoint(*search.solution, "pre_root_set_search", search.work);
        total_work += static_cast<double>(search.work) * 1e-6;
        if (verbose_) {
            log_.log(
                "Pre-root set search: work=%llu descents=%lld stop=%s point=%s objective=%.10e "
                "spent=%.2fs time=%.2fs\n",
                static_cast<unsigned long long>(search.work),
                static_cast<long long>(search.descents), search.timed_out ? "guard" : "work",
                accepted ? "better" : (search.solution ? "rejected" : "none"),
                log_obj_sign_ * incumbent,
                std::chrono::duration<double>(Deadline::Clock::now() - now).count(), elapsed());
        }
    }
    // HiGHS's central rounding (#1020): the centre alone before the root LP, which
    // can take most of the time limit, and from the LP's vertex to it after that. Not in
    // a restarted run, which has a point already, held back until the cut loop.
    std::vector<Real> centre;
    Real centre_objective = kInf;
    // For the centre and both roundings. The centre's own work limit should bind
    // first; a rounding's propagation can run into this, as on germanrr (#1024).
    double central_seconds = 0.1 * timeLeft();
    auto runCentralRounding = [&](std::span<const Real> vertex) {
        const double started = elapsed();
        auto rounding = heuristic_detail::runCentralRounding(
            problem_, vertex, centre, incumbent,
            Deadline::after(std::min(central_seconds, timeLeft())));
        central_seconds = std::max(central_seconds - (elapsed() - started), 0.0);
        total_lp_iters += rounding.lp_iterations;
        total_work += rounding.work_units;
        if (rounding.solution && isAcceptableIncumbent(rounding.solution->values)) {
            incumbent = rounding.solution->objective;
            best_solution = rounding.solution->values;
            solution_pool.submit(std::move(*rounding.solution), "central_rounding", 0);
        }
        if (verbose_) {
            log_.log("Central rounding: from=%s points=%d lp_iters=%d objective=%.10e time=%.2fs\n",
                     vertex.empty() ? "centre" : "root", rounding.points, rounding.lp_iterations,
                     log_obj_sign_ * incumbent, elapsed());
        }
    };
    if (root_central_rounding_enabled_ && !restarted && incumbent == kInf &&
        best_solution.empty() && !discrete_vars.empty() && !problem_.hasNativeSos() &&
        timeLeft() > 0.0) {
        const double started = elapsed();
        auto point = heuristic_detail::computeCentralPoint(problem_, central_seconds);
        total_work += point.work_units;
        centre = std::move(point.values);
        central_seconds = std::max(central_seconds - (elapsed() - started), 0.0);
        if (verbose_) {
            log_.log("Analytic centre: %s barrier_iters=%d seconds=%.2f\n",
                     centre.empty() ? "none" : "found", point.iterations, elapsed() - started);
        }
        if (!centre.empty()) {
            runCentralRounding({});
            centre_objective = incumbent;
        }
    }
    if (pre_root_stage_enabled) {
        pre_root_stats_.enabled = true;
        pre_root_stats_.lp_light_enabled = pre_root_lp_light_enabled_;
        pre_root_stats_.lp_light_available = pre_root_lp_light_enabled_ && hasLpLightCapability();

        std::optional<LpLightGuide> lp_light_guide;
        if (pre_root_stats_.lp_light_available) {
            lp_light_guide =
                solveLpLightGuide(problem_, timeLeft(), lpOptions(), dual_retain_dse_weights_);
            if (lp_light_guide.has_value()) {
                pre_root_stats_.lp_light_lp_solves = 1;
                pre_root_stats_.lp_light_lp_iterations = lp_light_guide->iterations;
                pre_root_stats_.lp_light_lp_work = lp_light_guide->work_units;
                total_lp_iters += lp_light_guide->iterations;
                total_work += lp_light_guide->work_units;
            }
        }
        const bool run_lp_free_arms = pre_root_lp_free_enabled_;
        const bool run_lp_light_arms = lp_light_guide.has_value();
        std::vector<PreRootArm> available_arms;
        if (run_lp_free_arms) {
            available_arms.push_back(PreRootArm::FeasJump);
            available_arms.push_back(PreRootArm::Fpr);
            available_arms.push_back(PreRootArm::LocalMip);
        }
        if (run_lp_light_arms) {
            available_arms.push_back(PreRootArm::LpLightFpr);
            available_arms.push_back(PreRootArm::LpLightDiving);
        }
        const Int hw_threads =
            static_cast<Int>(std::max<unsigned>(1, std::thread::hardware_concurrency()));
        const Int stage_threads = std::max<Int>(1, std::min(num_threads_, hw_threads));
        const bool adaptive_portfolio_requested =
            pre_root_portfolio_enabled_ && available_arms.size() > 1;
        const bool force_fixed_for_determinism =
            (parallel_mode_ == ParallelMode::Deterministic) && (stage_threads > 1);
        pre_root_stats_.portfolio_enabled =
            adaptive_portfolio_requested && !force_fixed_for_determinism;
        const auto lp_light_primals = run_lp_light_arms
                                          ? std::span<const Real>(lp_light_guide->primals.data(),
                                                                  lp_light_guide->primals.size())
                                          : std::span<const Real>{};
        const auto lp_light_reduced_costs =
            run_lp_light_arms ? std::span<const Real>(lp_light_guide->reduced_costs.data(),
                                                      lp_light_guide->reduced_costs.size())
                              : std::span<const Real>{};

        if (verbose_ && pre_root_lp_light_enabled_ && !pre_root_stats_.lp_light_available) {
            log_.log("Pre-root LP-light requested but unavailable (backend=%s).\n",
                     lpLightBackendName());
        }
        if (verbose_ && pre_root_stats_.lp_light_available && !run_lp_light_arms) {
            log_.log(
                "Pre-root LP-light guide solve unavailable for this model; "
                "continuing with LP-free arms only.\n");
        }
        if (verbose_ && force_fixed_for_determinism && adaptive_portfolio_requested) {
            log_.log(
                "Pre-root adaptive portfolio disabled in deterministic multi-thread mode; "
                "using fixed schedule.\n");
        }
        if (!run_lp_free_arms && !run_lp_light_arms) {
            if (verbose_) {
                log_.log("Pre-root stage enabled but no usable arms are available.\n");
            }
        } else {
            class AdaptivePortfolioState {
            public:
                AdaptivePortfolioState(bool enabled, HeuristicRuntimeMode mode,
                                       std::span<const PreRootArm> arms)
                    : enabled_(enabled), mode_(mode), arms_(arms.begin(), arms.end()) {
                    alpha_.fill(1.0);
                    beta_.fill(1.0);
                    reward_sum_.fill(0.0);
                    pulls_.fill(0);
                    improvements_.fill(0);
                }

                PreRootArm select(Int round, std::mt19937_64& rng, bool local_mip_allowed) {
                    std::lock_guard<std::mutex> lock(mutex_);
                    ++epochs_;
                    if (arms_.empty()) {
                        return PreRootArm::FeasJump;
                    }
                    std::array<PreRootArm, kPreRootArmCount> eligible{};
                    std::size_t eligible_count = 0;
                    for (PreRootArm arm : arms_) {
                        if (!local_mip_allowed && arm == PreRootArm::LocalMip) {
                            continue;
                        }
                        eligible[eligible_count++] = arm;
                    }
                    if (eligible_count == 0) {
                        return PreRootArm::FeasJump;
                    }
                    if (!enabled_) {
                        if (mode_ == HeuristicRuntimeMode::Deterministic) {
                            const std::size_t idx =
                                static_cast<std::size_t>(std::max<Int>(0, round)) % eligible_count;
                            ++pulls_[preRootArmIndex(eligible[idx])];
                            return eligible[idx];
                        }
                        const std::size_t idx =
                            std::uniform_int_distribution<std::size_t>(0, eligible_count - 1)(rng);
                        ++pulls_[preRootArmIndex(eligible[idx])];
                        return eligible[idx];
                    }

                    // Warm-up: make one pull from each available arm before sampling.
                    for (std::size_t i = 0; i < eligible_count; ++i) {
                        const PreRootArm arm = eligible[i];
                        if (pulls_[preRootArmIndex(arm)] == 0) {
                            ++pulls_[preRootArmIndex(arm)];
                            return arm;
                        }
                    }

                    if (mode_ == HeuristicRuntimeMode::Deterministic) {
                        // Deterministic adaptive choice: pick highest posterior mean with stable
                        // tie-break.
                        PreRootArm best_arm = eligible[0];
                        double best_score = -1.0;
                        std::size_t best_idx = preRootArmIndex(best_arm);
                        for (std::size_t i = 0; i < eligible_count; ++i) {
                            const PreRootArm arm = eligible[i];
                            const std::size_t idx = preRootArmIndex(arm);
                            const double denom = alpha_[idx] + beta_[idx];
                            const double score = (denom > 0.0) ? (alpha_[idx] / denom) : 0.0;
                            if (score > best_score + 1e-12 ||
                                (std::abs(score - best_score) <= 1e-12 && idx < best_idx)) {
                                best_score = score;
                                best_arm = arm;
                                best_idx = idx;
                            }
                        }
                        ++pulls_[preRootArmIndex(best_arm)];
                        return best_arm;
                    }

                    PreRootArm best_arm = eligible[0];
                    double best_score = -1.0;
                    for (std::size_t i = 0; i < eligible_count; ++i) {
                        const PreRootArm arm = eligible[i];
                        const std::size_t idx = preRootArmIndex(arm);
                        const double score = sampleBeta(alpha_[idx], beta_[idx], rng);
                        if (score > best_score) {
                            best_score = score;
                            best_arm = arm;
                        }
                    }
                    ++pulls_[preRootArmIndex(best_arm)];
                    return best_arm;
                }

                void update(PreRootArm arm, double reward, bool improved) {
                    std::lock_guard<std::mutex> lock(mutex_);
                    if (!enabled_ && mode_ == HeuristicRuntimeMode::Deterministic) {
                        return;
                    }
                    const std::size_t idx = preRootArmIndex(arm);
                    const double clipped = std::clamp(reward, 0.0, 1.0);
                    reward_sum_[idx] += clipped;
                    alpha_[idx] += clipped;
                    beta_[idx] += (1.0 - clipped);

                    if (improved) {
                        ++improvements_[idx];
                        ++wins_total_;
                        effort_scale_ = std::min(1.75, effort_scale_ * 1.08);
                    } else if (clipped <= 1e-9) {
                        ++stagnant_total_;
                        effort_scale_ = std::max(0.35, effort_scale_ * 0.94);
                    }
                }

                [[nodiscard]] double currentBudget(double base_budget) const {
                    std::lock_guard<std::mutex> lock(mutex_);
                    return std::max(1.0, base_budget * effort_scale_);
                }
                [[nodiscard]] Int epochs() const {
                    std::lock_guard<std::mutex> lock(mutex_);
                    return epochs_;
                }
                [[nodiscard]] Int winsTotal() const {
                    std::lock_guard<std::mutex> lock(mutex_);
                    return wins_total_;
                }
                [[nodiscard]] Int stagnantTotal() const {
                    std::lock_guard<std::mutex> lock(mutex_);
                    return stagnant_total_;
                }
                [[nodiscard]] double effortScale() const {
                    std::lock_guard<std::mutex> lock(mutex_);
                    return effort_scale_;
                }
                [[nodiscard]] Int improvements(PreRootArm arm) const {
                    std::lock_guard<std::mutex> lock(mutex_);
                    return improvements_[preRootArmIndex(arm)];
                }
                [[nodiscard]] double rewardSum(PreRootArm arm) const {
                    std::lock_guard<std::mutex> lock(mutex_);
                    return reward_sum_[preRootArmIndex(arm)];
                }

            private:
                bool enabled_ = false;
                HeuristicRuntimeMode mode_ = HeuristicRuntimeMode::Deterministic;
                std::vector<PreRootArm> arms_;
                mutable std::mutex mutex_;
                std::array<double, kPreRootArmCount> alpha_{};
                std::array<double, kPreRootArmCount> beta_{};
                std::array<double, kPreRootArmCount> reward_sum_{};
                std::array<Int, kPreRootArmCount> pulls_{};
                std::array<Int, kPreRootArmCount> improvements_{};
                Int epochs_ = 0;
                Int wins_total_ = 0;
                Int stagnant_total_ = 0;
                double effort_scale_ = 1.0;
            };

            AdaptivePortfolioState portfolio(pre_root_stats_.portfolio_enabled,
                                             heuristicRuntimeMode(parallel_mode_), available_arms);
            std::vector<LpProblem> stage_thread_problems;
            if (stage_threads > 1) {
                stage_thread_problems.reserve(static_cast<std::size_t>(stage_threads));
                for (Int t = 0; t < stage_threads; ++t) {
                    stage_thread_problems.push_back(problem_);
                }
            }
            auto stageProblemForThread = [&](Int thread_id) -> const LpProblem& {
                if (stage_thread_problems.empty()) {
                    return problem_;
                }
                return stage_thread_problems[static_cast<std::size_t>(thread_id)];
            };
            std::atomic<Int> next_round{0};
            std::atomic<bool> should_stop{false};
            std::atomic<Int> calls{0};
            std::atomic<Int> improvements{0};
            std::atomic<Int> feasible_found{0};
            std::atomic<Int> early_stops{0};
            std::atomic<Int> fj_calls{0};
            std::atomic<Int> fpr_calls{0};
            std::atomic<Int> local_mip_calls{0};
            std::atomic<Int> lp_light_calls{0};
            std::atomic<Int> lp_light_fpr_calls{0};
            std::atomic<Int> lp_light_diving_calls{0};
            AtomicWorkUnits stage_work;
            std::atomic<double> first_feasible_seconds{kInf};
            constexpr uint64_t kNoFirstFeasibleWorkTick = std::numeric_limits<uint64_t>::max();
            std::atomic<uint64_t> first_feasible_work_tick{kNoFirstFeasibleWorkTick};
            SolutionPool pre_root_pool(problem_.sense);
            observe_bench_incumbents(pre_root_pool);
            if (incumbent < kInf) {
                pre_root_pool.submit({best_solution, incumbent}, "root_rapid_learning", 0);
            }
            observeIncumbents(pre_root_pool);
            Real deterministic_stage_incumbent = pre_root_pool.bestObjective();
            std::vector<Real> deterministic_incumbent_values = best_solution;
            const auto stage_start = SolveClock::now();
            auto stageElapsed = [&]() -> double {
                return std::chrono::duration<double>(SolveClock::now() - stage_start).count();
            };
            auto addStageWork = [&](double add) { stage_work.count(workUnitTicks(add)); };
            auto roundSeed = [&](Int round) -> uint64_t {
                uint64_t x = heuristic_seed_ ^ (0x9e3779b97f4a7c15ULL *
                                                static_cast<uint64_t>(std::max<Int>(0, round) + 1));
                x += 0x9e3779b97f4a7c15ULL;
                x = (x ^ (x >> 30U)) * 0xbf58476d1ce4e5b9ULL;
                x = (x ^ (x >> 27U)) * 0x94d049bb133111ebULL;
                x = x ^ (x >> 31U);
                return x;
            };

            auto countArmCall = [&](PreRootArm arm) {
                switch (arm) {
                    case PreRootArm::FeasJump:
                        ++fj_calls;
                        break;
                    case PreRootArm::Fpr:
                        ++fpr_calls;
                        break;
                    case PreRootArm::LocalMip:
                        ++local_mip_calls;
                        break;
                    case PreRootArm::LpLightFpr:
                        ++lp_light_calls;
                        ++lp_light_fpr_calls;
                        break;
                    case PreRootArm::LpLightDiving:
                        ++lp_light_calls;
                        ++lp_light_diving_calls;
                        break;
                }
            };

            struct PreRootRoundResult {
                Int round = -1;
                Int thread_id = 0;
                PreRootArm arm = PreRootArm::FeasJump;
                std::optional<HeuristicSolution> candidate;
                double local_work = 0.0;
            };

            auto runPreRootRound =
                [&](Int round, Int thread_id, std::mt19937_64& round_rng,
                    Real deterministic_incumbent_for_round,
                    std::span<const Real> deterministic_incumbent_span) -> PreRootRoundResult {
                PreRootRoundResult out;
                out.round = round;
                out.thread_id = thread_id;
                const LpProblem& round_problem = stageProblemForThread(thread_id);

                const Real incumbent_for_round = (parallel_mode_ == ParallelMode::Deterministic)
                                                     ? deterministic_incumbent_for_round
                                                     : pre_root_pool.bestObjective();
                std::optional<HeuristicSolution> incumbent_sol;
                std::span<const Real> incumbent_span_for_round = deterministic_incumbent_span;
                if (parallel_mode_ != ParallelMode::Deterministic) {
                    incumbent_sol = pre_root_pool.bestSolution();
                    if (incumbent_sol.has_value()) {
                        incumbent_span_for_round = std::span<const Real>(
                            incumbent_sol->values.data(), incumbent_sol->values.size());
                    } else {
                        incumbent_span_for_round = std::span<const Real>{};
                    }
                }
                const bool has_incumbent = std::isfinite(incumbent_for_round) &&
                                           incumbent_for_round < kInf &&
                                           !incumbent_span_for_round.empty();
                out.arm = portfolio.select(round, round_rng, has_incumbent);

                switch (out.arm) {
                    case PreRootArm::FeasJump: {
                        out.candidate = runLpFreeFeasJump(round_problem, discrete_vars, round_rng,
                                                          incumbent_for_round, out.local_work);
                        break;
                    }
                    case PreRootArm::Fpr: {
                        out.candidate = runLpFreeFpr(round_problem, discrete_vars, round_rng,
                                                     incumbent_for_round, out.local_work);
                        break;
                    }
                    case PreRootArm::LocalMip: {
                        const std::span<const Real> incumbent_span = incumbent_span_for_round;
                        if (incumbent_span.empty()) {
                            break;
                        }
                        // The work of 64 full passes a round, half of it without a better point.
                        const auto pass =
                            static_cast<std::uint64_t>(round_problem.matrix.numNonzeros()) +
                            round_problem.num_rows + round_problem.num_cols;
                        auto found = heuristic_detail::runPreRootLocalMip(
                            round_problem, round_rng(), Deadline::after(timeLeft()), 64 * pass,
                            32 * pass, incumbent_span);
                        out.local_work += static_cast<double>(found.work) * 1e-6;
                        if (found.solution &&
                            improvesObjective(round_problem.sense, found.solution->objective,
                                              incumbent_for_round)) {
                            out.candidate = std::move(found.solution);
                        }
                        break;
                    }
                    case PreRootArm::LpLightFpr: {
                        if (!run_lp_light_arms) {
                            break;
                        }
                        out.candidate = runLpLightFpr(
                            round_problem, discrete_vars, lp_light_primals, lp_light_reduced_costs,
                            round_rng, incumbent_for_round, out.local_work,
                            Deadline::after(timeLeft()), lpOptions(), dual_retain_dse_weights_);
                        break;
                    }
                    case PreRootArm::LpLightDiving: {
                        if (!run_lp_light_arms) {
                            break;
                        }
                        out.candidate = runLpLightDiving(round_problem, discrete_vars,
                                                         lp_light_primals, lp_light_reduced_costs,
                                                         incumbent_for_round, out.local_work);
                        break;
                    }
                }
                return out;
            };

            auto commitPreRootRound = [&](const PreRootRoundResult& out) {
                ++calls;
                countArmCall(out.arm);
                addStageWork(out.local_work);

                const Real incumbent_before = pre_root_pool.bestObjective();
                const bool had_incumbent_before =
                    std::isfinite(incumbent_before) && incumbent_before < kInf;
                bool accepted = false;
                if (out.candidate.has_value() && isAcceptableIncumbent(out.candidate->values) &&
                    pre_root_pool.submit(*out.candidate, "pre_root_stage", out.thread_id)) {
                    accepted = true;
                    ++improvements;
                    ++feasible_found;
                    if (parallel_mode_ == ParallelMode::Deterministic) {
                        deterministic_stage_incumbent = out.candidate->objective;
                        deterministic_incumbent_values = out.candidate->values;
                        const uint64_t seen_tick = stage_work.ticks();
                        uint64_t old_tick =
                            first_feasible_work_tick.load(std::memory_order_relaxed);
                        while (seen_tick < old_tick &&
                               !first_feasible_work_tick.compare_exchange_weak(
                                   old_tick, seen_tick, std::memory_order_relaxed)) {
                        }
                    } else {
                        const double seen = stageElapsed();
                        auto old_first = first_feasible_seconds.load(std::memory_order_relaxed);
                        while (seen < old_first &&
                               !first_feasible_seconds.compare_exchange_weak(
                                   old_first, seen, std::memory_order_relaxed)) {
                        }
                    }
                    if (pre_root_lp_free_early_stop_) {
                        should_stop.store(true, std::memory_order_relaxed);
                        ++early_stops;
                    }
                }

                double reward = 0.0;
                if (accepted && !had_incumbent_before) {
                    reward = 1.0;
                } else if (accepted) {
                    reward = 0.8;
                } else if (out.candidate.has_value()) {
                    reward = 0.2;
                }
                portfolio.update(out.arm, reward, accepted);
            };

            if (parallel_mode_ == ParallelMode::Deterministic && stage_threads > 1) {
                const uint64_t budget_ticks =
                    workUnitTicks(portfolio.currentBudget(pre_root_lp_free_work_budget_));
                Int next_round_value = 0;
                while (!should_stop.load(std::memory_order_relaxed)) {
                    if (next_round_value >= pre_root_lp_free_max_rounds_) {
                        break;
                    }
                    if (stage_work.ticks() >= budget_ticks || timeLeft() <= 0.0) {
                        break;
                    }

                    const Int batch_size = std::min<Int>(
                        stage_threads, pre_root_lp_free_max_rounds_ - next_round_value);
                    std::vector<PreRootRoundResult> batch(static_cast<std::size_t>(batch_size));
                    const Real batch_incumbent = deterministic_stage_incumbent;
                    const std::span<const Real> batch_incumbent_span(
                        deterministic_incumbent_values.data(),
                        deterministic_incumbent_values.size());
                    std::vector<std::thread> batch_threads;
                    batch_threads.reserve(static_cast<std::size_t>(batch_size));
                    for (Int t = 0; t < batch_size; ++t) {
                        const Int round = next_round_value + t;
                        batch_threads.emplace_back([&, t, round]() {
                            std::mt19937_64 round_rng(roundSeed(round));
                            batch[static_cast<std::size_t>(t)] = runPreRootRound(
                                round, t, round_rng, batch_incumbent, batch_incumbent_span);
                        });
                    }
                    for (auto& w : batch_threads) {
                        w.join();
                    }

                    next_round_value += batch_size;
                    next_round.store(next_round_value, std::memory_order_relaxed);

                    for (Int t = 0; t < batch_size; ++t) {
                        commitPreRootRound(batch[static_cast<std::size_t>(t)]);
                        if (should_stop.load(std::memory_order_relaxed)) {
                            break;
                        }
                        if (stage_work.ticks() >= budget_ticks) {
                            break;
                        }
                    }
                }
            } else {
                auto worker = [&](Int thread_id) {
                    std::mt19937_64 thread_rng(
                        heuristic_seed_ ^
                        (0x9e3779b97f4a7c15ULL * static_cast<uint64_t>(thread_id + 1)));
                    while (!should_stop.load(std::memory_order_relaxed)) {
                        if (stage_work.units() >=
                                portfolio.currentBudget(pre_root_lp_free_work_budget_) ||
                            timeLeft() <= 0.0) {
                            break;
                        }
                        const Int round = next_round.fetch_add(1, std::memory_order_relaxed);
                        if (round >= pre_root_lp_free_max_rounds_) {
                            break;
                        }

                        std::mt19937_64 round_rng(parallel_mode_ == ParallelMode::Deterministic
                                                      ? roundSeed(round)
                                                      : thread_rng());
                        const std::span<const Real> incumbent_span(
                            deterministic_incumbent_values.data(),
                            deterministic_incumbent_values.size());
                        const auto out =
                            runPreRootRound(round, thread_id, round_rng,
                                            deterministic_stage_incumbent, incumbent_span);
                        commitPreRootRound(out);
                    }
                };

                std::vector<std::thread> workers;
                workers.reserve(stage_threads);
                for (Int t = 0; t < stage_threads; ++t) {
                    workers.emplace_back(worker, t);
                }
                for (auto& w : workers) {
                    w.join();
                }
            }

            if (auto best = pre_root_pool.bestSolution(); best.has_value()) {
                incumbent = best->objective;
                best_solution = std::move(best->values);
            }
            pre_root_stats_.calls = calls.load(std::memory_order_relaxed);
            pre_root_stats_.rounds = pre_root_stats_.calls;
            pre_root_stats_.improvements = improvements.load(std::memory_order_relaxed);
            pre_root_stats_.feasible_found = feasible_found.load(std::memory_order_relaxed);
            pre_root_stats_.early_stops = early_stops.load(std::memory_order_relaxed);
            pre_root_stats_.fj_calls = fj_calls.load(std::memory_order_relaxed);
            pre_root_stats_.fpr_calls = fpr_calls.load(std::memory_order_relaxed);
            pre_root_stats_.local_mip_calls = local_mip_calls.load(std::memory_order_relaxed);
            pre_root_stats_.lp_light_calls = lp_light_calls.load(std::memory_order_relaxed);
            pre_root_stats_.lp_light_fpr_calls = lp_light_fpr_calls.load(std::memory_order_relaxed);
            pre_root_stats_.lp_light_diving_calls =
                lp_light_diving_calls.load(std::memory_order_relaxed);
            pre_root_stats_.portfolio_epochs = portfolio.epochs();
            pre_root_stats_.portfolio_wins = portfolio.winsTotal();
            pre_root_stats_.portfolio_stagnant = portfolio.stagnantTotal();
            pre_root_stats_.effort_scale_final = portfolio.effortScale();
            pre_root_stats_.fj_improvements = portfolio.improvements(PreRootArm::FeasJump);
            pre_root_stats_.fpr_improvements = portfolio.improvements(PreRootArm::Fpr);
            pre_root_stats_.local_mip_improvements = portfolio.improvements(PreRootArm::LocalMip);
            pre_root_stats_.lp_light_fpr_improvements =
                portfolio.improvements(PreRootArm::LpLightFpr);
            pre_root_stats_.lp_light_diving_improvements =
                portfolio.improvements(PreRootArm::LpLightDiving);
            pre_root_stats_.fj_reward = portfolio.rewardSum(PreRootArm::FeasJump);
            pre_root_stats_.fpr_reward = portfolio.rewardSum(PreRootArm::Fpr);
            pre_root_stats_.local_mip_reward = portfolio.rewardSum(PreRootArm::LocalMip);
            pre_root_stats_.lp_light_fpr_reward = portfolio.rewardSum(PreRootArm::LpLightFpr);
            pre_root_stats_.lp_light_diving_reward = portfolio.rewardSum(PreRootArm::LpLightDiving);
            pre_root_stats_.work_units = stage_work.units();
            if (parallel_mode_ == ParallelMode::Deterministic) {
                pre_root_stats_.time_seconds = pre_root_stats_.work_units;
                const uint64_t first_tick =
                    first_feasible_work_tick.load(std::memory_order_relaxed);
                pre_root_stats_.time_to_first_feasible =
                    (first_tick == kNoFirstFeasibleWorkTick)
                        ? kInf
                        : static_cast<double>(first_tick) * 1e-6;
            } else {
                pre_root_stats_.time_seconds = stageElapsed();
                pre_root_stats_.time_to_first_feasible =
                    first_feasible_seconds.load(std::memory_order_relaxed);
            }
            pre_root_stats_.incumbent_at_root = incumbent;
            total_work += pre_root_stats_.work_units;

            if (verbose_) {
                if (std::isfinite(pre_root_stats_.time_to_first_feasible)) {
                    log_.log(
                        "Pre-root stage (%s, %d thread%s): calls=%d fj=%d fpr=%d local=%d "
                        "lpfpr=%d lpdiv=%d "
                        "found=%d best=%.10e work=%.3f time=%.3fs first=%.3fs\n",
                        parallelModeName(parallel_mode_), stage_threads,
                        stage_threads == 1 ? "" : "s", pre_root_stats_.calls,
                        pre_root_stats_.fj_calls, pre_root_stats_.fpr_calls,
                        pre_root_stats_.local_mip_calls, pre_root_stats_.lp_light_fpr_calls,
                        pre_root_stats_.lp_light_diving_calls, pre_root_stats_.feasible_found,
                        log_obj_sign_ * pre_root_stats_.incumbent_at_root,
                        pre_root_stats_.work_units, pre_root_stats_.time_seconds,
                        pre_root_stats_.time_to_first_feasible);
                } else {
                    log_.log(
                        "Pre-root stage (%s, %d thread%s): calls=%d fj=%d fpr=%d local=%d "
                        "lpfpr=%d lpdiv=%d "
                        "found=%d best=%.10e work=%.3f time=%.3fs first=n/a\n",
                        parallelModeName(parallel_mode_), stage_threads,
                        stage_threads == 1 ? "" : "s", pre_root_stats_.calls,
                        pre_root_stats_.fj_calls, pre_root_stats_.fpr_calls,
                        pre_root_stats_.local_mip_calls, pre_root_stats_.lp_light_fpr_calls,
                        pre_root_stats_.lp_light_diving_calls, pre_root_stats_.feasible_found,
                        log_obj_sign_ * pre_root_stats_.incumbent_at_root,
                        pre_root_stats_.work_units, pre_root_stats_.time_seconds);
                }
                if (pre_root_stats_.lp_light_lp_solves > 0) {
                    log_.log("Pre-root LP-light guide (%s): solves=%d iters=%d work=%.3f\n",
                             lpLightBackendName(), pre_root_stats_.lp_light_lp_solves,
                             pre_root_stats_.lp_light_lp_iterations,
                             pre_root_stats_.lp_light_lp_work);
                }
                log_.log(
                    "Pre-root portfolio: mode=%s epochs=%d wins=%d stagnant=%d effort=%.2f "
                    "reward[fj=%.2f fpr=%.2f local=%.2f lpfpr=%.2f lpdiv=%.2f] "
                    "impr[fj=%d fpr=%d local=%d lpfpr=%d lpdiv=%d]\n",
                    pre_root_stats_.portfolio_enabled ? "adaptive" : "fixed",
                    pre_root_stats_.portfolio_epochs, pre_root_stats_.portfolio_wins,
                    pre_root_stats_.portfolio_stagnant, pre_root_stats_.effort_scale_final,
                    pre_root_stats_.fj_reward, pre_root_stats_.fpr_reward,
                    pre_root_stats_.local_mip_reward, pre_root_stats_.lp_light_fpr_reward,
                    pre_root_stats_.lp_light_diving_reward, pre_root_stats_.fj_improvements,
                    pre_root_stats_.fpr_improvements, pre_root_stats_.local_mip_improvements,
                    pre_root_stats_.lp_light_fpr_improvements,
                    pre_root_stats_.lp_light_diving_improvements);
            }
        }
    }

    // Solve root LP.
    DualSimplexSolver lp;
    setLpPricingOptions(lp, lpOptions(), dual_retain_dse_weights_);
    lp.load(problem_);
    lp.setVerbose(false);

    enum class RootBackend : int {
        Dual = 0,
        Barrier = 1,
        Pdlp = 2,
    };

    struct RootCandidateResult {
        RootBackend backend = RootBackend::Dual;
        LpResult lp_result{};
        std::vector<Real> primals;
        std::vector<BasisStatus> basis;
        std::optional<std::vector<Real>> pdlp_reduced_costs;
        std::string error_message;
        bool used_gpu = false;
        double seconds = 0.0;
    };

    auto backendName = [](RootBackend backend) {
        switch (backend) {
            case RootBackend::Dual:
                return "dual";
            case RootBackend::Barrier:
                return "barrier";
            case RootBackend::Pdlp:
                return "pdlp";
            default:
                return "dual";
        }
    };

    auto backendWarmStartRank = [](RootBackend backend) {
        switch (backend) {
            case RootBackend::Dual:
                return 0;
            case RootBackend::Barrier:
                return 1;
            case RootBackend::Pdlp:
                return 2;
            default:
                return 3;
        }
    };

    auto betterBound = [&](Real candidate, Real incumbent) {
        if (!std::isfinite(incumbent)) {
            return true;
        }
        if (problem_.sense == Sense::Minimize) {
            return candidate < incumbent - 1e-7;
        }
        return candidate > incumbent + 1e-7;
    };

    auto comparableBound = [](Real a, Real b) {
        const Real scale = std::max<Real>({1.0, std::abs(a), std::abs(b)});
        return std::abs(a - b) <= 1e-7 * scale;
    };

    auto runRootBackend = [&](RootBackend backend,
                              const std::atomic<bool>* stop_flag) -> RootCandidateResult {
        RootCandidateResult out;
        out.backend = backend;

        if (stop_flag != nullptr && stop_flag->load(std::memory_order_relaxed)) {
            out.lp_result.status = Status::IterLimit;
            return out;
        }
        // Past the deadline (the race's dual fallback after every arm
        // stopped on it), not even a load().
        if (timeLeft() <= 0.0) {
            out.lp_result.status = Status::TimeLimit;
            return out;
        }

        const auto started = SolveClock::now();
        if (backend == RootBackend::Dual) {
            DualSimplexSolver solver;
            // Before load(), which scales by them.
            solver.setOptions(lpOptions());
            solver.load(problem_);
            solver.setVerbose(false);
            auto opts = solver.getOptions();
            opts.retain_dse_weights =
                dual_retain_dse_weights_.value_or(lp_options_.retain_dse_weights);
            opts.stop_flag = stop_flag;
            opts.max_solve_seconds = timeLeft();
            solver.setOptions(opts);
            out.lp_result = solver.solve();
            out.primals = solver.getPrimalValues();
            out.basis = solver.getBasis();
        } else if (backend == RootBackend::Barrier) {
            BarrierSolver solver;
            BarrierOptions opts;
            opts.verbose = false;
            opts.mip_simplex = true;
            opts.algorithm = barrier_algorithm_;
            opts.ordering = barrier_ordering_;
            opts.dualize = barrier_dualize_;
            opts.stop_flag = stop_flag;
            solver.setOptions(opts);
            solver.load(problem_);
            // The barrier's clock starts in solve() (#275), so the limit is
            // read after load()'s presolve, which it does not cover.
            opts.max_solve_seconds = timeLeft();
            solver.setOptions(opts);
            out.lp_result = solver.solve();
            out.primals = solver.getPrimalValues();
            out.basis = solver.getBasis();
            out.error_message = solver.lastError();
            out.used_gpu = solver.usedGpu();
        } else {
            PdlpSolver solver;
            PdlpOptions opts;
            opts.verbose = false;
            opts.mip_simplex = true;
            opts.use_gpu = (barrier_algorithm_ == BarrierAlgorithm::Auto ||
                            barrier_algorithm_ == BarrierAlgorithm::GpuCholesky ||
                            barrier_algorithm_ == BarrierAlgorithm::GpuAugmented);
            opts.stop_flag = stop_flag;
            solver.setOptions(opts);
            solver.load(problem_);
            // As for the barrier: PDLP's clock starts in solve().
            opts.max_solve_seconds = timeLeft();
            solver.setOptions(opts);
            out.lp_result = solver.solve();
            out.primals = solver.getPrimalValues();
            if (out.lp_result.status == Status::Optimal) {
                out.pdlp_reduced_costs = solver.getReducedCosts();
            }
            out.used_gpu = solver.usedGpu();
        }
        if (backend != RootBackend::Dual) {
            out.lp_result.work_units *= kLpOperationWorkUnit;
        }
        out.seconds = std::chrono::duration<double>(SolveClock::now() - started).count();
        return out;
    };

    bool root_used_dual = true;
    std::vector<Real> root_primals;
    std::vector<BasisStatus> root_basis;
    std::optional<std::vector<Real>> root_pdlp_reduced_costs;
    const char* root_backend_used = rootPolicyName(root_lp_policy_);
    // What a second root solve (setRootLpWorkCap) proved before a limit stopped it.
    Real root_resolve_bound = -kInf;

    auto t0 = SolveClock::now();
    LpResult root_result;
    Int root_lp_iters_total = 0;
    double root_lp_work_total = 0.0;
    if (root_lp_policy_ == RootLpPolicy::BarrierRoot) {
        root_used_dual = false;
        const auto result = runRootBackend(RootBackend::Barrier, nullptr);
        root_result = result.lp_result;
        root_primals = result.primals;
        root_basis = result.basis;
        root_lp_iters_total = root_result.iterations;
        root_lp_work_total = root_result.work_units;
        root_backend_used = "barrier";
        if (verbose_) {
            log_.log("Root barrier mode%s.\n", result.used_gpu ? " (GPU backend)" : "");
            if (!result.error_message.empty()) {
                log_.log("Root barrier error: %s\n", result.error_message.c_str());
            }
        }
    } else if (root_lp_policy_ == RootLpPolicy::PdlpRoot) {
        root_used_dual = false;
        auto result = runRootBackend(RootBackend::Pdlp, nullptr);
        root_result = result.lp_result;
        root_primals = std::move(result.primals);
        root_pdlp_reduced_costs = std::move(result.pdlp_reduced_costs);
        root_lp_iters_total = root_result.iterations;
        root_lp_work_total = root_result.work_units;
        root_backend_used = "pdlp";
        if (verbose_) {
            log_.log("Root PDLP mode%s.\n", result.used_gpu ? " (GPU backend)" : "");
        }
    } else if (root_lp_policy_ == RootLpPolicy::ConcurrentRootExperimental) {
        root_used_dual = false;
        lp_stats_.root_race_runs = 1;
        std::vector<RootCandidateResult> race_results;
        race_results.reserve(3);

        if (parallel_mode_ == ParallelMode::Deterministic) {
            race_results.push_back(runRootBackend(RootBackend::Dual, nullptr));
            race_results.push_back(runRootBackend(RootBackend::Barrier, nullptr));
            race_results.push_back(runRootBackend(RootBackend::Pdlp, nullptr));
        } else {
            // The deadline stops every arm through its own time limit (#336).
            std::atomic<bool> race_stop{false};
            std::mutex race_mutex;
            auto run_and_store = [&](RootBackend backend) {
                auto result = runRootBackend(backend, &race_stop);
                bool mark_stop = false;
                {
                    std::lock_guard<std::mutex> lock(race_mutex);
                    race_results.push_back(result);
                    if (result.lp_result.status == Status::Optimal &&
                        !race_stop.load(std::memory_order_relaxed)) {
                        mark_stop = true;
                    }
                }
                if (mark_stop) {
                    race_stop.store(true, std::memory_order_relaxed);
                }
            };

            std::thread dual_thread(run_and_store, RootBackend::Dual);
            std::thread barrier_thread(run_and_store, RootBackend::Barrier);
            std::thread pdlp_thread(run_and_store, RootBackend::Pdlp);
            dual_thread.join();
            barrier_thread.join();
            pdlp_thread.join();
        }

        lp_stats_.root_race_candidates = static_cast<Int>(race_results.size());
        for (const auto& candidate : race_results) {
            root_lp_iters_total += candidate.lp_result.iterations;
            root_lp_work_total += candidate.lp_result.work_units;
            if (candidate.lp_result.status == Status::IterLimit) {
                ++lp_stats_.root_race_cancelled;
            }
        }

        std::optional<std::size_t> winner;
        Real best_obj = (problem_.sense == Sense::Minimize) ? kInf : -kInf;
        for (std::size_t i = 0; i < race_results.size(); ++i) {
            const auto& c = race_results[i];
            if (c.lp_result.status != Status::Optimal) {
                continue;
            }
            if (!winner.has_value() || betterBound(c.lp_result.objective, best_obj)) {
                winner = i;
                best_obj = c.lp_result.objective;
                continue;
            }
            if (!comparableBound(c.lp_result.objective, best_obj)) {
                continue;
            }
            const auto& w = race_results[*winner];
            // Deterministic tie-break among equal-objective arms: prefer the
            // arm whose result gives the strongest B&B warm-start. Dual yields
            // a simplex basis, Barrier can recover one in its solve, and PDLP
            // can seed crossover after selection. This depends
            // only on the deterministic backend identity, never on wall-clock
            // time (which varies with machine load) nor on the per-backend
            // work_units magnitude (computed on incommensurable scales), so the
            // selected root basis is reproducible regardless of load.
            if (backendWarmStartRank(c.backend) < backendWarmStartRank(w.backend)) {
                winner = i;
            }
        }

        if (!winner.has_value()) {
            for (std::size_t i = 0; i < race_results.size(); ++i) {
                if (race_results[i].lp_result.status == Status::Infeasible ||
                    race_results[i].lp_result.status == Status::Unbounded) {
                    winner = i;
                    break;
                }
            }
        }

        if (!winner.has_value()) {
            // Safety fallback if all race arms terminate without a usable root result.
            auto dual_fallback = runRootBackend(RootBackend::Dual, nullptr);
            race_results.push_back(dual_fallback);
            winner = race_results.size() - 1;
            root_lp_iters_total += dual_fallback.lp_result.iterations;
            root_lp_work_total += dual_fallback.lp_result.work_units;
        }

        const auto& selected = race_results[*winner];
        root_result = selected.lp_result;
        root_primals = selected.primals;
        root_basis = selected.basis;
        root_pdlp_reduced_costs = selected.pdlp_reduced_costs;
        lp_stats_.root_race_winner_seconds = selected.seconds;
        root_backend_used = backendName(selected.backend);
        switch (selected.backend) {
            case RootBackend::Dual:
                ++lp_stats_.root_race_dual_wins;
                break;
            case RootBackend::Barrier:
                ++lp_stats_.root_race_barrier_wins;
                break;
            case RootBackend::Pdlp:
                ++lp_stats_.root_race_pdlp_wins;
                break;
            default:
                break;
        }

        if (verbose_) {
            for (const auto& candidate : race_results) {
                if (!candidate.error_message.empty()) {
                    log_.log(
                        "Root race arm=%s status=%d obj=%.10e iters=%d time=%.4fs%s err=\"%s\"\n",
                        backendName(candidate.backend),
                        static_cast<int>(candidate.lp_result.status),
                        log_obj_sign_ * candidate.lp_result.objective,
                        candidate.lp_result.iterations, candidate.seconds,
                        candidate.used_gpu ? " gpu" : "", candidate.error_message.c_str());
                } else {
                    log_.log("Root race arm=%s status=%d obj=%.10e iters=%d time=%.4fs%s\n",
                             backendName(candidate.backend),
                             static_cast<int>(candidate.lp_result.status),
                             log_obj_sign_ * candidate.lp_result.objective,
                             candidate.lp_result.iterations, candidate.seconds,
                             candidate.used_gpu ? " gpu" : "");
                }
            }
            log_.log("Root race winner=%s time=%.4fs\n", root_backend_used,
                     lp_stats_.root_race_winner_seconds);
        }
    } else {
        // A basis for the second solve, from the folded LP's optimum: folded, the
        // LP can end where it would not unfolded (#1112). Any other verdict is
        // left to that solve, which then starts cold.
        const auto foldedRootBasis = [&]() -> std::optional<std::vector<BasisStatus>> {
            auto seconds = [last = SolveClock::now()]() mutable {
                const auto from = std::exchange(last, SolveClock::now());
                return std::chrono::duration<double>(last - from).count();
            };
            const auto deadline = Deadline::after(timeLeft()).orStop(lp.getOptions().stop_flag);
            // Folding refuses integer columns; the root LP has none.
            LpProblem relaxed = problem_;
            std::ranges::fill(relaxed.col_type, VarType::Continuous);
            const auto fold = foldLp(relaxed);
            const Index nonzeros = relaxed.matrix.numNonzeros();
            const Index left = fold ? fold->problem.matrix.numNonzeros() : nonzeros;
            if (!fold || left > kRootFoldMaxNonzeros * nonzeros) {
                if (verbose_) {
                    log_.log("Root LP folding: not used, %d of %d nonzeros left, %.2fs.\n", left,
                             nonzeros, seconds());
                }
                return std::nullopt;
            }
            const double fold_seconds = seconds();
            DualSimplexSolver folded;
            loadOnLpDefaults(folded, lp, fold->problem);
            folded.setVerbose(verbose_);
            setLpTimeLimit(folded, timeLeft());
            const auto solved = folded.solve();
            root_lp_iters_total += solved.iterations;
            root_lp_work_total += solved.work_units;
            lp_stats_.root_lp_folded_iterations = solved.iterations;
            const double solve_seconds = seconds();
            std::optional<std::vector<BasisStatus>> basis;
            if (solved.status == Status::Optimal) {
                basis = liftedBasis(relaxed, fold->lift(folded.getPrimalValues()),
                                    fold->liftReducedCosts(folded.getReducedCosts()),
                                    fold->liftDuals(folded.getDualValues()), deadline);
            }
            if (solved.status != Status::Infeasible && solved.status != Status::Unbounded) {
                // Its duals lift, so what they prove holds for the root too.
                root_resolve_bound = folded.provenBound();
            }
            lp_stats_.root_lp_folded_basis = basis.has_value();
            if (verbose_) {
                std::fflush(stdout);  // the LP solver's printf log comes first
                log_.log(
                    "Root LP folding: %d rows, %d cols, %d of %d nonzeros left, %d iterations, %s; "
                    "fold %.2fs, solve %.2fs, basis %.2fs.\n",
                    fold->problem.num_rows, fold->problem.num_cols, left, nonzeros,
                    solved.iterations, basis ? "a basis" : "no basis", fold_seconds, solve_seconds,
                    seconds());
            }
            return basis;
        };
        lp.setVerbose(verbose_);
        setLpTimeLimit(lp, timeLeft());
        const std::uint64_t cap = loaded_lp_ ? 0 : getRootLpWorkCap();
        lp.setWorkLimit(cap);
        root_result = lp.solve();
        lp.setWorkLimit(0);
        root_lp_iters_total += root_result.iterations;
        root_lp_work_total += root_result.work_units;
        if (cap > 0) {
            lp_stats_.root_lp_capped_work = lp.solveWork();
            if (verbose_) {
                std::fflush(stdout);  // the LP solver's printf log comes first
                log_.log("Root LP work: %llu of %llu after %d iterations.\n",
                         static_cast<unsigned long long>(lp.solveWork()),
                         static_cast<unsigned long long>(cap), root_result.iterations);
            }
        }
        if (cap > 0 && root_result.status == Status::IterLimit && lp.solveWork() >= cap &&
            timeLeft() > 0.0) {
            lp_stats_.root_lp_resolved = true;
            if (verbose_) {
                log_.log("Root LP at its work cap: solving it with an LP's defaults.\n");
            }
            const auto folded_basis = root_lp_folding_ ? foldedRootBasis() : std::nullopt;
            std::optional<DualSimplexSolver> fresh(std::in_place);
            loadOnLpDefaults(*fresh, lp, problem_);
            fresh->setVerbose(verbose_);
            // Not from the basis at the cap: that took 2 to 3 times as long (#1022).
            if (folded_basis) {
                fresh->setBasis(*folded_basis);
            }
            setLpTimeLimit(*fresh, timeLeft());
            root_result = fresh->solve();
            lp_stats_.root_lp_second_status = root_result.status;
            lp_stats_.root_lp_second_iterations = root_result.iterations;
            root_lp_iters_total += root_result.iterations;
            root_lp_work_total += root_result.work_units;
            const bool ended =
                root_result.status == Status::Infeasible || root_result.status == Status::Unbounded;
            if (!ended) {
                root_resolve_bound = std::max(root_resolve_bound, fresh->provenBound());
            }
            if (root_result.status == Status::Optimal || (!ended && timeLeft() > 0.0)) {
                // The tree's solver confirms the basis under its own options.
                // If the second solve failed, it goes on from where it stopped.
                if (root_result.status == Status::Optimal) {
                    lp.setBasis(fresh->getBasis());
                }
                fresh.reset();  // its factors can be large
                setLpTimeLimit(lp, timeLeft());
                root_result = lp.solve();
                lp_stats_.root_lp_confirm_iterations = root_result.iterations;
                root_lp_iters_total += root_result.iterations;
                root_lp_work_total += root_result.work_units;
            }
        }
        root_primals = lp.getPrimalValues();
        root_basis = lp.getBasis();
        root_backend_used = "dual";
    }
    lp_stats_.root_lp_seconds = std::chrono::duration<double>(SolveClock::now() - t0).count();

    total_lp_iters += root_lp_iters_total;
    total_work += root_lp_work_total;

    if (root_result.status == Status::Infeasible) {
        if (verbose_) {
            log_.log("Root LP infeasible.\n");
        }
        MipResult result;
        result.status = Status::Infeasible;
        result.nodes = 1;
        result.lp_iterations = total_lp_iters;
        result.work_units = canonicalReportedWork(total_work);
        result.time_seconds = elapsed();
        restoreProblem();
        return result;
    }

    if (root_result.status == Status::Unbounded) {
        if (verbose_) {
            log_.log("Root LP unbounded.\n");
        }
        MipResult result;
        result.status = Status::Unbounded;
        result.nodes = 1;
        result.lp_iterations = total_lp_iters;
        result.work_units = canonicalReportedWork(total_work);
        result.time_seconds = elapsed();
        restoreProblem();
        return result;
    }

    // The deadline stopped a root LP (#336): the incumbent so far, and the
    // bound that the dual simplex got to (#1022). Barrier and PDLP leave none,
    // so there it is the column bounds'.
    auto rootTimeLimitResult = [&]() {
        finishGpuSearch();
        const Real proven = std::max(lp.provenBound(), root_resolve_bound);
        MipResult result;
        result.status = Status::TimeLimit;
        result.nodes = 1;
        result.lp_iterations = total_lp_iters;
        result.work_units = canonicalReportedWork(total_work);
        result.best_bound = proven > -kInf ? reportedBound(proven, incumbent) : -kInf;
        if (verbose_) {
            std::fflush(stdout);  // the LP solver's printf log comes first
            if (result.best_bound > -kInf) {
                log_.log("Time limit reached in the root LP. Bound: %.10e\n",
                         log_obj_sign_ * result.best_bound);
            } else {
                log_.log("Time limit reached in the root LP.\n");
            }
        }
        if (incumbent < kInf) {
            result.objective = incumbent;
            result.solution = std::move(best_solution);
            if (proven > -kInf) {
                // As at the end of the tree: the bound can prove the incumbent.
                const bool complete = proven >= pruneBound(incumbent);
                if (complete) {
                    result.best_bound = incumbent;
                }
                result.gap = computeGap(incumbent, result.best_bound);
                result.gap_limit_reached = !complete && result.gap < gap_tol_;
                if (complete || result.gap_limit_reached) {
                    result.status = Status::Optimal;
                }
                if (verbose_) {
                    logClosingLine(result);
                }
            }
        }
        result.time_seconds = elapsed();
        applyPostsolve(result);
        restoreProblem();
        return result;
    };
    if (root_result.status != Status::Optimal && timeLeft() <= 0.0) {
        return rootTimeLimitResult();
    }

    if (root_result.status != Status::Optimal) {
        if (verbose_) {
            std::fflush(stdout);  // the LP solver's printf log comes first
            log_.log("Root LP failed: status %d\n", static_cast<int>(root_result.status));
        }
        MipResult result;
        result.status = Status::Error;
        result.nodes = 1;
        result.lp_iterations = total_lp_iters;
        result.work_units = canonicalReportedWork(total_work);
        result.time_seconds = elapsed();
        restoreProblem();
        return result;
    }

    Real root_bound = root_result.objective;

    if (verbose_) {
        std::fflush(stdout);  // flush LP solver's printf output before Logger write()
        log_.log("Root LP (%s -> %s): obj = %.10e, %d iters\n", rootPolicyName(root_lp_policy_),
                 root_backend_used, log_obj_sign_ * root_bound, root_result.iterations);
    }

    // Initialize the tree's simplex state. A selected PDLP point seeds
    // crossover directly in this solver, so its cleanup also initializes
    // the cuts and node LPs. Barrier can supply a basis for the sync solve.
    if (!root_used_dual) {
        LpResult sync;
        if (root_pdlp_reduced_costs) {
            const auto deadline = Deadline::after(timeLeft());
            setLpDeadline(lp, deadline);
            const auto candidate =
                crossoverBasis(problem_, root_primals, *root_pdlp_reduced_costs, deadline);
            if (!candidate) {
                return rootTimeLimitResult();
            }
            sync = solveCrossoverBasis(lp, *candidate);
            if (sync.status == Status::Optimal) {
                const auto starts = lp.basisStartStats();
                lp_stats_.root_pdlp_crossover = !starts.cold_start && !starts.singular_recovery;
                if (verbose_ && lp_stats_.root_pdlp_crossover) {
                    log_.log("Root PDLP crossover: %d simplex iterations.\n", sync.iterations);
                }
            } else {
                // Confirm a contradiction to PDLP's optimum with the same
                // cold solve used when no crossover basis was available.
                total_lp_iters += sync.iterations;
                total_work += sync.work_units;
                if (!lp.loadUntil(problem_, deadline)) {
                    return rootTimeLimitResult();
                }
                sync = lp.solve();
            }
            setLpDeadline(lp, {});
        } else {
            if (!root_basis.empty() &&
                static_cast<Index>(root_basis.size()) == lp.numCols() + lp.numRows()) {
                lp.setBasis(root_basis);
            }
            setLpTimeLimit(lp, timeLeft());
            sync = lp.solve();
        }
        total_lp_iters += sync.iterations;
        total_work += sync.work_units;
        if (sync.status != Status::Optimal && sync.status != Status::Infeasible &&
            sync.status != Status::Unbounded && timeLeft() <= 0.0) {
            // root_bound came from barrier or PDLP, whose "optimal" holds to
            // a relative tolerance only, so it is no proven bound.
            return rootTimeLimitResult();
        }
        if (sync.status == Status::Infeasible) {
            if (verbose_) {
                log_.log("Root sync LP infeasible after non-dual root solve.\n");
            }
            MipResult result;
            result.status = Status::Infeasible;
            result.nodes = 1;
            result.lp_iterations = total_lp_iters;
            result.work_units = canonicalReportedWork(total_work);
            result.time_seconds = elapsed();
            restoreProblem();
            return result;
        }
        if (sync.status == Status::Unbounded) {
            if (verbose_) {
                log_.log("Root sync LP unbounded after non-dual root solve.\n");
            }
            MipResult result;
            result.status = Status::Unbounded;
            result.nodes = 1;
            result.lp_iterations = total_lp_iters;
            result.work_units = canonicalReportedWork(total_work);
            result.time_seconds = elapsed();
            restoreProblem();
            return result;
        }
        if (sync.status != Status::Optimal) {
            if (verbose_) {
                log_.log("Root sync LP failed: status %d\n", static_cast<int>(sync.status));
            }
            MipResult result;
            result.status = Status::Error;
            result.nodes = 1;
            result.lp_iterations = total_lp_iters;
            result.work_units = canonicalReportedWork(total_work);
            result.time_seconds = elapsed();
            restoreProblem();
            return result;
        }
        root_bound = sync.objective;
        root_primals = lp.getPrimalValues();
        root_basis = lp.getBasis();
    }

    // Samples and clauses belong to this working model. A fallback solve in
    // different columns keeps the telemetry and starts with fresh history.
    const bool ran_root_lookahead = root_lp_lookahead_enabled_ && !discrete_vars.empty() &&
                                    root_lp_lookahead_stats_.stop == RootLpLookaheadStop::NotRun;
    if (ran_root_lookahead) {
        const double bench_start = bench_phase_start();
        const auto now = Deadline::Clock::now();
        const auto phase = root_learning_overhead_.start(timeLeft(now), now);
        const bool can_learn = root_lp_lookahead_work_ > 0 && phase.canStart();
        runRootLpLookahead(lp.getOptions(), root_primals, root_basis, root_bound, incumbent, phase);
        const auto& stats = root_lp_lookahead_stats_;
        if (root_learning_overhead_.limit && can_learn) {
            root_learning_overhead_.charge(phase, Deadline::Clock::now(),
                                           static_cast<std::uint64_t>(stats.row_visits) +
                                               stats.lp_solves + stats.lp_iterations);
        }
        bench_phase_end("lookahead", bench_start);
        root_learning_clauses_active_ |= stats.conflicts_imported > 0;
        total_lp_iters += stats.lp_iterations;
        total_work +=
            stats.lp_work_units + (static_cast<double>(stats.row_visits) + stats.lp_solves) * 1e-6;
    }

    recordLurkingBounds(lp, root_bound);

    // The result when nothing better than the incumbent is left.
    const auto incumbentOptimalResult = [&]() -> MipResult {
        finishGpuSearch();
        MipResult result;
        result.status = Status::Optimal;
        result.objective = incumbent;
        result.best_bound = incumbent;
        result.gap = 0.0;
        result.nodes = 1;
        result.lp_iterations = total_lp_iters;
        result.work_units = canonicalReportedWork(total_work);
        result.time_seconds = elapsed();
        result.solution = std::move(best_solution);
        applyPostsolve(result);
        restoreProblem();
        return result;
    };
    // The answer of a run on problem_, whose bounds hold the root's fixings.
    const auto restartOnFixings = [&](Int root_lp_iters) -> MipResult {
        finishGpuSearch();  // The restarted run has a model, and so a search, of its own.
        IncumbentObserver observer;
        if (incumbent_observer_) {
            // The restarted run checks its points against problem_ as it is
            // here. They still go through this run's postsolve.
            observer = [&, outer = incumbent_observer_](const std::vector<Real>& x,
                                                        const std::string& source) {
                if (!did_presolve) {
                    outer(x, source);
                    return;
                }
                const std::vector<Real> loaded_x = presolver.postsolve(x);
                double observer_work = 0.0;
                const auto checked = completeIncumbent(
                    original_problem, loaded_x,
                    heuristic_detail::computeObjective(original_problem, loaded_x), observer_work);
                if (checked.has_value()) {
                    outer(checked->values, source);
                }
            };
        }
        if (restart_cuts_enabled_) {
            // The LP's rows past the model's own are the root's cuts. Without a
            // cut loop yet, the ones from the restart before are still to go in.
            for (Index i = problem_.num_rows; i < lp.numRows(); ++i) {
                SparseRow& cut = restart_cuts_.emplace_back();
                lp.getRowExternal(i, cut.indices, cut.values, cut.lower, cut.upper);
            }
            if (restart_cuts_.empty()) {
                restart_cuts_ = std::move(restart_cuts);
            }
            root_restart_stats_.cuts_offered += static_cast<Int>(restart_cuts_.size());
        }
        // Without a point of its own this run hands on the one it was given.
        restart_point_ = best_solution.empty() ? restart_guide_ : best_solution;
        root_submip_history_.earlier_lp_iterations += static_cast<Real>(total_lp_iters);
        root_submip_history_.earlier_root_lp_iterations += static_cast<Real>(root_lp_iters);
        MipResult result =
            runRootRestart(incumbent, std::move(best_solution), searchWork(total_work),
                           reportedBound(root_bound, incumbent), std::move(observer));
        result.lp_iterations += total_lp_iters;
        result.work_units = canonicalReportedWork(result.work_units + total_work);
        result.time_seconds = elapsed();
        applyPostsolve(result);
        restoreProblem();
        return result;
    };
    // From here on the run looks only for what beats the restart's incumbent.
    // Its point can violate the fixings, so there is none here (RINS takes it
    // from restart_guide_), unless the jump held on to the loaded model's
    // point: its image has the same objective up to rounding.
    const auto takeRestartCutoff = [&]() {
        if (restart_cutoff_ >= incumbent) {
            return false;
        }
        const bool same_point =
            loaded_jump_point != nullptr && !best_solution.empty() &&
            incumbent - restart_cutoff_ <= 1e-9 * std::max(1.0, std::abs(restart_cutoff_));
        incumbent = restart_cutoff_;
        if (!same_point) {
            best_solution.clear();
        }
        return true;
    };

    offerLpPoint(root_primals);
    takeGpuPoint();

    // Early root restart (#918): what the incumbent fixes here, the cut loop
    // need not separate on. Nothing is kept unless the run ends here, as the
    // cuts and the certificates below must hold without an incumbent.
    if (early_root_restart_enabled_ && exact_refinement_mode_ == ExactRefinementMode::Off &&
        lp.getStatus() == Status::Optimal &&
        rootRestartAllowed(std::min(incumbent, restart_cutoff_), root_bound, did_presolve)) {
        if (saved_root_lower.empty()) {
            saved_root_lower = problem_.col_lower;
            saved_root_upper = problem_.col_upper;
        }
        const std::vector<Real> reduced_costs = lp.getReducedCosts();
        const auto outcome = fixBeforeCuts(std::min(incumbent, restart_cutoff_),
                                           {root_bound, root_primals, reduced_costs}, total_work);
        if (outcome != EarlyFixingOutcome::TooFew) {
            takeRestartCutoff();
            total_work += root_lurking_work_;
            if (outcome == EarlyFixingOutcome::IncumbentOptimal) {
                if (verbose_) {
                    log_.log("Root fixings leave nothing better than the incumbent.\n");
                }
                return incumbentOptimalResult();
            }
            ++root_restart_stats_.before_cuts;
            return restartOnFixings(total_lp_iters);
        }
    }

    // The cut loop, the back-outs and the tree reuse this solver: each solve
    // that runs against the deadline sets its own limit.
    setLpTimeLimit(lp, -1.0);

    // Only while the centre's point, or none, is all there is.
    if (!centre.empty() && incumbent == centre_objective && lp.getStatus() == Status::Optimal &&
        timeLeft() > 0.0) {
        runCentralRounding(root_primals);
    }

    // Run cutting planes at root (suppress LP iteration logs — we log per round).
    // Preserve a replay model before any root cuts or incumbent-dependent
    // reduced-cost fixing. Those deductions cannot certify a global cut.
    std::optional<LpProblem> reconvergence_model;
    if (reconvergenceCutsActive()) {
        reconvergence_model = problem_;
    }
    // Here for the same reason: a fixing that depends on the incumbent makes no
    // column integer in every solution.
    implied_integers_.clear();
    if (implied_integer_cuts_ && cuts_enabled_) {
        implied_integers_ = ImpliedIntegers::byEquations(problem_);
        if (verbose_) {
            log_.log("Implied integers in cuts: %d continuous columns\n",
                     static_cast<Int>(implied_integers_.size()));
        }
    }
    std::optional<NodeCutSeparator> node_cuts;
    if (nodeCutsActive() && problem_.hasIntegers()) {
        node_cuts.emplace(withIntegerColumns(problem_, implied_integers_), vb_store_,
                          row_variable_bounds_, cut_family_config_, node_tableau_cuts_enabled_,
                          cut_strengthening_, Deadline::after(timeLeft()));
        total_work += node_cuts->setupWork();
    }
    LpProblem root_certificate_problem;
    LpProblem* root_certificate_problem_ptr = nullptr;
    // Choose serial or parallel tree search.
    bool use_parallel = false;
#ifdef MIPX_HAS_TBB
    use_parallel = (num_threads_ > 1);
#endif
    // The tree's LP proofs read a copy of the rows its LPs start from, taken
    // before incumbent-dependent fixings (#789). It is this one, which the root
    // cut loop extends, unless parallel workers hold no root cuts (#807).
    const bool serial_tree = num_threads_ <= 1;
    const bool tree_lp_proofs =
        conflictRayShorteningActive() || lpConflictProofsActive() || boundConflictLearningActive();
    const bool workers_have_root_cuts = use_parallel && parallel_root_cuts_;
    if (exact_refinement_mode_ != ExactRefinementMode::Off ||
        (tree_lp_proofs && (serial_tree || workers_have_root_cuts))) {
        root_certificate_problem = problem_;
        root_certificate_problem_ptr = &root_certificate_problem;
    }
    std::optional<LpProblem> model_proof_rows;
    if (tree_lp_proofs && use_parallel && !workers_have_root_cuts) {
        model_proof_rows = problem_;
    }
    lp.setVerbose(false);
    SlackCutPool slack_cuts;
    std::vector<Real> pre_cut_primals;
    if (cuts_enabled_ && problem_.hasIntegers()) {
        pre_cut_primals = root_primals;
        if (root_used_dual || !root_basis.empty()) {
            const Real cutoff = root_cutoff_feedback_enabled_ && std::isfinite(incumbent) &&
                                        isAcceptableIncumbent(best_solution)
                                    ? heuristic_detail::computeObjective(problem_, best_solution)
                                    : kInf;
            const bool propagate_root_cuts = root_cut_propagation_enabled_ ||
                                             root_cut_inference_enabled_ ||
                                             root_inactive_cut_propagation_enabled_;
            if ((propagate_root_cuts || std::isfinite(cutoff)) &&
                cut_effort_mode_ != CutEffortMode::Off && max_cut_rounds_ > 0) {
                if (root_certificate_problem_ptr == nullptr) {
                    root_certificate_problem = problem_;
                    root_certificate_problem_ptr = &root_certificate_problem;
                }
                if (propagate_root_cuts && saved_root_lower.empty()) {
                    saved_root_lower = problem_.col_lower;
                    saved_root_upper = problem_.col_upper;
                }
            }
            t0 = SolveClock::now();
            const bool root_lp_changed = runCuttingPlanes(
                lp, total_lp_iters, total_work, root_certificate_problem_ptr, cutoff, incumbent,
                best_solution, solution_pool, slack_cuts, restart_cuts);
            restart_cuts.clear();
            lp_stats_.root_cut_lp_seconds =
                std::chrono::duration<double>(SolveClock::now() - t0).count();
            // A failed round is backed out (to the LP the cuts started
            // from, if need be), so a non-Optimal LP here holds no cuts and
            // the root solution from before them stands.
            if (root_lp_changed && lp.getStatus() == Status::Optimal) {
                root_bound = lp.getObjective();
                root_primals = lp.getPrimalValues();
                root_basis = lp.getBasis();
            }
        }
    }

    auto objectiveMismatchAllowed = [&](const LpCertificateMetrics& metrics, Real reported_obj,
                                        Real tol) {
        const Real scale =
            std::max<Real>({1.0, std::abs(reported_obj), std::abs(metrics.recomputed_objective)});
        return metrics.objective_mismatch <= tol * scale;
    };
    auto certificatePassed = [&](const LpCertificateMetrics& metrics, Real reported_obj) {
        if (metrics.max_row_violation > exact_refinement_certificate_tol_) {
            return false;
        }
        if (metrics.max_col_violation > exact_refinement_certificate_tol_) {
            return false;
        }
        if (!objectiveMismatchAllowed(metrics, reported_obj, exact_refinement_certificate_tol_)) {
            return false;
        }
        if (exact_refinement_rational_check_ &&
            (!metrics.rational_supported || !metrics.rational_ok)) {
            return false;
        }
        return true;
    };

    if (exact_refinement_mode_ != ExactRefinementMode::Off) {
        const LpProblem& certificate_problem =
            (root_certificate_problem_ptr != nullptr) ? *root_certificate_problem_ptr : problem_;
        double eval_work_units = 0.0;
        auto baseline_metrics = evaluateLpCertificate(
            certificate_problem, root_primals, root_bound, exact_refinement_rational_check_,
            exact_refinement_certificate_tol_, exact_refinement_rational_scale_, &eval_work_units);
        exact_refinement_stats_.max_row_violation_before = baseline_metrics.max_row_violation;
        exact_refinement_stats_.max_col_violation_before = baseline_metrics.max_col_violation;
        exact_refinement_stats_.objective_mismatch_before = baseline_metrics.objective_mismatch;

        const bool warning_trigger =
            baseline_metrics.max_row_violation > exact_refinement_warning_tol_ ||
            baseline_metrics.max_col_violation > exact_refinement_warning_tol_ ||
            !objectiveMismatchAllowed(baseline_metrics, root_bound,
                                      exact_refinement_warning_tol_) ||
            (exact_refinement_rational_check_ &&
             (!baseline_metrics.rational_supported || !baseline_metrics.rational_ok));

        const bool trigger_refinement =
            (exact_refinement_mode_ == ExactRefinementMode::On) ||
            (exact_refinement_mode_ == ExactRefinementMode::Auto && warning_trigger);
        exact_refinement_stats_.triggered = trigger_refinement;

        auto refined_primals = root_primals;
        Real refined_objective = root_bound;
        auto refined_metrics = baseline_metrics;

        if (trigger_refinement) {
            for (Int round = 0; round < exact_refinement_max_rounds_; ++round) {
                if (timeLeft() <= 0.0) {
                    break;
                }
                ++exact_refinement_stats_.rounds;

                iterativePrimalRepair(certificate_problem, refined_primals,
                                      exact_refinement_certificate_tol_,
                                      exact_refinement_repair_passes_, &eval_work_units);
                exact_refinement_stats_.repair_passes += exact_refinement_repair_passes_;

                refined_metrics = evaluateLpCertificate(
                    certificate_problem, refined_primals, refined_objective,
                    exact_refinement_rational_check_, exact_refinement_certificate_tol_,
                    exact_refinement_rational_scale_, &eval_work_units);
                if (certificatePassed(refined_metrics, refined_objective)) {
                    break;
                }

                // Unlimited, as the cut back-outs: a warm re-solve, usually
                // of no iterations, and a stopped one would leave `lp`
                // non-optimal for the root basis and branching (#240).
                auto refine_result = lp.solve();
                ++exact_refinement_stats_.resolve_calls;
                exact_refinement_stats_.resolve_iterations += refine_result.iterations;
                exact_refinement_stats_.resolve_work_units += refine_result.work_units;
                total_lp_iters += refine_result.iterations;
                total_work += refine_result.work_units;
                if (refine_result.status != Status::Optimal) {
                    break;
                }

                refined_objective = refine_result.objective;
                refined_primals = lp.getPrimalValues();
                refined_metrics = evaluateLpCertificate(
                    certificate_problem, refined_primals, refined_objective,
                    exact_refinement_rational_check_, exact_refinement_certificate_tol_,
                    exact_refinement_rational_scale_, &eval_work_units);
                if (certificatePassed(refined_metrics, refined_objective)) {
                    break;
                }
            }
        }

        if (trigger_refinement &&
            objectiveMismatchAllowed(refined_metrics, refined_objective,
                                     exact_refinement_certificate_tol_) &&
            refined_metrics.max_row_violation <=
                baseline_metrics.max_row_violation + exact_refinement_certificate_tol_ &&
            refined_metrics.max_col_violation <=
                baseline_metrics.max_col_violation + exact_refinement_certificate_tol_) {
            root_primals = refined_primals;
            root_bound = refined_objective;
        }

        exact_refinement_stats_.max_row_violation_after = refined_metrics.max_row_violation;
        exact_refinement_stats_.max_col_violation_after = refined_metrics.max_col_violation;
        exact_refinement_stats_.objective_mismatch_after = refined_metrics.objective_mismatch;
        exact_refinement_stats_.rows_evaluated = refined_metrics.rows_evaluated;
        exact_refinement_stats_.cols_evaluated = refined_metrics.cols_evaluated;
        exact_refinement_stats_.rational_supported = refined_metrics.rational_supported;
        exact_refinement_stats_.rational_certificate_passed =
            (!exact_refinement_rational_check_) ||
            (refined_metrics.rational_supported && refined_metrics.rational_ok);
        exact_refinement_stats_.certificate_passed =
            certificatePassed(refined_metrics, refined_objective);
        exact_refinement_stats_.evaluation_work_units = eval_work_units;
        total_work += eval_work_units;

        if (verbose_) {
            log_.log(
                "Exact refinement: mode=%s triggered=%s rounds=%d resolves=%d "
                "row_violation=%.3e->%.3e col_violation=%.3e->%.3e "
                "obj_mismatch=%.3e->%.3e cert=%s rational=%s\n",
                exactRefinementModeName(exact_refinement_mode_), trigger_refinement ? "yes" : "no",
                exact_refinement_stats_.rounds, exact_refinement_stats_.resolve_calls,
                exact_refinement_stats_.max_row_violation_before,
                exact_refinement_stats_.max_row_violation_after,
                exact_refinement_stats_.max_col_violation_before,
                exact_refinement_stats_.max_col_violation_after,
                exact_refinement_stats_.objective_mismatch_before,
                exact_refinement_stats_.objective_mismatch_after,
                exact_refinement_stats_.certificate_passed ? "ok" : "warn",
                exact_refinement_stats_.rational_certificate_passed ? "ok" : "warn");
        }
    }

    if (conflict_bench_stats_) {
        conflict_stats_.root_bound_before_tree = log_obj_sign_ * root_bound;
    }
    // Check if root solution is integer feasible.
    root_basis = lp.getBasis();
    // Snapshot the root relaxation's reduced costs *here*, next to the basis and
    // while root_bound and root_primals still describe this same LP solution.
    // Reduced-cost fixing is only sound for a (reduced cost, primal point,
    // objective) triple that comes from one optimal basis. The root heuristics
    // below re-solve `lp` with substituted objectives (aux-objective,
    // zero-objective, feasibility pump, proximity) and with fixed column bounds
    // (RENS, RINS, local branching, undercover, ...). They restore the objective
    // vector, the bounds and the basis, but the solver's cached duals are
    // whatever its last simplex solve produced, and setBasis() does not
    // recompute them. Reading lp.getReducedCosts() after the portfolio therefore
    // yields the duals of a heuristic subproblem, which are not dual-feasible
    // for the root relaxation. Pairing those with root_primals/root_bound made
    // global reduced-cost fixing unsound and silently cut off optimal solutions.
    std::vector<Real> root_reduced_costs = lp.getReducedCosts();
    // Without an optimal root LP (a cut back-out that did not re-solve) these
    // reduced costs prove nothing about root_primals and root_bound.
    const bool root_reduced_costs_valid = lp.getStatus() == Status::Optimal;
    total_work += root_lurking_work_;
    HeuristicRuntimeConfig runtime_config = makeHeuristicRuntimeConfig();
    HeuristicRuntime root_runtime(runtime_config);
    if (incumbent < solution_pool.bestObjective() && !best_solution.empty()) {
        solution_pool.submit({best_solution, incumbent}, "pre_root_stage", 0);
    }
    if (takeRestartCutoff()) {
        if ((objective_cutoff_ || loaded_jump_point != nullptr) &&
            root_bound >= pruneBound(incumbent)) {
            root_runtime.finish();
            return incumbentOptimalResult();
        }
    }

    const bool normalized =
        normalizeSosFixedZeros(problem_, problem_.col_lower, problem_.col_upper, root_primals);
    const Real root_candidate_objective =
        normalized ? heuristic_detail::computeObjective(problem_, root_primals) : root_bound;
    const bool root_feasible = !problem_.hasNativeSos()
                                   ? isFeasibleLp(root_primals) && isFeasibleMip(root_primals)
                                   : isAcceptableIncumbent(root_primals);
    // A heuristic can have found the root's optimum already, or a point that rounding puts
    // below it. A run below a cutoff can have no point: its caller holds that one.
    if (root_feasible && root_candidate_objective < incumbent) {
        incumbent = root_candidate_objective;
        best_solution = root_primals;
        solution_pool.submit({best_solution, incumbent}, "root_lp", 0);
    }
    if (root_feasible && (!normalized || root_bound >= pruneBound(incumbent))) {
        if (verbose_) {
            log_.log(!problem_.hasNativeSos() ? "Root solution is integer feasible!\n"
                                              : "Root solution is MIP feasible!\n");
        }
        finishGpuSearch();
        root_runtime.finish();
        MipResult result;
        result.status = Status::Optimal;
        result.objective = incumbent;
        result.best_bound = std::min(root_bound, incumbent);
        result.gap = 0.0;
        result.nodes = 1;
        result.lp_iterations = total_lp_iters;
        result.work_units = canonicalReportedWork(total_work);
        result.time_seconds = elapsed();
        result.solution = std::move(best_solution);
        applyPostsolve(result);
        restoreProblem();
        return result;
    }

    // Root heuristic runtime.
    Int root_int_inf = 0;
    Int root_int_vars = 0;
    for (Index j = 0; j < problem_.num_cols; ++j) {
        if (problem_.col_type[j] == VarType::Continuous) {
            continue;
        }
        ++root_int_vars;
        if (!isIntegral(root_primals[j], kIntTol)) {
            ++root_int_inf;
        }
    }
    // From here on, the root heuristics, the root's branching and the whole
    // tree run on the time left (#351, #355); parallel workers arm their own
    // solvers the same way. A heuristic LP stopped by it is no result: each
    // heuristic takes a candidate only from an Optimal solve and puts back
    // the root basis, and the portfolio's basis_dirty restore below needs no
    // re-solve, so the tree never starts from a stopped LP.
    setLpDeadline(lp, Deadline::after(timeLeft()));
    const RootHeuristicContext root_ctx{
        .problem = problem_,
        .lp = lp,
        .primals = root_primals,
        .root_int_inf = root_int_inf,
        .root_int_vars = root_int_vars,
        .node_count = 0,
        .thread_id = 0,
        .total_work_units = total_work,
        .solution_pool = &solution_pool,
        .pre_cut_primals = pre_cut_primals,
    };
    // Past the deadline the portfolio is skipped (#336); the tree's first
    // check then returns TimeLimit.
    const auto root_heur_outcome =
        timeLeft() > 0.0 ? root_runtime.runRootPortfolio(root_ctx, incumbent, best_solution)
                         : RootHeuristicOutcome{};
    const Int root_lp_iters = total_lp_iters;
    probe_budget_iterations_ = 0;
    countProbeBudgetIterations(root_lp_iters);
    total_lp_iters += root_heur_outcome.lp_iterations;
    total_work += root_heur_outcome.work_units;
    if (verbose_) {
        log_.log(
            "Root heuristics: int_inf=%d/%d int_vars=%d/%d calls=%d wins=%d "
            "round=%d/%d aux=%d/%d zero=%d/%d "
            "fp=%d/%d rens=%d/%d rins=%d/%d lb=%d/%d "
            "zir=%d/%d shift=%d/%d randround=%d/%d clique=%d/%d "
            "propcomp=%d/%d lpround=%d/%d feasjump=%d/%d undercover=%d/%d rc=%d/%d "
            "crossover=%d/%d proximity=%d/%d oneopt=%d/%d twoopt=%d/%d "
            "work=%.3f feasjump_passes=%d\n",
            root_int_inf, runtime_config.root_max_int_inf, root_int_vars,
            runtime_config.root_max_int_vars, root_heur_outcome.calls,
            root_heur_outcome.improvements, root_heur_outcome.rounding_calls,
            root_heur_outcome.rounding_improvements, root_heur_outcome.auxobj_calls,
            root_heur_outcome.auxobj_improvements, root_heur_outcome.zeroobj_calls,
            root_heur_outcome.zeroobj_improvements, root_heur_outcome.feaspump_calls,
            root_heur_outcome.feaspump_improvements, root_heur_outcome.rens_calls,
            root_heur_outcome.rens_improvements, root_heur_outcome.rins_calls,
            root_heur_outcome.rins_improvements, root_heur_outcome.localbranching_calls,
            root_heur_outcome.localbranching_improvements, root_heur_outcome.zirounding_calls,
            root_heur_outcome.zirounding_improvements, root_heur_outcome.shifting_calls,
            root_heur_outcome.shifting_improvements, root_heur_outcome.randrounding_calls,
            root_heur_outcome.randrounding_improvements, root_heur_outcome.cliquerounding_calls,
            root_heur_outcome.cliquerounding_improvements, root_heur_outcome.propcompletion_calls,
            root_heur_outcome.propcompletion_improvements, root_heur_outcome.lprounding_calls,
            root_heur_outcome.lprounding_improvements, root_heur_outcome.feasjump_calls,
            root_heur_outcome.feasjump_improvements, root_heur_outcome.undercover_calls,
            root_heur_outcome.undercover_improvements, root_heur_outcome.reducedcost_calls,
            root_heur_outcome.reducedcost_improvements, root_heur_outcome.crossover_calls,
            root_heur_outcome.crossover_improvements, root_heur_outcome.proximity_calls,
            root_heur_outcome.proximity_improvements, root_heur_outcome.oneopt_calls,
            root_heur_outcome.oneopt_improvements, root_heur_outcome.twoopt_calls,
            root_heur_outcome.twoopt_improvements, root_heur_outcome.work_units,
            root_heur_outcome.feasjump_passes);
    }

    offerLpPoint(root_primals);
    takeGpuPoint();

    // The root sub-MIPs: HiGHS's schedule (#765), the root reduced-cost
    // heuristic and then RENS. With that off, RENS alone is opt-in (#718), on
    // a root the portfolio left without an incumbent.
    const auto finishRootSubMip = [&](const char* name, const MipRootSubMipStats& s) {
        total_lp_iters += s.lp_iterations;
        total_work += s.work_units;
        if (verbose_) {
            log_.log(
                "%s: ran=%d dive_nodes=%d backtracks=%d sub_mips=%d "
                "stalled=%d sub_mip_nodes=%d plunge_nodes=%d cut_rows=%d fixing_rate=%.3f "
                "incumbents=%d "
                "lp_iters=%d work=%.3f "
                "incumbent=%.10g time=%.2f%s\n",
                name, s.ran ? 1 : 0, s.dive_nodes, s.backtracks, s.sub_mips, s.sub_mips_stalled,
                s.sub_mip_nodes, s.sub_mip_plunge_nodes, s.cut_rows, s.fixing_rate, s.incumbents,
                s.lp_iterations, s.work_units, log_obj_sign_ * incumbent, elapsed(),
                s.stopped_at_lp_allowance ? " (LP allowance)" : "");
            if (s.dive_lps_resolved > 0) {
                log_.log("%s: %d dive LPs at the work cap, solved with an LP's defaults.\n", name,
                         s.dive_lps_resolved);
            }
            if (s.root_lps_resolved > 0) {
                log_.log("%s: %d sub-MIP root LPs at the work cap, solved with an LP's defaults.\n",
                         name, s.root_lps_resolved);
            }
        }
    };
    // rootSubMipLpAllowance(), and without an incumbent no limit.
    //
    // Deviation (#765, the maintainer's choice of 2026-12-14): HiGHS scales a
    // sub-MIP's LP iterations by its unfixed share both in the heuristics'
    // count and in the total that count is held to. Here a solve of its own
    // scales only the count (budgetedSubMipIterations); its total holds every
    // sub-MIP's iterations in full. In a sub-MIP both are scaled since #938.
    // HiGHS's rule stopped them too early for mipx when #765 measured it at
    // every level, before the sub-MIPs took the root's cuts. On 24
    // permuted models each (30 s, one thread, defaults), the mean final gap
    // with this rule against HiGHS's was 7.2% / 27.4% on air05, 11.6% / 66.5%
    // on neos-1112782, 12.8% / 62.9% on neos-1112787, 17.6% / 18.2% on
    // h80x6320d and 9.9% / 10.3% on neos-574665, each a Wilcoxon p < 0.05, for
    // up to 2.2 times the sub-MIPs' LP iterations. On 47 other instances,
    // 3 paths each, the gap was 0.6 points better on average and no incumbent
    // was worse (#765 issuecomment-7666628603).
    const auto rootSubMipAllowed = [&]() {
        // The nodes of its sub-MIPs can use up a sub-MIP's limit at its root.
        return timeLeft() > 0.0 && lpIterationsLeft(total_lp_iters) > 0.0 &&
               (root_submip_level_ == 0 || root_submip_history_.nodes < node_limit_) &&
               (incumbent == kInf ||
                root_submip_history_.lp_iterations < rootSubMipLpAllowance(total_lp_iters));
    };
    // Reduced-cost fixing: load engine and apply global fixings at root. These
    // and cutoff probing's hold for every solution better than the incumbent,
    // so a domain they empty proves the incumbent optimal.
    rc_fixer_.load(problem_);
    Real fixing_cutoff = kInf;
    const auto fixByReducedCosts = [&]() -> bool {
        if (withinObjectiveStep(root_bound, incumbent)) {
            return false;
        }
        const Real cutoff = objectivePropagationCutoff(incumbent);
        fixing_cutoff = std::min(fixing_cutoff, cutoff);
        std::vector<Index> rc_tightened;
        // root_reduced_costs is the snapshot taken with root_basis, not a fresh
        // lp.getReducedCosts(): the heuristic portfolio above may have left the
        // solver's cached duals belonging to one of its subproblems.
        if (!rc_fixer_.applyGlobalFixing(root_reduced_costs, root_primals, root_bound, cutoff,
                                         problem_.col_lower, problem_.col_upper, rc_tightened)) {
            return false;
        }
        for (Index j : rc_tightened) {
            lp.setColBounds(j, problem_.col_lower[j], problem_.col_upper[j]);
        }
        if (verbose_ && !rc_tightened.empty()) {
            log_.log("Root RC fixing: %d global tightenings, %d fixings\n",
                     rc_fixer_.stats().root_global_tightenings,
                     rc_fixer_.stats().root_global_fixings);
        }
        return true;
    };
    bool incumbent_optimal = false;
    bool root_resolved = false;
    Int probing_passes_logged = 0;
    const auto fixUnderIncumbent = [&] {
        if (incumbent == kInf || !root_reduced_costs_valid) {
            return;
        }
        if (saved_root_lower.empty()) {
            saved_root_lower = problem_.col_lower;
            saved_root_upper = problem_.col_upper;
        }
        // From before the first pass, which the reasons must not rest on.
        if (root_fixings_.lower.empty() &&
            (bound_reasons_enabled_ || tree_lp_proofs || reconvergenceCutsActive())) {
            root_fixings_.lower = problem_.col_lower;
            root_fixings_.upper = problem_.col_upper;
        }
        incumbent_optimal = !fixByReducedCosts();
        // Cutoff probing (#763), while a pass tightens the root LP.
        for (Int pass = 0; cutoff_probing_enabled_ && !incumbent_optimal && timeLeft() > 0.0 &&
                           pass < kMaxCutoffProbingPasses;
             ++pass) {
            const Int iterations_before = cutoff_probing_stats_.lp_iterations;
            const auto outcome = runRootCutoffProbing(
                lp, incumbent, {root_bound, root_primals, root_basis, root_reduced_costs},
                total_work);
            total_lp_iters += cutoff_probing_stats_.lp_iterations - iterations_before;
            incumbent_optimal = outcome == CutoffProbingOutcome::IncumbentOptimal;
            if (outcome != CutoffProbingOutcome::Refreshed) {
                break;
            }
            root_resolved = true;
            incumbent_optimal = !fixByReducedCosts();
            cutoff_probing_stats_.incumbent_optimal = incumbent_optimal;
        }
        if (verbose_ && cutoff_probing_stats_.passes > probing_passes_logged) {
            const auto& s = cutoff_probing_stats_;
            log_.log(
                "Cutoff probing: passes=%d probed=%d infeasible=%d/%d tightened=%d fixed=%d "
                "implications=%d bound=%.6f->%.6f lp_iters=%d %.3fs work=%llu%s%s%s\n",
                s.passes, s.probing.variables_probed, s.probing.infeasible_up,
                s.probing.infeasible_down, s.columns_tightened, s.probing.columns_fixed,
                s.probing.implications, log_obj_sign_ * s.bound_before,
                log_obj_sign_ * s.bound_after, s.lp_iterations, s.time_seconds,
                static_cast<unsigned long long>(s.probing.work),
                s.probing.stopped_at_work_limit ? " (limit)" : "",
                s.incumbent_optimal ? " incumbent optimal" : "",
                probing_passes_logged > 0 ? " (with the passes before the sub-MIPs)" : "");
            probing_passes_logged = s.passes;
        }
    };
    const auto fixingsOptimalResult = [&] {
        if (verbose_) {
            log_.log("Root fixings leave nothing better than the incumbent.\n");
        }
        root_runtime.finish();
        return incumbentOptimalResult();
    };
    // Before the sub-MIPs (#956): what the incumbent fixes here they need not
    // search, and it can end the solve without them.
    bool basis_dirty = root_heur_outcome.basis_dirty;
    const auto restoreRootBasis = [&] {
        if (basis_dirty && !root_basis.empty()) {
            lp.setBasis(root_basis);
        }
        basis_dirty = false;
    };
    if (root_fixing_after_heuristics_ && root_int_inf > 0 && incumbent < kInf) {
        restoreRootBasis();
        lp.setVerbose(false);
        const Int passes_before = cutoff_probing_stats_.passes;
        fixUnderIncumbent();
        cutoff_probing_stats_.passes_before_sub_mips = cutoff_probing_stats_.passes - passes_before;
        if (incumbent_optimal) {
            return fixingsOptimalResult();
        }
    }

    if (root_submips && root_int_inf > 0 && rootSubMipAllowed()) {
        work_before_submip_ = searchWork(total_work);
        runRootReducedCostSubMip(lp, root_bound, total_lp_iters, solution_pool, incumbent,
                                 best_solution);
        finishRootSubMip("Root reduced-cost sub-MIP", root_reduced_cost_stats_);
    }
    if (root_int_inf > 0 &&
        (root_submips_enabled_ ? root_submips && rootSubMipAllowed()
                               : submip_rens_enabled_ && incumbent == kInf && timeLeft() > 0.0)) {
        work_before_submip_ = searchWork(total_work);
        runRootSubMipRens(lp, root_primals, root_lp_iters, total_lp_iters, solution_pool, incumbent,
                          best_solution);
        finishRootSubMip("Sub-MIP RENS", submip_rens_stats_);
    }
    basis_dirty = basis_dirty || submip_rens_stats_.ran;
    restoreRootBasis();

    // Suppress LP iteration logs during tree search.
    lp.setVerbose(false);

    takeGpuPoint();
    fixUnderIncumbent();
    if (incumbent_optimal) {
        return fixingsOptimalResult();
    }

    // Root restart (#764): presolve finds more on the model the fixings left.
    if (wantRootRestart(incumbent, root_bound, did_presolve)) {
        root_runtime.finish();
        return restartOnFixings(root_lp_iters);
    }

    // Objective integrality (#261) on the problem the tree searches: after
    // presolve, with the root's global fixings, which hold for every solution
    // better than the incumbent and so for every one the tree can still find.
    // The one found before the root's work still holds where this finds none,
    // e.g. because a fixing left a continuous column a fractional bound.
    updateObjectiveLattice();
    if (verbose_ && objective_integrality_enabled_ && !objective_lattice_.detected()) {
        log_.log("Objective not integral\n");
    }

    // The tree's reasons must not take a fixing above for a bound of the model:
    // a clause that rests on one holds under this cutoff only (#930).
    if (root_fixings_.lower == problem_.col_lower && root_fixings_.upper == problem_.col_upper) {
        root_fixings_ = {};
    }
    // The lattice can have changed since those fixings, so theirs counts too.
    root_fixings_.cutoff = std::min(fixing_cutoff, objectivePropagationCutoff(incumbent));

    // Objective propagation works on the root domain as the tree sees it,
    // global reduced-cost fixings included. The global cutoff bounds are
    // first computed by the first node that sees an incumbent.
    if (objectivePropagationActive()) {
        objective_propagator_.load(problem_);
        objective_cutoff_bounds_.load(
            problem_, &objective_propagator_,
            implication_graph_.numImplications() > 0 ? &implication_graph_ : nullptr,
            cliquePropagationActive() ? &clique_table_ : nullptr);
    }
    findCliqueSeeds();

    // Branch-and-bound.
    if (verbose_) {
        log_.log("\n%10s  %8s  %6s  %6s  %14s  %14s  %7s  %5s\n", "Nodes", "Active", "LPit/n",
                 "IntInf", "BestBound", "BestSolution", "Gap", "Time");
    }

    NodePolicy initial_policy = NodePolicy::BestFirst;
    if (search_profile_ == SearchProfile::Aggressive) {
        initial_policy = NodePolicy::BestEstimate;
    }
    NodeQueue queue(initial_policy, compact_node_queue_);

    // Create root children.
    BnbNode root_node;
    root_node.id = 0;
    root_node.depth = 0;
    root_node.lp_bound = root_bound;
    root_node.estimate = root_bound;
    if (!use_parallel || parallel_root_cuts_ || lp.numRows() == problem_.num_rows) {
        root_node.basis = root_basis;
        root_node.basis_rows = lp.numRows();
    }  // Else the workers hold no root cuts, and a basis over them fits none.

    BranchSelectionTrace root_trace{BranchDecisionReason::GeneralDisjunction};
    Index root_trace_column = -1;
    bool root_branched = false;
    if (const auto split = selectNativeSosSplit(problem_, root_primals)) {
        for (auto& child :
             createSosChildren(std::move(root_node), split->left_excluded, split->right_excluded,
                               problem_.col_lower, problem_.col_upper)) {
            queue.push(std::move(child));
            root_branched = true;
        }
    } else {
        std::lock_guard<std::mutex> lock(branching_mutex_);
        const ScopedObjectiveCutoff probe_cutoff(lp,
                                                 lp_objective_cutoff_enabled_ && incumbent < kInf
                                                     ? std::optional<Real>(pruneBound(incumbent))
                                                     : std::nullopt);
        const auto selection = branching_rule_.selectWithBranchTrace(
            lp, problem_, root_primals, problem_.col_lower, problem_.col_upper, root_bound, true,
            branching_stats_, {},
            {.dual_degeneracy = !use_parallel && branch_dual_degeneracy_enabled_
                                    ? &branch_dual_degeneracy_stats_
                                    : nullptr},
            wantSerialBranchScores() ? &root_trace : nullptr);
        const Index branch_var = selection.variable;
        if (branch_var >= 0) {
            root_branched = true;
            root_trace_column = branch_var;
            branching_stats_.root_branch_variable = branch_var;
            auto [left, right] =
                createChildren(std::move(root_node), branch_var, root_primals[branch_var]);
            left.lp_bound = right.lp_bound = root_bound;
            if (!tree_lp_proofs) {  // As processNode: those learn from a closed side.
                for (auto* child : {&left, &right}) {
                    const Real closed = selection.closedBound(branch_var, child == &right);
                    lp_stats_.probe_closed_children += closed > -kInf;
                    child->lp_bound = std::max(child->lp_bound, closed);
                }
            }
            left.estimate = right.estimate =
                pseudocostNodeEstimate(branching_rule_, problem_, root_primals, root_bound);
            queue.push(std::move(left));
            queue.push(std::move(right));
        } else if (problem_.hasNativeSos() || root_resolved) {
            // The root point failed the incumbent gate beyond integrality and SOS support,
            // or cutoff probing's re-solve reached an integral point no gate has seen.
            // Let the tree's usual integral-node repair and branching handle it.
            queue.push(std::move(root_node));
        }
    }
    if (root_branched) {
        emitSerialBranch(0, root_trace_column, root_trace,
                         did_presolve ? std::span<const Index>(presolver.colMapping())
                                      : std::span<const Index>{});
    }

    Int nodes_explored = 1;  // root counts

    if (use_parallel) {
        const LpProblem* proof_rows = nullptr;
        if (tree_lp_proofs) {
            proof_rows = workers_have_root_cuts ? root_certificate_problem_ptr : &*model_proof_rows;
        }
        solveParallel(lp, queue, nodes_explored, total_lp_iters, total_work, root_runtime,
                      solution_pool, incumbent, best_solution, root_bound, elapsed, proof_rows);
    } else {
        if (conflict_bench_stats_ && !queue.empty()) {
            conflict_stats_.bound_conflict_learning_in_tree = boundConflictLearningActive();
            conflict_stats_.reconvergence_cuts_in_tree = reconvergence_model.has_value();
        }
        std::span<const Index> history_col_mapping;
        const bool inference_coverage =
            inference_branch_coverage_enabled_ || inference_branch_score_enabled_;
        const bool collect_cutoffs =
            branch_cutoff_stats_enabled_ || branch_cutoff_score_mode_ != BranchCutoffScoreMode::Off;
        const bool collect_subtrees = allow_subtree_history && branch_subtree_history_enabled_ &&
                                      !queue.empty() && !restarts_enabled_ &&
                                      search_profile_ != SearchProfile::Aggressive &&
                                      conflict_restart_threshold_ == 0;
        if ((directional_inference_enabled_ || inference_coverage || collect_cutoffs ||
             collect_subtrees || serial_branch_observer_) &&
            did_presolve) {
            history_col_mapping = presolver.colMapping();
        }
        if (directional_inference_enabled_ && did_presolve) {
            branch_inference_stats_.resize(original_problem.num_cols);
        }
        std::vector<MipBranchInferenceStats> inference_history;
        const Index history_columns = did_presolve ? original_problem.num_cols : problem_.num_cols;
        if (collect_subtrees) {
            branch_subtree_history_.resize(history_columns);
        }
        if (inference_coverage) {
            inference_history.resize(history_columns);
            if (ran_root_lookahead) {
                for (const auto& sample : root_lp_lookahead_stats_.samples) {
                    const Index col = history_col_mapping.empty()
                                          ? sample.branch.variable
                                          : history_col_mapping[sample.branch.variable];
                    auto& history = inference_history[col];
                    auto& direction = sample.branch.is_upper ? history.down : history.up;
                    direction.samples += sample.inference.samples;
                    direction.tightened_columns += sample.inference.tightened_columns;
                }
            }
        }
        if (collect_cutoffs) {
            branch_cutoff_stats_.resize(history_columns);
        }
        solveSerial(lp, queue, nodes_explored, total_lp_iters, total_work, root_runtime,
                    solution_pool, incumbent, best_solution, root_bound, elapsed,
                    history_col_mapping, inference_history,
                    tree_lp_proofs ? root_certificate_problem_ptr : nullptr,
                    reconvergence_model ? &*reconvergence_model : nullptr, root_primals,
                    slack_cuts.empty() && !node_cuts ? nullptr : &slack_cuts,
                    node_cuts ? &*node_cuts : nullptr);
    }

    if (best_solution.empty()) {
        auto pooled = solution_pool.bestSolution();
        if (pooled.has_value() && pooled->objective < incumbent) {
            incumbent = pooled->objective;
            best_solution = std::move(pooled->values);
        }
    }
    finishGpuSearch();

    root_runtime.finish();

    // Build result.
    MipResult result;
    result.lp_iterations = total_lp_iters;
    result.work_units = canonicalReportedWork(total_work);
    result.nodes = nodes_explored;
    result.time_seconds = elapsed();

    // A node dropped for want of an LP verdict is unexplored, not pruned: its
    // bound holds the result's bound down, and an empty queue no longer
    // proves the search complete (#283). One the final incumbent would have
    // pruned by bound anyway leaves the search complete.
    const Real dropped_bound = lp_stats_.dropped_node_bound;
    const bool dropped_open = dropped_bound < kInf && dropped_bound < pruneBound(incumbent);
    if (dropped_open && verbose_) {
        const std::string line = droppedNodesLine(
            lp_stats_.nodes_dropped_no_verdict, lp_stats_.nodes_dropped_time_limit, dropped_bound,
            reportedBound(std::min(dropped_bound, queue.empty() ? kInf : queue.bestBound()),
                          incumbent),
            log_obj_sign_);
        log_.log("%s", line.c_str());
    }
    // An open queue means a limit stopped the tree, or its gap test, which
    // can leave out dropped nodes: with some dropped, the gap may still be open
    // and no limit reached, which is no limit's status. A node the deadline
    // stopped is the time limit's, even when it was the last (#351).
    const bool node_limit_hit = nodes_explored + root_submip_history_.nodes >= node_limit_ ||
                                search_stats_.stall_limit_reached ||
                                search_stats_.lp_iteration_limit_reached;
    const bool limit_hit = (!queue.empty() && (!dropped_open || node_limit_hit ||
                                               result.time_seconds >= time_limit_)) ||
                           (dropped_open && lp_stats_.nodes_dropped_time_limit > 0);
    const Status limit_status = node_limit_hit ? Status::NodeLimit : Status::TimeLimit;
    if (incumbent < kInf) {
        result.objective = incumbent;
        result.solution = std::move(best_solution);
        Real final_bound = queue.empty() ? incumbent : queue.bestBound();
        if (dropped_open) {
            final_bound = std::min(final_bound, dropped_bound);
        }
        // The incumbent prunes all that is left, which a limit can stop the
        // search from doing itself: it is optimal, whatever the gap tolerance.
        const bool complete = final_bound >= pruneBound(incumbent);
        result.best_bound = complete ? incumbent : reportedBound(final_bound, incumbent);
        result.gap = computeGap(incumbent, result.best_bound);
        result.gap_limit_reached = !complete && result.gap < gap_tol_;

        if (complete || result.gap_limit_reached) {
            result.status = Status::Optimal;
        } else if (limit_hit) {
            result.status = limit_status;
        } else {
            // The tree ran out with the gap open on dropped nodes: no limit
            // stopped it, and no proof came of it.
            result.status = Status::Error;
        }
    } else {
        if (limit_hit) {
            result.status = limit_status;
        } else if (dropped_open) {
            result.status = Status::Error;
        } else {
            result.status = Status::Infeasible;
        }
        result.best_bound = queue.empty() ? kInf : queue.bestBound();
        if (dropped_open) {
            result.best_bound = std::min(result.best_bound, dropped_bound);
        }
        result.best_bound = reportedBound(result.best_bound, incumbent);
    }

    applyPostsolve(result);
    restoreProblem();

    // Reduced-cost fixing statistics, by phase. The root/global counters live
    // on the engine (root work is single-threaded); the tree/local counters and
    // the re-propagation trigger count were merged in from the node workers.
    {
        const RcFixingStats& root_rc_stats = rc_fixer_.stats();
        std::lock_guard<std::mutex> rc_lock(rc_fixing_stats_mutex_);
        rc_fixing_stats_.root_global_fixings = root_rc_stats.root_global_fixings;
        rc_fixing_stats_.root_global_tightenings = root_rc_stats.root_global_tightenings;
    }

    if (verbose_ && (pre_lp_propagation_enabled_ || pre_lp_propagation_bounds_enabled_)) {
        log_.log("Pre-LP propagation: calls=%d pruned=%d fixings=%d\n",
                 lp_stats_.pre_lp_propagation_calls, lp_stats_.pre_lp_propagation_pruned,
                 lp_stats_.pre_lp_propagation_fixings);
        log_.log("Tree node LPs: first=%d\n", lp_stats_.warm_starts + lp_stats_.cold_starts);
    }
    if (verbose_) {
        log_.log(
            "LP cutoff: enabled=%s node_lp_it=%d node_lps_cut_off=%d probe_lp_it=%d "
            "probes_cut_off=%d closed_children=%d\n",
            lp_objective_cutoff_enabled_ ? "on" : "off", lp_stats_.node_lp_iterations,
            lp_stats_.node_lp_cutoffs, branching_stats_.strong_branch_probe_iters,
            branching_stats_.strong_branch_cutoffs, lp_stats_.probe_closed_children);
    }
    if (verbose_ && tighten_refuted_sides_) {
        log_.log("Refuted sides: propagation=%d infeasible_lp=%d cutoff=%d\n",
                 lp_stats_.sides_refuted_by_propagation, lp_stats_.sides_refuted_by_lp,
                 lp_stats_.sides_refuted_by_cutoff);
    }
    if (const auto cliques = getCliqueStats(); verbose_ && cliques.num_cliques > 0) {
        log_.log(
            "Tree cliques: held=%d literals_held=%lld from_cuts=%d entry_fixings=%llu "
            "entry_cutoffs=%llu explained=%llu literals=%llu "
            "node_tightenings=%llu\n",
            cliques.num_cliques, static_cast<long long>(cliques.num_literals),
            cliques.cliques_from_cuts, static_cast<unsigned long long>(cliques.entry_fixings),
            static_cast<unsigned long long>(cliques.entry_cutoffs),
            static_cast<unsigned long long>(cliques.entry_cutoffs_explained),
            static_cast<unsigned long long>(cliques.entry_literals_read),
            static_cast<unsigned long long>(cliques.node_tightenings));
    }
    if (verbose_ && inherit_bounds_) {
        log_.log("Inherited bounds: nodes=%d columns=%lld\n", lp_stats_.inherited_bound_nodes,
                 static_cast<long long>(lp_stats_.inherited_bound_columns));
    }
    if (verbose_ && propagate_native_sos2) {
        const auto& stats = lp_stats_.tree_sos2_propagation;
        log_.log("Tree SOS2 propagation: fixings=%llu prunes=%d\n",
                 static_cast<unsigned long long>(stats.fixings), stats.prunes);
    }
    symmetry_stats_.orbital_fixing_nodes = orbital_fixing_nodes_.load(std::memory_order_relaxed);
    symmetry_stats_.orbital_fixing_columns =
        orbital_fixing_columns_.load(std::memory_order_relaxed);
    symmetry_stats_.orbital_fixing_cutoffs =
        orbital_fixing_cutoffs_.load(std::memory_order_relaxed);
    if (verbose_ && !orbital_fixing_.empty()) {
        log_.log("Orbital fixing: nodes=%lld columns=%lld cutoffs=%lld\n",
                 static_cast<long long>(symmetry_stats_.orbital_fixing_nodes),
                 static_cast<long long>(symmetry_stats_.orbital_fixing_columns),
                 static_cast<long long>(symmetry_stats_.orbital_fixing_cutoffs));
    }
    symmetry_stats_.orbitopal_fixing_nodes =
        orbitopal_fixing_nodes_.load(std::memory_order_relaxed);
    symmetry_stats_.orbitopal_fixing_columns =
        orbitopal_fixing_columns_.load(std::memory_order_relaxed);
    symmetry_stats_.orbitopal_fixing_cutoffs =
        orbitopal_fixing_cutoffs_.load(std::memory_order_relaxed);
    if (verbose_ && !orbitopal_fixing_.empty()) {
        log_.log("Orbitopal fixing: nodes=%lld columns=%lld cutoffs=%lld\n",
                 static_cast<long long>(symmetry_stats_.orbitopal_fixing_nodes),
                 static_cast<long long>(symmetry_stats_.orbitopal_fixing_columns),
                 static_cast<long long>(symmetry_stats_.orbitopal_fixing_cutoffs));
    }

    if (verbose_ && objective_propagator_.loaded()) {
        const ObjPropStats obj_stats = getObjPropStats();
        log_.log(
            "Objective propagation: node_tightenings=%d node_infeasible=%d "
            "repropagations=%d global_tightenings=%d\n",
            obj_stats.node_tightenings, obj_stats.node_infeasible, obj_stats.repropagations,
            obj_stats.global_tightenings);
    }

    if (verbose_) {
        if (branching_stats_.selections > 0) {
            const double avg_probe_iters =
                branching_stats_.strong_branch_probes > 0
                    ? static_cast<double>(branching_stats_.strong_branch_probe_iters) /
                          static_cast<double>(branching_stats_.strong_branch_probes)
                    : 0.0;
            const double avg_probe_work =
                branching_stats_.strong_branch_probes > 0
                    ? branching_stats_.strong_branch_probe_work_units /
                          static_cast<double>(branching_stats_.strong_branch_probes)
                    : 0.0;
            const double pseudocost_hit_rate =
                branching_stats_.pseudocost_uses > 0
                    ? 100.0 * static_cast<double>(branching_stats_.pseudocost_hits) /
                          static_cast<double>(branching_stats_.pseudocost_uses)
                    : 0.0;
            log_.log(
                "Branching: strong_calls=%d probes=%d avg_probe_lp_it=%.1f "
                "avg_probe_work=%.2f pseudocost_uses=%d hit_rate=%.1f%% "
                "pc_updates_strong=%d pc_updates_tree=%d pc_tree_skipped=%d "
                "planned_probes=%d\n",
                branching_stats_.strong_branch_calls, branching_stats_.strong_branch_probes,
                avg_probe_iters, avg_probe_work, branching_stats_.pseudocost_uses,
                pseudocost_hit_rate, branching_stats_.pseudocost_updates_strong,
                branching_stats_.pseudocost_updates_tree, branching_stats_.pseudocost_tree_skipped,
                branching_stats_.strong_branch_planned_probes);
            log_.log(
                "Strong branching: probe_lp_it=%d probe_refactors=%d kept_starts=%d "
                "over_budget=%d seconds=%.3f\n",
                branching_stats_.strong_branch_probe_iters,
                branching_stats_.strong_branch_refactors,
                branching_stats_.strong_branch_kept_starts,
                branching_stats_.strong_branch_over_budget, branching_stats_.strong_branch_seconds);
            if (branching_rule_.strongBranchLpBudgetEnabled()) {
                log_.log(
                    "Strong branching budget: search_lp_it=%lld probe_lp_it=%lld budget=%lld\n",
                    static_cast<long long>(branching_rule_.spentSearchIterations()),
                    static_cast<long long>(branching_rule_.spentProbeIterations()),
                    static_cast<long long>(branching_rule_.strongBranchLpBudget()));
            }
            if (branching_rule_.budgetByYield()) {
                log_.log("Strong branching yield: paid=%d of %d share=1/%d\n",
                         branching_stats_.strong_branch_paid, branching_stats_.strong_branch_calls,
                         branching_rule_.budgetShareDivisor());
            }
        }
        if (cut_stats_.root_rounds > 0 || cut_stats_.tree_rounds > 0) {
            log_.log(
                "Cuts: root_rounds=%d root_added=%d tree_nodes=%d "
                "tree_skipped=%d tree_rounds=%d tree_local=%d tree_global=%d "
                "tree_purged=%d tree_revived=%d tree_lp_delta=%.3e\n",
                cut_stats_.root_rounds, cut_stats_.root_cuts_added, cut_stats_.tree_nodes_with_cuts,
                cut_stats_.tree_nodes_skipped, cut_stats_.tree_rounds, cut_stats_.tree_cuts_local,
                cut_stats_.tree_cuts_global, cut_stats_.tree_cuts_purged,
                cut_stats_.tree_cuts_revived, cut_stats_.tree_lp_delta);
        }
        if (cut_stats_.tree_cut_pool_proposed > 0) {
            log_.log("Tree cut pool: %d proposed, %d admitted, %d rows synced\n",
                     cut_stats_.tree_cut_pool_proposed, cut_stats_.tree_cut_pool_admitted,
                     cut_stats_.tree_cut_pool_rows_synced);
        }
        if (root_cut_cost_perturbation_) {
            log_.log("Root cut re-solves with perturbed costs: %d\n",
                     cut_stats_.root_solves_perturbed);
        }
        if (root_cut_stall_cost_perturbation_) {
            log_.log("Root cut re-solves with costs perturbed after a stall: %d\n",
                     cut_stats_.root_solves_stall_perturbed);
        }
        if (cut_stats_.root_cuts_removed > 0) {
            log_.log("Slack root cuts: %d removed, %d put back in the tree\n",
                     cut_stats_.root_cuts_removed, cut_stats_.tree_cuts_put_back);
        }
        if (node_cuts && cut_stats_.node_cut_calls > 0) {
            log_.log(
                "Node cuts: %d separations, %d pooled, %d added, work %.0f against %.0f of LPs%s; "
                "rows: %d removed, %d added again for a basis, %d as violated\n",
                cut_stats_.node_cut_calls, cut_stats_.node_cuts_pooled, cut_stats_.node_cuts_added,
                node_cuts->separationWork(), node_cuts->lpWork(),
                cut_stats_.node_cut_row_limit_reached ? " (row limit reached)" : "",
                cut_stats_.tree_rows_removed, cut_stats_.tree_rows_restored,
                cut_stats_.tree_rows_violated_again);
        }
        if (propagation_scheduler_enabled_) {
            logPropagationSchedule(log_, "root", cut_stats_.root_propagation_schedule);
            logPropagationSchedule(log_, "tree", cut_stats_.tree_propagation_schedule);
        }
        if (tree_cut_propagation_enabled_) {
            const auto& work = cut_stats_.tree_cut_propagation;
            log_.log(
                "Tree cut propagation: row_visits=%llu clique_visits=%llu "
                "implication_visits=%llu tightenings=%llu resolves=%d backouts=%d "
                "budget_exhaustions=%d\n",
                static_cast<unsigned long long>(work.rows.visits),
                static_cast<unsigned long long>(work.cliques.visits),
                static_cast<unsigned long long>(work.implications.visits),
                static_cast<unsigned long long>(work.rows.tightenings + work.cliques.tightenings +
                                                work.implications.tightenings),
                cut_stats_.tree_cut_propagation_resolves, cut_stats_.tree_cut_propagation_backouts,
                cut_stats_.tree_cut_propagation_budget_exhaustions);
        }
        if (conflict_stats_.learned > 0 || conflict_stats_.reused > 0) {
            log_.log(
                "Conflicts: learned=%d reused=%d pruned=%d purged=%d "
                "min_literals=%d src_lp=%d src_bound=%d branch_overrides=%d literals=%lld "
                "tightenings=%d clause_pc_updates=%d\n",
                conflict_stats_.learned, conflict_stats_.reused, conflict_stats_.pruned,
                conflict_stats_.purged, conflict_stats_.minimized_literals,
                conflict_stats_.lp_infeasible_conflicts, conflict_stats_.bound_infeasible_conflicts,
                conflict_stats_.branch_score_overrides,
                static_cast<long long>(conflict_stats_.learned_literals),
                conflict_stats_.bound_conflict_tightenings,
                conflict_stats_.clause_pseudocost_updates);
        }
        if (conflict_ray_shortening_enabled_) {
            log_.log(
                "Conflict rays: active=%s qualified=%d shortened=%d literals_dropped=%d "
                "reused=%d path_literals=%lld tightenings=%d scoped=%d resolved=%d "
                "after_fixing=%d after_fixing_qualified=%d explained=%d\n",
                conflictRayShorteningActive() ? "yes" : "no", conflict_stats_.ray_qualified,
                conflict_stats_.ray_shortened, conflict_stats_.ray_literals_dropped,
                conflict_stats_.ray_reused,
                static_cast<long long>(conflict_stats_.ray_path_literals),
                conflict_stats_.ray_tightenings, conflict_stats_.ray_scoped,
                conflict_stats_.ray_resolved, conflict_stats_.ray_after_fixing,
                conflict_stats_.ray_after_fixing_qualified, conflict_stats_.ray_explained);
        }
        if (conflict_ray_shortening_enabled_ || bound_conflict_learning_enabled_) {
            log_.log(
                "Conflict reasons: rc_bounds_deferred=%d rc_bounds_explained=%d "
                "rc_bounds_unexplained=%d\n",
                conflict_stats_.rc_bounds_deferred, conflict_stats_.rc_bounds_explained,
                conflict_stats_.rc_bounds_unexplained);
        }
        if (conflict_watches_) {
            log_.log("Conflict watches: candidates=%llu body_scans=%llu literal_checks=%llu\n",
                     static_cast<unsigned long long>(conflict_stats_.watch_candidates),
                     static_cast<unsigned long long>(conflict_stats_.watch_body_scans),
                     static_cast<unsigned long long>(conflict_stats_.watch_literal_checks));
        }
        if (bound_conflict_learning_enabled_) {
            log_.log(
                "Bound conflicts: active=%s learned=%d subsumed=%d tightenings=%d cutoffs=%d "
                "literals=%lld path_literals=%lld fallbacks=%d\n",
                boundConflictLearningActive() ? "yes" : "no",
                conflict_stats_.bound_conflicts_learned, conflict_stats_.bound_conflict_subsumed,
                conflict_stats_.bound_conflict_tightenings, conflict_stats_.bound_conflict_cutoffs,
                static_cast<long long>(conflict_stats_.bound_conflict_literals),
                static_cast<long long>(conflict_stats_.bound_conflict_path_literals),
                conflict_stats_.bound_conflict_fallbacks);
        }
        if (conflict_lp_proofs_enabled_) {
            const auto& bound = conflict_stats_.lp_bound_proofs;
            const auto& ray = conflict_stats_.lp_ray_proofs;
            log_.log(
                "Conflict LP proofs: active=%s cutoff=%d combined=%d bound_tried=%d "
                "bound_skipped=%d bound_work=%.1f ray_tried=%d ray_skipped=%d ray_work=%.1f "
                "node_work=%.1f\n",
                lpConflictProofsActive() ? "yes" : "no", conflict_stats_.lp_cutoff_proofs_learned,
                conflict_stats_.lp_combined_proofs_learned, bound.tried, bound.skipped, bound.work,
                ray.tried, ray.skipped, ray.work, conflict_stats_.lp_proof_node_lp_work);
        }
        if (reconvergence_cuts_enabled_) {
            log_.log("Reconvergence cuts: added=%d\n", conflict_stats_.reconvergence_cuts_added);
        }
        if (search_stats_.incumbent_dives > 0) {
            log_.log("Incumbent dive: dives=%d nodes=%d backtracks=%d\n",
                     search_stats_.incumbent_dives, search_stats_.incumbent_dive_nodes,
                     search_stats_.incumbent_dive_backtracks);
        }
        if (search_stats_.best_bound_picks > 0) {
            log_.log("Best-bound picks: %d\n", search_stats_.best_bound_picks);
        }
        if (search_stats_.plunge_nodes > 0 || search_stats_.plunge_backtracks_bound > 0) {
            log_.log(
                "Plunge: nodes=%d bt_infeasible=%d bt_depth=%d bt_bound=%d "
                "rounding_calls=%d rounding_improvements=%d\n",
                search_stats_.plunge_nodes, search_stats_.plunge_backtracks_infeasible,
                search_stats_.plunge_backtracks_depth, search_stats_.plunge_backtracks_bound,
                search_stats_.plunge_rounding_calls, search_stats_.plunge_rounding_improvements);
        }
        if (search_stats_.policy_switches > 0 || search_stats_.restarts > 0 ||
            search_stats_.sibling_cache_hits > 0) {
            log_.log(
                "Search: profile=%s switches=%d restarts=%d dropped=%d "
                "sibling_hits=%d sibling_misses=%d strong_budget_updates=%d\n",
                searchProfileName(search_profile_), search_stats_.policy_switches,
                search_stats_.restarts, search_stats_.restart_nodes_dropped,
                search_stats_.sibling_cache_hits, search_stats_.sibling_cache_misses,
                search_stats_.strong_budget_updates);
        }
        if (search_stats_.conflict_restarts > 0) {
            log_.log("Conflict restarts: count=%d threshold=%d last_activity=%.6g\n",
                     search_stats_.conflict_restarts, conflict_restart_threshold_,
                     search_stats_.last_conflict_restart_activity);
        }
        if (incumbent_guided_restarts_enabled_) {
            log_.log(
                "Incumbent-guided restarts: selections=%d promotions=%d no_incumbent=%d "
                "no_match=%d\n",
                search_stats_.incumbent_restart_selections,
                search_stats_.incumbent_restart_promotions,
                search_stats_.incumbent_restart_no_incumbent,
                search_stats_.incumbent_restart_no_match);
        }
        if (restart_branch_diversification_enabled_) {
            log_.log(
                "Restart branching: eligible=%d changes=%d last_phase=%d first_phase=%d "
                "node=%d baseline=%d selected=%d\n",
                search_stats_.restart_branch_eligible, search_stats_.restart_branch_changes,
                search_stats_.restart_branch_last_phase, search_stats_.first_restart_branch_phase,
                search_stats_.first_restart_branch_node_id,
                search_stats_.first_restart_branch_baseline,
                search_stats_.first_restart_branch_variable);
        }
        if (tree_presolve_stats_.attempts > 0) {
            log_.log(
                "TreePresolve: attempts=%d runs=%d skipped=%d infeasible=%d "
                "tight_activity=%d tight_rc=%d resolves=%d lp_delta=%.3e\n",
                tree_presolve_stats_.attempts, tree_presolve_stats_.runs,
                tree_presolve_stats_.skipped, tree_presolve_stats_.infeasible,
                tree_presolve_stats_.activity_tightenings,
                tree_presolve_stats_.reduced_cost_tightenings, tree_presolve_stats_.lp_resolves,
                tree_presolve_stats_.lp_delta);
        }
        if (rc_fixing_stats_.root_global_fixings > 0 ||
            rc_fixing_stats_.root_global_tightenings > 0 ||
            rc_fixing_stats_.tree_local_fixings > 0 ||
            rc_fixing_stats_.tree_local_tightenings > 0 ||
            rc_fixing_stats_.propagation_triggers > 0) {
            log_.log(
                "RCFixing: root_global_fix=%d root_global_tight=%d "
                "tree_local_fix=%d tree_local_tight=%d prop_triggers=%d\n",
                rc_fixing_stats_.root_global_fixings, rc_fixing_stats_.root_global_tightenings,
                rc_fixing_stats_.tree_local_fixings, rc_fixing_stats_.tree_local_tightenings,
                rc_fixing_stats_.propagation_triggers);
        }
        char node_buf[16], iter_buf[16];
        Logger::formatCount(result.nodes, node_buf, sizeof(node_buf));
        Logger::formatCount(result.lp_iterations, iter_buf, sizeof(iter_buf));
        if (parallel_mode_ == ParallelMode::Deterministic) {
            log_.log("\nExplored %s nodes, %s LP iterations, %.1f work\n", node_buf, iter_buf,
                     result.work_units);
        } else {
            log_.log("\nExplored %s nodes, %s LP iterations, %.1fs\n", node_buf, iter_buf,
                     result.time_seconds);
        }
        if (result.status == Status::Optimal || incumbent < kInf) {
            logClosingLine(result);
        }
    }

    return result;
}

bool MipSolver::runCuttingPlanes(DualSimplexSolver& lp, Int& total_lp_iters, double& total_work,
                                 LpProblem* certificate_problem, Real cutoff, Real& incumbent,
                                 std::vector<Real>& best_solution, SolutionPool& solution_pool,
                                 SlackCutPool& slack_cuts,
                                 std::span<const SparseRow> restart_cuts) {
    if (cut_effort_mode_ == CutEffortMode::Off) {
        return false;
    }
    const ScopedRootCutCostPerturbation perturbation(lp, root_cut_cost_perturbation_,
                                                     root_cut_stall_cost_perturbation_);

    CutPool pool;
    // HiGHS's mip_pool_soft_limit and mip_pool_age_limit. The first only caps a
    // family's cuts in a round here; HiGHS also ages a pool above it faster.
    // HiGHS ages every pooled cut that is not violated, but ageAll() keeps one
    // that is binding at the LP point young, so such a cut stays longer here.
    constexpr Int kPoolSoftLimit = 10000;
    constexpr Int kPoolAgeLimit = 30;
    const bool orthogonal_selection = root_cut_orthogonal_selection_;
    if (orthogonal_selection) {
        pool.rejectDuplicatesOnly();
    }
    SeparatorManager separators;
    separators.setStrengthenCuts(cut_strengthening_);
    separators.setImpliedIntegers(implied_integers_);
    separators.setImpliedBoundDomainFeedback(root_cut_inference_enabled_);
    // One separator call can outlast a short limit (rail507's cmir takes
    // seconds), so separation stops at the deadline too (#336).
    const Deadline separation_deadline = Deadline::after(timeLeft());
    separators.setDeadline(separation_deadline);
    // With the rows' bounds the loop has a store of its own: the tree's
    // separators keep probing's (#910).
    VariableBoundStore root_bounds;
    const VariableBoundStore* bounds = &vb_store_;
    double row_bound_work = 0.0;
    if (row_variable_bounds_) {
        root_bounds = vb_store_;
        if (vb_store_.numVUBs() == 0 && vb_store_.numVLBs() == 0) {
            root_bounds.init(problem_.num_cols);
        }
        // Read with the types the separators see, as NodeCutSeparator does.
        const std::uint64_t ticks =
            implied_integers_.empty()
                ? root_bounds.addFromRows(problem_, separation_deadline)
                : root_bounds.addFromRows(withIntegerColumns(problem_, implied_integers_),
                                          separation_deadline);
        row_bound_work = static_cast<double>(ticks) * 1e-6;
        total_work += row_bound_work;
        bounds = &root_bounds;
        if (verbose_) {
            log_.log("Row variable bounds: %d upper, %d lower\n", root_bounds.numVUBs(),
                     root_bounds.numVLBs());
        }
    }
    if (bounds->numVUBs() > 0 || bounds->numVLBs() > 0) {
        separators.setVariableBoundStore(bounds);
    }
    if (isCliqueTableEnabled()) {
        // Attach even when the table is still empty: cuts extracted during the
        // rounds below can populate it for later rounds.
        separators.setCliqueTable(&clique_table_);
    }
    CutSeparationStats total_family_stats;
    CutManager cut_manager;
    cut_manager.setMode(cut_effort_mode_);
    cut_manager.setBaseLimits(max_cut_rounds_, max_cuts_per_round_);
    RootCutLimits root_limits = getRootCutLimits();
    // The near-orthogonal selection always takes HiGHS's stall rule with it, and
    // in the Auto mode its round limit unless limits are set. In HiGHS a restart
    // inside evaluateRootNode keeps that limit, lowered to the rounds done so
    // far unless the loop was cut short (stall == -1), and a later root has
    // none; here each loop has the limit of the problem it runs on (#874).
    std::optional<RootCutStall> stall;
    if (orthogonal_selection) {
        stall.emplace(lp.getPrimalValues(), lp.getObjective());
        if (!root_cut_limits_set_ && cut_effort_mode_ == CutEffortMode::Auto) {
            root_limits.rounds = treeSizeRootRounds(problem_);
        }
    }
    cut_manager.setRootLimits(root_limits);
    cut_manager.setRootRetryBackoff(root_cut_retry_backoff_);
    cut_manager.setBudgets(cut_per_node_work_budget_, cut_per_round_work_budget_,
                           cut_global_work_budget_);
    cut_manager.resetNodeState(true, 0);
    cut_manager.setFamilyEnabled(CutFamily::Gomory, cut_family_config_.gomory);
    cut_manager.setFamilyEnabled(CutFamily::Mir, cut_family_config_.mir);
    cut_manager.setFamilyEnabled(CutFamily::Cover, cut_family_config_.cover);
    cut_manager.setFamilyEnabled(CutFamily::ImpliedBound, cut_family_config_.implied_bound);
    cut_manager.setFamilyEnabled(CutFamily::Clique, cut_family_config_.clique);
    cut_manager.setFamilyEnabled(CutFamily::ZeroHalf, cut_family_config_.zero_half);
    cut_manager.setFamilyEnabled(CutFamily::Mixing, cut_family_config_.mixing);
    cut_manager.setFamilyEnabled(CutFamily::Cmir, cut_family_config_.cmir);
    cut_manager.setFamilyEnabled(CutFamily::StrongCg, cut_family_config_.strong_cg);
    cut_manager.setFamilyEnabled(CutFamily::LiftedCover, cut_family_config_.lifted_cover);
    cut_manager.setFamilyEnabled(CutFamily::ModK, cut_family_config_.mod_k);
    cut_manager.setFamilyEnabled(CutFamily::IntersectionCut, cut_family_config_.intersection_cut);
    cut_manager.setFamilyEnabled(CutFamily::MultiRow, cut_family_config_.multi_row);
    cut_manager.setFamilyEnabled(CutFamily::FlowCover, cut_family_config_.flow_cover);
    cut_manager.setFamilyEnabled(CutFamily::Aggregate, cut_family_config_.aggregate);
    cut_manager.setFamilyEnabled(CutFamily::Path, cut_family_config_.path);
    cut_manager.setFamilyEnabled(CutFamily::Tableau, cut_family_config_.tableau);

    auto userFamilyEnabled = [&](CutFamily family) -> bool {
        switch (family) {
            case CutFamily::Gomory:
                return cut_family_config_.gomory;
            case CutFamily::Mir:
                return cut_family_config_.mir;
            case CutFamily::Cover:
                return cut_family_config_.cover;
            case CutFamily::ImpliedBound:
                return cut_family_config_.implied_bound;
            case CutFamily::Clique:
                return cut_family_config_.clique;
            case CutFamily::ZeroHalf:
                return cut_family_config_.zero_half;
            case CutFamily::Mixing:
                return cut_family_config_.mixing;
            case CutFamily::Cmir:
                return cut_family_config_.cmir;
            case CutFamily::StrongCg:
                return cut_family_config_.strong_cg;
            case CutFamily::LiftedCover:
                return cut_family_config_.lifted_cover;
            case CutFamily::ModK:
                return cut_family_config_.mod_k;
            case CutFamily::IntersectionCut:
                return cut_family_config_.intersection_cut;
            case CutFamily::MultiRow:
                return cut_family_config_.multi_row;
            case CutFamily::FlowCover:
                return cut_family_config_.flow_cover;
            case CutFamily::Aggregate:
                return cut_family_config_.aggregate;
            case CutFamily::Path:
                return cut_family_config_.path;
            case CutFamily::Tableau:
                return cut_family_config_.tableau;
            case CutFamily::Unknown:
            case CutFamily::Count:
            default:
                return false;
        }
    };

    Int total_cuts = 0;
    Int rounds_done = 0;
    Real start_obj = lp.getObjective();
    const Index initial_rows = lp.numRows();
    const auto initial_basis = lp.getBasis();
    const bool remove_slack_cuts = rootCutRemovalActive();
    RootCutRows cut_rows(initial_rows);
    std::vector<RootCutBound> retained_bound_undo;
    std::vector<RootCutBound> proposed_bounds;
    std::optional<CliqueTable> initial_cliques;
    const auto initial_clique_stats = clique_stats_;
    const bool inactive_propagation = root_inactive_cut_propagation_enabled_;
    const bool propagate_base_rows = root_cut_propagation_enabled_ || root_cut_inference_enabled_;
    Index next_inactive_cut = 0;
    auto setRootBounds = [&](const RootCutBound& bound) {
        problem_.col_lower[bound.col] = bound.lower;
        problem_.col_upper[bound.col] = bound.upper;
        certificate_problem->col_lower[bound.col] = bound.lower;
        certificate_problem->col_upper[bound.col] = bound.upper;
    };
    auto backOutRound = [&](Index keep_rows, std::span<const BasisStatus> basis,
                            std::span<const RootCutBound> staged_bounds) {
        const auto restored =
            backOutRootCutRound(lp, keep_rows, basis, certificate_problem, staged_bounds);
        total_lp_iters += restored.iterations;
        total_work += restored.work_units;
        return restored.status;
    };
    Int stagnation_rounds = 0;
    double cut_node_work = row_bound_work;
    Int propagation_visits_left = root_cut_propagation_row_budget_;
    const bool limit_propagation_visits = propagation_visits_left > 0;
    auto recordPropagationWork = [&](Int visits, const DomainPropagationWork& work,
                                     std::uint64_t cutoff_nonrow_work) {
        auto& stats = cut_stats_.root_cut_inference;
        stats.rows.visits += work.rows.visits;
        stats.cliques.visits += work.cliques.visits;
        stats.implications.visits += work.implications.visits;
        stats.inactive_cuts.visits += work.inactive_cuts.visits;
        cut_stats_.root_cut_propagation_row_visits +=
            static_cast<std::uint64_t>(visits) - work.cliques.visits - work.implications.visits -
            work.inactive_cuts.visits - cutoff_nonrow_work;
        if (!limit_propagation_visits || visits == 0) {
            return false;
        }
        propagation_visits_left -= visits;
        const bool exhausted = propagation_visits_left == 0;
        cut_stats_.root_cut_propagation_budget_exhaustions += exhausted;
        return exhausted;
    };
    std::optional<RootCutoffFeedback> cutoff_feedback;
    if (certificate_problem != nullptr && std::isfinite(cutoff)) {
        cutoff_feedback.emplace(problem_, cutoff);
    }
    const bool scheduled_root = propagation_scheduler_enabled_ &&
                                (propagate_base_rows || inactive_propagation || cutoff_feedback);
    PropagationScheduler schedule_history;
    std::span<const Real> guide;
    bool cutoff_changed = false;

    const Int round_limit =
        max_cut_rounds_ > 0 && root_limits.rounds > 0 ? root_limits.rounds : max_cut_rounds_;
    // Whether the loop has used its share of the time limit: by the clock, or
    // in the deterministic mode by its LP and separation work, as a clock
    // would end the loop at a different round each run (#808).
    const auto cut_loop_start = Deadline::Clock::now();
    const bool share_by_clock = parallel_mode_ == ParallelMode::Opportunistic;
    const auto cutLoopWork = [&] {
        return cut_node_work + static_cast<double>(total_family_stats.work()) * 1e-6;
    };
    const auto timeShareUsed = [&] {
        if (root_limits.time_share <= 0.0 || root_cut_work_limit_ < kInf) {
            return false;
        }
        if (share_by_clock) {
            return std::chrono::duration<double>(Deadline::Clock::now() - cut_loop_start).count() >=
                   root_limits.time_share * time_limit_;
        }
        return cutLoopWork() >= root_limits.time_share * cut_share_seconds_ * kWorkUnitsPerSecond;
    };
    // Should the LP before a failed solve not re-solve either, go back to the LP
    // the cuts started from, whose point the caller still has.
    const auto backOutToStart = [&] {
        if (total_cuts == 0 && retained_bound_undo.empty()) {
            return;
        }
        for (auto it = retained_bound_undo.rbegin(); it != retained_bound_undo.rend(); ++it) {
            lp.setColBounds(it->col, it->lower, it->upper);
            setRootBounds(*it);
        }
        cut_stats_.root_cut_bound_tightenings_backed_out +=
            static_cast<Int>(retained_bound_undo.size());
        retained_bound_undo.clear();
        if (initial_cliques) {
            clique_table_ = std::move(*initial_cliques);
            clique_stats_ = initial_clique_stats;
        }
        cut_stats_.root_cut_inference.rows.tightenings = 0;
        cut_stats_.root_cut_inference.cliques.tightenings = 0;
        cut_stats_.root_cut_inference.implications.tightenings = 0;
        cut_stats_.root_cut_inference.inactive_cuts.tightenings = 0;
        backOutRound(initial_rows, initial_basis, {});
        cut_rows.clear();
        total_cuts = 0;
        rounds_done = 0;
        for (auto& family : total_family_stats.families) {
            family.installed = 0;
        }
    };
    for (Int round = 0; round < round_limit; ++round) {
        const auto policy = cut_manager.beginRound(round, true, 0, cut_node_work, total_work);
        if (!policy.run) {
            break;
        }
        // The deadline ends the loop before a round's separation (#336).
        if (timeLeft() <= 0.0) {
            if (verbose_) {
                log_.log("  cut-round %d: time limit reached, cut loop stopped\n", round + 1);
            }
            break;
        }
        if (lpIterationsLeft(total_lp_iters) <= 0.0) {
            if (verbose_) {
                log_.log("  cut-round %d: LP iteration limit reached, cut loop stopped\n",
                         round + 1);
            }
            break;
        }
        if (round > 0 && timeShareUsed()) {
            if (verbose_) {
                log_.log("  cut-round %d: root cut time share %g used, cut loop stopped\n",
                         round + 1, root_limits.time_share);
            }
            break;
        }
        if (round > 0 && cutLoopWork() >= root_cut_work_limit_) {
            if (verbose_) {
                log_.log("  cut-round %d: root cut work limit %g reached, cut loop stopped\n",
                         round + 1, root_cut_work_limit_);
            }
            break;
        }
        takeGpuPoint();

        // A family runs this round only when both the adaptive policy and the
        // user configuration allow it. Set every flag so its default never
        // overrides the round's decision.
        auto familyEnabledThisRound = [&](CutFamily family) {
            return policy.family_enabled[static_cast<std::size_t>(family)] &&
                   userFamilyEnabled(family);
        };
        CutFamilyConfig round_config{};
        round_config.gomory = familyEnabledThisRound(CutFamily::Gomory);
        round_config.mir = familyEnabledThisRound(CutFamily::Mir);
        round_config.cover = familyEnabledThisRound(CutFamily::Cover);
        round_config.implied_bound = familyEnabledThisRound(CutFamily::ImpliedBound);
        round_config.clique = familyEnabledThisRound(CutFamily::Clique);
        round_config.zero_half = familyEnabledThisRound(CutFamily::ZeroHalf);
        round_config.mixing = familyEnabledThisRound(CutFamily::Mixing);
        round_config.cmir = familyEnabledThisRound(CutFamily::Cmir);
        round_config.cmir_delta_search = cut_family_config_.cmir_delta_search;
        round_config.implied_bound_probing = cut_family_config_.implied_bound_probing;
        round_config.clique_search = cut_family_config_.clique_search;
        round_config.strong_cg = familyEnabledThisRound(CutFamily::StrongCg);
        round_config.lifted_cover = familyEnabledThisRound(CutFamily::LiftedCover);
        round_config.mod_k = familyEnabledThisRound(CutFamily::ModK);
        round_config.mod_k_aggregation = cut_family_config_.mod_k_aggregation;
        round_config.cut_generation_covers = cut_family_config_.cut_generation_covers;
        round_config.intersection_cut = familyEnabledThisRound(CutFamily::IntersectionCut);
        round_config.multi_row = familyEnabledThisRound(CutFamily::MultiRow);
        round_config.flow_cover = familyEnabledThisRound(CutFamily::FlowCover);
        round_config.aggregate = familyEnabledThisRound(CutFamily::Aggregate);
        round_config.path = familyEnabledThisRound(CutFamily::Path);
        round_config.tableau = familyEnabledThisRound(CutFamily::Tableau);
        separators.setConfig(round_config);
        separators.setMaxCutsPerFamily(
            orthogonal_selection ? kPoolSoftLimit : std::max<Int>(1, policy.max_cuts_per_round));

        auto primals = lp.getPrimalValues();
        offerLpPoint(primals);

        if (isFeasibleMip(primals)) {
            break;
        }

        Real prev_obj = lp.getObjective();

        CutSeparationStats round_family_stats;
        // Every row of the root LP holds in the whole tree: the model's own
        // rows, plus the global cuts the rounds above added. Families that
        // substitute a nonbasic row logical (Gomory) need that to know their
        // cut is global rather than node-local.
        separators.setGlobalRowCount(lp.numRows());
        separators.setLpIterations(total_lp_iters);
        Int new_cuts = separators.separate(lp, problem_, primals, pool, round_family_stats, guide);

        // Fold the separation counters in before the early exits below, so the
        // reported per-family stats cover every round that actually separated,
        // including a final round that produced nothing.
        for (std::size_t fi = 0; fi < total_family_stats.families.size(); ++fi) {
            auto& dst = total_family_stats.families[fi];
            const auto& src = round_family_stats.families[fi];
            addSaturated(dst.attempted, src.attempted);
            addSaturated(dst.generated, src.generated);
            dst.accepted += src.accepted;
            dst.efficacy_sum += src.efficacy_sum;
            dst.time_seconds += src.time_seconds;
            dst.work += src.work;
            dst.strengthened += src.strengthened;
            dst.strengthened_coefs += src.strengthened_coefs;
            dst.strengthen_efficacy_gain += src.strengthen_efficacy_gain;
        }

        if (new_cuts == 0 && !root_cut_recheck_ && !orthogonal_selection && !inactive_propagation &&
            !cutoff_changed) {
            break;
        }
        // Past the deadline the round's cuts are not added: the re-solve
        // would get no time and be backed out (#336).
        if (timeLeft() <= 0.0) {
            if (verbose_) {
                log_.log("  cut-round %d: time limit reached after separation\n", round + 1);
            }
            break;
        }

        std::vector<Index> selected_indices;
        if (orthogonal_selection) {
            const std::uint64_t scan_before = pool.scanWork();
            selected_indices =
                pool.selectNearOrthogonal(primals, problem_.col_lower, problem_.col_upper);
            const double scan_work = static_cast<double>(pool.scanWork() - scan_before) * 1e-6;
            total_work += scan_work;
            cut_node_work += scan_work;
        } else if (root_cut_recheck_ || new_cuts > 0) {
            selected_indices =
                scheduled_root && !root_cut_recheck_
                    ? selectUninstalledRootCuts(pool, policy)
                    : selectRootCuts(pool, policy, primals, root_cut_recheck_, guide);
        }
        const auto inactive_cuts =
            inactive_propagation && certificate_problem != nullptr
                ? pool.inactiveGlobalCuts(std::min(policy.max_cuts_per_round,
                                                   std::max(1, certificate_problem->num_rows / 4)),
                                          selected_indices, &next_inactive_cut)
                : std::vector<const Cut*>{};
        if (selected_indices.empty() && inactive_cuts.empty() && !cutoff_changed) {
            break;
        }
        const bool propagate_root_cuts = propagate_base_rows || !inactive_cuts.empty();

        std::vector<Index> starts;
        std::vector<Index> col_indices;
        std::vector<Real> values;
        std::vector<Real> lower;
        std::vector<Real> upper;
        std::vector<const Cut*> selected_cuts;
        std::array<Int, static_cast<std::size_t>(CutFamily::Count)> selected_by_family{};
        const auto selected_total = static_cast<Int>(selected_indices.size());

        for (Index idx : selected_indices) {
            const auto& cut = pool[idx];

            starts.push_back(static_cast<Index>(col_indices.size()));
            for (Index k = 0; k < static_cast<Index>(cut.indices.size()); ++k) {
                col_indices.push_back(cut.indices[k]);
                values.push_back(cut.values[k]);
            }
            lower.push_back(cut.lower);
            upper.push_back(cut.upper);
            selected_cuts.push_back(&cut);
            ++selected_by_family[static_cast<std::size_t>(cut.family)];
        }

        // Stage new clique entries alongside the cut rows. Merging can
        // subsume older cliques, so defer it until the round succeeds.
        const Index pre_round_cliques = clique_table_.numCliques();
        // Charged as the build is: only over the unlimited size.
        std::int64_t charged_reads = clique_table_.numReads();
        const auto chargeCliqueReads = [&] {
            if (conflict_graph_.numBinaries() > ConflictGraph::kUnlimitedBinaries) {
                total_work += static_cast<double>(clique_table_.numReads() - charged_reads) * 1e-6;
            }
            charged_reads = clique_table_.numReads();
        };
        if (isCliqueTableEnabled()) {
            for (const Cut* cut : selected_cuts) {
                clique_table_.extractFromCut(*cut, problem_, conflict_graph_,
                                             clique_table_probing_);
            }
            chargeCliqueReads();
        }
        const Index new_cliques = clique_table_.numCliques() - pre_round_cliques;

        Index cuts_this_round = static_cast<Index>(lower.size());

        if (certificate_problem != nullptr) {
            for (Index r = 0; r < cuts_this_round; ++r) {
                const Index start = starts[r];
                const Index end = (r + 1 < cuts_this_round)
                                      ? starts[r + 1]
                                      : static_cast<Index>(col_indices.size());
                const auto idx_span = std::span<const Index>(col_indices.data() + start,
                                                             static_cast<std::size_t>(end - start));
                const auto val_span = std::span<const Real>(values.data() + start,
                                                            static_cast<std::size_t>(end - start));
                appendCertificateRow(*certificate_problem, idx_span, val_span, lower[r], upper[r]);
                // A mirror used only for tree conflict learning must leave
                // the root cut budget and its stopping decisions unchanged.
                if (exact_refinement_mode_ != ExactRefinementMode::Off || propagate_base_rows ||
                    inactive_propagation || cutoff_feedback) {
                    const double mirror_work = static_cast<double>((end - start) + 1) * 1e-6;
                    total_work += mirror_work;
                    cut_node_work += mirror_work;
                }
            }
        }

        const auto pre_round_basis = lp.getBasis();
        if (cuts_this_round > 0) {
            lp.addRows(starts, col_indices, values, lower, upper);
        }

        proposed_bounds.clear();
        const Int row_limit = certificate_problem != nullptr ? certificate_problem->num_rows : 0;
        // A wide LP can cost more to scan than its row pass. Allow the two
        // scans and an initial row visit after reserving the usual base pass,
        // while still respecting the configured cumulative cap.
        const Int cutoff_reserve =
            scheduled_root && cutoff_feedback ? 2 * cutoffScanWork(lp.numCols()) + 1 : 0;
        const Int base_reserve = propagate_root_cuts ? row_limit - row_limit / 2 : 0;
        const Int round_limit = std::max(row_limit, base_reserve + cutoff_reserve);
        const Int visit_limit =
            limit_propagation_visits ? std::min(round_limit, propagation_visits_left) : round_limit;
        Int round_visits_left = visit_limit;
        DomainPropagationWork inference_work;
        if (propagate_root_cuts && certificate_problem != nullptr) {
            DomainPropagator propagator;
            propagator.load(*certificate_problem);
            // The mirror has exactly the rows in the LP. A full-pass visit
            // budget bounds the work even if rows keep waking one another.
            // Leave any propagation contradiction to the regular cut solve
            // and its back-out path.
            // Reserve part of the same cap for rows woken by cutoff deductions.
            Int global_limit = cutoff_feedback ? visit_limit - visit_limit / 2 : visit_limit;
            if (cutoff_reserve > 0) {
                global_limit = std::min(
                    {global_limit, base_reserve, std::max<Int>(1, visit_limit - cutoff_reserve)});
            }
            Int global_visits_left = global_limit;
            if (root_cut_inference_enabled_) {
                if (cliquePropagationActive()) {
                    propagator.setCliqueTable(&clique_table_);
                }
                if (implication_graph_.numImplications() > 0) {
                    propagator.setImplicationGraph(&implication_graph_);
                }
            }
            bool feasible;
            if (propagation_scheduler_enabled_) {
                const auto deadline = Deadline::after(timeLeft());
                feasible = propagator.propagateScheduled(global_visits_left, inference_work,
                                                         cut_stats_.root_propagation_schedule,
                                                         {.inactive = inactive_cuts,
                                                          .first_clique = pre_round_cliques,
                                                          .sweep_rows = propagate_base_rows,
                                                          .first_new_row = std::nullopt,
                                                          .deadline = &deadline,
                                                          .history = &schedule_history});
            } else if (root_cut_inference_enabled_ || !inactive_cuts.empty()) {
                feasible = propagator.propagateWithInactiveCuts(global_visits_left, inference_work,
                                                                inactive_cuts, pre_round_cliques,
                                                                propagate_base_rows);
            } else {
                feasible = propagator.propagateWithRowBudget(global_visits_left);
            }
            round_visits_left -= global_limit - global_visits_left;
            if (!feasible && !inactive_cuts.empty() && verbose_) {
                log_.log(
                    "  cut-round %d: root propagation found an empty domain, "
                    "discarding staged deductions\n",
                    round + 1);
            }
            if (feasible) {
                for (Index j = 0; j < problem_.num_cols; ++j) {
                    const Real lb = propagator.getLower(j);
                    const Real ub = propagator.getUpper(j);
                    if (lb <= ub && (lb > problem_.col_lower[j] || ub < problem_.col_upper[j])) {
                        proposed_bounds.push_back({j, lb, ub});
                        lp.setColBounds(j, lb, ub);
                    }
                }
            }
        }
        const bool staged_lp_change = cuts_this_round > 0 || !proposed_bounds.empty();
        if (!staged_lp_change && !cutoff_changed) {
            recordPropagationWork(visit_limit - round_visits_left, inference_work, 0);
            // With no LP change, stop at this bounded window.
            break;
        }

        // A re-solve the deadline stops is backed out below like any other
        // that ends without an optimum. The back-out's own re-solve runs
        // without a limit on purpose: it restores the previous LP's optimal
        // basis (zero iterations unless the warm check falls back cold), and
        // the caller reads the root point from it, which must be optimal
        // (#240). Correctness over the limit, in that rare cold case.
        LpResult result{Status::Optimal, lp.getObjective(), 0};
        if (staged_lp_change) {
            setLpTimeLimit(lp, timeLeft());
            result = lp.solve();
            cut_stats_.root_solves_perturbed += lp.getDegeneracyStats().cost_perturbed;
            cut_stats_.root_solves_stall_perturbed +=
                lp.getDegeneracyStats().stall_cost_perturbations > 0;
            setLpTimeLimit(lp, -1.0);
        }
        cutoff_changed = false;
        total_lp_iters += result.iterations;
        total_work += result.work_units;
        cut_node_work += result.work_units;
        guide = {};
        DomainPropagationWork cutoff_work;
        if (result.status == Status::Optimal && cutoff_feedback) {
            const double work_left = std::min({cut_per_round_work_budget_ - result.work_units,
                                               cut_per_node_work_budget_ - cut_node_work,
                                               cut_global_work_budget_ - total_work});
            const auto deadline = Deadline::after(timeLeft());
            const RootCutoffInference scope{
                .first_new_row = lp.numRows() - cuts_this_round,
                .cliques = root_cut_inference_enabled_ && cliquePropagationActive() ? &clique_table_
                                                                                    : nullptr,
                .implications =
                    root_cut_inference_enabled_ && implication_graph_.numImplications() > 0
                        ? &implication_graph_
                        : nullptr};
            const auto feedback =
                scheduled_root
                    ? cutoff_feedback->updateScheduled(*certificate_problem, lp, round_visits_left,
                                                       cutoff_work, schedule_history, deadline,
                                                       cut_stats_, work_left, scope)
                    : cutoff_feedback->update(*certificate_problem, lp, round_visits_left, deadline,
                                              cut_stats_, work_left);
            total_lp_iters += feedback.iterations;
            total_work += feedback.work_units;
            cut_node_work += feedback.work_units;
            result.work_units += feedback.work_units;
            result.status = feedback.status;
            guide = cutoff_feedback->primals();
        }
        auto& inference = cut_stats_.root_cut_inference;
        const bool propagation_budget_exhausted =
            recordPropagationWork(visit_limit - round_visits_left, inference_work,
                                  cutoff_work.objective.visits + cutoff_work.reduced_cost.visits +
                                      cutoff_work.cliques.visits + cutoff_work.implications.visits);

        if (result.status != Status::Optimal) {
            clique_table_.truncate(pre_round_cliques);
            // Back the round out. Left in, its rows keep the LP in a state
            // with no optimal point, and the caller reads the root solution
            // from it (#240: root rounding took a column far outside its
            // bounds). The cuts are valid, so a failed solve is numerical,
            // not a proof of infeasibility; the LP of the previous round is
            // the safe one to continue from.
            cut_stats_.root_cut_bound_tightenings_backed_out +=
                static_cast<Int>(proposed_bounds.size());
            const Status restored =
                backOutRound(lp.numRows() - cuts_this_round, pre_round_basis, proposed_bounds);
            if (restored != Status::Optimal) {
                backOutToStart();
            }
            ++cut_stats_.root_rounds_backed_out;
            if (verbose_) {
                log_.log("  cut-round %d: LP status %d after adding cuts, round backed out\n",
                         round + 1, static_cast<int>(result.status));
            }
            break;
        }

        if (new_cliques > 0) {
            if (!initial_cliques) {
                initial_cliques = clique_table_;
                initial_cliques->truncate(pre_round_cliques);
            }
            clique_table_.mergeAndSubsume(pre_round_cliques);
            chargeCliqueReads();
            clique_stats_.cliques_from_cuts += new_cliques;
            clique_stats_.num_cliques = clique_table_.numCliques();
            clique_stats_.num_literals = clique_table_.numLiterals();
            clique_stats_.truncated = clique_table_.truncated();
        }
        for (const auto& bound : proposed_bounds) {
            const Index j = bound.col;
            retained_bound_undo.push_back({j, problem_.col_lower[j], problem_.col_upper[j]});
            setRootBounds(bound);
        }
        if (!proposed_bounds.empty()) {
            inference.rows.tightenings += inference_work.rows.tightenings;
            inference.cliques.tightenings += inference_work.cliques.tightenings;
            inference.implications.tightenings += inference_work.implications.tightenings;
            inference.inactive_cuts.tightenings += inference_work.inactive_cuts.tightenings;
        }
        if (root_cut_recheck_ || orthogonal_selection || inactive_propagation || scheduled_root ||
            cut_family_config_.aggregate) {
            pool.markInstalled(selected_indices);
        }
        if (remove_slack_cuts) {
            cut_rows.append(pool, selected_indices);
        }
        total_cuts += cuts_this_round;
        rounds_done = round + 1;
        Real new_obj = result.objective;
        recordLurkingBounds(lp, new_obj);
        Real improvement = std::abs(new_obj - prev_obj);
        const Real orthogonality = averageOrthogonality(selected_cuts);

        // The separation counters were folded in earlier. This round's selected
        // rows now have a successful LP solve and count as installed.
        for (std::size_t fi = 0; fi < total_family_stats.families.size(); ++fi) {
            auto& src = round_family_stats.families[fi];
            total_family_stats.families[fi].installed += selected_by_family[fi];
            if (selected_total > 0 && selected_by_family[fi] > 0) {
                src.lp_delta += improvement * static_cast<Real>(selected_by_family[fi]) /
                                static_cast<Real>(selected_total);
            }
            total_family_stats.families[fi].lp_delta += src.lp_delta;
        }
        if (cuts_this_round > 0) {
            cut_manager.recordRound(round_family_stats, selected_by_family, improvement,
                                    orthogonality, result.work_units, true, 0, root_cut_recheck_);
        }

        const auto new_primals = lp.getPrimalValues();
        if (scheduled_root && !guide.empty()) {
            const Real candidate = heuristic_detail::computeObjective(problem_, guide);
            if (candidate < incumbent && isAcceptableIncumbent(guide)) {
                incumbent = candidate;
                best_solution.assign(guide.begin(), guide.end());
                solution_pool.submit({best_solution, incumbent}, "root_cutoff_feedback", 0);
                cutoff_feedback->strengthenCutoff(candidate);
                cutoff_changed = true;
            }
        }
        pool.ageAll(new_primals, 1e-4, guide);
        pool.purge(orthogonal_selection ? kPoolAgeLimit : 10,
                   inactive_propagation ? &next_inactive_cut : nullptr);
        if (remove_slack_cuts) {
            const auto aged = cut_rows.ageRows(lp, certificate_problem, pool, timeLeft());
            total_lp_iters += aged.iterations;
            total_work += aged.work_units;
            cut_node_work += aged.work_units;
        }

        if (verbose_) {
            log_.log(
                "  cut-round %d: selected=%d lp_delta=%.3e ortho=%.3f "
                "reopt_work=%.1f policy={%s}\n",
                round + 1, selected_total, improvement, orthogonality, result.work_units,
                cut_manager.summarizeState().c_str());
            if (propagate_root_cuts) {
                log_.log("  cut-round %d propagation: tightened=%d bound=%.10e\n", round + 1,
                         static_cast<Int>(proposed_bounds.size()), log_obj_sign_ * new_obj);
            }
        }

        if (propagation_budget_exhausted || result.work_units > cut_per_round_work_budget_) {
            break;
        }
        const bool retained_cutoff_bounds =
            !guide.empty() &&
            (cutoff_work.rows.tightenings > 0 || cutoff_work.objective.tightenings > 0 ||
             cutoff_work.reduced_cost.tightenings > 0 || cutoff_work.cliques.tightenings > 0 ||
             cutoff_work.implications.tightenings > 0);
        if (stall) {
            if (stall->record(new_primals, new_obj)) {
                cut_stats_.root_loop_stalled = true;
                if (verbose_) {
                    log_.log("  cut-round %d: stalled, cut loop stopped\n", round + 1);
                }
                break;
            }
        } else if (scheduled_root && (cuts_this_round > 0 || !proposed_bounds.empty() ||
                                      retained_cutoff_bounds || cutoff_changed)) {
            stagnation_rounds = 0;
        } else if (cuts_this_round > 0) {
            stagnation_rounds = improvement < kCutImprovementTol ? stagnation_rounds + 1 : 0;
            if (stagnation_rounds >= 2) {
                break;
            }
        }
        if (cut_node_work >= cut_per_node_work_budget_) {
            break;
        }
        if (total_work >= cut_global_work_budget_) {
            break;
        }
    }

    // The last root's cuts that this one's LP point violates go in now, in one
    // re-solve (#958). Before the loop they kept it from the stronger cuts of the
    // smaller model: it ended at a weaker bound on mik-250-20-75-4. They go
    // through the pool like a round's, so that the slack ones can leave.
    if (!restart_cuts.empty() && round_limit > 0 && timeLeft() > 0.0 &&
        lp.getStatus() == Status::Optimal) {
        const Index rows_before = lp.numRows();
        const auto basis_before = lp.getBasis();
        const Real obj_before = lp.getObjective();
        const auto primals = lp.getPrimalValues();
        const std::uint64_t scan_before = pool.scanWork();
        std::vector<Index> carried;
        std::vector<Index> starts;
        std::vector<Index> col_indices;
        std::vector<Real> values;
        std::vector<Real> lower;
        std::vector<Real> upper;
        for (const SparseRow& row : restart_cuts) {
            Cut cut{.indices = row.indices,
                    .values = row.values,
                    .lower = row.lower,
                    .upper = row.upper};
            const Real norm = std::sqrt(
                std::inner_product(cut.values.begin(), cut.values.end(), cut.values.begin(), 0.0));
            cut.efficacy = std::max(0.0, cutViolation(cut, primals)) / norm;
            if (!pool.addCut(std::move(cut))) {
                continue;
            }
            carried.push_back(pool.size() - 1);
            starts.push_back(static_cast<Index>(col_indices.size()));
            col_indices.insert(col_indices.end(), row.indices.begin(), row.indices.end());
            values.insert(values.end(), row.values.begin(), row.values.end());
            lower.push_back(row.lower);
            upper.push_back(row.upper);
            if (certificate_problem != nullptr) {
                appendCertificateRow(*certificate_problem, row.indices, row.values, row.lower,
                                     row.upper);
            }
        }
        total_work += static_cast<double>(pool.scanWork() - scan_before) * 1e-6;
        Status status = Status::Optimal;
        if (!carried.empty()) {
            lp.addRows(starts, col_indices, values, lower, upper);
            setLpTimeLimit(lp, timeLeft());
            const LpResult result = lp.solve();
            cut_stats_.root_solves_perturbed += lp.getDegeneracyStats().cost_perturbed;
            cut_stats_.root_solves_stall_perturbed +=
                lp.getDegeneracyStats().stall_cost_perturbations > 0;
            setLpTimeLimit(lp, -1.0);
            total_lp_iters += result.iterations;
            total_work += result.work_units;
            status = result.status;
        }
        if (status != Status::Optimal) {
            // As for a round: the cuts are valid, so this is the LP's failure.
            if (backOutRound(rows_before, basis_before, {}) != Status::Optimal) {
                backOutToStart();
            }
            carried.clear();
            ++cut_stats_.root_rounds_backed_out;
        } else if (!carried.empty()) {
            pool.markInstalled(carried);
            if (remove_slack_cuts) {
                cut_rows.append(pool, carried);
            }
            total_cuts += static_cast<Int>(carried.size());
            recordLurkingBounds(lp, lp.getObjective());
        }
        root_restart_stats_.cuts_carried += static_cast<Int>(carried.size());
        if (verbose_) {
            log_.log("Root cuts carried over: %d of %d, obj %.10e -> %.10e%s\n",
                     static_cast<Int>(carried.size()), static_cast<Int>(restart_cuts.size()),
                     log_obj_sign_ * obj_before, log_obj_sign_ * lp.getObjective(),
                     status != Status::Optimal ? " (backed out)" : "");
        }
    }

    if (remove_slack_cuts && (cut_rows.size() > 0 || cut_rows.numRemoved() > 0)) {
        const Index before = cut_rows.size();
        if (lp.getStatus() == Status::Optimal) {
            const auto result = cut_rows.removeSlack(lp, certificate_problem, timeLeft());
            total_lp_iters += result.iterations;
            total_work += result.work_units;
        }
        slack_cuts = SlackCutPool(cut_rows.removedCuts());
        cut_stats_.root_cuts_removed = cut_rows.numRemoved();
        if (verbose_) {
            log_.log("Slack root cuts: %d removed, %d of them after the last round, %d rows left\n",
                     cut_rows.numRemoved(), before - cut_rows.size(), cut_rows.size());
        }
    }

    if (verbose_ && rounds_done > 0) {
        Real end_obj = lp.getObjective();
        log_.log("Cutting planes (%s): %d rounds, %d cuts, obj %.10e -> %.10e\n",
                 cutEffortName(cut_effort_mode_), rounds_done, total_cuts,
                 log_obj_sign_ * start_obj, log_obj_sign_ * end_obj);
        for (std::size_t fi = 0; fi < total_family_stats.families.size(); ++fi) {
            const auto family = static_cast<CutFamily>(fi);
            if (family == CutFamily::Unknown || family == CutFamily::Count) {
                continue;
            }
            const auto& s = total_family_stats.families[fi];
            if (s.attempted == 0 && s.generated == 0 && s.accepted == 0) {
                continue;
            }
            const Real avg_eff =
                (s.accepted > 0) ? s.efficacy_sum / static_cast<Real>(s.accepted) : 0.0;
            log_.log(
                "  cuts[%s]: attempted=%d generated=%d accepted=%d installed=%d "
                "avg_eff=%.3e lp_delta=%.3e work=%.2f time=%.3fs\n",
                cutFamilyName(family), s.attempted, s.generated, s.accepted, s.installed, avg_eff,
                s.lp_delta, static_cast<double>(s.work) * 1e-6, s.time_seconds);
            if (s.strengthened > 0) {
                log_.log("  strengthened[%s]: cuts=%d coefs=%d avg_eff_gain=%.3e\n",
                         cutFamilyName(family), s.strengthened, s.strengthened_coefs,
                         s.strengthen_efficacy_gain / static_cast<Real>(s.strengthened));
            }
        }
        for (std::size_t fi = 0; fi < cut_manager.kpis().size(); ++fi) {
            const auto family = static_cast<CutFamily>(fi);
            if (family == CutFamily::Unknown || family == CutFamily::Count) {
                continue;
            }
            const auto& kpi = cut_manager.kpis()[fi];
            if (kpi.attempted == 0) {
                continue;
            }
            log_.log(
                "  policy[%s]: enabled=%d roi=%.3e ortho=%.3f "
                "rejected=%d demotions=%d promotions=%d\n",
                cutFamilyName(family), kpi.enabled ? 1 : 0, kpi.roi_ema, kpi.orthogonality_ema,
                kpi.rejected, kpi.demotions, kpi.promotions);
        }
    }

    cut_stats_.root_rounds += rounds_done;
    cut_stats_.root_cuts_added += total_cuts;
    cut_stats_.root_cut_bound_tightenings += static_cast<Int>(retained_bound_undo.size());
    if (verbose_ && (propagate_base_rows || inactive_propagation || cutoff_feedback)) {
        log_.log(
            "Root cut propagation: tightenings=%d backed_out=%d row_visits=%llu "
            "budget_exhaustions=%d\n",
            cut_stats_.root_cut_bound_tightenings, cut_stats_.root_cut_bound_tightenings_backed_out,
            static_cast<unsigned long long>(cut_stats_.root_cut_propagation_row_visits),
            cut_stats_.root_cut_propagation_budget_exhaustions);
    }
    if (verbose_ && root_cut_inference_enabled_) {
        const auto& work = cut_stats_.root_cut_inference;
        log_.log(
            "Root cut inference (visits/tightenings): rows=%llu/%llu cliques=%llu/%llu "
            "implications=%llu/%llu\n",
            static_cast<unsigned long long>(work.rows.visits),
            static_cast<unsigned long long>(work.rows.tightenings),
            static_cast<unsigned long long>(work.cliques.visits),
            static_cast<unsigned long long>(work.cliques.tightenings),
            static_cast<unsigned long long>(work.implications.visits),
            static_cast<unsigned long long>(work.implications.tightenings));
    }
    if (verbose_ && inactive_propagation) {
        const auto& work = cut_stats_.root_cut_inference.inactive_cuts;
        log_.log("Root inactive cut propagation: visits=%llu tightenings=%llu\n",
                 static_cast<unsigned long long>(work.visits),
                 static_cast<unsigned long long>(work.tightenings));
    }
    if (verbose_ && cutoff_feedback) {
        log_.log(
            "Root cutoff feedback: objective=%d reduced_cost=%d rows=%d resolves=%d "
            "backed_out=%d\n",
            cut_stats_.root_cutoff_objective_tightenings,
            cut_stats_.root_cutoff_reduced_cost_tightenings, cut_stats_.root_cutoff_row_tightenings,
            cut_stats_.root_cutoff_feedbacks, cut_stats_.root_cutoff_resolves_backed_out);
    }
    root_cut_family_stats_ = total_family_stats;

    return total_cuts > 0 || !retained_bound_undo.empty();
}

}  // namespace mipx
