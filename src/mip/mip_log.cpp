// The log's lines, and the names in them.

#include "../presolve/set_rows.h"
#include "mip_solver_internal.h"
#include "mipx/symmetry_detection.h"
#include "mipx/work_units.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdio>

namespace mipx {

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

}  // namespace mipx
