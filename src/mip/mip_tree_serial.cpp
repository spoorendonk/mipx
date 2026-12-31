// The tree search on one thread.

#include "mip_solver_internal.h"
#include "mipx/heuristics.h"
#include "node_cuts.h"
#include "slack_cuts.h"
#include "sub_mip.h"
#include "subtree_history.h"
#include "tree_rows.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <functional>
#include <limits>
#include <optional>
#include <span>
#include <utility>
#include <vector>

namespace mipx {

namespace {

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

}  // namespace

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

void MipSolver::solveSerial(DualSimplexSolver& lp, NodeQueue& queue, Int& nodes_explored,
                            Int& total_lp_iters, double& total_work, SolutionPool& solution_pool,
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
}

}  // namespace mipx
