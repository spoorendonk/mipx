// The tree search on several threads.

#include "mip_solver_internal.h"
#include "mipx/cut_pool.h"
#include "mipx/work_units.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <cassert>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <functional>
#include <mutex>
#include <optional>
#include <span>
#include <thread>
#include <utility>
#include <vector>

#ifdef MIPX_HAS_TBB
#include <tbb/parallel_for.h>
#include <tbb/task_arena.h>
#include <tbb/task_group.h>
#endif

namespace mipx {

namespace {

#ifdef MIPX_HAS_TBB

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

}  // namespace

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
                              HeuristicRuntime& /*heuristic_runtime*/, SolutionPool& solution_pool,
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
    solveSerial(lp, queue, nodes_explored, total_lp_iters, total_work, solution_pool, incumbent,
                best_solution, root_bound, elapsed, {});
}
#endif

}  // namespace mipx
