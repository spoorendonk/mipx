// Conflicts: clauses, proofs, their pool and its snapshots.

#include "../heuristics/common.h"
#include "conflict_ray.h"
#include "conflict_watches.h"
#include "mip_solver_internal.h"
#include "mipx/bound_conflict.h"

#include <algorithm>
#include <bit>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <memory>
#include <mutex>
#include <optional>
#include <span>
#include <type_traits>
#include <utility>
#include <vector>

namespace mipx {

namespace {

constexpr Real kConflictActivityDecay = 0.995;

/// The work of one pass of an LP conflict proof per row, column and matrix
/// entry, in the dual simplex's work units, so that the share of the node LPs'
/// work it is held to is about the share of their time: within a factor of two
/// on swath3, markshare_4_0 and rocII-5-11, one thread.
constexpr double kLpProofWorkPerEntry = 1e-5;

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
    clause.used_late = false;
    clause.bound_scope.reset();
    clause.lbd = 0;
    return clause;
}

void MipSolver::recycleConflictClause(ConflictClause clause) {
    if (!clause.literals.empty()) {
        if (clause.bound_scope) {
            if (clause_watches_) {
                clause_watches_->remove(clause.watch_slot);
            }
        } else if (path_watches_) {
            path_watches_->remove(clause.watch_slot);
        }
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

    // In place, as most nodes drop few clauses or none of a pool that may be large.
    auto kept = conflict_pool_.begin();
    for (auto it = kept; it != conflict_pool_.end(); ++it) {
        if ((conflict_max_age_ >= 0 && it->age > conflict_max_age_) || it->literals.empty()) {
            recycleConflictClause(std::move(*it));
            ++conflict_stats_.purged;
            continue;
        }
        if (kept != it) {
            *kept = std::move(*it);
        }
        ++kept;
    }
    conflict_pool_.erase(kept, conflict_pool_.end());
}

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

bool MipSolver::learnBoundConflict(const std::vector<BranchDecision>& path,
                                   const DomainPropagator& dp, NodeScratch& scratch,
                                   bool learn_clause, DeferredConflicts* deferred,
                                   DeferredFixings* fixings) {
    const bool derive_cut = scratch.reconvergence_model != nullptr;
    if (!(learn_clause || derive_cut) || dp.boundReasons() == nullptr) {
        return false;
    }
    if (fixings != nullptr) {
        explainFixings(*fixings, deferred != nullptr ? deferred->stats : conflict_stats_);
    }
    const auto learned = analyzeBoundConflict(*dp.boundReasons(), derive_cut);
    if (!learned) {
        return false;
    }
    if (derive_cut) {
        auto& pool = scratch.reconvergence_pool;
        if (auto cut =
                checkedReconvergenceCut(learned->reconvergence, *scratch.reconvergence_model)) {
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
        publishBoundConflict(path, *learned, deferred);
    }
    return learn_clause;
}

void MipSolver::publishBoundConflict(const std::vector<BranchDecision>& path,
                                     const LearnedBoundConflict& learned,
                                     DeferredConflicts* deferred) {
    MipConflictStats& stats = deferred != nullptr ? deferred->stats : conflict_stats_;
    ConflictClause clause = acquireConflictClause(deferred);
    clause.literals.assign(learned.literals.begin(), learned.literals.end());
    clause.bound_scope = learned.scope;
    clause.lbd = learned.lbd;
    stats.bound_conflict_subsumed += static_cast<Int>(learned.removed_literals.size());
    ++stats.bound_conflicts_learned;
    stats.bound_conflict_literals += static_cast<std::int64_t>(clause.literals.size());
    auto path_literals = path;
    coalesceConflictPath(path_literals);
    stats.bound_conflict_path_literals += static_cast<std::int64_t>(path_literals.size());
    publishConflict(std::move(clause), ConflictSource::BoundInfeasible, deferred);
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
    replay.setImpliedIntegers(boundImpliedIntegers());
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
    const bool quiet = conflict_back_off_.quiet;
    if (!quiet) {
        clause.id = ++last_conflict_id_;
        ++conflict_stats_.learned;
        conflict_stats_.learned_literals += static_cast<std::int64_t>(clause.literals.size());
        conflict_stats_.lp_infeasible_conflicts += source == ConflictSource::LpInfeasible;
        conflict_stats_.bound_infeasible_conflicts += source == ConflictSource::BoundInfeasible;
    }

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

    if (quiet) {
        clause.literals.clear();  // it has no watches to remove
        recycleConflictClause(std::move(clause));
        return;
    }
    // An empty one is dropped before the next node reads the pool.
    if (!clause.literals.empty()) {
        // Moving the owning vector between pool entries preserves its buffer.
        static_assert(std::is_nothrow_move_constructible_v<ConflictClause>);
        static_assert(std::is_nothrow_move_assignable_v<ConflictClause>);
        if (clause.bound_scope) {
            if (clause_watches_) {
                clause.watch_slot = clause_watches_->add(clause.id, clause.literals);
            }
        } else if (path_watches_) {
            clause.watch_slot = path_watches_->add(clause.id, clause.literals, clause.tolerance());
        }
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
    assert(deferred == nullptr || !path_watches_);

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
    if (path_watches_) {
        const auto query = path_watches_->findTriggered(node_scratch.vars, entails);
        stats.watch_candidates += query.candidates;
        stats.watch_body_scans += query.body_scans;
        stats.watch_literal_checks += query.literal_checks;
        if (query.triggered) {
            match = std::ranges::lower_bound(pool, *query.triggered, {}, &ConflictClause::id);
            assert(match != pool.end() && match->id == *query.triggered);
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

void MipSolver::recordConflictTightening(const ClauseTightening& tightening, bool found,
                                         std::uint64_t& clause_bounds,
                                         DeferredConflicts* deferred) {
    // A unit inference keeps the clause useful in the pool.
    // Branch scores are updated on learning and cutoff.
    const ConflictClause& clause = readableConflictPool(deferred)[tightening.clause];
    const bool rapid = found && clause.rapid_learning;
    if (found) {
        MipConflictStats& stats = deferred != nullptr ? deferred->stats : conflict_stats_;
        ++stats.bound_conflict_tightenings;
        stats.ray_tightenings += clause.ray_shortened;
        clause_bounds += endpointFingerprint(tightening.bound);
    }
    if (deferred != nullptr) {
        deferred->rapid_tree_tightenings += rapid;
        deferred->tightenings.push_back(clause.id);
        return;
    }
    rapid_learning_stats_.tree_conflict_tightenings += rapid;
    freshenConflictClause(conflict_pool_[tightening.clause]);
    ++conflict_pool_[tightening.clause].hits;
}

void MipSolver::freshenConflictClause(ConflictClause& clause) {
    if (clause.age > kDefaultConflictMaxAge) {
        ++conflict_stats_.late_uses;
        conflict_stats_.late_used += !clause.used_late;
        clause.used_late = true;
    }
    clause.age = 0;
}

void MipSolver::refreshCutoffClause(ConflictClause& clause) {
    freshenConflictClause(clause);
    ++clause.hits;
    for (const auto& lit : clause.literals) {
        if (lit.variable >= 0 && lit.variable < static_cast<Index>(conflict_scores_.size())) {
            conflict_scores_[lit.variable] += 0.25;
        }
    }
}

bool MipSolver::propagateBoundConflicts(DualSimplexSolver& lp, Real cutoff,
                                        std::vector<Real>& lower, std::vector<Real>& upper,
                                        std::vector<Index>& touched, std::uint64_t& clause_bounds,
                                        DeferredConflicts* deferred,
                                        ClauseBoundTrail* clause_trail) {
    // A single scan at node entry. NodeRun::propagateNodeLoop() reads them in
    // turn with the rows.
    MipConflictStats& stats = deferred != nullptr ? deferred->stats : conflict_stats_;
    const auto& pool = readableConflictPool(deferred);
    auto* const literal_checks = countsConflictWork() ? &stats.bound_literal_checks : nullptr;
    for (std::size_t index = 0; index < pool.size(); ++index) {
        const ConflictClause& clause = pool[index];
        if (!clause.bound_scope) {
            continue;
        }
        const auto inference =
            evaluateBoundConflict(clause.literals, *clause.bound_scope, lower, upper,
                                  problem_.col_type, cutoff, literal_checks);
        if (!inference) {
            continue;
        }
        if (inference->tightening) {
            const auto [col, is_upper, value] = *inference->tightening;
            const Real lb = is_upper ? lower[col] : value;
            const Real ub = is_upper ? value : upper[col];
            if (lb <= ub) {
                recordConflictTightening({index, *inference->tightening}, /*found=*/true,
                                         clause_bounds, deferred);
                if (clause_trail != nullptr) {
                    clause_trail->record(*inference, is_upper ? upper[col] : lower[col]);
                }
                lower[col] = lb;
                upper[col] = ub;
                lp.setColBounds(col, lb, ub);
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

std::uint64_t MipSolver::conflictWork() const {
    return recordedReasonWork() + conflict_stats_.bound_literal_checks +
           (conflict_stats_.replays.row_visits + conflict_stats_.node_loops.row_visits) *
               meanRowLength();
}

void MipSolver::updateConflictBackOff() {
    // Settled with the window on swath3, gmu-35-40 and neos17 (#1174).
    constexpr std::int64_t kWindowGives = 20;
    constexpr Int kMaxInterval = 64;

    auto& state = conflict_back_off_;
    const std::uint64_t work = conflictWork();
    const auto gives = static_cast<std::int64_t>(conflict_stats_.pruned) +
                       static_cast<std::int64_t>(conflict_stats_.bound_conflict_tightenings);
    const bool useful = gives - state.gives_mark >= kWindowGives;
    if (useful || work - state.work_mark >= conflict_back_off_window_) {
        const Int interval = useful ? 1 : std::min(2 * state.interval, kMaxInterval);
        conflict_stats_.back_off_raised += interval > state.interval;
        if (interval < state.interval) {
            ++conflict_stats_.back_off_reset;
            state.until_learning = 0;
        }
        state.interval = interval;
        state.work_mark = work;
        state.gives_mark = gives;
    }
    state.quiet = state.until_learning > 0;
    state.until_learning = state.quiet ? state.until_learning - 1 : state.interval - 1;
    ++conflict_stats_.back_off_nodes;
    conflict_stats_.back_off_quiet += state.quiet;
}

void MipSolver::commitDeferredConflicts(DeferredConflicts& deferred) {
    // The serial node ages the pool on entry, before it reuses or learns; an
    // opportunistic buffer holds several nodes and ages it once per node.
    // A clause the buffer reused must survive that ageing, as it survives
    // the serial node's, so it is made fresh first and refreshed after.
    for (const auto* ids : {&deferred.tightenings, &deferred.cutoffs}) {
        for (const std::uint64_t id : *ids) {
            if (auto* clause = findConflictClause(id)) {
                freshenConflictClause(*clause);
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
            clause->age = 0;  // Its late use, if it was one, is counted above.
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
    s.replays += delta.replays;
    s.node_loops += delta.node_loops;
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
    s.bound_literal_checks += delta.bound_literal_checks;
    s.clause_pseudocost_updates += delta.clause_pseudocost_updates;
    // publishConflict and ageConflictPool count learned, its sources and
    // purged here; reconvergence cuts are serial-only and never deferred.
    assert(delta.learned == 0 && delta.learned_literals == 0 && delta.purged == 0 &&
           delta.late_uses == 0 && delta.late_used == 0 && delta.lp_infeasible_conflicts == 0 &&
           delta.bound_infeasible_conflicts == 0 && delta.reconvergence_cuts_added == 0);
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

}  // namespace mipx
