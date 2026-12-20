#pragma once

#include "mipx/core.h"
#include "mipx/dual_simplex.h"
#include "mipx/lp_problem.h"
#include "mipx/lp_solver.h"

#include <cstdint>
#include <deque>
#include <limits>
#include <optional>
#include <span>
#include <unordered_map>
#include <vector>

namespace mipx {

/// Options of a BasisStore (#639, #647).
struct BasisStoreOptions {
    /// Which stored basis of the family starts the next member.
    enum class Pick {
        Latest,   // the last one stored
        Nearest,  // the nearest in normalized L2 over (c, row sides, bounds)
    };

    /// K: the optimal bases kept per structure key, the oldest evicted first.
    Index capacity = 4;
    Pick pick = Pick::Latest;
    /// The guard caps a warm solve at max(guard_floor, ceil(share * E))
    /// iterations, share being guard_share, or guard_share *
    /// guard_proven_factor where that applies (below), and E the mean
    /// iterations of the family's cold solves; at the cap the start is dropped
    /// and the member solved cold. E counts the cold solves that ended Optimal.
    /// guard_share must be 0 or more (BasisStore's constructor throws
    /// otherwise). 0.1 from mipx-basis-store-bench's families of 13 LPs (#648):
    /// every member of 12 of them stayed within 1.28x cold, where 0.2 and 0.3
    /// broke the 1.3x ceiling (pilot, pilot87, d2q06c, nattai); held-out
    /// members took 0.26x (eps 0.01) and 0.61x (eps 0.1) cold in geometric
    /// mean, against 0.27x and 0.52x at 0.2. The cap counts iterations, not
    /// their cost: on momentum1 the capped warm iterations stall at about 50x a
    /// cold one's cost and a member takes up to 4x cold (#650). So the warm
    /// solve is also capped in work (DualSimplexSolver::setWorkLimit, #651) at
    /// max(guard_floor * W / E, ceil(share * W)), W the mean work of the same
    /// cold solves; whichever cap it reaches first drops the start. No work cap
    /// while those solves took no iterations or no work. A family whose warm
    /// solves' mean setup work (DualSimplexSolver::setupWork(), before the
    /// first iteration) is at least the work cap is solved cold without a warm
    /// attempt: the start would cost the cap before its first iteration.
    double guard_share = 0.1;
    Int guard_floor = 50;
    /// Multiplies guard_share for a family's first warm solve, for as long as
    /// its warm solves end within their cap, and again for one member after
    /// every guard_retry members in a row that did not (dropped, or solved
    /// cold for their setup work); with guard_retry 0 only a warm solve that
    /// ends within its cap brings it back. The small share bounds what a
    /// family loses whose starts do not help; the large one lets those through
    /// that need more (#866). On the same bench's 14 LPs of #651, #866 as a
    /// whole (this, the limit on substitutions and guard_presolve_growth) took
    /// members 8 to 12 to 0.35x (eps 0.01) and 0.77x (eps 0.1) cold in
    /// geometric mean, from 0.52x and 1.09x. A factor of 2 dropped two starts
    /// of fit2p that 2.5 lets through. The price is dearer drops, mostly of a
    /// family's first warm solve: the dearest of members 0 to 12 took 1.55x
    /// cold (pilot87), and 10 of the 364 (both eps) took more than #651's
    /// ceiling of 1.3x. It must be finite and 1 or more (BasisStore's
    /// constructor throws otherwise); 1 turns it off.
    double guard_proven_factor = 2.5;
    Index guard_retry = 8;
    /// A dropped start's member is solved cold on the LP it was presolved to
    /// for that start, unless that LP has more than this factor times the rows
    /// or the columns of the family's last one presolved without a start, for
    /// a member that ended Optimal: then, unless the time limit has passed, it
    /// is presolved again, without the start's limit on substitutions (#866).
    /// Without this a member of app1-2, whose LP had grown to 1.48x the
    /// columns, cost 2.18x cold; with it 1.29x at most. Presolving again after
    /// every drop loses more than it saves on the other LPs: members 5 to 7 of
    /// the 14 LPs then take 0.88 (eps 0.01) and 0.76 (eps 0.1) of the
    /// instructions before #866, against 0.70 and 0.70. 1.05 was chosen on
    /// members 0 to 7, between LPs that grow by 4% at most and the two that
    /// grow by 7% or more with a start dropped; members 8 to 12, run after
    /// that, took 0.67 and 0.70. Must be 1 or more (BasisStore's constructor
    /// throws otherwise); infinity never presolves again.
    double guard_presolve_growth = 1.05;
};

/// What BasisStore::solve() did, and its answer on the model as given.
struct BasisStoreResult {
    /// Status, and on Optimal the objective on the model as given (else the
    /// solver's on the LP it solved); iterations of every solve added up.
    LpResult result;
    /// The optimal point on the model as given (postsolved), else empty.
    std::vector<Real> primals;
    /// pointViolation() of `primals` on the model as given, 0 when it holds.
    Real violation = 0.0;

    bool key_matched = false;   // the store held a basis of this structure
    bool warm_started = false;  // a completed start was loaded with setBasis
    bool guard_fired = false;   // the warm solve hit the cap; solved cold
    bool presolved = false;     // solved on the presolved model
    /// The guard dropped the start, and the member was presolved again for its
    /// cold solve (guard_presolve_growth).
    bool presolved_again = false;
    // The postsolved point missed, or only the final primal tolerance refuted
    // the presolved model (#695).
    bool resolved_without_presolve = false;
    /// Of the picked basis: 0 for the latest stored, 1 for the one before...
    Index picked_age = -1;
    /// Normalized L2 distance of the picked basis's (c, sides, bounds).
    Real pick_distance = 0.0;
    Int warm_iterations = 0;  // spent in the warm solve, the guard's share
    Int cap = 0;              // the guard's cap on that solve
    /// The work count (DualSimplexSolver::solveWork()) of every solve added
    /// up, of the warm solve, and the guard's work cap on it (0: none).
    std::uint64_t work = 0;
    std::uint64_t warm_work = 0;
    std::uint64_t work_cap = 0;
    /// The guard fired on the work cap, with iterations left under `cap`.
    bool work_cap_fired = false;
    /// The warm solve's setup work (DualSimplexSolver::setupWork()).
    std::uint64_t warm_setup_work = 0;
    /// The key matched, but the family's mean warm setup work was at least
    /// the work cap: solved cold, no start loaded.
    bool warm_skipped = false;
    /// Basics the completion took from the mapped start, and gave back.
    Index start_basics_kept = 0;
    Index start_basics_dropped = 0;
};

/// An opt-in store of optimal bases for repeated solves of LPs of one
/// structure (#639): the same dimensions, sparsity pattern, and bound and
/// side types, with costs, sides and finite bounds that move. Nothing in the
/// library uses it unless asked.
///
/// solve() keys the model as given, before presolve (#646: presolve does not
/// reduce a family's members alike). The bases are stored in the model's own
/// column and row ids, each written from the reduced LP its member was solved
/// on (Presolver::colMapping(), rowMapping()). A column that presolve
/// substituted out is stored basic and its row nonbasic
/// (Presolver::substitutedCols()), any other removed variable with the status
/// its postsolved value suggests. A new member is presolved with
/// PresolveOptions::dualSimplex(), but substitutes out only columns that were
/// substituted out of the picked basis's member
/// (Presolver::setNoSubstitution()): with others gone the reduced LP cannot
/// hold the start (#866). So a member never substitutes out more columns than
/// its start's member did. Only a member solved without a start
/// (warm_skipped), or presolved again after its start was dropped
/// (presolved_again), is free of this limit, and its basis, once stored, can
/// start others. The picked basis is mapped onto the reduced LP by id,
/// completed (completeBasis()), loaded with setBasis and solved with
/// warm_verdict_as_cold (#645) under the guard. The answer is postsolved and
/// checked on the model as given, as the CLI checks it, and the basis of an
/// Optimal accepted there is stored. The LP relaxation is solved: integer
/// columns are taken as continuous; semi-continuous columns, SOS and
/// indicators make solve() throw std::invalid_argument. One time limit,
/// options.max_solve_seconds and options.deadline, holds every solve of a
/// call (the warm one, the guard's cold one, one without presolve), but not
/// presolve, which does not read it.
class BasisStore {
public:
    explicit BasisStore(BasisStoreOptions options = {});

    /// The structure key: dimensions, sense, and a hash of the sparsity
    /// pattern and of each column's and row's bound type (lower finite,
    /// upper finite, the two equal). A bound that becomes infinite or fixed
    /// changes the key.
    [[nodiscard]] static std::uint64_t structureKey(const LpProblem& lp);

    /// Solves `lp` with the dual simplex under `options` (its
    /// warm_verdict_as_cold is set on the warm solve) and at most
    /// `iteration_limit` iterations per solve, starting from a stored basis
    /// of its structure if there is one, and stores the optimal basis.
    BasisStoreResult solve(const LpProblem& lp, const DualSimplexOptions& options = {},
                           Int iteration_limit = std::numeric_limits<Int>::max());

    /// Bases stored under `key`.
    [[nodiscard]] Index size(std::uint64_t key) const;
    [[nodiscard]] Index numKeys() const { return static_cast<Index>(families_.size()); }
    void clear() { families_.clear(); }
    [[nodiscard]] const BasisStoreOptions& options() const { return options_; }

private:
    struct Entry {
        // One status per column, then per row, of the model.
        std::vector<BasisStatus> basis;
        // The columns presolve substituted out of the member.
        std::vector<Index> substituted;
        // c, row lower, row upper, col lower, col upper of the member.
        std::vector<Real> point;
    };
    struct Family {
        Index num_cols = 0;
        Index num_rows = 0;
        std::deque<Entry> entries;  // oldest first
        std::int64_t cold_iterations = 0;
        std::int64_t cold_solves = 0;
        std::uint64_t cold_work = 0;  // their work counts added up
        // The size of the last LP presolved without a start, for a member
        // that ended Optimal.
        Index free_rows = 0;
        Index free_cols = 0;
        // Warm solves run, and their setup work added up.
        std::int64_t warm_setups = 0;
        std::uint64_t warm_setup_work = 0;
        // Members in a row whose start the guard dropped or skipped.
        std::int64_t misses = 0;
    };

    /// The family's basis to start from, by options_.pick; sets the result's
    /// picked_age and pick_distance.
    const Entry& pick(const Family& family, std::span<const Real> point, const LpProblem& lp,
                      BasisStoreResult& out) const;
    /// `entry`, of a model of `num_cols` columns, on the reduced LP `work`, by
    /// original id, completed.
    static std::vector<BasisStatus> startFrom(const Entry& entry, Index num_cols,
                                              const LpProblem& work, std::span<const Index> col_map,
                                              std::span<const Index> row_map,
                                              BasisStoreResult& out);
    /// The share of the mean cold solve a warm solve of `family` may take:
    /// guard_share, times guard_proven_factor where that applies.
    [[nodiscard]] double guardShare(const Family& family) const;
    /// The guard's cap on a warm solve of `family`.
    [[nodiscard]] Int guardCap(const Family& family, Int iteration_limit) const;
    /// The guard's work cap on a warm solve of `family`, 0 for none.
    [[nodiscard]] std::uint64_t guardWorkCap(const Family& family) const;
    /// Whether the family's mean warm setup work reaches `work_cap` (> 0).
    [[nodiscard]] static bool setupReachesCap(const Family& family, std::uint64_t work_cap);
    void store(std::uint64_t key, Entry entry);

    BasisStoreOptions options_;
    std::unordered_map<std::uint64_t, Family> families_;
};

/// Completes `basis` (one status per column, then per row, of `lp`) into one
/// setBasis accepts: the Basic entries are the candidates, and the
/// rank-revealing LU (RankRevealingLU, as the crossover start uses it) keeps
/// a nonsingular subset of them; each one it rejects goes nonbasic at a
/// finite bound (lower, else upper, else free; Fixed when they are equal),
/// and each row it leaves without a pivot gets its logical basic. The result
/// has exactly lp.num_rows Basic entries. Every nonbasic status is also
/// moved to a bound `lp` has: AtLower without a finite lower bound goes to
/// the upper, or Free, and so on. Returns the candidates kept.
Index completeBasis(const LpProblem& lp, std::span<BasisStatus> basis);

}  // namespace mipx
