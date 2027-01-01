#pragma once

#include "mipx/conflict_graph.h"
#include "mipx/core.h"
#include "mipx/deadline.h"
#include "mipx/lp_problem.h"

#include <cmath>
#include <cstdint>
#include <limits>
#include <optional>
#include <span>
#include <string>
#include <unordered_map>
#include <utility>
#include <variant>
#include <vector>

namespace mipx {

struct TableReductions;
namespace presolve_detail {
class PresolveProof;
}

// ---- Postsolve operations ---------------------------------------------------

/// A variable was fixed to a value and removed.
struct PostsolveFixVariable {
    Index orig_col;
    Real value;
};

/// A singleton row was removed (variable bound was tightened instead).
struct PostsolveSingletonRow {
    Index orig_row;
};

/// A singleton column was substituted out.
struct PostsolveSingletonCol {
    Index orig_col;
    Index orig_row;  // The single constraint it appeared in.
    Real coeff;      // The coefficient a_{row,col}.
    Real obj_coeff;  // Original objective coefficient.
    Real row_lower;  // Original row bounds.
    Real row_upper;
    VarType var_type;  // Original variable type.
    Real col_lower;    // Original variable bounds.
    Real col_upper;
};

/// A forcing constraint removed variables.
struct PostsolveForcingRow {
    Index orig_row;
    struct FixedVar {
        Index orig_col;
        Real value;
    };
    std::vector<FixedVar> fixed_vars;
};

/// A dominated (redundant) row was removed.
struct PostsolveDominatedRow {
    Index orig_row;
};

/// Coefficient was tightened for an integer variable.
struct PostsolveCoeffTightening {
    Index orig_row;
    Index orig_col;
    Real old_coeff;
    Real new_coeff;
    Real old_rhs;  // The row_upper that was adjusted.
    Real new_rhs;
};

/// A doubleton equality row was used to substitute out a variable.
struct PostsolveDoubletonEquality {
    Index eliminated_col;
    Index kept_col;
    Real a_eliminated;
    Real a_kept;
    Real rhs;
    Real eliminated_lower;
    Real eliminated_upper;
    Index orig_row = -1;  ///< The equation, or -1 when no one row gave it.
    /// How far below rhs the row may be: where the eliminated column's bounds
    /// need it, postsolve leaves the row there.
    Real width = 0.0;
};

/// Two parallel columns of equal cost ratio, A_removed = scale * A_kept and
/// c_removed = scale * c_kept, were merged into the kept one: y = x_kept +
/// scale * x_removed, with y's bounds the sum of theirs (#308). Postsolve
/// splits y back within both columns' original bounds.
struct PostsolveParallelCol {
    Index kept_col;
    Index removed_col;
    Real scale;
    Real kept_lower;  ///< The kept column's bounds before the merge.
    Real kept_upper;
    Real removed_lower;
    Real removed_upper;
    /// Both columns are integer (#1203), the scale is a whole number and the
    /// kept column's range is at least |scale| - 1: a whole y then splits into
    /// whole values.
    bool integral = false;
};

/// An implied-free continuous column singleton was substituted out of its
/// row (#324): x_col = (rhs - sum a_k x_k) / coeff over the row's other
/// columns as they were then, rhs the row's equation side or the side the
/// column's cost pushes it to. The row and the column were removed; the
/// row's terms are kept for postsolve (and for a dual postsolve, #323).
struct PostsolveFreeColSubstitution {
    Index orig_col;
    Index orig_row;
    Real coeff;
    Real rhs;
    std::vector<Index> row_cols;
    std::vector<Real> row_coeffs;
    bool integral = false;  ///< x_col is an integer column (the aggregator's, #984).
    /// The largest |coefficient| x_col had in its other rows then, set where
    /// integral is: rounding x_col moves those rows too.
    Real other_coeff = 0.0;
};

/// A zero-cost continuous column singleton in a row with both sides finite
/// was that row's slack (#359, HiGHS's zero-cost singleton): the column was
/// removed and the row's sides widened to row_lower - max(a l, a u) and
/// row_upper - min(a l, a u) over the other columns. Postsolve picks x_col
/// in [col_lower, col_upper] that puts a x_col + (the row's other terms)
/// back in [row_lower, row_upper]; the row's terms are kept for that.
struct PostsolveZeroCostSingleton {
    Index orig_col;
    Index orig_row;
    Real coeff;
    Real row_lower;  ///< The row's sides before the column went.
    Real row_upper;
    Real new_row_lower;  ///< And after, over the other columns.
    Real new_row_upper;
    Real col_lower;
    Real col_upper;
    std::vector<Index> row_cols;
    std::vector<Real> row_coeffs;
};

/// A forcing column (#383, HiGHS's forcingColumn): a continuous column with
/// an infinite bound whose reduced cost is 0 in every dual, removed with all
/// its rows. Each row is one-sided in the direction the column can go
/// without limit, so the column can always be moved to satisfy it.
/// Postsolve starts the column at its other bound and moves it to the
/// nearest value that holds every row, (rhs - the row's other terms) /
/// coeff: up when its upper bound is infinite, down when its lower is.
struct PostsolveForcingCol {
    struct Row {
        Index orig_row;
        Real coeff;               ///< The column's coefficient in the row.
        Real rhs;                 ///< The side the column moves the row toward.
        std::vector<Index> cols;  ///< The row's other columns, then.
        std::vector<Real> coeffs;
    };
    Index orig_col;
    Real other_bound;
    bool at_infinite_upper;
    std::vector<Row> rows;
};

using PostsolveOp =
    std::variant<PostsolveFixVariable, PostsolveSingletonRow, PostsolveSingletonCol,
                 PostsolveForcingRow, PostsolveDominatedRow, PostsolveCoeffTightening,
                 PostsolveDoubletonEquality, PostsolveParallelCol, PostsolveFreeColSubstitution,
                 PostsolveZeroCostSingleton, PostsolveForcingCol>;

/// A row lower <= a'x <= upper, its columns ascending.
struct SparseRow {
    std::vector<Index> indices;
    std::vector<Real> values;
    Real lower = -kInf;
    Real upper = kInf;
};

// ---- PostsolveStack ---------------------------------------------------------

class PostsolveStack {
public:
    /// Push a postsolve operation.
    void push(PostsolveOp op);

    /// Drop the operations after the first `size`.
    void truncate(Index size);

    /// Clear all recorded operations.
    void clear();

    /// Given a solution to the presolved problem (indexed by presolved column),
    /// reconstruct the full solution (indexed by original column).
    /// `col_mapping` maps presolved col index -> original col index.
    std::vector<Real> postsolve(const std::vector<Real>& presolved_solution,
                                const std::vector<Index>& col_mapping, Index orig_num_cols) const;

    /// The other way: a point of the loaded problem in the reduced problem's
    /// columns (#896; see Presolver::mapForward).
    [[nodiscard]] std::vector<Real> mapForward(std::span<const Real> x,
                                               std::span<const Index> col_mapping) const;

    /// Rows over the loaded columns as rows over the reduced ones (#958; see
    /// Presolver::mapRowsForward). Past `deadline`, only the rows mapped so far.
    [[nodiscard]] std::vector<SparseRow> mapRowsForward(
        std::span<const SparseRow> rows, std::span<const Index> col_mapping, Index orig_num_cols,
        const LpProblem& reduced, std::uint64_t& work, const Deadline& deadline = {}) const;

    [[nodiscard]] Index size() const { return static_cast<Index>(ops_.size()); }
    [[nodiscard]] std::span<const PostsolveOp> ops() const { return ops_; }

private:
    std::vector<PostsolveOp> ops_;
};

// ---- Presolve statistics ----------------------------------------------------

struct PresolveStats {
    Index vars_removed = 0;
    Index rows_removed = 0;
    Index bounds_tightened = 0;
    Index coeffs_tightened = 0;
    Index fixed_var_changes = 0;
    Index singleton_row_changes = 0;
    Index singleton_col_changes = 0;
    Index forcing_row_changes = 0;
    Index dominated_row_changes = 0;
    Index coeff_tightening_changes = 0;
    /// Row changes by enable_integer_row_strengthening (#748): its
    /// Chvátal–Gomory rounding (also counted in
    /// integer_row_cg_strengthenings) and its coefficient strengthening each
    /// count one, so a row that both change counts two.
    Index integer_row_strengthening_changes = 0;
    Index integer_row_cg_strengthenings = 0;
    Index implied_equation_changes = 0;
    Index activity_bound_tightening_changes = 0;
    /// Bounds moved by Presolver::setObjectiveCutoff's cutoff (#896).
    Index objective_cutoff_changes = 0;
    Index dual_fixing_changes = 0;
    /// Of dual_fixing_changes, the columns without cost fixed at their upper
    /// bound (enable_zero_cost_dual_fixing).
    Index zero_cost_dual_fixing_changes = 0;
    /// Of dual_fixing_changes, the columns fixed by the cases
    /// enable_extended_dual_fixing adds (#366). Where both are on,
    /// zero_cost_dual_fixing_changes has the zero-cost case.
    Index extended_dual_fixing_changes = 0;
    /// Of dual_fixing_changes, the columns fixed by the single-equation
    /// extension enable_single_equation_dual_fixing adds (#367).
    Index single_equation_dual_fixing_changes = 0;
    /// Of dual_fixing_changes, the columns substituted out by a binary of
    /// their single lock row (enable_dual_fixing_substitution, #727).
    Index dual_fixing_substitution_changes = 0;
    /// The same by that rule's complement (enable_dual_fixing_complement,
    /// #873).
    Index dual_fixing_complement_changes = 0;
    Index empty_col_changes = 0;
    Index duplicate_row_changes = 0;
    Index parallel_row_changes = 0;
    /// Of parallel_row_changes, the rows removed by intersecting their sides
    /// into the other's (#728).
    Index parallel_row_intersections = 0;
    /// Columns substituted out (or fixed) by simple probing on a single
    /// equation (enable_equation_probing, #752, or
    /// enable_continuous_equation_probing); each such equation goes too.
    Index equation_probing_changes = 0;
    /// Bounds of integer columns tightened to the parity the all-integer
    /// equations give them (enable_parity_fixing, #871).
    Index parity_fixing_changes = 0;
    /// Equations that rule left out at its work or memory limit.
    Index parity_rows_skipped = 0;
    /// Calls of that rule whose back substitution stopped at its work limit,
    /// which may miss fixed columns too.
    Index parity_back_stops = 0;
    /// Columns fixed because another column dominates them
    /// (enable_pairwise_dominated_columns, #966).
    Index pairwise_dominated_col_changes = 0;
    /// That rule's calls, its work, and its calls that stopped at the work
    /// limit or the deadline.
    Index pairwise_dominated_col_calls = 0;
    std::int64_t pairwise_dominated_col_work = 0;
    Index pairwise_dominated_col_stops = 0;
    /// Parallel continuous columns fixed (dominated) or merged (#308).
    Index parallel_col_changes = 0;
    /// Integer columns merged into a parallel one
    /// (enable_parallel_integer_cols, #1203).
    Index parallel_integer_col_changes = 0;
    /// Implied-free column singletons substituted out with their row (#324).
    Index free_col_substitution_changes = 0;
    Index doubleton_eq_changes = 0;
    /// Entries a doubleton equation's substitution inserted into rows that
    /// did not hold the kept column (enable_doubleton_fill_in, #343).
    Index doubleton_fill_in = 0;
    /// Entries a doubleton equation's substitution cancelled exactly and
    /// erased (enable_doubleton_cancellation, #716).
    Index doubleton_cancellations = 0;
    /// Implied-free columns substituted out of an equation, with it, by the
    /// aggregator (enable_aggregator, #348), and the entries it inserted.
    Index aggregator_changes = 0;
    Index aggregator_fill_in = 0;
    /// Entries the aggregator's substitutions cancelled exactly and erased
    /// (enable_aggregator_cancellation, #716).
    Index aggregator_cancellations = 0;
    /// Aggregator passes that went on past aggregator_fill_refusals
    /// (enable_aggregator_long_pass, #1119), and those of them that were kept.
    Index aggregator_long_pass_trials = 0;
    Index aggregator_long_passes = 0;
    /// Rows that sparsify (enable_sparsify, #730) added an equation to, and
    /// the entries that removed net of its fill-in.
    Index sparsify_changes = 0;
    Index sparsify_nonzeros_removed = 0;
    /// Zero-cost column singletons removed as their ranged row's or
    /// equation's slack (enable_zero_cost_singletons, #359).
    Index zero_cost_singleton_changes = 0;
    /// Continuous singleton columns fixed at their preferred endpoint by
    /// MIP singleton stuffing (#450).
    Index mip_singleton_stuffing_changes = 0;
    /// Column bounds the enumeration presolve tightened (#715), and of them
    /// the columns it fixed.
    Index enumeration_changes = 0;
    Index enumeration_fixings = 0;
    /// Rows whose assignments it enumerated in full, over its calls.
    Index enumeration_rows = 0;
    /// Cliques it handed to its clique table, and the binary columns it
    /// substituted out as equal or complementary to another (#733).
    Index enumeration_cliques = 0;
    Index enumeration_substitutions = 0;
    /// Pure binary rows its first call rewrote as set packing or
    /// partitioning rows, and the columns that fixed (#734).
    Index enumeration_rows_normalised = 0;
    Index enumeration_normalise_fixings = 0;
    /// With clique merging (#741): set packing rows deleted as dominated by
    /// a merged clique, and nonzeros lifted into rows.
    Index enumeration_rows_deleted = 0;
    Index enumeration_lifted_nonzeros = 0;
    /// Row visits of its propagation, over its calls, which
    /// enumeration_work_limit bounds (#736).
    std::uint64_t enumeration_row_visits = 0;
    /// enable_probing (#726): its calls (#751), and over them its changes,
    /// binaries probed, failed probes, size-two cliques added, the columns
    /// fixed and the bounds tightened on columns left unfixed (as applied to
    /// the problem), the substitutions, deleted rows and lifted nonzeros of
    /// its clique table, and its implication substitutions (a non-binary
    /// column both probes of a binary fix, #750).
    Index probing_calls = 0;
    Index probing_changes = 0;
    Index probing_probed = 0;
    Index probing_failed = 0;
    Index probing_cliques = 0;
    Index probing_fixings = 0;
    Index probing_bounds = 0;
    Index probing_substitutions = 0;
    Index probing_rows_deleted = 0;
    Index probing_lifted_nonzeros = 0;
    /// Its counted work, which probing_work_limit bounds (#926; weighted as
    /// ProbingState::work in src/presolve/presolve_probing.h).
    std::int64_t probing_work = 0;
    Index probing_implied_substitutions = 0;
    /// Bounds of an LP's columns that presolve tightened and then put back
    /// to their original value, as the remaining rows still imply the
    /// tightened ones; bounds_tightened still counts them. The barrier pays
    /// a row for every column boxed by a bound it does not need (#279).
    Index implied_bounds_relaxed = 0;
    /// Presolve emptied a row whose excess over its side was past 1e-6 but
    /// within its row slack, and so returned the problem unreduced (#679,
    /// #681); or it dropped a singleton row or a doubleton equation that its
    /// column's crossed bounds miss by more than 1e-6 (#863); or it found the
    /// problem infeasible by a small miss that it could not prove (#942).
    /// Every other count is then zero.
    bool gave_up_emptied_row = false;
    Index rounds = 0;
    /// Rounds with a change that counts towards another round; under
    /// skip_bound_only_rounds, an LP's moved bounds do not (#844).
    Index rounds_with_changes = 0;
    Index rows_examined = 0;
    Index cols_examined = 0;
    /// Matrix entries the singleton-column pass read, summed over the
    /// rounds, with a row's active count taken from presolve's bookkeeping
    /// as one. A test holds it to about the matrix's entries per round
    /// (#414), so code there that walks a singleton's row adds what it
    /// reads here.
    int64_t singleton_col_entries_visited = 0;
    /// Wall time of presolve's setup (copying the problem, rounding integer
    /// bounds, counting row and column lengths) and its reduction loop;
    /// building the reduced problem after it is not included.
    Real time_seconds = 0.0;
    /// Wall time in each reduction, summed over the rounds, so a slow
    /// presolve can be traced to the pass that takes it (#287). What
    /// time_seconds holds beyond their sum is the setup and the loop's own
    /// bookkeeping.
    Real fixed_var_seconds = 0.0;
    Real singleton_row_seconds = 0.0;
    Real singleton_col_seconds = 0.0;
    Real doubleton_eq_seconds = 0.0;
    Real equation_probing_seconds = 0.0;
    Real parity_fixing_seconds = 0.0;
    Real pairwise_dominated_col_seconds = 0.0;
    Real forcing_row_seconds = 0.0;
    Real dominated_row_seconds = 0.0;
    Real duplicate_row_seconds = 0.0;
    Real parallel_row_seconds = 0.0;
    Real parallel_col_seconds = 0.0;
    Real parallel_integer_col_seconds = 0.0;
    Real free_col_substitution_seconds = 0.0;
    Real aggregator_seconds = 0.0;
    Real sparsify_seconds = 0.0;
    Real zero_cost_singleton_seconds = 0.0;
    Real mip_singleton_stuffing_seconds = 0.0;
    Real implied_equation_seconds = 0.0;
    Real activity_bound_tightening_seconds = 0.0;
    Real objective_cutoff_seconds = 0.0;
    Real dual_fixing_seconds = 0.0;
    Real empty_col_seconds = 0.0;
    Real coeff_tightening_seconds = 0.0;
    Real integer_row_strengthening_seconds = 0.0;
    Real enumeration_seconds = 0.0;
    Real probing_seconds = 0.0;
    Real implied_bounds_relaxed_seconds = 0.0;
    /// Finite implied row-dual bounds (lower and upper counted apart) the
    /// enable_dominated_columns derivation found (#375).
    Index implied_row_dual_bounds = 0;
    Real dual_bounds_seconds = 0.0;
    /// Columns the enable_dominated_columns pass fixed as dominated, strongly
    /// or weakly (#376).
    Index dominated_col_changes = 0;
    /// Of dominated_col_changes, the weakly dominated ones.
    Index weakly_dominated_col_changes = 0;
    /// Of weakly_dominated_col_changes, the forcing columns, removed with
    /// their rows rather than fixed (#383).
    Index forcing_col_changes = 0;
    Real dominated_col_seconds = 0.0;
    /// Equations the enable_dependent_equations pass dropped (#393).
    Index dependent_equation_changes = 0;
    /// Columns the factorization left without a pivot that were fictitious,
    /// so dropped nothing (HiGHS's "fictitious rows skipped").
    Index dependent_equation_fictitious = 0;
    /// 1 when the factorization ran out of time and nothing was dropped.
    Index dependent_equation_timeouts = 0;
    Real dependent_equation_seconds = 0.0;
    /// Two-entry inequalities the enable_dual_implied_equations pass made
    /// equations (#594), and those of them another rule then removed.
    Index dual_implied_equation_changes = 0;
    Index dual_implied_equations_eliminated = 0;
    Real dual_implied_equation_seconds = 0.0;
    /// Continuous columns fixed by a finite singleton replacement (#465).
    Index mip_singleton_exchange_changes = 0;
    Real mip_singleton_exchange_seconds = 0.0;
    /// Pairs of exact opposing upper rows replaced by one equation (#468).
    Index mip_opposing_row_changes = 0;
    Real mip_opposing_row_seconds = 0.0;
};

/// One reduction's change count and time in PresolveStats.
struct PresolveRuleStat {
    const char* name;
    Index PresolveStats::* changes;
    Real PresolveStats::* seconds;
};

/// Every reduction's counters, in the order presolve runs them: the one list
/// the CLI, the MIP solver's log and the presolve bench name them from, so a
/// new reduction is printed everywhere once it is added here.
std::span<const PresolveRuleStat> presolveRuleStats();

/// "name=changes" for each reduction that changed something, in
/// presolveRuleStats() order, space-separated; "none" when none did.
std::string formatPresolveRuleChanges(const PresolveStats& stats);

struct PresolveOptions {
    bool enable_forcing_rows = true;
    bool enable_dual_fixing = true;
    bool enable_coefficient_tightening = false;
    bool enable_doubleton_aggregation = true;
    /// Let a doubleton equation's substitution x_e = (r - a_k x_k) / a_e
    /// insert x_k into x_e's rows that do not hold it, instead of refusing
    /// the candidate (#343). Off by default: #686 loses an infeasibility with
    /// it on. No cap on the entries added: one substitution never grows the
    /// active matrix (the working matrix's pool of entries does grow; see
    /// aggregateDoubletonEqualities). Nor on their size: an inserted entry
    /// is -a_row_e times the ratio a_k / a_e, however large, as a changed
    /// one already was without fill-in.
    bool enable_doubleton_fill_in = false;
    bool enable_parallel_rows = true;
    /// Fix dominated and merge equal-cost parallel continuous columns (#308).
    /// Off by default, for a MIP too (#978): on three copies each of the 17
    /// MIPLIB models that this rule or the zero-cost singletons reduce most,
    /// 60 s, it solved 28 of 51 runs against 29, in 1.04 times the time, at
    /// about the same gap. Not measured on LPs.
    bool enable_parallel_cols = false;
    /// Substitute implied-free continuous column singletons out of their row,
    /// removing both (#324). Off by default (#609): newly wrong verdicts on the
    /// random sweeps, and the CPU barrier ends in an error on scfxm2 and
    /// greenbea.
    bool enable_free_col_substitution = false;
    /// The aggregator (#348), after HiGHS's: substitute an implied-free
    /// continuous column out of an equation into every other row it is in,
    /// filling in, and remove both. Runs once the other passes reach a
    /// fixpoint (see enable_size_gate). Off here, as PDLP and the concurrent
    /// root were not measured with it. On for the dual simplex, in
    /// dualSimplex() (#846), for the barrier, in barrier() (#865), and for a
    /// MIP, in mip() (#747).
    bool enable_aggregator = false;
    /// Remove a zero-cost continuous column singleton whose row has both
    /// sides finite as that row's slack, widening the row's sides (#359,
    /// HiGHS's zero-cost singleton). Off by default, for a MIP too (#978): on
    /// two copies each of 44 held-out models, 60 s, it changed the final gap
    /// of five, two for the better and three for the worse, at 15 solves in
    /// both arms. It helped on the 17 MIPLIB models of enable_parallel_cols'
    /// runs (31 of 51 solved against 29, in 0.90 times the time; #978 lists
    /// them). Not measured on LPs.
    bool enable_zero_cost_singletons = false;
    /// In a MIP's one-sided row, fix the continuous singleton columns whose
    /// preferred endpoints fit even at the worst activity of the other
    /// columns, in decreasing order of objective gain per unit of activity.
    /// Requires enable_dual_fixing. Off by default until benchmarked.
    bool enable_mip_singleton_stuffing = false;
    /// Dual fixing's cases from HiGHS's dualFixing that the cost-sign rule
    /// misses (#366): a column is fixed at a finite bound its cost does not
    /// push it away from when every row that locks it the other way holds
    /// there whatever its other columns take (HiGHS's worst-case bound,
    /// applied as a fix), e.g. a zero-cost column with no up locks at its
    /// upper bound. Off by default until benchmarked.
    bool enable_extended_dual_fixing = false;
    /// Dual fixing's single-equation extension (#367; HiGHS's
    /// handleSingleEquation, Achterberg et al. 2020, section 6.1): a column
    /// whose one lock in a direction is an equation triggers a check of that
    /// equation, which fixes every column of it that all its other rows and
    /// its cost push the same way, when the equation's activity bounds allow.
    /// Off by default (#609): false infeasible verdicts on the random sweeps.
    bool enable_single_equation_dual_fixing = false;
    /// Dual fixing's substitution case on a MIP (#727; HiGHS's substituteCol
    /// in dualFixing, Achterberg et al. 2020, section 4.4): a column x with
    /// finite bounds and one row R locking it downward, its cost not, is
    /// replaced by l + (u - l) z for the first binary z of R such that z = 0
    /// leaves R redundant and z = 1 forces x = u through R; the same upward
    /// with x = u + (l - u) z. Requires enable_dual_fixing; skipped with a
    /// proof log. Off by default: the #727 solve smoke showed no gain.
    bool enable_dual_fixing_substitution = false;
    /// That substitution's complement on a MIP (#873): z = 1 leaves R
    /// redundant and z = 0 forces x to its bound l, so x = l + (u - l) z (or
    /// to u, x = u + (l - u) z). It takes x_j <= y out of a set cover or
    /// facility model whose rows sum_j x_j <= n y are the only ones holding
    /// the x_j back: on MIPLIB neos-787933 it removes 61,944 of 63,708 columns
    /// and 1,766 of 1,897 rows. HiGHS finds these by probing with dual
    /// fixing. Requires enable_dual_fixing; skipped with a proof log. On by
    /// default for a MIP (mip()).
    bool enable_dual_fixing_complement = false;
    /// Dominated columns from implied row-dual bounds, as HiGHS's
    /// detectDominatedCol (#361), on an LP: a column whose reduced cost the
    /// implied row-dual bounds (#375) keep positive (negative) is fixed at
    /// its lower (upper) bound, and one they keep nonnegative (nonpositive)
    /// too, as weakly dominated, when that bound is finite (#376). The
    /// bounds are also counted once before the #279 put-back, in
    /// PresolveStats::implied_row_dual_bounds. Off by default until
    /// benchmarked.
    bool enable_dominated_columns = false;
    /// Dependent equations, as HiGHS's removeDependentEquations (#393), on an
    /// LP: the active equations, each with its rhs as one more entry, are
    /// factored by the rank-revealing LU, and an equation left without a
    /// pivot is a combination of the others, rhs included, and is dropped.
    /// When rows are combinations of others but their rhs is not, the rhs
    /// row takes a pivot and the inconsistency stays, as in HiGHS, for the
    /// LP solve to find infeasible.
    /// Runs once, when the reduction loop first stalls or its rounds run
    /// out; the loop goes on if it dropped more than 0.05% of the rows. On
    /// by default (#609).
    bool enable_dependent_equations = true;
    /// Seconds that factorization may take; past it nothing is dropped.
    /// HiGHS gives it max(1, min(0.01 * time_limit, 100)). mipx's presolve
    /// has no time limit, so the default is HiGHS's cap of 100; a caller
    /// with a time limit passes HiGHS's formula.
    double dependent_equations_time_limit = 100.0;
    /// Two-entry inequalities that a column can be moved to make tight at a
    /// gain made equations, after HiGHS's isImpliedEquation test (#594): the
    /// row's dual is strictly signed, and the doubleton rule or
    /// free column substitution can then remove it. Rows whose coefficients
    /// are more than 1e3 apart are left alone. LP-only; on in dualSimplex()
    /// (#880), the only LP method it was measured on. Where the answer hangs
    /// on tolerances, it can change the verdict either way: of the 126,955
    /// random LPs of #880's sweep with an optimum or none feasible, 17 were
    /// newly wrong with it and 17 newly right. None of the newly wrong ones
    /// is well posed: a change of 1e-9 in the sides and bounds changes the
    /// answer, or the dual simplex is wrong without presolve too.
    bool enable_dual_implied_equations = false;
    /// Make a row an equation when its least (greatest) activity is within
    /// kTol, 1e-8 in the row's own units, of its upper (lower) side, and, by
    /// default, enable_column_gap_implied_equations's test holds too. In a row
    /// with small coefficients that gap is not small in the columns, and the
    /// equation can cut off the optimum (#621). Off skips the pass; on by
    /// default.
    bool enable_implied_equations = true;
    /// With enable_implied_equations, make only those rows equations that the
    /// activity, summed with its rounding error and rounded outward, proves
    /// cannot be slack under the bounds, sides and coefficients as presolve
    /// then has them, which earlier passes may have rounded. Off by default
    /// (#621).
    bool enable_proven_implied_equations = false;
    /// With enable_implied_equations, make only those rows equations whose
    /// gap (side to least or greatest activity, either way) is small in every
    /// column's units too: the gap divided by the column's |coefficient|,
    /// capped at its width, at most 1e-9 times the larger of 1 and |b|, b
    /// the bound the column takes in that activity. With proven on too, a row
    /// must pass both tests. On by default (#677; #658 made it); off keeps
    /// only the kTol test in row units, the default before #677.
    bool enable_column_gap_implied_equations = true;
    /// In a MIP, HiGHS's enumeration presolve (#715): once the other
    /// reductions stall, propagate every 0/1 assignment of up to 400 short
    /// pure binary rows and keep the column bounds that hold in all of the
    /// feasible ones (see src/presolve/enumeration.h); with #733 it also
    /// keeps the cliques it finds and substitutes out columns equal or
    /// complementary in every feasible one. Runs again at each later
    /// fixpoint while its last call tightened a bound or substituted a
    /// column. On by default since #733 (group rule 5: its smoke panel was
    /// faster with the same objectives).
    bool enable_enumeration = true;
    /// Seconds the enumeration's calls may take in all, per presolve call;
    /// none by default, as in HiGHS. MipSolver also stops them at the
    /// solve's time limit (setPassDeadline).
    double enumeration_time_limit = std::numeric_limits<double>::infinity();
    /// Row visits the enumeration's propagation may make in all its calls,
    /// per presolve call, as a multiple of the problem's nonzeros at its
    /// first call, and at least 100,000 (#736). Deterministic, unlike the
    /// time limit: past it a call stops between assignments, as at its
    /// deadline, and no further call runs. None by default, as HiGHS's
    /// enumeration has no such limit (#715): its stop after more than 6 rows in
    /// a row that find nothing ends an unproductive call. MIPLIB ex10 needs the
    /// calls in full: they leave 8 of its 69,608 rows and solve it at the
    /// root in seconds on one thread (#906), while at 30, the default before,
    /// presolve takes 2 to 4 s and the root LP is unfinished at 120 s. Set a
    /// finite limit for reductions that do not depend on the machine's speed
    /// when the time limit would cut a call short.
    double enumeration_work_limit = std::numeric_limits<double>::infinity();
    /// With enable_enumeration, HiGHS's clique merging at the end of each
    /// enumeration call (#741): extend the clique table's cliques, delete
    /// the set packing rows a merged clique dominates and lift the merged
    /// literals into the rows. Not with the proof log.
    bool enumeration_clique_merging = true;

    /// Keep the cliques of the binary columns that the enumeration and the
    /// probing found (Presolver::cliques()). Changes nothing in presolve.
    bool keep_cliques = false;
    /// HiGHS's presolve probing (#726; src/presolve/presolve_probing.h):
    /// probe each binary at 1 and at 0 through the rows and the clique table
    /// the enumeration shares, in HiGHS's order and under its limits; a
    /// failed probe fixes the column, an implied binary adds a size-two
    /// clique, a non-binary column takes the hull of both probes' bounds or,
    /// fixed by both, is substituted by the binary (#750); the table's
    /// substitutions and merging then apply as after the enumeration. Runs
    /// after the enumeration at a fixpoint of the cheap reductions, first
    /// once, then again on HiGHS's tryProbing (#751): while its probe budget
    /// lasts, after a call that ended in its early abort or removed more
    /// than 1% of the rows or of the columns. It replaced the older
    /// ProbingEngine pass (#751). It has no effect on an LP; on for a MIP, in
    /// mip() (#874). It lifts physiciansched6-2's root LP from 46620 to
    /// 48566, and to HiGHS's 48774 with enable_aggregator off too; HiGHS
    /// without its probing gets 46622. Its cost is time: piperout-08's
    /// presolve goes from 0.2 s to about 2.5 s (#901).
    bool enable_probing = false;
    /// Seconds for all of the probing calls of one presolve call. None by
    /// default since #926, where it was 5: what presolve removed then
    /// depended on the machine's load. The solve's time limit still holds.
    double probing_time_limit = std::numeric_limits<double>::infinity();
    /// Counted work for all of the probing calls of one presolve call
    /// (PresolveStats::probing_work), past which no binary is probed. HiGHS
    /// has no such limit, and at three times this one MIPLIB s100 probes for
    /// 22 s. Every model of the panel stays below it (at most 420 million, on
    /// piperout-08 in 3 to 5 s). Of eight large MIPLIB models four reach it,
    /// after 5 to 8 s, s100 up to 16 s on a busy machine. So the value is
    /// fitted to those 37 models, 1.2 times the panel's most, not derived;
    /// the margin can be small as the count repeats exactly (#926).
    double probing_work_limit = 5e8;
    /// Derive column bounds from row activities inside the reduction loop.
    bool enable_activity_bound_tightening = true;
    /// On an LP, a bound moved by activity bound tightening does not send
    /// the reduction loop on to another round, nor hold back the passes that
    /// wait for a round without changes, the aggregator first (#844). The
    /// passes after it in its round still read the bound, and so does the
    /// next round when another pass changed something. Without this, bounds
    /// that creep towards a limit keep the loop going to its 20 rounds. Does
    /// nothing on a MIP, where the bounds matter for their own sake. On in
    /// dualSimplex(), the only LP method it was measured on.
    bool skip_bound_only_rounds = false;
    /// On an LP, presolve ends by putting back each bound it tightened that
    /// the remaining rows imply (Presolver::relaxImpliedBounds, #279). With
    /// this on, a column without a cost keeps its tightened bounds. Such a
    /// column's reduced cost often ends at zero, with either sign once the
    /// dual simplex drops its cost perturbation: a boxed column then moves to
    /// its other bound, a one-sided one needs a primal phase. On in
    /// dualSimplex(), and the CLI turns it on for --dual with
    /// enable_aggregator or enable_doubleton_fill_in, which leave many of
    /// them: 422 on satellites2-40's root LP with the aggregator, which then
    /// solves in 3 s and not in 60 s without this (#843). Off by default:
    /// without those two rules the dual simplex does 3% less work with it on
    /// Netlib, but no less on MIPLIB's root LPs, and twice as much on dano3_3.
    bool keep_zero_cost_implied_bounds = false;
    /// Fix an expensive continuous column at its lower bound when a cheaper
    /// continuous singleton can replace it in its only lower row (#465).
    /// MIP only, independent of enable_dual_fixing. Off by default.
    bool enable_mip_singleton_exchange = false;
    /// In a MIP, turn exactly opposing upper-only rows into one equation.
    /// Off by default (#468).
    bool enable_mip_opposing_rows = false;
    /// Let a doubleton equation's substitution cancel x_k out of one of x_e's
    /// rows, erasing the entry, instead of refusing the candidate (#716).
    /// Only an exact 0.0 cancels, so no rounding is dropped; a result that is
    /// tiny but nonzero is still refused. A transit node's x_in = x_out is
    /// such a doubleton: substituting either one cancels the other in the
    /// node's balance row. On by default (#716): on the #705 panel it lifts
    /// beasleyC3's root LP from 152 to 184 and its 18 s gap from 80.8% to
    /// 77.4%, the other 19 within noise. With enable_doubleton_fill_in too
    /// the root LP reaches 238, but fill-in stays off for #686.
    bool enable_doubleton_cancellation = true;
    /// Likewise for the aggregator (enable_aggregator): substituting x_j may
    /// cancel an x_k of the equation out of another row of x_j exactly,
    /// erasing the entry, instead of refusing the candidate (#716). On a
    /// multicommodity network (MIPLIB's n5-3), an arc's total flow
    /// z = sum_k x_k cancels each x_k from rows already holding it. The
    /// entry's rounding is charged as any other fold's. On where the
    /// aggregator is: in dualSimplex() (#846), barrier() (#865) and mip()
    /// (#747).
    bool enable_aggregator_cancellation = false;
    /// HiGHS's sparsify (#730, HPresolve::sparsify): add a multiple of an
    /// equation to another row when that cancels more of the row's entries
    /// than it fills in, moving the multiple of the equation's rhs into the
    /// row's sides. The rows' solutions are those of the original, so the
    /// primal postsolve has nothing to undo (a row dual, were it postsolved,
    /// would take back y_eq += sum scale y_row). Runs once the reductions,
    /// the aggregator included, reach a fixpoint, and again after probing.
    /// A multiple, up to HiGHS's 1e3, also multiplies a reduced point's miss
    /// of the equation into the original row. Off for an LP: the barrier
    /// failed on Netlib pilot-ja with it before #865, and no LP panel has
    /// measured it since. On for a MIP, in mip() (#746).
    bool enable_sparsify = false;
    /// HiGHS's size gate on the presolve loop (#747, HPresolve::presolve's
    /// problemSizeReduction): the aggregator's changes hold the stages after
    /// it (sparsify, MIP singleton stuffing and exchange, opposing rows, the
    /// enumeration, probing, dependent equations) back to another round only
    /// when it removed more than 0.05% of the rows or of the columns, and
    /// sparsify's never, as HiGHS loops back after the aggregator only above
    /// that threshold and never after sparsify. Their changes still send the
    /// loop on. HiGHS runs its fast loop after sparsify and before those
    /// stages; here they run in the same round on the problem as the
    /// aggregator and sparsify left it, with the rows they emptied dropped,
    /// and the next round's reductions catch up. MIP singleton stuffing, MIP
    /// singleton exchange and opposing rows have no HiGHS counterpart there
    /// and take the same gate as the enumeration. Without
    /// the gate, any change of the aggregator's or sparsify's holds those
    /// stages back, and their small tails can use up the 20 rounds first: on
    /// MIPLIB's piperout-08 with the aggregator, the enumeration never ran
    /// and the root bound fell from 124959 to 99229. Off by default: on its
    /// own it did not improve the MIP panel. On for a MIP with the
    /// aggregator, in mip().
    bool enable_size_gate = false;
    /// In a MIP, HiGHS's integer-row strengthening from its row presolve
    /// (#748, HPresolve::rowPresolve). On an inequality whose columns are
    /// all integer and whose coefficients no small scale makes integral, the
    /// Chvátal–Gomory strengthening of Achterberg et al. 2020, section 3.4:
    /// shift or complement the columns to lower bound 0, scale by one of a
    /// few candidates, round the coefficients and the side up, and keep the
    /// first rounding at least as strong in every coefficient and stronger
    /// in one. Then, on a one-sided row with an integer column, HiGHS's
    /// coefficient strengthening: an integer coefficient larger in size
    /// than d, the gap from the row's largest activity to its side, becomes
    /// d, and the side moves with it. Both keep every integer point and
    /// carry no safety margin, so integral data gives integral rows:
    /// x - 2y <= 0 over binaries becomes x - y <= 0, which the aggregator
    /// can substitute through. enable_coefficient_tightening is the same
    /// coefficient rule with a margin of 1e-9. Not with the proof log. Runs
    /// on a MIP only; on for one in mip() (#747).
    bool enable_integer_row_strengthening = false;
    /// Two parallel rows whose sides neither contains the other's become one
    /// row on the intersection of their sides, HiGHS's parallel-rows rule
    /// (#728): x - y <= 0 and y - x <= 0 make the equation x = y. Without it
    /// only a row whose sides contain the other's is removed. Needs
    /// enable_parallel_rows; not with the proof log. Off by default: the
    /// #705 smoke panel showed no gain.
    bool enable_parallel_row_intersection = false;
    /// Simple probing on a single equation (#752), HiGHS 1.16.1's rule in
    /// rowPresolve (Achterberg et al. 2020, section 3.6): an equation whose
    /// least and greatest activity lie symmetric about its side, holding a
    /// binary x_k whose coefficient spans the gap from either to the side.
    /// x_k at one bound forces every other column of the row to one of its
    /// bounds, so each is substituted out as an affine function of x_k and
    /// the row goes. On a MIP only; not with the proof log or native SOS.
    /// Off by default (#978): on two copies each of 44 held-out models, 60 s,
    /// it changed the final gap of four, two for the better and two for the
    /// worse, and on ns894236 it found no incumbent where the default does.
    bool enable_equation_probing = false;
    /// The same rule on the equations alone whose other columns, those already
    /// fixed aside, are all continuous, as sum_j x_j = k z over k columns x_j
    /// in [0, 1] and a binary z: x_j = z for each j, where the LP asks it of
    /// their sum only. enable_equation_probing covers these rows too. Off by
    /// default: where such rows make up most of a model it can bring a MIP
    /// within reach that is not solved otherwise, but over the other MIPLIB
    /// models it changes, solves took longer and one fewer finished in time.
    bool enable_continuous_equation_probing = false;
    /// Parity fixing (#871): modulo 2, each equation over integer columns
    /// with integral coefficients (divided by their greatest common
    /// divisor) and an integral side is a linear equation over GF(2) in
    /// the columns with an odd coefficient. A column whose parity is the
    /// same in every solution of that system gets its bounds moved to that
    /// parity, which fixes a binary; a system without a solution proves the
    /// problem infeasible. No LP or bound argument sees this: enlight_hard
    /// is 100 equations sum(x) - 2 y = b whose binaries have one solution.
    /// Runs on a MIP only, at a fixpoint of the cheap reductions, again
    /// while it finds something; not with the proof log. On by default for a
    /// MIP (mip()).
    bool enable_parity_fixing = false;
    /// Pairwise dominated columns (#966), after HiGHS 1.16.1: a column is
    /// fixed at a bound if another column, read upwards or downwards, has
    /// no greater cost and no greater coefficient in any row (written as
    /// <=), and either the rows imply the bound that column moves to or the
    /// first is at its bound once that column is at its own. See
    /// presolve/dominated_columns.h for the cases covered. Runs on a MIP
    /// only, once the cheap reductions, the enumeration and probing change
    /// nothing more, again while it fixes something; not with native SOS. A
    /// presolve's calls together take at most max(10 nonzeros, 1e7) units of
    /// work, and 10,000 more for each column fixed, as HiGHS's. Off by
    /// default. `enable_dominated_columns` is another rule, for LPs, from dual
    /// bounds.
    bool enable_pairwise_dominated_columns = false;
    /// The same rule on set covering models alone: at the first point where
    /// it could run, at least half of the rows left are set covering or
    /// partitioning rows, which ask for at least or exactly one of their 0/1
    /// columns or complements. A row of two columns counts only if it is an
    /// equation: else it is a packing row of the complements too. On such a
    /// model one column often meets every row of another at no greater cost.
    /// enable_pairwise_dominated_columns runs the rule on these models too.
    /// On for a MIP, in mip(), but not in MipSolver's sub-MIPs, where it was
    /// not measured.
    bool enable_covering_dominated_columns = false;
    /// Late rounds (#982): on a MIP, the rounds go on past setMaxRounds()'s
    /// cap, which HiGHS does not have, while they still change enough. In a
    /// late round the cheap reductions hold the aggregator, sparsify, the
    /// enumeration and probing back only if they shrink the problem by more
    /// than 0.01%, so a rule that creeps on a bound at a time does not keep
    /// those from running. The rounds end once these stages had their turn,
    /// changed nothing that holds the next back, and the round shrank the
    /// problem by at most 0.05%, or once a deterministic limit on the work of
    /// the late rounds is spent. Their probing calls together stop after 4,000
    /// passes over the model's nonzeros, besides probing_work_limit, and the
    /// clique merging at those calls' end once it has lifted a quarter of the
    /// nonzeros into rows (#985). A presolve that stops before the cap is the
    /// same with and without. MipSolver leaves them out of the presolve after
    /// a root restart. Off by default.
    bool enable_late_rounds = false;
    /// The aggregator ends a pass after this many substitutions in a row that
    /// it refused for adding too many entries. At least 1; the default is
    /// HiGHS's 3. With 300 on a MIP (#1114), neural network verification
    /// models keep fewer than half the rows and a fifth of the entries, and 3
    /// of 6 fresh ones were solved in 120 s against 1. But over 4 permuted
    /// copies of the 18 MIPLIB models whose presolve it changed, the mean gap
    /// was 4.25 points larger, where main differs from itself by up to 3.62,
    /// so it is no default, although it solved 28 copies against 26.
    /// MipSolver passes the number on to its sub-MIPs.
    Index aggregator_fill_refusals = 3;
    /// Where aggregator_fill_refusals ends a pass of the aggregator, go on to
    /// 300 refusals in a row, and keep what that brings only if it at least
    /// halves the entries left; otherwise presolve goes on exactly as without
    /// it (#1119). It is kept on neural network verification models alone: of
    /// 12 fresh ones, run once each, 8 were solved in 120 s against 3. On 339
    /// MIPLIB models, permuted with two seeds, it is kept on none: the nearest
    /// keeps 0.57 of its entries. There the presolved models are the same bit
    /// for bit, for 0.25 % more instructions of presolve in sum. Not with the
    /// proof log. MipSolver leaves it out of its sub-MIPs and of the presolve
    /// after a root restart, where it was not measured. On for a MIP, in mip().
    bool enable_aggregator_long_pass = false;
    /// Dual fixing of a column without cost that no row keeps from rising, at
    /// its finite upper bound. The cost-sign rule tries such a column at its
    /// lower bound only. A model with big-M rows gets many of them once the
    /// objective cutoff has fixed binaries: a row r_i + r_j - z <= 1 whose pair
    /// needs no order any more holds z back from below only. Requires
    /// enable_dual_fixing. Part of enable_extended_dual_fixing. On for a MIP,
    /// in mip().
    bool enable_zero_cost_dual_fixing = false;
    /// Merge integer columns that are identical in every row and in cost, or
    /// so up to a whole factor s, into one integer column y = x1 + s x2, whose
    /// bounds are the sum of theirs (#1203). With a factor, only where x1's
    /// range is at least |s| - 1: every whole y within the bounds then splits
    /// back into whole values of both. Runs on a MIP only, where presolve
    /// would otherwise end, so the other rules still see the binary columns,
    /// and again while it merges something; not on a model with native SOS,
    /// and not with the proof log. Off by default: merged binaries are general
    /// integer columns to the cuts, the branching and the clique table.
    bool enable_parallel_integer_cols = false;

    /// A MIP's defaults (#737): the member defaults above, which are an LP's
    /// for any method, with the rules that a MIP panel supports switched on.
    /// MipSolver starts from these, and mipx-solve uses them on a MIP. A rule
    /// goes on here rather than in its member default when a MIP panel
    /// supports it and an LP gate does not (#716). Sparsify does (#746), and
    /// the aggregator with cancellation, integer-row strengthening and the
    /// size gate do together (#747): on the #705 panel they solve app1-1 and
    /// raise the bound on neos-860300, neos-787933, beasleyC3 and roll3000,
    /// at a worse incumbent on air05 and n5-3. Coefficient tightening stays
    /// off: it cost hypothyroid-k1 its incumbent, and its 1e-9 margin blocks
    /// the aggregator's integer substitutions on physiciansched6-2 (#747,
    /// x - 2y <= 0 becomes x - 1.000000002 y <= 0). Parity fixing changes five
    /// of 249 MIPLIB models (#871): it solves enlight_hard, which the tree
    /// finds no point for in 120 s, and on permuted copies of the other four
    /// the incumbents at 120 s are about even. The dual-fixing complement
    /// changes 36 of 317 (#873): it solves neos-787933, which takes over 120 s
    /// without it, in about a second, and the other 35 are about even.
    /// Probing is on with the root cut defaults of #874, measured together: on
    /// 25 MIPLIB instances held out from their tuning, one run each, both
    /// solved 6, all results correct, at a mean gap of 43.9% with them against
    /// 45.3% without. On its own, on the #705 panel (#883), probing solved 16
    /// of 40 runs against 18, in 1.19 times the time.
    /// Dominated columns on set covering models are on with thin evidence. On
    /// permuted copies of the models that they change, more were solved with
    /// them and none fewer, but the lower mean gap rests on one model, and
    /// irp, solved either way, takes twice as long. Zero-cost dual fixing is on
    /// for models with big-M order binaries: aircraft landing models gain in
    /// time. On the pool of mostly MIPLIB models that it changes it is level,
    /// not better, and the landing gain rests on few models with two copies.
    /// LPs were not measured with it.
    [[nodiscard]] static PresolveOptions mip() {
        PresolveOptions o;
        o.enable_sparsify = true;
        o.enable_aggregator = true;
        o.enable_aggregator_cancellation = true;
        o.enable_aggregator_long_pass = true;
        o.enable_integer_row_strengthening = true;
        o.enable_size_gate = true;
        o.enable_parity_fixing = true;
        o.enable_dual_fixing_complement = true;
        o.enable_probing = true;
        o.enable_covering_dominated_columns = true;
        o.enable_zero_cost_dual_fixing = true;
        return o;
    }

    /// The defaults of an LP that goes to the dual simplex (#846): the member
    /// defaults, which any LP method can follow, with the aggregator and its
    /// cancellation, and the zero-cost boxes the aggregator needs there
    /// (#843). mipx-solve starts from these
    /// under --dual, and MipSolver on a plain LP with the dual simplex at the
    /// root. On 90 Netlib LPs they take 8.4 s against 11.2 s. Presolve also
    /// stops once its rounds only move bounds (#844), which took 19% to 29%
    /// off its own time there and left no more rows or columns in total.
    /// Dual implied equations (#880) take 28 MIPLIB root LPs from 221 s to
    /// 170 s, all of it on two: neos-873061 from 31 s to 0.7 s and thor50dday
    /// from 21 s to 0.3 s. The other 26, and Netlib, take as long as before.
    [[nodiscard]] static PresolveOptions dualSimplex() {
        PresolveOptions o;
        o.enable_aggregator = true;
        o.enable_aggregator_cancellation = true;
        o.keep_zero_cost_implied_bounds = true;
        o.skip_bound_only_rounds = true;
        o.enable_dual_implied_equations = true;
        return o;
    }

    /// The defaults of an LP that goes to the barrier (#865): the member
    /// defaults with the aggregator and its cancellation. mipx-solve starts
    /// from these under --barrier, and MipSolver on a plain LP with a barrier
    /// root. On 90 Netlib LPs they take 16.8 s against 18.2 s, all objectives
    /// correct (one thread, medians of five interleaved runs). The aggregator
    /// needs the recentering of split free columns in the CPU barrier's
    /// Mehrotra loop: without it the IPM stalls on pilot-ja and perold. The
    /// homogeneous loop has none and solves all 90 (16.9 s against 17.9 s, one
    /// run). The GPU loop has none and was not measured with the aggregator,
    /// so where it may run (barrierMayUseGpu()) both keep the member defaults.
    [[nodiscard]] static PresolveOptions barrier() {
        PresolveOptions o;
        o.enable_aggregator = true;
        o.enable_aggregator_cancellation = true;
        return o;
    }

    [[nodiscard]] bool operator==(const PresolveOptions&) const = default;
};

// ---- Presolver --------------------------------------------------------------

class Presolver {
public:
    Presolver() = default;

    /// Run presolve on the given problem. Returns the reduced problem.
    /// The postsolve stack and column mapping are stored internally.
    /// Throws std::invalid_argument when the problem has semi columns, SOS or
    /// indicator constraints: linearize them with linearizeModelFeatures first.
    /// The matrix must hold each (row, col) at most once with columns sorted
    /// within each row, as SparseMatrix's triplet constructor leaves it: the
    /// working matrix looks entries up by binary search, so a repeated or
    /// out-of-order column would be missed (asserted in debug builds).
    LpProblem presolve(const LpProblem& problem);

    /// Postsolve: given solution to presolved problem, reconstruct full solution.
    std::vector<Real> postsolve(const std::vector<Real>& presolved_solution) const;

    /// Carry a point of the loaded problem (one value per loaded column) through
    /// the last presolve() into the reduced problem, one value per reduced column
    /// (#896). Merged parallel columns get their combined value and removed
    /// columns are dropped. The result is a starting point and nothing more: a
    /// reduction that keeps only some of the points (dual fixing, a cutoff) can
    /// leave it outside the reduced problem's rows and bounds, even when `x` is
    /// feasible. Throws std::invalid_argument when `x` has another size.
    [[nodiscard]] std::vector<Real> mapForward(std::span<const Real> x) const;

    /// Carry rows over the loaded columns that every feasible point of the
    /// loaded problem satisfies, such as cuts, through the last presolve() into
    /// `reduced`, the problem it returned (#958). Every point of `reduced` whose
    /// postsolved point satisfies a row satisfies the mapped one. A removed
    /// column that is no affine function of the others is relaxed to its
    /// bounds, which can leave a side open; a row with no finite side or no
    /// column left is not returned. Past setDeadline's or setPassDeadline's
    /// point it returns only the rows mapped so far. Adds the operations and
    /// entries visited to `work`.
    [[nodiscard]] std::vector<SparseRow> mapRowsForward(std::span<const SparseRow> rows,
                                                        const LpProblem& reduced,
                                                        std::uint64_t& work) const;

    /// Returns true if presolve detected infeasibility. With cutoffTightened()
    /// also true this means only that no point is better than the cutoff.
    [[nodiscard]] bool isInfeasible() const { return infeasible_; }

    /// Let the next presolve() calls drop points whose objective is worse than
    /// `cutoff` (#896), a value in the loaded problem's own sense and with its
    /// offset, such as an incumbent's objective. Off by default; std::nullopt or
    /// a value that is not finite turns it off. It only moves column bounds, to
    /// those that the objective being no worse than the cutoff implies, and it
    /// adds no row. So the reduced problem may hold no point, or a worse one than
    /// the incumbent, while postsolve stays valid for each point it does hold.
    /// A point worse than the cutoff may go even if its objective, summed in
    /// floating point, meets it: where a substitution cancels costs, no room is
    /// left for the rounding of their terms at large column values.
    void setObjectiveCutoff(std::optional<Real> cutoff) { objective_cutoff_ = cutoff; }

    /// Whether the cutoff moved a bound, or left no point, in the last
    /// presolve(). Then the reduced problem is not equivalent to the loaded one:
    /// an infeasible one means that nothing is better than the cutoff.
    [[nodiscard]] bool cutoffTightened() const { return cutoff_tightened_; }

    /// Access statistics.
    [[nodiscard]] const PresolveStats& stats() const { return stats_; }

    /// Access the column mapping (presolved col -> original col).
    [[nodiscard]] const std::vector<Index>& colMapping() const { return col_mapping_; }

    /// With PresolveOptions::keep_cliques, the cliques of the last presolve
    /// call over its reduced problem's binary columns, by reduced index. They
    /// hold the rows' cliques that presolve read as well as those it found.
    [[nodiscard]] const std::vector<Clique>& cliques() const { return cliques_; }

    /// Access the row mapping (presolved row -> original row), as colMapping()
    /// is for columns.
    [[nodiscard]] const std::vector<Index>& rowMapping() const { return row_mapping_; }

    /// Set maximum number of presolve rounds; enable_late_rounds goes past it.
    void setMaxRounds(Index rounds) { max_rounds_ = rounds; }

    /// Keep some columns from being substituted out (#866): one entry per
    /// column of the problems loaded from here on, nonzero for a column to keep,
    /// or empty (the default) for none. A substituted column is basic in every
    /// basis of the loaded problem that a basis of the reduced one extends to,
    /// so a start where it is nonbasic cannot be carried over. Such a column can
    /// still be removed in another way, such as by fixing it. It holds for the
    /// free column substitution, the aggregator and the doubleton equations, not
    /// for the substitutions by a binary column, which only a MIP has, nor for
    /// the merges of parallel columns.
    /// presolve() throws std::invalid_argument when its size is another.
    void setNoSubstitution(std::vector<uint8_t> mask) { no_substitution_ = std::move(mask); }

    /// A column the last presolve() substituted out, and the row it was taken
    /// from, both in the loaded problem's ids.
    struct SubstitutedCol {
        Index col;
        Index row;
    };
    /// Every such pair, in the order of the substitutions, but for those by a
    /// binary column. With each column basic and its row nonbasic, a basis of
    /// the reduced problem stays nonsingular on the rows it adds.
    [[nodiscard]] std::vector<SubstitutedCol> substitutedCols() const;

    void setOptions(const PresolveOptions& options) { options_ = options; }
    void setDeadline(Deadline deadline) { deadline_ = deadline; }
    /// The enumeration and probing passes stop by this point too, whatever
    /// their own time limits have left, and so does a proof replay. Unlike
    /// past setDeadline's, presolve goes on and keeps its reductions.
    void setPassDeadline(Deadline deadline) { pass_deadline_ = deadline; }
    [[nodiscard]] const PresolveOptions& options() const { return options_; }

private:
    friend class presolve_detail::PresolveProof;
    struct WorkingState;
    struct AggregatorTrial;
    [[nodiscard]] bool maySubstitute(Index j) const {
        return no_substitution_.empty() || no_substitution_[j] == 0;
    }
    LpProblem presolveImpl(const LpProblem& problem, presolve_detail::PresolveProof* proof);

    // Individual reductions. Return number of changes made.
    Index removeFixedVariables(LpProblem& lp, std::vector<bool>& col_removed,
                               std::vector<bool>& row_removed, std::vector<Index>& row_active_nnz,
                               std::vector<Index>& col_active_nnz,
                               const std::vector<Index>& dirty_cols,
                               std::vector<uint8_t>& next_dirty_rows,
                               std::vector<uint8_t>& next_dirty_cols);
    Index removeSingletonRows(LpProblem& lp, std::vector<bool>& col_removed,
                              std::vector<bool>& row_removed, std::vector<Index>& row_active_nnz,
                              std::vector<Index>& col_active_nnz,
                              const std::vector<Index>& dirty_rows,
                              std::vector<uint8_t>& next_dirty_rows,
                              std::vector<uint8_t>& next_dirty_cols);
    Index removeSingletonCols(LpProblem& lp, std::vector<bool>& col_removed,
                              std::vector<bool>& row_removed, std::vector<Index>& row_active_nnz,
                              std::vector<Index>& col_active_nnz,
                              const std::vector<Index>& dirty_cols,
                              std::vector<uint8_t>& next_dirty_rows,
                              std::vector<uint8_t>& next_dirty_cols);
    Index removeForcingRows(LpProblem& lp, std::vector<bool>& col_removed,
                            std::vector<bool>& row_removed, std::vector<Index>& row_active_nnz,
                            std::vector<Index>& col_active_nnz,
                            const std::vector<Index>& dirty_rows,
                            std::vector<uint8_t>& next_dirty_rows,
                            std::vector<uint8_t>& next_dirty_cols);
    Index removeDominatedRows(LpProblem& lp, std::vector<bool>& col_removed,
                              std::vector<bool>& row_removed, std::vector<Index>& row_active_nnz,
                              std::vector<Index>& col_active_nnz,
                              const std::vector<Index>& dirty_rows,
                              std::vector<uint8_t>& next_dirty_rows,
                              std::vector<uint8_t>& next_dirty_cols);
    Index removeDependentEquations(LpProblem& lp, std::vector<bool>& col_removed,
                                   std::vector<bool>& row_removed,
                                   std::vector<Index>& row_active_nnz,
                                   std::vector<Index>& col_active_nnz,
                                   std::vector<uint8_t>& next_dirty_rows,
                                   std::vector<uint8_t>& next_dirty_cols);
    Index detectImpliedEquations(LpProblem& lp, std::vector<bool>& col_removed,
                                 std::vector<bool>& row_removed,
                                 const std::vector<Index>& dirty_rows,
                                 std::vector<uint8_t>& next_dirty_rows,
                                 std::vector<uint8_t>& next_dirty_cols);
    Index convertDualImpliedEquations(
        LpProblem& lp, const std::vector<bool>& col_removed, const std::vector<bool>& row_removed,
        const std::vector<Index>& row_active_nnz, const std::vector<Real>& input_col_lower,
        const std::vector<Real>& input_col_upper, std::vector<uint8_t>& converted,
        std::vector<uint8_t>& next_dirty_rows, std::vector<uint8_t>& next_dirty_cols);
    Index activityBoundTightening(LpProblem& lp, std::vector<bool>& col_removed,
                                  std::vector<bool>& row_removed,
                                  const std::vector<Index>& dirty_rows,
                                  std::vector<uint8_t>& next_dirty_rows,
                                  std::vector<uint8_t>& next_dirty_cols);
    /// Column bounds from the objective being no worse than objective_cutoff_
    /// (#896; see the definition). Returns the bounds moved.
    Index tightenFromObjectiveCutoff(LpProblem& lp, const std::vector<bool>& col_removed,
                                     const std::vector<bool>& row_removed,
                                     std::vector<uint8_t>& next_dirty_rows,
                                     std::vector<uint8_t>& next_dirty_cols);
    /// Called after each term put into the objective offset, for offset_terms_.
    /// It takes the offset, not the term: a second use of the term's product
    /// would keep GCC from fusing it into the sum, and so change the offset.
    void noteOffset(Real offset) {
        offset_terms_ += std::abs(offset - noted_offset_);
        noted_offset_ = offset;
    }
    Index dualFixing(LpProblem& lp, std::vector<bool>& col_removed, std::vector<bool>& row_removed,
                     std::vector<Index>& row_active_nnz, std::vector<Index>& col_active_nnz,
                     const std::vector<Index>& dirty_cols, std::vector<uint8_t>& next_dirty_rows,
                     std::vector<uint8_t>& next_dirty_cols);
    Index removeDominatedColumns(LpProblem& lp, std::vector<bool>& col_removed,
                                 std::vector<bool>& row_removed, std::vector<Index>& row_active_nnz,
                                 std::vector<Index>& col_active_nnz,
                                 std::vector<uint8_t>& next_dirty_rows,
                                 std::vector<uint8_t>& next_dirty_cols);
    Index removeEmptyColumns(LpProblem& lp, std::vector<bool>& col_removed,
                             std::vector<bool>& row_removed, std::vector<Index>& row_active_nnz,
                             std::vector<Index>& col_active_nnz,
                             const std::vector<Index>& dirty_cols,
                             std::vector<uint8_t>& next_dirty_rows,
                             std::vector<uint8_t>& next_dirty_cols);
    Index removeDuplicateRows(LpProblem& lp, std::vector<bool>& col_removed,
                              std::vector<bool>& row_removed, std::vector<Index>& row_active_nnz,
                              std::vector<Index>& col_active_nnz,
                              const std::vector<Index>& dirty_rows,
                              std::vector<uint8_t>& next_dirty_rows,
                              std::vector<uint8_t>& next_dirty_cols);
    Index removeParallelRows(LpProblem& lp, std::vector<bool>& col_removed,
                             std::vector<bool>& row_removed, std::vector<Index>& row_active_nnz,
                             std::vector<Index>& col_active_nnz,
                             const std::vector<Index>& dirty_rows,
                             std::vector<uint8_t>& next_dirty_rows,
                             std::vector<uint8_t>& next_dirty_cols);
    Index mergeMipOpposingRows(LpProblem& lp, const std::vector<bool>& col_removed,
                               std::vector<bool>& row_removed, std::vector<Index>& row_active_nnz,
                               std::vector<Index>& col_active_nnz,
                               std::vector<uint8_t>& next_dirty_rows,
                               std::vector<uint8_t>& next_dirty_cols);
    Index removeParallelCols(LpProblem& lp, std::vector<bool>& col_removed,
                             const std::vector<bool>& row_removed,
                             std::vector<Index>& row_active_nnz, std::vector<Index>& col_active_nnz,
                             const std::vector<Index>& dirty_cols,
                             std::vector<uint8_t>& next_dirty_rows,
                             std::vector<uint8_t>& next_dirty_cols);
    /// Parallel integer columns (enable_parallel_integer_cols, #1203; described
    /// there). Returns the number of columns merged away.
    Index mergeParallelIntegerCols(LpProblem& lp, std::vector<bool>& col_removed,
                                   const std::vector<bool>& row_removed,
                                   std::vector<Index>& row_active_nnz,
                                   std::vector<Index>& col_active_nnz,
                                   std::vector<uint8_t>& next_dirty_rows,
                                   std::vector<uint8_t>& next_dirty_cols);
    /// Merge `rem` into `keep` as y = x_keep + scale * x_rem: bounds, what
    /// dropped rows rely on, and the postsolve record.
    void mergeColumns(LpProblem& lp, Index keep, Index rem, Real scale, bool integral,
                      std::vector<bool>& col_removed, const std::vector<bool>& row_removed,
                      std::vector<Index>& row_active_nnz, std::vector<Index>& col_active_nnz,
                      std::vector<uint8_t>& next_dirty_rows, std::vector<uint8_t>& next_dirty_cols);
    Index substituteFreeColSingletons(LpProblem& lp, std::vector<bool>& col_removed,
                                      std::vector<bool>& row_removed,
                                      std::vector<Index>& row_active_nnz,
                                      std::vector<Index>& col_active_nnz,
                                      const std::vector<Index>& dirty_cols,
                                      std::vector<uint8_t>& next_dirty_rows,
                                      std::vector<uint8_t>& next_dirty_cols);
    Index removeZeroCostSingletons(LpProblem& lp, std::vector<bool>& col_removed,
                                   std::vector<bool>& row_removed,
                                   std::vector<Index>& row_active_nnz,
                                   std::vector<Index>& col_active_nnz,
                                   const std::vector<Index>& dirty_cols,
                                   std::vector<uint8_t>& next_dirty_rows,
                                   std::vector<uint8_t>& next_dirty_cols);
    Index aggregateDoubletonEqualities(LpProblem& lp, std::vector<bool>& col_removed,
                                       std::vector<bool>& row_removed,
                                       std::vector<Index>& row_active_nnz,
                                       std::vector<Index>& col_active_nnz,
                                       const std::vector<Index>& dirty_rows,
                                       std::vector<uint8_t>& next_dirty_rows,
                                       std::vector<uint8_t>& next_dirty_cols);
    /// Parity fixing (enable_parity_fixing, #871; described there). Returns
    /// the number of bounds moved.
    Index fixParities(LpProblem& lp, const std::vector<bool>& col_removed,
                      const std::vector<bool>& row_removed, std::vector<uint8_t>& next_dirty_rows,
                      std::vector<uint8_t>& next_dirty_cols);

    /// Pairwise dominated columns (enable_pairwise_dominated_columns, #966;
    /// described there). Returns the number of columns fixed.
    Index fixDominatedColumns(LpProblem& lp, const std::vector<bool>& col_removed,
                              const std::vector<bool>& row_removed,
                              std::vector<uint8_t>& next_dirty_rows,
                              std::vector<uint8_t>& next_dirty_cols);

    /// Simple probing on a single equation (enable_equation_probing, #752, and
    /// enable_continuous_equation_probing; see the definition).
    Index probeSingleEquations(LpProblem& lp, std::vector<bool>& col_removed,
                               std::vector<bool>& row_removed, std::vector<Index>& row_active_nnz,
                               std::vector<Index>& col_active_nnz,
                               const std::vector<Index>& dirty_rows,
                               std::vector<uint8_t>& next_dirty_rows,
                               std::vector<uint8_t>& next_dirty_cols);
    /// The aggregator (enable_aggregator, #348): every active equation and
    /// implied-free continuous column in it, in HiGHS's order and under its
    /// pivot and fill limits (see the definition).
    Index aggregateImpliedFreeColumns(LpProblem& lp, std::vector<bool>& col_removed,
                                      std::vector<bool>& row_removed,
                                      std::vector<Index>& row_active_nnz,
                                      std::vector<Index>& col_active_nnz,
                                      std::vector<uint8_t>& next_dirty_rows,
                                      std::vector<uint8_t>& next_dirty_cols);
    /// Sparsify (enable_sparsify, #730): HiGHS's choice of rows and
    /// multiples for each active equation, shortest first (see the
    /// definition). Returns the rows changed.
    Index sparsify(LpProblem& lp, std::vector<bool>& col_removed, std::vector<bool>& row_removed,
                   std::vector<Index>& row_active_nnz, std::vector<Index>& col_active_nnz,
                   std::vector<uint8_t>& next_dirty_rows, std::vector<uint8_t>& next_dirty_cols);
    Index stuffMipSingletonColumns(LpProblem& lp, const std::vector<bool>& col_removed,
                                   const std::vector<bool>& row_removed,
                                   const std::vector<Index>& row_active_nnz,
                                   const std::vector<Index>& col_active_nnz,
                                   std::vector<uint8_t>& next_dirty_cols);
    Index fixMipSingletonExchanges(LpProblem& lp, const std::vector<bool>& col_removed,
                                   const std::vector<bool>& row_removed,
                                   const std::vector<Index>& col_active_nnz,
                                   std::vector<uint8_t>& next_dirty_cols);
    // Enumeration presolve (enable_enumeration): tightens the integer
    // columns' bounds to those every feasible assignment of a short binary
    // row implies, and substitutes out the binary columns its clique table
    // finds equal or complementary to another (#733), and with clique
    // merging deletes dominated set packing rows and lifts entries into rows
    // (#741). Returns the bounds tightened, the columns substituted, the
    // rows deleted and the entries lifted.
    Index enumerationPass(LpProblem& lp, std::vector<bool>& col_removed,
                          std::vector<bool>& row_removed, std::vector<Index>& row_active_nnz,
                          std::vector<Index>& col_active_nnz, std::vector<uint8_t>& next_dirty_rows,
                          std::vector<uint8_t>& next_dirty_cols);
    // HiGHS's presolve probing over the enumeration's clique table
    // (enable_probing, #726): fixes the columns a failed probe rules
    // out, tightens bounds to both probes' hull, and applies the table's
    // substitutions and merging as enumerationPass does. Returns its changes;
    // `early_abort` says whether the probes ended in HiGHS's early abort.
    Index probingPass(LpProblem& lp, std::vector<bool>& col_removed, std::vector<bool>& row_removed,
                      std::vector<Index>& row_active_nnz, std::vector<Index>& col_active_nnz,
                      std::vector<uint8_t>& next_dirty_rows, std::vector<uint8_t>& next_dirty_cols,
                      bool late, bool& early_abort);
    // HiGHS's prepareProbing for enumerationPass and probingPass: on
    // the first call of either normaliseCliqueRows (adding its changes to
    // `changes`), then the clique table, made on first use, rebuilt over the
    // free binaries and sized to `view`. Returns whether this is the first
    // call, which reads every row's cliques.
    bool prepareCliqueTablePass(LpProblem& lp, std::vector<bool>& col_removed,
                                std::vector<bool>& row_removed, std::vector<Index>& row_active_nnz,
                                std::vector<Index>& col_active_nnz,
                                std::vector<uint8_t>& next_dirty_rows,
                                std::vector<uint8_t>& next_dirty_cols, Index& changes);
    // What applyTableReductions applied.
    struct TableCounts {
        Index fixings = 0;
        // Bounds tightened on columns left unfixed (HiGHS's numBndsTightened).
        Index bounds = 0;
        Index substitutions = 0;
        Index rows_deleted = 0;
        Index lifted = 0;
        // Probing's implication substitutions (not in substitutions).
        Index implied_substitutions = 0;
    };
    // HiGHS's finaliseProbing after the pass: the integer columns' bounds
    // and found.continuous_hulls, the lifted nonzeros, probing's implication
    // substitutions, the table's substitutions and the deleted rows of
    // `found`. Returns the changes, the bound changes counted one per bound.
    Index applyTableReductions(LpProblem& lp, const TableReductions& found,
                               std::vector<bool>& col_removed, std::vector<bool>& row_removed,
                               std::vector<Index>& row_active_nnz,
                               std::vector<Index>& col_active_nnz,
                               std::vector<uint8_t>& next_dirty_rows,
                               std::vector<uint8_t>& next_dirty_cols, TableCounts& counts);
    // HiGHS's normaliseCliqueRows, at the enumeration's first call (#734): a
    // pure binary row whose binary points are those of a set packing row
    // (or partitioning row, for an equation) is rewritten as one, after
    // fixing the columns too large for the row alone. Returns the rows
    // rewritten plus the columns fixed.
    Index normaliseCliqueRows(LpProblem& lp, std::vector<bool>& col_removed,
                              const std::vector<bool>& row_removed,
                              std::vector<Index>& row_active_nnz,
                              std::vector<Index>& col_active_nnz,
                              std::vector<uint8_t>& next_dirty_rows,
                              std::vector<uint8_t>& next_dirty_cols);
    // x_s = offset + scale x_r for a binary column r: from the clique table,
    // s binary too (scale 1, offset 0 or scale -1, offset 1), from probing's
    // implications, s integer or continuous, or from dual fixing's
    // substitution (#727; s with finite bounds l, u: offset l and scale
    // u - l, or offset u and scale l - u). Moves x_s's entries
    // and cost onto x_r and removes x_s, with a PostsolveDoubletonEquality.
    // Returns false, and changes nothing, when x_r's new coefficient in a
    // row (a_r + a_s scale, a_r = 0 where x_r was absent) would come out
    // tiny but not zero. With `changed_rows`, appends the rows it changes
    // there and leaves marking their columns dirty to the caller, who can
    // then do it once a row over many substitutions.
    bool substituteByBinary(LpProblem& lp, Index s, Index r, Real offset, Real scale,
                            std::vector<bool>& col_removed, const std::vector<bool>& row_removed,
                            std::vector<Index>& row_active_nnz, std::vector<Index>& col_active_nnz,
                            std::vector<uint8_t>& next_dirty_rows,
                            std::vector<uint8_t>& next_dirty_cols,
                            std::vector<Index>* changed_rows = nullptr);
    // substituteByBinary's refusal for one row: x_r's merged coefficient
    // new_r nearly cancelling to rounding (#343), or new_r or the side's
    // shift a_s offset not finite.
    static bool binarySubstitutionRefused(Real new_r, Real a_s, Real offset) {
        return (new_r != 0.0 && std::abs(new_r) <= 10.0 * kTol) || !std::isfinite(new_r) ||
               !std::isfinite(a_s * offset);
    }
    // The current reduced problem in `lp`'s indexing, for probing and
    // enumeration: removed rows vacuous, removed columns at [0, 0] and out
    // of the matrix, the working coefficients in it, a zero objective.
    LpProblem propagationView(const LpProblem& lp, const std::vector<bool>& col_removed,
                              const std::vector<bool>& row_removed) const;
    Index tightenCoefficients(LpProblem& lp, std::vector<bool>& col_removed,
                              std::vector<bool>& row_removed, const std::vector<Index>& dirty_rows,
                              std::vector<uint8_t>& next_dirty_rows,
                              std::vector<uint8_t>& next_dirty_cols);
    Index strengthenIntegerRows(LpProblem& lp, const std::vector<bool>& col_removed,
                                const std::vector<bool>& row_removed,
                                std::vector<Index>& row_active_nnz,
                                std::vector<Index>& col_active_nnz,
                                const std::vector<Index>& dirty_rows,
                                std::vector<uint8_t>& next_dirty_rows,
                                std::vector<uint8_t>& next_dirty_cols);

    /// For an LP, puts back each column's original bound where presolve
    /// tightened it and a remaining row still implies the tightened one
    /// (#279). Returns the number of bounds put back.
    Index relaxImpliedBounds(LpProblem& lp, const LpProblem& original,
                             const std::vector<bool>& col_removed,
                             const std::vector<bool>& row_removed);

    // Build the reduced problem from the original with removed rows/cols.
    LpProblem buildReducedProblem(const LpProblem& lp, const std::vector<bool>& col_removed,
                                  const std::vector<bool>& row_removed);

    PostsolveStack postsolve_stack_;
    void collectCliques(const LpProblem& lp, const std::vector<bool>& col_removed);

    std::vector<Clique> cliques_;
    std::vector<Index> col_mapping_;  // presolved col -> original col
    std::vector<Index> row_mapping_;  // presolved row -> original row
    Index orig_num_cols_ = 0;
    PresolveStats stats_;
    PresolveOptions options_{};
    Deadline deadline_;
    Deadline pass_deadline_;
    Index max_rounds_ = 20;
    std::vector<uint8_t> no_substitution_;  // per loaded column, or empty
    std::optional<Real> objective_cutoff_;
    bool cutoff_tightened_ = false;
    /// What the cutoff pass measures rounding against: the sizes of all terms
    /// this call put into the objective offset, and the largest cost a column
    /// has had. Terms that cancelled leave no trace in the offset or the costs.
    Real offset_terms_ = 0.0;
    Real noted_offset_ = 0.0;
    Real largest_cost_ = 0.0;
    /// The most that the costs dropped with forcing columns can lower the
    /// objective by; infinite when one of them has no bound.
    Real dropped_costs_ = 0.0;
    bool infeasible_ = false;
    /// An emptied row was dropped with an excess in (kFeasTol, rowTol]:
    /// within the slack, but too far for the postsolved point to hold the
    /// model as loaded, and nothing tells presolve's rounding from a real
    /// miss there. Unless presolve proves infeasibility, it gives up (#679).
    /// Set too by a column whose bounds cross within kTol but by as much in a
    /// row dropped into a column's bounds (markDroppedRowMiss).
    bool emptied_row_in_band_ = false;
    /// The infeasible verdict misses by no more than presolve's displacements
    /// can, or follows a bound rounded by a hair, so it needs a proof (#942).
    bool doubtful_verdict_ = false;
    /// An integer column took a bound rounded a whole unit on from a value
    /// less than kDoubtfulMiss past its rounding tolerance, or the clique
    /// table's reductions or a parity came from displaced rows.
    bool rounded_by_a_hair_ = false;
    /// Some row is displaced (rowDisplaced), so what enumeration and probing
    /// conclude from propagating over all the rows may be wrong.
    bool row_displaced_ = false;
    /// HiGHS's trySparsify: sparsify runs at the next fixpoint, once, and
    /// again after probing.
    bool sparsify_pending_ = true;
    /// The enumeration pass runs at a fixpoint only while its last call
    /// tightened a bound (HiGHS reruns it while it shrinks the problem).
    bool enumeration_productive_ = true;
    /// Parity fixing runs at a fixpoint only while its last call tightened
    /// a bound.
    bool parity_productive_ = true;
    /// Per column, what the integer columns merged into it may move a row or
    /// the cost by, as their entries are not exact multiples. Empty with
    /// enable_parallel_integer_cols off.
    std::vector<Real> merge_move_;
    /// Pairwise dominated columns run at a fixpoint only while their last
    /// call fixed one.
    bool pairwise_domination_productive_ = true;
    /// Whether the model is one enable_covering_dominated_columns takes,
    /// decided the first time the rule could run.
    std::optional<bool> covering_model_;
    [[nodiscard]] bool pairwiseDominationApplies(const LpProblem& lp,
                                                 const std::vector<bool>& col_removed,
                                                 const std::vector<bool>& row_removed);
    /// HiGHS's tryProbing: probing runs at the next fixpoint (#751). Set
    /// before the first call; after each, while HiGHS's probe budget lasts
    /// and the call ended in its early abort or removed more than 1% of the
    /// rows or of the columns.
    bool try_probing_ = true;
    /// The working matrix (#326): every pass reads it, and every coefficient
    /// change is made in it; the input's matrix stays as given. Set only
    /// while presolve() runs, to its matrix and optional proof state.
    WorkingState* work_ = nullptr;

    /// Subtract a fixed column's term from the row's finite sides, and keep
    /// the term's size in the row's magnitude and its rounding in the row's.
    void shiftRowSides(LpProblem& lp, Index row, Real shift);
    /// Intersect row keep's sides with [lb, ub], the sides of a parallel row
    /// rem (A_rem = scale * A_keep) in keep's terms, and carry rem's
    /// magnitude and rounding over (#728). Returns false, with infeasible_
    /// set, when the two sides are disjoint past the row's tolerance.
    bool intersectParallelRow(LpProblem& lp, Index keep, Index rem, Real scale, Real lb, Real ub,
                              const std::vector<bool>& col_removed);
    /// Add the rounding of a fold that left the row's sides at `lo` and `up`
    /// (infinite ones ignored) to the row's: an ulp of the folded term,
    /// `shift`, and of the larger new side, each twice what rounding to
    /// nearest can lose.
    void addSideRounding(Index row, Real shift, Real lo, Real up);
    /// Charge the row for a column, or a forcing row's columns together, fixed
    /// at a point up to `displacement` away, in the row's activity, from where
    /// the model may hold them: at most kTol, plus what the forcing row was
    /// itself displaced by times the largest ratio. A row made an equation is
    /// charged the slack that takes from it (#1082). A fold multiplies it:
    /// 1.2e-9 reached 1.7e-6 in an emptied row, and a feasible LP read as
    /// infeasible (#819). The budgets of the implied-free aggregator and
    /// sparsify read it, and crossingAllowance (#846), not sideRounding: it is
    /// a tolerance spent, not rounding.
    void chargeFixing(Index row, Real displacement);
    /// How far, in the row's activity, a bound the row implies may cross a
    /// column's opposite bound by the rounding of the row's sides alone: four
    /// ulps of its magnitude, plus the rounding of every term folded into its
    /// sides (#669). Not a tolerance: kTol of activity through a coefficient
    /// of 1e-6 would be a crossing of 0.01, a real one.
    [[nodiscard]] Real sideRounding(Index row) const;
    /// sideRounding plus what the row's activity is off by already: the
    /// displacement of the columns fixed in it and the rounding of its folded
    /// coefficients (row_coef_rounding_), at most 1e-7. A crossing within it
    /// may be presolve's own doing: x2 fixed 6e-12 off moved a row of coefficient
    /// 1e3 by 6e-9, which through 0.01 crossed x0's bounds by 6e-7 and read a
    /// feasible LP as infeasible (#846, seed 174335 under the aggregator).
    [[nodiscard]] Real crossingAllowance(Index row) const;
    /// crossingAllowance without its four ulps of the row's magnitude: only
    /// what folding and fixing columns moved row by, so 0 on a row as loaded.
    [[nodiscard]] Real foldedRounding(Index row) const;

    /// Moves the bounds row implies on a continuous column of coefficient a
    /// outward by what folding columns rounded row's sides by, in that
    /// column's units, where that matters. The quotient takes the row's side as exact, but over a
    /// small a its rounding is no longer small: 3e-16 over 1e-8 put a bound
    /// 2.7e-8 inside the optimum, which a coefficient of 1e-6 in another row
    /// made an empty integer column (#984). The row moves by at most 1e-9:
    /// more would admit points that break it. A row as loaded is exact, and
    /// stays so: 0.1 x = 1e7 must still fix x.
    void loosenBySideError(Index row, Real a, Real& lb, Real& ub) const;
    /// Infeasibility tolerance of a row: kTol relative to its magnitude, the
    /// largest of 1, its original sides and every term folded into them. The
    /// sides carry the rounding of those terms, so an emptied row's rhs can be
    /// off zero by far more than an absolute kTol (#236).
    [[nodiscard]] Real rowTol(Index row) const { return kTol * row_scale_[row]; }
    /// An emptied row `row`: infeasible when its excess is past its
    /// slack; otherwise dropped, and past kFeasTol it marks the run to give
    /// up (#679). Returns false when infeasible.
    bool acceptEmptiedRow(const LpProblem& lp, Index row);
    /// Round bounds of an integer column, its own or ones implied for it,
    /// inward with `tol` to spare. Notes one that a hair more would have kept
    /// a unit out, if it tightens the column's bounds `col_lower` and
    /// `col_upper`.
    void roundBounds(Real& lower, Real& upper, Real tol, Real col_lower, Real col_upper);
    /// Infeasible: a row's activity misses a side by `miss`.
    void rowInfeasible(Real miss);
    /// Infeasible: a column's bounds cross.
    void columnInfeasible(Real lower, Real upper);
    /// Infeasible by integer logic (enumeration, probing, parity, the
    /// aggregator's integrality test), which has no miss to measure: doubtful
    /// only after a bound rounded by a hair or if `displaced`, when a row the
    /// verdict rests on is.
    void integerInfeasible(bool displaced);
    /// Fixings moved the row by enough that, grown through a small
    /// coefficient, it can pass the propagator's tolerance.
    bool rowDisplaced(Index row) const;
    /// How far the side that a substitution holds equation `row` at may be from
    /// where the model may hold the row (#1082).
    [[nodiscard]] Real pivotDisplacement(const LpProblem& lp, Index row) const;
    /// Whether adding `scale` times `pivot_row` to `row` carries in so much of
    /// the pivot row's displacement that, in a MIP, it may cut off a value of an
    /// integer column (#1082). `gone` is the column the caller substitutes, -1
    /// for none.
    [[nodiscard]] bool foldMovesTooFar(const LpProblem& lp, const std::vector<bool>& col_removed,
                                       Index row, Index pivot_row, Real scale, Index gone) const;
    /// What moveCarriesTooFar keeps between the calls of one pass, which may
    /// remove columns but not change a coefficient or a bound.
    struct MoveScan {
        std::vector<Real> smallest;      // each row's smallest coefficient, -1 before it is read
        std::vector<Real> direct;        // by row, the coefficients of `gone`
        std::vector<Index> direct_rows;  // the rows set in `direct`
        std::vector<Real> pending;       // by row, what the reduction being checked carries in
        std::vector<Index> pending_rows;
        std::vector<Real> here;  // by row, the most that one column carries in, in one call
        std::vector<Index> here_rows;
        Index gone = -1;
        std::int64_t work = 0;
    };
    /// The same for a further `move` of `row`'s own sides, by a fixing or by
    /// making it an equation: for `row` itself, and for the other rows of its
    /// continuous columns, which take on all `row` has moved by, over their
    /// coefficient (#1082). `gone` is the column the caller fixes, -1 for none.
    /// What it carries into the other rows is pending until settleCarries.
    [[nodiscard]] bool moveCarriesTooFar(const LpProblem& lp, const std::vector<bool>& col_removed,
                                         const std::vector<bool>& row_removed, Index row, Real move,
                                         Index gone, MoveScan& scan) const;
    /// Ends the check of one reduction: adds what it carries into other rows to
    /// row_carried_ if the reduction is `made`, and drops it if not.
    void settleCarries(MoveScan& scan, bool made);
    /// Swaps column `col`'s bounds if they cross within kTol: the model may
    /// need the column at either, or between (#1025). Its rows dropped so far
    /// are checked at both (markDroppedRowMiss). If a row dropped as redundant
    /// needs a bound the column had, it is held there instead. Crossings of
    /// one column that add up past kTol are infeasible. Called wherever a bound
    /// may have crossed.
    void absorbCrossing(LpProblem& lp, Index col);
    /// Whether the rows dropped as redundant still hold, to kFeasTol, with
    /// `col` anywhere in [lower, upper]. If so, takes from their room what
    /// that needs.
    bool redundantRowsHold(Index col, Real lower, Real upper);
    /// With `col` at `lower` or at `upper`, a row dropped into its
    /// bounds that misses by more than kFeasTol marks the run to give up,
    /// unless the replay certifies the crossing (#863).
    void markDroppedRowMiss(Index col, Real lower, Real upper);
    /// Hand back `problem` unreduced: empty postsolve stack, identity maps.
    [[nodiscard]] LpProblem giveUp(const LpProblem& problem);

    /// By column, how far the bounds absorbCrossing swapped had crossed.
    std::vector<Real> crossing_absorbed_;
    /// By row removeDominatedRows dropped: how far its least activity was above
    /// its lower side, and its greatest below its upper one. Infinite for the
    /// other rows.
    struct RowRoom {
        Real below = kInf;
        Real above = kInf;
    };
    std::vector<RowRoom> redundant_row_room_;
    /// By column, the tightest bounds those rows' room was measured at; a row
    /// dropped at looser ones has more. Infinite where none needs the bound.
    std::vector<Real> relied_lower_;
    std::vector<Real> relied_upper_;
    std::vector<Real> row_scale_;
    std::vector<Real> row_rounding_;
    /// The rounding the implied-free aggregator's substituted coefficients
    /// put into a row's activity, carried on through later folds (#692), and
    /// what chargeFixing adds.
    std::vector<Real> row_coef_rounding_;
    /// The same rounding as a relative error (#729): every coefficient a fold
    /// has produced in row r is off by at most row_coef_rel_[r] of its own
    /// magnitude, plus row_coef_rel_abs_[r] of activity that no coefficient
    /// carries (a carried error times a side, or a fixed column's
    /// displacement, see chargeFixing). Infinite once anything but
    /// the implied-free aggregator has changed one of the row's coefficients.
    std::vector<Real> row_coef_rel_;
    std::vector<Real> row_coef_rel_abs_;
    /// What chargeFixing adds alone, carried on through the folds that carry
    /// row_coef_rounding_, in a MIP with the distance between the pivot row's
    /// sides (pivotDisplacement): how far the row's sides are from where the
    /// model may hold them (#944).
    std::vector<Real> row_displacement_;
    /// What the row may move by, besides, as its continuous columns take on the
    /// moves of their other rows (#1082). Only moveCarriesTooFar reads it: once
    /// such a column is substituted, the fold charges the move itself.
    std::vector<Real> row_carried_;
    /// What postsolve may move the objective by where it holds the columns that
    /// doubletons with a width substituted to their own bounds (#1093). What a
    /// row's move costs through its other columns is not in it.
    Real objective_displacement_ = 0.0;
    /// Whether the model presolve was given has an integer column.
    bool mip_ = false;
    /// The rows dropped into a column's bounds, a list per column from its
    /// last: the bounds the row implies on the column, and its |coefficient|
    /// (#863). They are singleton rows, and the doubleton equations that
    /// eliminated another column, whose bounds they project. Merging a
    /// parallel column into it moves them as it moves the column's bounds.
    struct DroppedRow {
        Real lower;
        Real upper;
        Real scale;
        Index previous;
    };
    std::vector<DroppedRow> dropped_rows_;
    std::vector<Index> last_dropped_row_;
    /// Each coefficient's own relative error, by row << 32 | column, for the
    /// entries the aggregator has produced; absent is exact.
    std::unordered_map<std::uint64_t, Real> entry_coef_rel_;

    // Native SOS members must keep their values and positions, even when fixed.
    std::vector<bool> sos_member_;
    [[nodiscard]] bool isSosMember(Index col) const {
        return !sos_member_.empty() && sos_member_[col];
    }

    static constexpr Real kTol = 1e-8;
    /// A verdict that misses by no more than this needs a proof. kTol of
    /// activity through a coefficient of 1e-3 is 1e-5 in a column, and a
    /// second such step 1e-2; of 2859 wrong verdicts in #942's sweep, 2824
    /// miss by less.
    static constexpr Real kDoubtfulMiss = 1e-2;
    /// How far that proof moves the loaded bounds out, and how far past an
    /// integer it rounds them back: above the rounding of the input, below
    /// every feasibility tolerance.
    static constexpr Real kCertificateTol = 1e-9;

    /// Whether a column's bounds admit no point: crossed by more than kTol,
    /// or a lower bound of +inf or an upper one of -inf, which crosses no
    /// infinite opposite bound but would fix the column at infinity (#862).
    [[nodiscard]] static constexpr bool boundsCross(Real lower, Real upper) {
        return lower > upper + kTol || lower == kInf || upper == -kInf;
    }
};

/// Whether `x` holds `model`: every bound and row to 1e-6, and integral where
/// a column's type says so. This is the test every incumbent passes (#240).
/// Presolve holds its reductions to its own tolerances, so a postsolved point
/// can miss the model as loaded by more (#244); check it here before calling
/// it an answer (#257).
[[nodiscard]] bool pointHoldsModel(const LpProblem& model, std::span<const Real> x);

/// The largest amount by which `x` misses a bound or row of `model`, in model
/// units; infinite when `x` has the wrong size or a non-finite entry.
/// Integrality is not measured. Comparing it on the reduced and the
/// postsolved point tells a miss presolve added from one the solver left.
[[nodiscard]] Real pointViolation(const LpProblem& model, std::span<const Real> x);

}  // namespace mipx
