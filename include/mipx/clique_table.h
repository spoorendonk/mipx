#pragma once

#include "mipx/conflict_graph.h"
#include "mipx/core.h"
#include "mipx/cut_pool.h"
#include "mipx/lp_problem.h"

#include <algorithm>
#include <cstdint>
#include <limits>
#include <span>
#include <vector>

namespace mipx {

/// Persistent clique table with maximal clique detection, merging,
/// and subsumption.
class CliqueTable {
public:
    CliqueTable() = default;

    /// Build the clique table from problem data and conflict graph.
    /// Detects maximal cliques via greedy extension from the conflict graph.
    /// Also extracts cliques from SOS1 constraints.
    /// Over ConflictGraph::kUnlimitedBinaries binaries, or with @p known, the
    /// literals stored and the entries read are limited, by counts and not by
    /// time; a build that reaches a limit keeps the cliques it has
    /// (truncated()).
    /// @p known are cliques valid for @p problem from elsewhere, such as
    /// presolve's probing; those with a column the graph does not track, or
    /// with fewer than two literals, are left out. The graph should have them
    /// too (ConflictGraph::addCliques), for the extensions to use them.
    void build(const LpProblem& problem, const ConflictGraph& graph,
               std::span<const Clique> known = {});

    /// Extract cliques from a new cut added to the pool.
    /// Returns the number of new cliques found. With @p complemented also from
    /// a cut whose terms of coefficient -1 stand for complemented literals.
    Int extractFromCut(const Cut& cut, const LpProblem& problem, const ConflictGraph& graph,
                       bool complemented = false);

    /// Undo appends since a saved numCliques(), before merging or subsumption.
    void truncate(Index count);

    /// Number of cliques stored.
    [[nodiscard]] Index numCliques() const { return static_cast<Index>(cliques_.size()); }

    /// Number of literals the cliques hold together.
    [[nodiscard]] std::int64_t numLiterals() const { return num_literals_; }

    /// Entries of the graph and of the cliques read so far to build the table.
    [[nodiscard]] std::int64_t numReads() const { return reads_; }

    /// True when a limit stopped an extension or a subsumption, so that
    /// cliques may be missing, not maximal, or held in others.
    [[nodiscard]] bool truncated() const { return truncated_; }

    /// Access a clique by index.
    [[nodiscard]] const Clique& clique(Index i) const { return cliques_[i]; }

    /// Return all clique indices containing a given literal.
    [[nodiscard]] std::span<const Index> cliquesOf(Literal lit) const;

    /// Perform clique merging and subsumption.
    /// Removes cliques that are subsets of other cliques.
    /// Returns the number of cliques removed.
    /// Give the first clique added since the last call as @p from to compare
    /// only those and later ones with the table.
    Int mergeAndSubsume(Index from = 0);

    /// Separate violated clique cover inequalities from the current LP solution.
    /// Returns the number of cuts added to the pool.
    Int separateCliqueCover(const LpProblem& problem, std::span<const Real> primals, CutPool& pool,
                            Real min_violation = 1e-5, Int max_cuts = 50) const;

    /// Get objective cliques from 0-1 knapsack analysis of the objective.
    /// These identify sets of variables where at most one should be 1
    /// based on objective function structure.
    [[nodiscard]] std::vector<Clique> findObjectiveCliques(const LpProblem& problem,
                                                           const ConflictGraph& graph) const;

    /// Clique partitioning for branching: partition binary variables into
    /// clique covers. Returns a vector of cliques covering the fractional
    /// binary variables.
    [[nodiscard]] std::vector<Clique> cliquePartition(std::span<const Real> primals,
                                                      const LpProblem& problem) const;

    /// Propagate cliques: if a literal in a clique is fixed to 1,
    /// fix all other literals to 0. Returns false if infeasibility detected.
    /// Outputs the (col, new_lower, new_upper) tuples for tightened variables.
    struct BoundUpdate {
        Index col = -1;
        Real new_lower = -kInf;
        Real new_upper = kInf;
        Index clique = -1;
        Index fixed_one = -1;  // Literal forcing this update, or -1 for an equality.
        Index target = -1;     // Literal in the clique whose bound moves.
    };
    struct PropagationFailure {
        Index clique = -1;
        Index fixed_one = -1;
        Index other_one = -1;  // Both -1 when every literal is false in an equality.
        BoundUpdate crossing;
    };
    bool propagate(std::span<const Real> lower, std::span<const Real> upper,
                   std::vector<BoundUpdate>& updates, PropagationFailure* failure = nullptr) const;

    /// Scan at most one sweep, charging one visit per clique and advancing next.
    bool propagateWithBudget(std::span<const Real> lower, std::span<const Real> upper,
                             std::vector<BoundUpdate>& updates, PropagationFailure* failure,
                             Int& visits_left, Index& next) const;

    /// Clique substitutions in presolve: identify variables that can be
    /// eliminated via clique structure. Returns pairs (eliminated_var,
    /// substitute_var) where eliminated_var = 1 - substitute_var within a
    /// 2-clique.
    struct Substitution {
        Index eliminated;
        Index substitute;
        bool complement;  // eliminated = complement ? (1 - substitute)
                          //                         : substitute
    };
    [[nodiscard]] std::vector<Substitution> findSubstitutions(const LpProblem& problem) const;

private:
    friend class DomainPropagator;
    bool propagateImpl(std::span<const Real> lower, std::span<const Real> upper,
                       std::vector<BoundUpdate>& updates, PropagationFailure* failure,
                       Int* visits_left, Index& next, std::span<const Index> selected = {}) const;

    /// Literals a table may hold: this, plus ten per nonzero of the model, as
    /// presolve's table (PresolveCliqueTable::setMaxEntries).
    static constexpr std::int64_t kMinLiteralLimit = 2'000'000;
    /// Entries read by the extensions of a build, by the extension of one
    /// cut, and by one subsumption.
    static constexpr std::int64_t kMaxBuildReads = 100'000'000;
    static constexpr std::int64_t kMaxCutReads = 10'000'000;
    static constexpr std::int64_t kMaxSubsumptionReads = 100'000'000;
    /// Entries read by all the work on a table after its build.
    static constexpr std::int64_t kMaxLaterReads = 500'000'000;

    /// The value of reads_ at which work given @p reads more has to stop.
    [[nodiscard]] std::int64_t readLimit(std::int64_t reads) const {
        return limited_ ? std::min(reads_ + reads, last_read_)
                        : std::numeric_limits<std::int64_t>::max();
    }

    /// Greedy extension of a partial clique to a maximal clique, until
    /// reads_ reaches @p read_limit.
    void extendClique(Clique& clique, const ConflictGraph& graph, std::int64_t read_limit);

    /// Add a clique, maintaining the literal-to-clique index.
    void addClique(Clique clique);

    /// All stored cliques.
    std::vector<Clique> cliques_;

    /// For each literal (indexed by literal id), the list of clique indices
    /// containing it.
    std::vector<std::vector<Index>> lit_to_cliques_;

    /// Number of original binary variables (for sizing lit_to_cliques_).
    Index num_cols_ = 0;

    /// Per column: whether the graph the table was built from tracks it as
    /// binary.
    std::vector<bool> binary_;

    std::int64_t num_literals_ = 0;
    bool limited_ = true;
    std::int64_t max_literals_ = kMinLiteralLimit;
    std::int64_t reads_ = 0;
    /// The value of reads_ at which all work stops, set at the build's end.
    std::int64_t last_read_ = std::numeric_limits<std::int64_t>::max();
    bool truncated_ = false;

    /// extendClique's arrays over the graph's literals and rows, kept from
    /// one call to the next.
    struct Scratch {
        std::vector<std::uint32_t> mark;
        std::uint32_t stamp = 0;
        std::vector<Index> members;
        std::vector<Real> smallest;
        std::vector<Index> candidates;
    };
    Scratch scratch_;
};

}  // namespace mipx
