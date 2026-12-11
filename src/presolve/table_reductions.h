#pragma once

#include "mipx/core.h"
#include "mipx/lp_problem.h"

#include <cstdint>
#include <vector>

namespace mipx {

/// What a presolve pass over the clique table (the enumeration, #715, and
/// probing, #726) hands back to presolve: HiGHS's domain and clique table
/// after its finaliseProbing.
struct TableReductions {
    /// Column bounds valid for every feasible point of the problem: the
    /// input bounds, tightened by the pass and by propagating its
    /// tightenings. Sized to the problem's columns.
    std::vector<Real> lower;
    std::vector<Real> upper;
    /// Presolve applies the integer columns' bounds, and of the continuous
    /// columns only these, by increasing column: the bounds probing's hull
    /// of two probes set, which the rows do not imply, one side each (the
    /// other side is infinite). A continuous column's propagated bound is
    /// implied by the rows; HiGHS's finaliseProbing applies those its domain
    /// accepted (a tightening of at least 30% of the range), which the
    /// propagator here does not filter, so none is applied.
    struct HullBound {
        Index col = -1;
        Real lower = -kInf;
        Real upper = kInf;
    };
    std::vector<HullBound> continuous_hulls;
    /// x_substcol = offset + scale x_staycol, x_staycol binary: probing's
    /// implication substitutions (HiGHS's HighsSubstitution), a non-binary
    /// column that both probes of a binary fix, at different values. In the
    /// order to apply them, before the clique table's. Empty without probing.
    struct ImpliedSubstitution {
        Index substcol = -1;
        Index staycol = -1;
        Real offset = 0.0;
        Real scale = 0.0;
    };
    std::vector<ImpliedSubstitution> implied_substitutions;
    /// The pass proved the problem infeasible. The bounds are then
    /// meaningless.
    bool infeasible = false;
    /// The deadline passed. The bounds hold what the pass had found.
    bool stopped_at_deadline = false;
    /// Row visits of the call's propagation (DomainPropagator's unit); left
    /// at 0 when the call proves the problem infeasible.
    std::uint64_t row_visits = 0;
    /// x_substcol = x_replace (or 1 - x_replace when complement): the clique
    /// table's substitutions whose columns the bounds leave unfixed, in the
    /// order to apply them. Empty without a table.
    struct Substitution {
        Index substcol = -1;
        Index replace = -1;
        bool complement = false;
    };
    std::vector<Substitution> substitutions;
    /// With clique merging (#741): the set packing rows a merged clique
    /// dominates or a recorded substitution makes redundant (HiGHS's
    /// getDeletedRows; the latter only once the substitutions of the table
    /// are all applied), and the literals lifted into
    /// rows (getCliqueExtensions), x_col, or 1 - x_col when complement.
    /// Empty without merging.
    std::vector<Index> deleted_rows;
    struct Lifted {
        Index row = -1;
        Index col = -1;
        bool complement = false;
    };
    std::vector<Lifted> lifted;
};

/// Which of the problem's rows a pass reads into its clique table: HiGHS's
/// extractCliques of prepareProbing and finaliseProbing (#734).
enum class CliqueExtraction {
    kNone,
    /// HiGHS's first call: every row, before the pass (and before the
    /// enumeration's rows are scored).
    kAllRows,
    /// HiGHS's later calls: only the set packing and partitioning rows,
    /// after the pass.
    kSetPacking,
};

}  // namespace mipx
