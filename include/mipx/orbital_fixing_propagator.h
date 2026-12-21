#pragma once

#include "mipx/branch_decision.h"
#include "mipx/core.h"

#include <cstdint>
#include <span>
#include <vector>

namespace mipx {

struct ColumnPermutation;

/// Orbital fixing with stabilizers at a tree node, from the branching
/// decisions on its path alone (Margot, "Exploiting orbits in symmetric ILP",
/// 2003; Ostrowski, Linderoth, Rossi and Smriglio, "Orbital branching", 2011;
/// in the lexicographic form of van Doornmalen and Hojny, "A unified framework
/// for symmetry handling", 2024).
///
/// Why it is sound. Order the columns a path branches on by the depth of their
/// first decision. Of the images of an optimum under the group, follow from
/// the root the child that holds those with the largest value of the column
/// branched on: at every node on that path some image remains, and each is
/// lexicographically largest of all the images on the node's branched columns.
/// So a node may cut off every point that some group element makes larger
/// there, and the fixings below do only that. A column of the path is fixed at
/// its lower bound (B0) or at its upper bound (B1) by the path, or neither.
/// Take the generators that map B1 onto itself and move no column of the
/// third kind. For an element g of the group they make, g(x) is at least x on
/// every branched column, so if g maps column i to a column j of B0 and x_i is
/// above its lower bound, g(x) is larger than x at j: every column in the
/// orbit of a column of B0 can be fixed at its lower bound.
///
/// The argument needs the tree to keep every point that is no worse than the
/// incumbent and solves the model the generators are symmetries of, apart
/// from what nodes on the point's own path cut off. Bounds and clauses that
/// a node derives from its own bounds keep that; a conflict that names fewer
/// branching decisions than its path does not, unless it rests on bounds that
/// are explained by the model and the decisions it names. Nodes hand these
/// fixings to conflict analysis as bounds without a reason, so it falls back
/// to the whole path. Such a clause holds only in the tree that learned it,
/// whose other nodes it never cuts into: a tree that branched in another
/// order could hold its point in the region the clause removes. So the
/// clauses must not outlive the tree, and a new tree must detect again.
class OrbitalFixingPropagator {
public:
    /// Reusable work arrays, one set per thread.
    struct Scratch {
        /// A column on the path, a column reached, a generator refused: each
        /// marked with the call's epoch.
        std::vector<std::uint32_t> col_mark;
        std::vector<std::uint32_t> visit_mark;
        std::vector<std::uint32_t> gen_mark;
        std::vector<signed char> col_kind;
        std::vector<Real> path_lower;
        std::vector<Real> path_upper;
        std::vector<Index> path_cols;
        std::vector<Index> queue;
        std::uint32_t epoch = 0;
    };

    /// What one call did.
    struct Result {
        /// False when a column must be fixed at its lower bound but the node's
        /// lower bound is above it: the node holds no point to keep.
        bool feasible = true;
        /// Columns whose upper bound it lowered.
        Index fixed = 0;
        /// Entries of the generators and columns it visited.
        std::uint64_t work = 0;
    };

    /// Take the generators and the column data of the model they are
    /// symmetries of. Only integer columns with finite bounds are fixed.
    void load(std::span<const ColumnPermutation> generators, std::span<const Real> lower,
              std::span<const Real> upper, std::span<const VarType> types);
    void clear();
    [[nodiscard]] bool empty() const { return num_generators_ == 0; }
    [[nodiscard]] Index numGenerators() const { return num_generators_; }

    /// Lower the upper bound in `upper` of every column that the path's
    /// decisions allow to fix, given the node's bounds `lower` and `upper`,
    /// and append each to `tightened`.
    Result apply(std::span<const BranchDecision> path, std::span<const Real> lower,
                 std::span<Real> upper, std::vector<Index>& tightened, Scratch& scratch) const;

private:
    enum Kind : signed char { kNone = 0, kAtLower = 1, kAtUpper = 2, kOther = 3 };

    [[nodiscard]] bool fixable(Index col) const;

    Index num_cols_ = 0;
    Index num_generators_ = 0;
    /// For each column, the generators that move it and its image under each,
    /// in compressed rows.
    std::vector<Index> moves_start_;
    std::vector<Index> moves_gen_;
    std::vector<Index> moves_image_;
    std::vector<Real> lower_;
    std::vector<Real> upper_;
    std::vector<VarType> types_;
};

}  // namespace mipx
