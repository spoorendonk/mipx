#pragma once

#include "mipx/branch_decision.h"
#include "mipx/core.h"

#include <cstdint>
#include <span>
#include <vector>

namespace mipx {

struct Orbitope;

/// Orbitopal fixing on full orbitopes at a tree node, with the rows ordered by
/// the node's branching decisions (Kaibel, Peinhardt and Pfetsch, "Orbitopal
/// fixing", 2011; Bendotti, Fouilhoux and Rottner, "Orbitopal fixing for the
/// full (sub-)orbitope", 2021; in the dynamic form of van Doornmalen and
/// Hojny, "A unified framework for symmetry handling", 2024).
///
/// What it keeps. The group permutes the matrix columns of a full orbitope in
/// every way. At a node, order the orbitope's rows that its path branches on
/// by their first decision. Among the images of a point under the group, the
/// node keeps those whose matrix columns, read down the ordered rows, do not
/// increase lexicographically from left to right, and the fixings below cut
/// off only points that are not such.
///
/// Why it is sound. Read the ordered rows row by row as one order of
/// variables: it only grows from a node to its children. Of the images of an
/// optimum, follow from the root the child that holds those that are
/// lexicographically largest in the child's order: they agree on its rows, so
/// on the column branched on, and fall in one child. (A column outside the
/// orbitope is one the orbitope's group does not move.) So at every node on
/// that path some image remains, and fixing keeps it, for its columns are
/// sorted. Rows whose columns cannot be fixed (not integer, or an infinite
/// bound) take their place in the order like any other, and fixing reads only
/// the rows before the first of them: sorted on all rows means sorted on
/// those. Each orbitope is a component of the generators, which move no
/// column outside it, so the group is the product of the orbitopes' groups
/// and that of the other generators: the handling of each may use its own
/// order, and orbital fixing (OrbitalFixingPropagator) may handle the others.
///
/// The fixing. Take the node's bounds on the rows read. Going right, the
/// largest column under the bounds that is no larger than the one before
/// (alpha); going left, the smallest that is no smaller than the one after
/// (beta). Every kept point has each column between its beta and its alpha,
/// so where the two agree from the first row read down, the column is fixed
/// there, and at the first row where they differ it lies between them. When
/// no such column exists the node keeps no point.
///
/// As with orbital fixing, the fixings come from branching decisions alone and
/// reach conflict analysis without a reason, so a conflict falls back to the
/// whole path, and its clause holds only in the tree that learned it. That is
/// enough: the clause holds every decision of the node's path, so it acts only
/// in that node's subtree, whose orders extend the node's; an in-tree restart
/// keeps every open node with its path, so no order changes; and a root
/// restart clears the clauses and detects again.
class OrbitopalFixingPropagator {
public:
    /// Reusable work arrays, one set per thread.
    struct Scratch {
        /// A row on the path, and an orbitope whose order has reached a row it
        /// cannot read, each marked with the call's epoch.
        std::vector<std::uint32_t> row_mark;
        std::vector<std::uint32_t> closed_mark;
        std::uint32_t epoch = 0;
        /// The rows read on the path, in the order of their first decision.
        std::vector<Index> path_rows;
        /// alpha and beta of one orbitope, ordered row by matrix column.
        std::vector<Real> alpha;
        std::vector<Real> beta;
        std::vector<Real> lo;
        std::vector<Real> hi;
    };

    /// What one call did.
    struct Result {
        /// False when the node's bounds hold no point that fixing keeps.
        bool feasible = true;
        /// Columns whose bounds it tightened.
        Index fixed = 0;
        /// Entries of the orbitopes and the path it visited.
        std::uint64_t work = 0;
    };

    /// Take the orbitopes and the column data of the model they are symmetries
    /// of. An orbitope is kept when its first row has integer columns with
    /// finite bounds, so that some row can be read.
    void load(std::span<const Orbitope> orbitopes, std::span<const Real> lower,
              std::span<const Real> upper, std::span<const VarType> types);
    void clear();
    [[nodiscard]] bool empty() const { return orbitope_cols_.empty(); }
    /// The orbitopes kept.
    [[nodiscard]] Index numOrbitopes() const { return static_cast<Index>(orbitope_cols_.size()); }
    /// Whether `col` is in an orbitope kept: the generators that move it belong
    /// to that orbitope's group.
    [[nodiscard]] bool handles(Index col) const {
        return col >= 0 && col < static_cast<Index>(handled_.size()) && handled_[col] != 0;
    }

    /// Tighten in `lower` and `upper` the bounds that the path's ordered rows
    /// allow, and append each column changed to `tightened`.
    Result apply(std::span<const BranchDecision> path, std::span<Real> lower, std::span<Real> upper,
                 std::vector<Index>& tightened, Scratch& scratch) const;

private:
    /// One orbitope's ordered rows: alpha and beta, then the fixing.
    Result fixOrbitope(Index orbitope, std::span<const Index> rows, std::span<Real> lower,
                       std::span<Real> upper, std::vector<Index>& tightened,
                       Scratch& scratch) const;

    /// For each column, its row among those of the orbitopes kept, or -1.
    std::vector<Index> row_of_;
    std::vector<char> handled_;
    /// For each row, its orbitope, whether it can be read, and the start of
    /// its columns in row_cols_, one per matrix column.
    std::vector<Index> row_orbitope_;
    std::vector<char> row_readable_;
    std::vector<Index> row_start_;
    std::vector<Index> row_cols_;
    /// For each orbitope kept, its matrix columns.
    std::vector<Index> orbitope_cols_;
};

}  // namespace mipx
