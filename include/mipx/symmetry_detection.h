#pragma once

#include "mipx/core.h"

#include <cstdint>
#include <vector>

namespace mipx {

struct LpProblem;

/// Limits of detectSymmetry(). Both count work, not wall clock, so what it
/// finds does not depend on the machine's load.
struct SymmetryDetectionOptions {
    /// Steps it may take before it stops with what it has found: one step is
    /// one entry of an adjacency list scanned, one vertex moved or compared.
    // Calibrated in #1051: on the presolved models of #968's 89 and #1043's
    // four the most was 8.3e7 steps (neos-4722843-widden; 3.7e8 unpresolved),
    // and the slowest rate measured, 1.3e8 steps a second on one thread,
    // makes the limit about 7.5 s, under the bar of 13.6 s.
    std::uint64_t work_limit = 1'000'000'000;
    /// Dead ends below one candidate image of a vertex before that image is
    /// given up. The search for an image tries the first path's own vertex
    /// first at every level, so an image that exists is almost always found
    /// on the first descent; this bounds the search for one that does not.
    Int candidate_dead_ends = 64;
};

/// One generator of the group, on the columns only: column cols[k] goes to
/// images[k]. A column not listed is fixed.
struct ColumnPermutation {
    std::vector<Index> cols;
    std::vector<Index> images;
};

/// A full orbitope: the columns of a rows x cols matrix (row-major in
/// columns), whose matrix columns the group permutes in every way.
struct Orbitope {
    Index rows = 0;
    Index cols = 0;
    std::vector<Index> columns;
};

/// What detectSymmetry() found. Every generator is a symmetry of the model.
struct SymmetryDetectionResult {
    /// Not run: the model has SOS sets or indicator rows, which the graph
    /// does not encode.
    bool skipped = false;
    /// It stopped at SymmetryDetectionOptions::work_limit, so the group can
    /// be larger than its generators make.
    bool work_limit_reached = false;
    /// Images given up after SymmetryDetectionOptions::candidate_dead_ends
    /// dead ends. When it is not zero the group can also be larger than its
    /// generators make.
    Index candidates_given_up = 0;
    std::uint64_t work = 0;
    /// Generators that move a column. Generators that move rows only are
    /// used in the search but not reported.
    std::vector<ColumnPermutation> generators;
    /// The column orbits of two or more columns, each sorted, ordered by
    /// their first column.
    std::vector<std::vector<Index>> orbits;
    /// The columns in those orbits.
    Index columns_moved = 0;
    std::vector<Orbitope> orbitopes;
};

/// The symmetry group of a MIP: permutations of its columns and rows
/// that keep the costs, bounds, types, sides and coefficients. The solve uses
/// it for orbital fixing (MipSolver::setAutoOrbitalFixing and
/// MipSolver::setOrbitalFixing), orbitopal fixing and fixing by symmetry.
///
/// The usual method, written for mipx: a graph with a vertex per column and
/// per row, an edge per nonzero coloured by its coefficient, and vertices
/// coloured by cost, bounds and type or by sides, all compared exactly. Colour
/// refinement makes the partition equitable; individualising a vertex of the
/// first non-singleton cell and refining again, down to a discrete partition,
/// makes the first path. Generators come from searching, at each level of
/// that path from the deepest up, for an automorphism that fixes the path's
/// earlier vertices and maps its vertex there to another of its cell. The
/// orbits of the generators found so far prune the images to try, and a
/// candidate is checked as an automorphism, edge by edge, as soon as the two
/// partitions differ only in singletons, so most generators are found right
/// after their first refinement.
[[nodiscard]] SymmetryDetectionResult detectSymmetry(const LpProblem& problem,
                                                     const SymmetryDetectionOptions& options = {});

}  // namespace mipx
