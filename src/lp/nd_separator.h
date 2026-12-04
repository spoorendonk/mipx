#pragma once

#include "mipx/core.h"

#include <cstdint>
#include <span>
#include <vector>

namespace mipx::detail {

/// A node's side of a vertex separator.
enum class NdSide : std::uint8_t { Part0 = 0, Part1 = 1, Separator = 2 };

/// A small vertex separator of a graph, found by multilevel bisection in the
/// spirit of METIS's node bisection (Karypis & Kumar, "A fast and high quality
/// multilevel scheme for partitioning irregular graphs", SIAM J. Sci. Comput.
/// 20(1), 1998): coarsen by heavy-edge matching (and matching nodes that
/// share a neighbour when that leaves too many unmatched), separate the
/// coarsest graph from a few grown bisections, then project the separator
/// back level by level and refine it at each with a vertex-separator
/// Fiduccia-Mattheyses pass. No edge joins Part0 to Part1, and neither part
/// weighs more than 60% of the graph unless no refinement could balance it.
///
/// The graph is given by both directions of every edge in compressed form,
/// without self-loops or duplicates: node u's neighbours are
/// neighbours[starts[u] .. starts[u + 1]). `seed` drives the random visiting
/// orders; the same input and seed give the same labels on every platform.
std::vector<NdSide> ndSeparator(Index n, std::span<const Index> starts,
                                std::span<const Index> neighbours, std::uint64_t seed);

}  // namespace mipx::detail
