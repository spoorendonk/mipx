#pragma once

#include "mipx/core.h"
#include "mipx/deadline.h"

#include <span>
#include <vector>

namespace mipx::detail {

/// What one ordering run did, for tests and diagnostics.
struct NdInfo {
    Index max_depth = 0;      // bisections above the deepest subgraph
    Index depth_limited = 0;  // subgraphs AMD ordered at the depth limit
};

/// Nested dissection ordering: bisect by breadth-first level sets, order both
/// halves recursively and number the separator last; subgraphs of at most 64
/// nodes are ordered by AMD. A subgraph is split into its connected components
/// before it is bisected, and one still larger than 64 nodes after
/// ndMaxDepth(n) bisections is ordered by AMD, so the recursion is
/// logarithmic in n whatever the graph (#629).
///
/// The pattern is a symmetric matrix's in compressed columns: either triangle
/// or both, duplicates and the diagonal ignored; col_starts has n + 1 entries
/// and every row index lies in [0, n). On return perm[k] is the k-th node to
/// eliminate and iperm its inverse. Returns false, with perm and iperm not an
/// ordering, when `deadline` passes or its stop flag is raised (checked once
/// per subgraph, and by AMD once per pivot); always true without a deadline.
bool ndOrder(Index n, std::span<const Index> col_starts, std::span<const Index> row_indices,
             std::vector<Index>& perm, std::vector<Index>& iperm, const Deadline& deadline = {},
             NdInfo* info = nullptr);

/// The most bisections above a subgraph of a graph with n nodes: four times
/// the bits of n. Halving from n down to 64 takes about log2(n) - 6; the rest
/// leaves room for uneven splits.
[[nodiscard]] Index ndMaxDepth(Index n);

}  // namespace mipx::detail
