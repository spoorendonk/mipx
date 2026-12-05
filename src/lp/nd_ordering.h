#pragma once

#include "mipx/core.h"
#include "mipx/deadline.h"

#include <span>
#include <vector>

namespace mipx::detail {

/// What one ordering run did, for tests and diagnostics.
struct NdInfo {
    Index max_depth = 0;      // bisections above the deepest subgraph
    Index depth_limited = 0;  // subgraphs left whole at the depth limit
    Index unsplit = 0;        // subgraphs left whole as no separator split them well
    Index filled_more = 0;    // dissections undone as they filled more than AMD (#671)
};

/// Nested dissection ordering: bisect at a multilevel vertex separator
/// (ndSeparator, #633), dissect both parts recursively and number the
/// separator after them. A subgraph is split into its connected components
/// before it is bisected. One of at most 64 nodes is left whole, and so is
/// one still larger after ndMaxDepth(n) bisections, so the recursion is
/// logarithmic in n whatever the graph (#629), and one whose best separator
/// is larger than its smaller part or than a fifth of its nodes. A bisected
/// subgraph is also left whole, bottom-up, when constrained AMD on it alone
/// (its neighbours outside numbered last) fills fewer of its columns than its
/// dissection does (#671), so on a connected graph without dense nodes the
/// fill is AMD's or, up to AMD's tie-breaking, less. Dense nodes (AMD's rule) are taken out first
/// and numbered last. The parts, separators and dense nodes become the
/// constraint blocks of one constrained AMD (AmdOptions::constraint) over the
/// whole graph, which orders within each block. The order is deterministic.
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
