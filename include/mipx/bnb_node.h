#pragma once

#include "mipx/branch_decision.h"
#include "mipx/core.h"
#include "mipx/cut_pool.h"
#include "mipx/deadline.h"
#include "mipx/lp_solver.h"

#include <algorithm>
#include <array>
#include <cstdint>
#include <map>
#include <memory>
#include <optional>
#include <set>
#include <span>
#include <vector>

namespace mipx {

/// Bounds that an ancestor's propagation and reduced-cost fixing found (#928).
/// They hold for every point below it that is better than `cutoff`, but no
/// conflict can name a reason for them. A list holds only what its node found
/// beyond the list that the node itself started from, its `parent` (#929).
struct InheritedBounds {
    /// One side of a column, the lower one at code 2 * col, the upper one at
    /// 2 * col + 1. On large trees these are most of the memory, so a value
    /// takes 4 bytes; `wide` has those that do not fit.
    struct Bound {
        std::uint32_t code;
        std::int32_t value;
    };
    struct WideBound {
        std::uint32_t code;
        Real value;
    };
    /// Longest chain of lists. The next one holds all bounds again, so that
    /// reading and freeing a chain stay bounded in a deep tree.
    static constexpr Int kMaxLinks = 256;

    std::vector<Bound> bounds;
    std::vector<WideBound> wide;
    /// Those of them that reduced-cost fixing set, with the value it gave, for
    /// the counts of MipConflictStats::Replays. Empty without the counts.
    std::vector<WideBound> reduced_cost;
    Real cutoff = kInf;
    std::shared_ptr<const InheritedBounds> parent;
    Int links = 1;

    void add(std::uint32_t code, Real value);
    /// Calls visit(code, value) for each bound of this list alone.
    template <typename Visit>
    void visitOwn(Visit visit) const {
        for (const auto& [code, value] : bounds) {
            visit(code, static_cast<Real>(value));
        }
        for (const auto& [code, value] : wide) {
            visit(code, value);
        }
    }
    /// Tighten lower/upper to the bounds of this list and of those it builds on.
    void tighten(std::span<Real> lower, std::span<Real> upper) const;
};

/// A cut that the serial tree added to the LP, nonbasic in a node's basis (#952).
struct TreeRowStatus {
    std::shared_ptr<const Cut> cut;
    BasisStatus status;
};

/// A basis as an open node keeps it: a byte a status, where BasisStatus takes 4.
/// On models with many columns it is most of the node's memory (#1215).
class StoredBasis {
public:
    StoredBasis() = default;
    explicit StoredBasis(std::span<const BasisStatus> basis) : statuses_(basis.size()) {
        std::ranges::transform(basis, statuses_.begin(), [](BasisStatus status) {
            return static_cast<std::uint8_t>(status);
        });
    }

    bool empty() const { return statuses_.empty(); }
    std::size_t size() const { return statuses_.size(); }

    /// Replaces what `basis` holds.
    void copyTo(std::vector<BasisStatus>& basis) const {
        basis.resize(statuses_.size());
        std::ranges::transform(statuses_, basis.begin(), [](std::uint8_t status) {
            return static_cast<BasisStatus>(status);
        });
    }

    bool operator==(const StoredBasis&) const = default;

private:
    std::vector<std::uint8_t> statuses_;
};

/// A node in the branch-and-bound tree.
struct BnbNode {
    Int id = -1;
    Int parent_id = -1;
    Int depth = 0;
    Real lp_bound = -kInf;
    Real estimate = -kInf;
    bool is_solved = false;
    bool is_pruned = false;

    /// Branching decision that created this node (from parent).
    BranchDecision branch;

    /// The parent's LP value of branch.variable and the parent's LP
    /// objective. When this node's LP is solved, the objective gain over
    /// parent_objective, divided by the distance from branch_value to
    /// branch.bound, is a tree-observed pseudocost sample for that variable
    /// and direction (#199).
    Real branch_value = 0.0;
    Real parent_objective = -kInf;

    /// Basis snapshot for warm-starting LP.
    StoredBasis basis;
    Index basis_rows = 0;
    /// Of the serial tree's own rows, past basis_rows, the ones that are not
    /// basic in the basis (#952).
    std::vector<TreeRowStatus> tree_rows;

    /// Bound changes accumulated from root to this node.
    std::vector<BranchDecision> bound_changes;

    /// Tighter bounds than bound_changes and the global ones give, shared by
    /// siblings. Null for none.
    std::shared_ptr<const InheritedBounds> inherited_bounds;

    /// Local cuts inherited along this subtree branch.
    std::vector<Cut> local_cuts;

    /// Fingerprint of the bounds learned clauses tightened in the LP for
    /// parent_objective, 0 for none.
    std::uint64_t parent_clause_bounds = 0;
};

/// Node selection policies.
enum class NodePolicy {
    BestFirst,
    DepthFirst,
    BestEstimate,
    DepthBiased,
    /// Half LP bound, half estimate (the bound alone without an estimate), ties
    /// to the deeper node: the key of HiGHS's HighsNodeQueue::popBestNode.
    HybridEstimate,
};

/// Priority queue for branch-and-bound nodes.
class NodeQueue {
public:
    explicit NodeQueue(NodePolicy policy = NodePolicy::BestFirst, bool compact_indexes = false);

    /// Add a node to the queue. Assigns a unique id and returns it.
    Int push(BnbNode node);

    /// Remove and return the next node to process.
    BnbNode pop();

    /// ID selected by the current policy. Requires a nonempty queue.
    Int nextId() const { return nextId(policy_); }
    /// The same for another policy than the queue's own.
    Int nextId(NodePolicy policy) const;

    /// The queued node with this id, or nullptr. Valid until it is removed.
    const BnbNode* find(Int id) const;

    /// Optional cap for queued node and branch bound visits.
    struct IncumbentScanBudget {
        Deadline deadline;
        std::uint64_t work_left;
        std::uint64_t visits = 0;
        bool stopped = false;

        bool visit();
    };

    /// Lowest ID whose branch bounds accept the incumbent. Integer columns use
    /// rounded values and native SOS2 fixings use the actual support values.
    std::optional<Int> incumbentCompatibleId(std::span<const Real> incumbent,
                                             std::span<const VarType> types,
                                             IncumbentScanBudget* budget = nullptr) const;

    /// Remove and return the node with the given id, or nullopt when it is no
    /// longer queued (for example after prune() dropped it). Used by the serial
    /// plunge phase to dive into a specific child without bypassing the queue.
    std::optional<BnbNode> popById(Int id);

    /// Best (lowest) LP bound in the queue.
    Real bestBound() const;

    Int size() const;
    bool empty() const;
    /// The share of the tree still queued: 2^-depth summed over the nodes.
    Real openWeight() const { return nodes_.empty() ? 0.0 : open_weight_; }
    void setPolicy(NodePolicy policy) { policy_ = policy; }

    /// Remove nodes with bound >= cutoff.
    void prune(Real cutoff);
    /// Remove nodes with bound >= cutoff and return their queue IDs.
    std::vector<Int> pruneWithIds(Real cutoff);

    template <typename Visit>
    void visitQueuedNodes(Visit visit) const {
        for (const auto& entry : nodes_) {
            visit(entry.second.node);
        }
    }

    NodePolicy policy() const { return policy_; }

private:
    struct NodeKey {
        Int id = -1;
        Real lp_bound = kInf;
        Real estimate = kInf;
        Int depth = 0;
    };

    struct BestBoundLess {
        bool operator()(const NodeKey& a, const NodeKey& b) const;
    };
    struct BestFirstLess {
        bool operator()(const NodeKey& a, const NodeKey& b) const;
    };
    struct DepthFirstLess {
        bool operator()(const NodeKey& a, const NodeKey& b) const;
    };
    struct BestEstimateLess {
        bool operator()(const NodeKey& a, const NodeKey& b) const;
    };
    struct DepthBiasedLess {
        bool operator()(const NodeKey& a, const NodeKey& b) const;
    };
    struct HybridEstimateLess {
        bool operator()(const NodeKey& a, const NodeKey& b) const;
    };

    struct CompactIndexes {
        static constexpr std::size_t kOrders = 6;

        struct Entry {
            NodeKey key;
            std::array<Int, kOrders> positions{};
        };

        template <std::size_t Order, typename Less>
        struct Heap {
            std::vector<Int> slots;

            void insert(std::vector<Entry>& entries, Int slot);
            void erase(std::vector<Entry>& entries, Int slot);
            void repair(std::vector<Entry>& entries, std::size_t position);
        };

        std::vector<Entry> entries;
        Heap<0, BestBoundLess> best_bound;
        Heap<1, BestFirstLess> best_first;
        Heap<2, DepthFirstLess> depth_first;
        Heap<3, BestEstimateLess> best_estimate;
        Heap<4, DepthBiasedLess> depth_biased;
        Heap<5, HybridEstimateLess> hybrid_estimate;

        // A vacant entry links to the next vacant slot through positions[0].
        static constexpr Int kNoSlot = -1;
        Int free_slot = kNoSlot;

        void prepareInsert();
        Int insert(const NodeKey& key);
        void erase(Int slot);
        Int nextId(NodePolicy policy) const;
        Real bestBound() const;
    };

    struct StoredNode {
        BnbNode node;
        Int compact_slot = CompactIndexes::kNoSlot;
    };

    [[nodiscard]] static NodeKey makeKey(const BnbNode& node);
    void insertNode(BnbNode node);

    void eraseNode(std::map<Int, StoredNode>::iterator it);

    NodePolicy policy_;
    std::map<Int, StoredNode> nodes_;
    std::set<NodeKey, BestBoundLess> best_bound_;
    std::set<NodeKey, BestFirstLess> best_first_;
    std::set<NodeKey, DepthFirstLess> depth_first_;
    std::set<NodeKey, BestEstimateLess> best_estimate_;
    std::set<NodeKey, DepthBiasedLess> depth_biased_;
    std::set<NodeKey, HybridEstimateLess> hybrid_estimate_;
    std::optional<CompactIndexes> compact_;
    Int next_id_ = 0;
    Real open_weight_ = 0.0;  // openWeight(), kept by every insertion and removal.
};

}  // namespace mipx
