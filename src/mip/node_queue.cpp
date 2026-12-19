#include "mipx/bnb_node.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace mipx {

NodeQueue::NodeQueue(NodePolicy policy, bool compact_indexes) : policy_(policy) {
    if (compact_indexes)
        // A value, as Clang takes a nested class with default member initializers
        // for not default constructible where the class declares the optional.
        compact_.emplace(CompactIndexes{});
}

namespace {

bool finiteLess(Real a, Real b) {
    const bool a_nan = std::isnan(a);
    const bool b_nan = std::isnan(b);
    if (a_nan || b_nan) {
        if (a_nan == b_nan)
            return false;
        return !a_nan;
    }
    return a < b;
}

bool orderedRealLess(Real a, Real b) {
    if (finiteLess(a, b))
        return true;
    if (finiteLess(b, a))
        return false;
    return false;
}

}  // namespace

bool NodeQueue::BestBoundLess::operator()(const NodeKey& a, const NodeKey& b) const {
    if (orderedRealLess(a.lp_bound, b.lp_bound))
        return true;
    if (orderedRealLess(b.lp_bound, a.lp_bound))
        return false;
    return a.id < b.id;
}

bool NodeQueue::BestFirstLess::operator()(const NodeKey& a, const NodeKey& b) const {
    if (orderedRealLess(a.lp_bound, b.lp_bound))
        return true;
    if (orderedRealLess(b.lp_bound, a.lp_bound))
        return false;
    if (a.depth != b.depth)
        return a.depth > b.depth;
    return a.id < b.id;
}

bool NodeQueue::DepthFirstLess::operator()(const NodeKey& a, const NodeKey& b) const {
    if (a.depth != b.depth)
        return a.depth > b.depth;
    if (orderedRealLess(a.lp_bound, b.lp_bound))
        return true;
    if (orderedRealLess(b.lp_bound, a.lp_bound))
        return false;
    return a.id < b.id;
}

bool NodeQueue::BestEstimateLess::operator()(const NodeKey& a, const NodeKey& b) const {
    const Real a_score = std::isfinite(a.estimate) ? a.estimate : a.lp_bound;
    const Real b_score = std::isfinite(b.estimate) ? b.estimate : b.lp_bound;
    if (orderedRealLess(a_score, b_score))
        return true;
    if (orderedRealLess(b_score, a_score))
        return false;
    if (a.depth != b.depth)
        return a.depth > b.depth;
    return a.id < b.id;
}

bool NodeQueue::DepthBiasedLess::operator()(const NodeKey& a, const NodeKey& b) const {
    const Real a_score = a.lp_bound - 1e-3 * static_cast<Real>(a.depth);
    const Real b_score = b.lp_bound - 1e-3 * static_cast<Real>(b.depth);
    if (orderedRealLess(a_score, b_score))
        return true;
    if (orderedRealLess(b_score, a_score))
        return false;
    if (orderedRealLess(a.lp_bound, b.lp_bound))
        return true;
    if (orderedRealLess(b.lp_bound, a.lp_bound))
        return false;
    return a.id < b.id;
}

bool NodeQueue::HybridEstimateLess::operator()(const NodeKey& a, const NodeKey& b) const {
    const auto score = [](const NodeKey& key) {
        return std::isfinite(key.estimate) ? 0.5 * key.lp_bound + 0.5 * key.estimate : key.lp_bound;
    };
    const Real a_score = score(a);
    const Real b_score = score(b);
    if (orderedRealLess(a_score, b_score))
        return true;
    if (orderedRealLess(b_score, a_score))
        return false;
    if (a.depth != b.depth)
        return a.depth > b.depth;
    return a.id < b.id;
}

NodeQueue::NodeKey NodeQueue::makeKey(const BnbNode& node) {
    return NodeKey{
        .id = node.id,
        .lp_bound = node.lp_bound,
        .estimate = node.estimate,
        .depth = node.depth,
    };
}

template <std::size_t Order, typename Less>
void NodeQueue::CompactIndexes::Heap<Order, Less>::repair(std::vector<Entry>& entries,
                                                          std::size_t position) {
    const Int slot = slots[position];
    const auto less = [&](Int a, Int b) { return Less{}(entries[a].key, entries[b].key); };
    const auto move_to = [&](std::size_t to, Int moved) {
        slots[to] = moved;
        entries[moved].positions[Order] = static_cast<Int>(to);
    };

    // The displaced slot moves in just one direction. Move each neighbor into
    // the hole and update its reverse index before advancing the hole.
    if (position > 0 && less(slot, slots[(position - 1) / 2])) {
        do {
            const std::size_t parent = (position - 1) / 2;
            move_to(position, slots[parent]);
            position = parent;
        } while (position > 0 && less(slot, slots[(position - 1) / 2]));
    } else {
        while (position < slots.size() / 2) {
            std::size_t child = 2 * position + 1;
            if (child + 1 < slots.size() && less(slots[child + 1], slots[child]))
                ++child;
            if (!less(slots[child], slot))
                break;
            move_to(position, slots[child]);
            position = child;
        }
    }
    move_to(position, slot);
}

template <std::size_t Order, typename Less>
void NodeQueue::CompactIndexes::Heap<Order, Less>::insert(std::vector<Entry>& entries, Int slot) {
    slots.push_back(slot);
    repair(entries, slots.size() - 1);
}

template <std::size_t Order, typename Less>
void NodeQueue::CompactIndexes::Heap<Order, Less>::erase(std::vector<Entry>& entries, Int slot) {
    const auto position = static_cast<std::size_t>(entries[slot].positions[Order]);
    const Int last = slots.back();
    slots.pop_back();
    if (position < slots.size()) {
        slots[position] = last;
        repair(entries, position);
    }
}

void NodeQueue::CompactIndexes::prepareInsert() {
    // Complete all potentially allocating vector growth before changing any
    // index, so a failed allocation leaves the old active set intact.
    const auto reserve_one = [](auto& values) {
        if (values.size() == values.capacity())
            values.reserve(values.size() + std::max<std::size_t>(1, values.size() / 2));
    };
    if (free_slot == kNoSlot)
        reserve_one(entries);
    reserve_one(best_bound.slots);
    reserve_one(best_first.slots);
    reserve_one(depth_first.slots);
    reserve_one(best_estimate.slots);
    reserve_one(depth_biased.slots);
    reserve_one(hybrid_estimate.slots);
}

Int NodeQueue::CompactIndexes::insert(const NodeKey& key) {
    Int slot = free_slot;
    if (slot == kNoSlot) {
        slot = static_cast<Int>(entries.size());
        entries.emplace_back();
    } else {
        free_slot = entries[slot].positions[0];
    }
    entries[slot].key = key;
    best_bound.insert(entries, slot);
    best_first.insert(entries, slot);
    depth_first.insert(entries, slot);
    best_estimate.insert(entries, slot);
    depth_biased.insert(entries, slot);
    hybrid_estimate.insert(entries, slot);
    return slot;
}

void NodeQueue::CompactIndexes::erase(Int slot) {
    best_bound.erase(entries, slot);
    best_first.erase(entries, slot);
    depth_first.erase(entries, slot);
    best_estimate.erase(entries, slot);
    depth_biased.erase(entries, slot);
    hybrid_estimate.erase(entries, slot);
    entries[slot].positions[0] = free_slot;
    free_slot = slot;
}

void NodeQueue::CompactIndexes::clear() {
    entries.clear();
    best_bound.slots.clear();
    best_first.slots.clear();
    depth_first.slots.clear();
    best_estimate.slots.clear();
    depth_biased.slots.clear();
    hybrid_estimate.slots.clear();
    free_slot = kNoSlot;
}

Int NodeQueue::CompactIndexes::nextId(NodePolicy policy) const {
    switch (policy) {
        case NodePolicy::BestFirst:
            return entries[best_first.slots.front()].key.id;
        case NodePolicy::DepthFirst:
            return entries[depth_first.slots.front()].key.id;
        case NodePolicy::BestEstimate:
            return entries[best_estimate.slots.front()].key.id;
        case NodePolicy::DepthBiased:
            return entries[depth_biased.slots.front()].key.id;
        case NodePolicy::HybridEstimate:
            return entries[hybrid_estimate.slots.front()].key.id;
    }
    throw std::runtime_error("NodeQueue policy selection failed");
}

Real NodeQueue::CompactIndexes::bestBound() const {
    if (best_bound.slots.empty())
        return kInf;
    return entries[best_bound.slots.front()].key.lp_bound;
}

void NodeQueue::insertNode(BnbNode node) {
    if (node.id < 0) {
        throw std::runtime_error("NodeQueue::insertNode() requires non-negative id");
    }
    const NodeKey key = makeKey(node);
    if (compact_)
        compact_->prepareInsert();
    auto [it, inserted] = nodes_.try_emplace(key.id, std::move(node));
    if (!inserted) {
        throw std::runtime_error("NodeQueue duplicate node id");
    }
    open_weight_ += std::ldexp(1.0, -it->second.node.depth);
    if (compact_) {
        it->second.compact_slot = compact_->insert(key);
        return;
    }
    best_bound_.insert(key);
    best_first_.insert(key);
    depth_first_.insert(key);
    best_estimate_.insert(key);
    depth_biased_.insert(key);
    hybrid_estimate_.insert(key);
}

void NodeQueue::eraseNode(std::map<Int, StoredNode>::iterator it) {
    open_weight_ -= std::ldexp(1.0, -it->second.node.depth);
    if (compact_) {
        compact_->erase(it->second.compact_slot);
    } else {
        const NodeKey key = makeKey(it->second.node);
        best_bound_.erase(key);
        best_first_.erase(key);
        depth_first_.erase(key);
        best_estimate_.erase(key);
        depth_biased_.erase(key);
        hybrid_estimate_.erase(key);
    }
    nodes_.erase(it);
}

Int NodeQueue::push(BnbNode node) {
    const Int id = next_id_++;
    node.id = id;
    insertNode(std::move(node));
    return id;
}

Int NodeQueue::nextId(NodePolicy policy) const {
    if (nodes_.empty()) {
        throw std::runtime_error("NodeQueue policy selection on empty queue");
    }
    if (compact_)
        return compact_->nextId(policy);
    switch (policy) {
        case NodePolicy::BestFirst:
            return best_first_.begin()->id;
        case NodePolicy::DepthFirst:
            return depth_first_.begin()->id;
        case NodePolicy::BestEstimate:
            return best_estimate_.begin()->id;
        case NodePolicy::DepthBiased:
            return depth_biased_.begin()->id;
        case NodePolicy::HybridEstimate:
            return hybrid_estimate_.begin()->id;
    }
    throw std::runtime_error("NodeQueue policy selection failed");
}

BnbNode NodeQueue::pop() {
    auto node = popById(nextId());
    if (!node) {
        throw std::runtime_error("NodeQueue internal inconsistency on pop");
    }
    return std::move(*node);
}

bool NodeQueue::IncumbentScanBudget::visit() {
    if (work_left == 0 || deadline.passed()) {
        stopped = true;
        return false;
    }
    --work_left;
    ++visits;
    return true;
}

std::optional<Int> NodeQueue::incumbentCompatibleId(std::span<const Real> incumbent,
                                                    std::span<const VarType> types,
                                                    IncumbentScanBudget* budget) const {
    if (incumbent.empty() || incumbent.size() != types.size()) {
        return std::nullopt;
    }
    const auto compatible = [&](const BranchDecision& decision) {
        if (budget != nullptr && !budget->visit()) {
            return false;
        }
        if (decision.variable < 0 || static_cast<std::size_t>(decision.variable) >= types.size()) {
            return false;
        }
        const VarType type = types[decision.variable];
        const Real raw = incumbent[decision.variable];
        const bool discrete =
            type == VarType::Integer || type == VarType::Binary || type == VarType::SemiInteger;
        const Real value = discrete ? std::round(raw) : raw;
        constexpr Real tolerance = 1e-7;
        return decision.is_upper ? value <= decision.bound + tolerance
                                 : value >= decision.bound - tolerance;
    };
    for (const auto& [id, entry] : nodes_) {
        if (budget != nullptr && !budget->visit()) {
            break;
        }
        if (std::ranges::all_of(entry.node.bound_changes, compatible)) {
            return id;
        }
        if (budget != nullptr && budget->stopped) {
            break;
        }
    }
    return std::nullopt;
}

const BnbNode* NodeQueue::find(Int id) const {
    const auto it = nodes_.find(id);
    return it == nodes_.end() ? nullptr : &it->second.node;
}

std::optional<BnbNode> NodeQueue::popById(Int id) {
    auto it = nodes_.find(id);
    if (it == nodes_.end()) {
        return std::nullopt;
    }
    BnbNode result = std::move(it->second.node);
    eraseNode(it);
    return result;
}

Real NodeQueue::bestBound() const {
    if (compact_)
        return compact_->bestBound();
    if (best_bound_.empty())
        return kInf;
    return best_bound_.begin()->lp_bound;
}

Int NodeQueue::size() const {
    return static_cast<Int>(nodes_.size());
}

bool NodeQueue::empty() const {
    return nodes_.empty();
}

void NodeQueue::prune(Real cutoff) {
    static_cast<void>(pruneWithIds(cutoff));
}

std::vector<Int> NodeQueue::pruneWithIds(Real cutoff) {
    // Called at every node, so it reads the bound index, not the nodes: walking
    // them took 62 % of the cycles on mik-250-20-75-4 (#892).
    std::vector<Int> to_erase;
    if (compact_) {
        for (const Int slot : compact_->best_bound.slots) {
            const NodeKey& key = compact_->entries[slot].key;
            if (key.lp_bound >= cutoff)
                to_erase.push_back(key.id);
        }
    } else {
        // The highest bounds come last, behind them only NaN, which stays.
        for (auto it = best_bound_.rbegin(); it != best_bound_.rend(); ++it) {
            if (it->lp_bound >= cutoff)
                to_erase.push_back(it->id);
            else if (!std::isnan(it->lp_bound))
                break;
        }
    }
    // By id, the order the callers see and the one open_weight_ is rounded in.
    std::ranges::sort(to_erase);
    for (Int id : to_erase)
        eraseNode(nodes_.find(id));
    return to_erase;
}

std::vector<BnbNode> NodeQueue::takeAll() {
    std::vector<BnbNode> out;
    out.reserve(nodes_.size());
    for (auto& [id, entry] : nodes_) {
        static_cast<void>(id);
        out.push_back(std::move(entry.node));
    }
    clear();
    return out;
}

void NodeQueue::clear() {
    nodes_.clear();
    open_weight_ = 0.0;
    if (compact_)
        compact_->clear();
    best_bound_.clear();
    best_first_.clear();
    depth_first_.clear();
    best_estimate_.clear();
    depth_biased_.clear();
    hybrid_estimate_.clear();
}

void NodeQueue::replaceAll(std::vector<BnbNode> nodes) {
    clear();
    for (auto& node : nodes) {
        if (node.id < 0 || nodes_.contains(node.id)) {
            node.id = next_id_;
        }
        next_id_ = std::max(next_id_, node.id + 1);
        insertNode(std::move(node));
    }
}

}  // namespace mipx
