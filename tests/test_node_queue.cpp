#include "mipx/bnb_node.h"

#include <array>
#include <catch2/catch_test_macros.hpp>
#include <catch2/generators/catch_generators.hpp>
#include <catch2/matchers/catch_matchers_floating_point.hpp>
#include <cmath>
#include <limits>

using namespace mipx;

TEST_CASE("NodeQueue basic push/pop/size/empty", "[node_queue]") {
    NodeQueue q;
    REQUIRE(q.empty());
    REQUIRE(q.size() == 0);

    BnbNode n;
    n.lp_bound = 1.0;
    q.push(n);
    REQUIRE(q.size() == 1);
    REQUIRE_FALSE(q.empty());

    auto popped = q.pop();
    REQUIRE(popped.id == 0);
    REQUIRE(q.empty());
}

TEST_CASE("NodeQueue assigns unique ids", "[node_queue]") {
    NodeQueue q;
    BnbNode n;
    n.lp_bound = 0.0;
    q.push(n);
    q.push(n);
    q.push(n);

    auto a = q.pop();
    auto b = q.pop();
    auto c = q.pop();
    // All ids should be distinct.
    REQUIRE(a.id != b.id);
    REQUIRE(b.id != c.id);
    REQUIRE(a.id != c.id);
}

TEST_CASE("Incumbent path preference preserves the queue proof and node payload", "[node_queue]") {
    NodeQueue queue(NodePolicy::BestFirst);
    BnbNode node;
    node.lp_bound = 1.0;
    node.bound_changes = {{0, 2.0, true}, {1, 0.0, true}};
    const Int proof_node = queue.push(node);

    node.lp_bound = 3.0;
    node.basis = {BasisStatus::Basic};
    node.basis_rows = 1;
    node.bound_changes = {{0, 3.0, false}, {0, 3.0, true}, {1, 0.0, true}};
    const Int preferred = queue.push(node);
    node.lp_bound = 2.0;
    const Int other_match = queue.push(node);

    constexpr std::array types{VarType::Integer, VarType::Continuous};
    constexpr std::array incumbent{3.0 - 1e-8, 0.0};
    CHECK(queue.nextId() == proof_node);
    CHECK(queue.incumbentCompatibleId(incumbent, types) == preferred);
    CHECK_FALSE(queue.incumbentCompatibleId({}, types));
    CHECK(queue.bestBound() == 1.0);
    CHECK(queue.size() == 3);

    const auto selected = queue.popById(preferred);
    REQUIRE(selected);
    CHECK(selected->basis == node.basis);
    CHECK(selected->basis_rows == node.basis_rows);
    CHECK(queue.incumbentCompatibleId(incumbent, types) == other_match);
    CHECK(queue.bestBound() == 1.0);
    queue.prune(2.0);
    CHECK_FALSE(queue.incumbentCompatibleId(incumbent, types));
    CHECK(queue.pop().id == proof_node);
    CHECK(queue.empty());
}

TEST_CASE("Incumbent path preference checks native SOS2 support", "[node_queue]") {
    NodeQueue queue;
    BnbNode node;
    node.bound_changes = {{0, 0.0, true}, {0, 0.0, false}};
    const Int excluded = queue.push(node);
    node.bound_changes = {{1, 0.0, true}, {1, 0.0, false}};
    const Int compatible = queue.push(node);
    node.bound_changes = {{2, 0.0, true}};
    queue.push(node);

    constexpr std::array types{VarType::Continuous, VarType::Continuous};
    constexpr std::array incumbent{0.4, -1e-9};
    CHECK(queue.nextId() == excluded);
    CHECK(queue.incumbentCompatibleId(incumbent, types) == compatible);
    REQUIRE(queue.popById(compatible));
    CHECK_FALSE(queue.incumbentCompatibleId(incumbent, types));
}

TEST_CASE("BestFirst pops in order of increasing lp_bound", "[node_queue]") {
    NodeQueue q(NodePolicy::BestFirst);

    BnbNode n1, n2, n3;
    n1.lp_bound = 5.0;
    n2.lp_bound = 1.0;
    n3.lp_bound = 3.0;

    q.push(n1);
    q.push(n2);
    q.push(n3);

    REQUIRE(q.pop().lp_bound == 1.0);
    REQUIRE(q.pop().lp_bound == 3.0);
    REQUIRE(q.pop().lp_bound == 5.0);
}

TEST_CASE("BestFirst tie-breaking prefers deeper node", "[node_queue]") {
    NodeQueue q(NodePolicy::BestFirst);

    BnbNode shallow, deep;
    shallow.lp_bound = 2.0;
    shallow.depth = 1;
    deep.lp_bound = 2.0;
    deep.depth = 5;

    q.push(shallow);
    q.push(deep);

    auto first = q.pop();
    REQUIRE(first.depth == 5);
}

TEST_CASE("DepthFirst pops deepest node first", "[node_queue]") {
    NodeQueue q(NodePolicy::DepthFirst);

    BnbNode n1, n2, n3;
    n1.depth = 1;
    n1.lp_bound = 10.0;
    n2.depth = 3;
    n2.lp_bound = 20.0;
    n3.depth = 2;
    n3.lp_bound = 15.0;

    q.push(n1);
    q.push(n2);
    q.push(n3);

    REQUIRE(q.pop().depth == 3);
    REQUIRE(q.pop().depth == 2);
    REQUIRE(q.pop().depth == 1);
}

TEST_CASE("DepthFirst tie-breaking prefers better bound", "[node_queue]") {
    NodeQueue q(NodePolicy::DepthFirst);

    BnbNode a, b;
    a.depth = 3;
    a.lp_bound = 10.0;
    b.depth = 3;
    b.lp_bound = 5.0;

    q.push(a);
    q.push(b);

    REQUIRE(q.pop().lp_bound == 5.0);
}

TEST_CASE("BestEstimate pops by smallest estimate", "[node_queue]") {
    NodeQueue q(NodePolicy::BestEstimate);

    BnbNode a, b, c;
    a.lp_bound = 1.0;
    a.estimate = 10.0;
    a.depth = 1;
    b.lp_bound = 3.0;
    b.estimate = 4.0;
    b.depth = 2;
    c.lp_bound = 2.0;
    c.estimate = 6.0;
    c.depth = 3;

    q.push(a);
    q.push(b);
    q.push(c);

    REQUIRE(q.pop().estimate == 4.0);
    REQUIRE(q.pop().estimate == 6.0);
    REQUIRE(q.pop().estimate == 10.0);
}

TEST_CASE("DepthBiased favors deeper nodes at near-equal bounds", "[node_queue]") {
    NodeQueue q(NodePolicy::DepthBiased);

    BnbNode shallow, deep;
    shallow.lp_bound = 5.0;
    shallow.depth = 1;
    deep.lp_bound = 5.0;
    deep.depth = 9;

    q.push(shallow);
    q.push(deep);

    auto first = q.pop();
    REQUIRE(first.depth == 9);
}

TEST_CASE("bestBound returns minimum bound in queue", "[node_queue]") {
    NodeQueue q;

    BnbNode n1, n2, n3;
    n1.lp_bound = 5.0;
    n2.lp_bound = 1.0;
    n3.lp_bound = 3.0;

    q.push(n1);
    q.push(n2);
    q.push(n3);

    REQUIRE(q.bestBound() == 1.0);
}

TEST_CASE("bestBound returns kInf for empty queue", "[node_queue]") {
    NodeQueue q;
    REQUIRE(q.bestBound() == kInf);
}

TEST_CASE("prune removes nodes with bound >= cutoff", "[node_queue]") {
    NodeQueue q;

    BnbNode n1, n2, n3, n4;
    n1.lp_bound = 1.0;
    n2.lp_bound = 5.0;
    n3.lp_bound = 3.0;
    n4.lp_bound = 7.0;

    q.push(n1);
    q.push(n2);
    q.push(n3);
    q.push(n4);

    q.prune(5.0);
    REQUIRE(q.size() == 2);
    // Remaining nodes should have bound < 5.0.
    REQUIRE(q.bestBound() == 1.0);

    auto a = q.pop();
    auto b = q.pop();
    REQUIRE((a.lp_bound < 5.0 && b.lp_bound < 5.0));
}

TEST_CASE("Single node push/pop roundtrip", "[node_queue]") {
    NodeQueue q;
    BnbNode n;
    n.lp_bound = 42.0;
    n.depth = 7;
    n.parent_id = 3;
    q.push(n);

    auto result = q.pop();
    REQUIRE(result.lp_bound == 42.0);
    REQUIRE(result.depth == 7);
    REQUIRE(result.parent_id == 3);
    REQUIRE(result.id >= 0);
}

TEST_CASE("takeAll and replaceAll preserve queue contents", "[node_queue]") {
    NodeQueue q;
    BnbNode a, b;
    a.lp_bound = 3.0;
    b.lp_bound = 1.0;
    q.push(a);
    q.push(b);

    auto nodes = q.takeAll();
    REQUIRE(q.empty());
    REQUIRE(nodes.size() == 2);

    q.replaceAll(std::move(nodes));
    REQUIRE(q.size() == 2);
    REQUIRE(q.bestBound() == 1.0);
}

TEST_CASE("popById returns the requested node and only that node", "[node_queue]") {
    NodeQueue q;
    BnbNode a;
    a.lp_bound = 1.0;
    a.depth = 1;
    BnbNode b;
    b.lp_bound = 5.0;
    b.depth = 2;
    const Int id_a = q.push(a);
    const Int id_b = q.push(b);
    REQUIRE(id_a != id_b);
    REQUIRE(q.size() == 2);

    // The worse-bound node can be taken directly, bypassing the policy order.
    auto plunged = q.popById(id_b);
    REQUIRE(plunged.has_value());
    CHECK(plunged->id == id_b);
    CHECK(plunged->depth == 2);
    CHECK(q.size() == 1);

    // A node that is no longer queued yields nullopt rather than throwing.
    CHECK_FALSE(q.popById(id_b).has_value());
    CHECK(q.size() == 1);
    CHECK(q.pop().id == id_a);
}

TEST_CASE("popById reports nodes removed by prune", "[node_queue]") {
    NodeQueue q;
    BnbNode good;
    good.lp_bound = 1.0;
    BnbNode bad;
    bad.lp_bound = 9.0;
    const Int id_good = q.push(good);
    const Int id_bad = q.push(bad);

    q.prune(5.0);
    CHECK_FALSE(q.popById(id_bad).has_value());
    auto kept = q.popById(id_good);
    REQUIRE(kept.has_value());
    CHECK(kept->id == id_good);
}

TEST_CASE("NodeQueue preserves ascending-ID scans and bulk operations with sparse IDs",
          "[node_queue]") {
    const bool compact = GENERATE(false, true);
    NodeQueue queue(NodePolicy::BestFirst, compact);
    constexpr Int far_id = 1'000'000'000;
    const auto node = [](Int id, Real bound) {
        BnbNode result;
        result.id = id;
        result.lp_bound = bound;
        return result;
    };
    auto incompatible = node(6, 1.0);
    incompatible.bound_changes = {{0, 0.0, true}};
    queue.replaceAll(
        {node(far_id, 5.0), node(41, 7.0), incompatible, node(41, 1.0), node(-1, 2.0)});

    std::vector<Int> visited;
    queue.visitQueuedNodes([&](const BnbNode& node) { visited.push_back(node.id); });
    CHECK(visited == std::vector<Int>{6, 41, far_id, far_id + 1, far_id + 2});
    constexpr std::array incumbent{1.0};
    constexpr std::array types{VarType::Integer};
    CHECK(queue.incumbentCompatibleId(incumbent, types) == 41);
    CHECK(queue.pruneWithIds(5.0) == std::vector<Int>{41, far_id});
    CHECK(queue.incumbentCompatibleId(incumbent, types) == far_id + 1);
    CHECK(queue.bestBound() == 1.0);

    auto nodes = queue.takeAll();
    REQUIRE(nodes.size() == 3);
    CHECK(nodes[0].id == 6);
    CHECK(nodes[1].id == far_id + 1);
    CHECK(nodes[2].id == far_id + 2);
    CHECK(queue.empty());
    CHECK(queue.bestBound() == kInf);
    std::swap(nodes[0], nodes[2]);
    queue.replaceAll(std::move(nodes));
    CHECK(queue.push(node(-1, 1.0)) == far_id + 3);
    CHECK(queue.pop().id == 6);
    CHECK(queue.pop().id == far_id + 1);
    CHECK(queue.pop().id == far_id + 3);
    CHECK(queue.pop().id == far_id + 2);
}

TEST_CASE("NodeQueue prunes the nodes a walk over all of them finds, by ascending ID",
          "[node_queue]") {
    const bool compact = GENERATE(false, true);
    const Real nan = std::numeric_limits<Real>::quiet_NaN();
    const Real cutoff = GENERATE_COPY(-kInf, 0.5, 4.0, 4.5, 9.0, 20.0, kInf, nan);
    NodeQueue queue(NodePolicy::BestFirst, compact);
    // Bounds that fall and rise with the ID, with ties, infinities and NaN.
    for (Int i = 0; i < 90; ++i) {
        BnbNode node;
        node.depth = i % 8;
        node.lp_bound = 1.0 + (i * 7) % 9;
        if (i % 11 == 0)
            node.lp_bound = nan;
        if (i % 13 == 0)
            node.lp_bound = kInf;
        if (i % 17 == 0)
            node.lp_bound = -kInf;
        queue.push(node);
        if (i % 5 == 4)
            queue.popById(i - 2);
    }
    std::vector<Int> expected;
    std::vector<Int> kept;
    queue.visitQueuedNodes([&](const BnbNode& node) {
        (node.lp_bound >= cutoff ? expected : kept).push_back(node.id);
    });
    CHECK(queue.pruneWithIds(cutoff) == expected);
    std::vector<Int> left;
    queue.visitQueuedNodes([&](const BnbNode& node) { left.push_back(node.id); });
    CHECK(left == kept);
    CHECK(queue.pruneWithIds(cutoff).empty());
}

TEST_CASE("Compact NodeQueue matches existing policies through mixed removals and slot reuse",
          "[node_queue]") {
    NodeQueue legacy;
    NodeQueue compact(NodePolicy::BestFirst, true);
    constexpr std::array policies{NodePolicy::BestFirst, NodePolicy::DepthFirst,
                                  NodePolicy::BestEstimate, NodePolicy::DepthBiased,
                                  NodePolicy::HybridEstimate};
    const auto compare = [&] {
        REQUIRE(compact.size() == legacy.size());
        const Real bound = legacy.bestBound();
        if (std::isnan(bound)) {
            CHECK(std::isnan(compact.bestBound()));
        } else {
            CHECK(compact.bestBound() == bound);
        }
        if (legacy.empty())
            return;
        for (const auto policy : policies) {
            legacy.setPolicy(policy);
            compact.setPolicy(policy);
            REQUIRE(compact.nextId() == legacy.nextId());
            REQUIRE(compact.nextId(NodePolicy::BestFirst) == legacy.nextId(NodePolicy::BestFirst));
        }
    };

    for (Int i = 0; i < 180; ++i) {
        BnbNode node;
        node.depth = i % 8;
        node.lp_bound = (i % 13 == 0) ? std::numeric_limits<Real>::quiet_NaN() : 1.0 + i % 9;
        node.estimate = (i % 7 == 0) ? kInf : 1.0 + (3 * i) % 5;
        const Int id = legacy.push(node);
        REQUIRE(compact.push(node) == id);
        if (i % 3 == 2) {
            const Int target = (i * 11) % (i + 1);
            const auto expected = legacy.popById(target);
            const auto actual = compact.popById(target);
            REQUIRE(actual.has_value() == expected.has_value());
            if (actual)
                CHECK(actual->id == expected->id);
        }
        if (i % 17 == 16)
            REQUIRE(compact.pruneWithIds(7.0) == legacy.pruneWithIds(7.0));
        compare();
        if (i % 4 == 3 && !legacy.empty()) {
            const auto policy = policies[(i / 4) % policies.size()];
            legacy.setPolicy(policy);
            compact.setPolicy(policy);
            REQUIRE(compact.pop().id == legacy.pop().id);
        }
    }

    while (!legacy.empty()) {
        compare();
        REQUIRE(compact.pop().id == legacy.pop().id);
    }
    compare();
}

TEST_CASE("NodeQueue hybrid-estimate policy weighs bound and estimate alike", "[node_queue]") {
    const bool compact = GENERATE(false, true);
    NodeQueue queue(NodePolicy::HybridEstimate, compact);
    const auto push = [&](Real bound, Real estimate, Int depth) {
        BnbNode node;
        node.lp_bound = bound;
        node.estimate = estimate;
        node.depth = depth;
        return queue.push(node);
    };
    // Scores 1e6 + 6, + 5, + 5 and + 4, the last from the bound alone.
    const Int low_bound = push(1e6, 1e6 + 12.0, 9);
    const Int shallow = push(1e6 + 2.0, 1e6 + 8.0, 1);
    const Int deep = push(1e6 + 4.0, 1e6 + 6.0, 3);
    const Int no_estimate = push(1e6 + 4.0, -kInf, 1);
    CHECK(queue.nextId(NodePolicy::BestFirst) == low_bound);
    REQUIRE(queue.find(low_bound) != nullptr);
    CHECK(queue.find(low_bound)->depth == 9);
    for (const Int id : {no_estimate, deep, shallow, low_bound}) {
        CHECK(queue.pop().id == id);
    }
    CHECK(queue.find(low_bound) == nullptr);
}

TEST_CASE("NodeQueue keeps the open weight through every insertion and removal", "[node_queue]") {
    const bool compact = GENERATE(false, true);
    NodeQueue queue(NodePolicy::BestFirst, compact);
    CHECK(queue.openWeight() == 0.0);
    // Powers of two down to 2^-7 add up exactly.
    const auto check = [&] {
        Real sum = 0.0;
        queue.visitQueuedNodes([&](const BnbNode& node) { sum += std::ldexp(1.0, -node.depth); });
        CHECK(queue.openWeight() == sum);
    };
    for (Int i = 0; i < 60; ++i) {
        BnbNode node;
        node.depth = i % 8;
        node.lp_bound = 1.0 + i % 9;
        queue.push(node);
        check();
        if (i % 3 == 2) {
            queue.popById((i * 11) % (i + 1));
            check();
        }
        if (i % 4 == 3) {
            queue.pop();
            check();
        }
        if (i % 17 == 16) {
            queue.prune(7.0);
            check();
        }
    }
    auto nodes = queue.takeAll();
    REQUIRE_FALSE(nodes.empty());
    CHECK(queue.openWeight() == 0.0);
    queue.replaceAll(std::move(nodes));
    CHECK(queue.openWeight() > 0.0);
    check();
    while (!queue.empty()) {
        queue.pop();
    }
    CHECK(queue.openWeight() == 0.0);
}
