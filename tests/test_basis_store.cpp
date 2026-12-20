#include "mipx/basis_store.h"
#include "mipx/dual_simplex.h"
#include "mipx/presolve.h"

#include <algorithm>
#include <catch2/catch_test_macros.hpp>
#include <cmath>
#include <cstdint>
#include <memory>
#include <optional>
#include <stdexcept>
#include <utility>
#include <vector>

using namespace mipx;

namespace {

/// A fixed-sequence generator, the same on every standard library.
struct Lcg {
    std::uint64_t state;
    double next() {
        state = state * 6364136223846793005ULL + 1442695040888963407ULL;
        return static_cast<double>(state >> 11) * 0x1.0p-53;
    }
};

constexpr Index kCols = 30;
constexpr Index kCoverRows = 16;
constexpr Index kCapRows = 4;
constexpr Index kSpecial = kCols - 1;  // only in capacity row 0

/// min c x over 0 <= x <= 10 with kCoverRows rows a x >= b and kCapRows rows
/// sum x <= cap. Column kSpecial sits only in the first capacity row, so
/// with a cost of +1 dual fixing removes it and with -1 presolve keeps it.
LpProblem baseLp(Real special_cost = 1.0) {
    Lcg rng{12345};
    LpProblem lp;
    lp.sense = Sense::Minimize;
    lp.num_cols = kCols;
    lp.num_rows = kCoverRows + kCapRows;
    lp.obj.resize(kCols);
    lp.col_lower.assign(kCols, 0.0);
    lp.col_upper.assign(kCols, 10.0);
    lp.col_type.assign(kCols, VarType::Continuous);
    for (Index j = 0; j < kCols; ++j) {
        lp.obj[j] = 1.0 + 9.0 * rng.next();
    }
    lp.obj[kSpecial] = special_cost;
    std::vector<Triplet> entries;
    for (Index i = 0; i < kCoverRows; ++i) {
        Real activity = 0.0;
        for (Index j = 0; j < kSpecial; ++j) {
            if (rng.next() < 0.3 || j == i || j == i + 1) {
                const Real a = 1.0 + 4.0 * rng.next();
                entries.push_back({i, j, a});
                activity += a * 10.0;
            }
        }
        lp.row_lower.push_back(0.25 * activity);
        lp.row_upper.push_back(kInf);
    }
    for (Index r = 0; r < kCapRows; ++r) {
        const Index i = kCoverRows + r;
        Real room = 0.0;
        for (Index j = 0; j < kSpecial; ++j) {
            if (rng.next() < 0.3 || j == 2 * r || j == 2 * r + 1) {
                entries.push_back({i, j, 1.0});
                room += 10.0;
            }
        }
        if (r == 0) {
            entries.push_back({i, kSpecial, 1.0});
            room += 10.0;
        }
        lp.row_lower.push_back(-kInf);
        lp.row_upper.push_back(0.6 * room);
    }
    lp.matrix = SparseMatrix(lp.num_rows, lp.num_cols, entries);
    return lp;
}

/// `base` with its costs, finite sides and upper bounds each scaled by a
/// factor in [1 - eps, 1 + eps]: the same structure key.
LpProblem member(const LpProblem& base, std::uint64_t seed, Real eps) {
    Lcg rng{seed};
    LpProblem lp = base;
    const auto scale = [&] { return 1.0 + eps * (2.0 * rng.next() - 1.0); };
    for (Real& c : lp.obj) {
        c *= scale();
    }
    for (Index i = 0; i < lp.num_rows; ++i) {
        if (std::isfinite(lp.row_lower[i])) {
            lp.row_lower[i] *= scale();
        }
        if (std::isfinite(lp.row_upper[i])) {
            lp.row_upper[i] *= scale();
        }
    }
    for (Real& u : lp.col_upper) {
        u *= scale();
    }
    return lp;
}

Real coldObjective(const LpProblem& lp) {
    DualSimplexSolver solver;
    solver.setVerbose(false);
    solver.load(lp);
    const LpResult res = solver.solve();
    REQUIRE(res.status == Status::Optimal);
    return res.objective;
}

void checkAgainstCold(const LpProblem& lp, const BasisStoreResult& got) {
    REQUIRE(got.result.status == Status::Optimal);
    const Real cold = coldObjective(lp);
    CHECK(std::abs(got.result.objective - cold) <= 1e-6 * (1.0 + std::abs(cold)));
    CHECK(got.violation <= 1e-6);
    REQUIRE(static_cast<Index>(got.primals.size()) == lp.num_cols);
}

/// baseLp() with capacity row 0, the one with kSpecial, held to `lower` <=
/// sum x + kSpecial <= `upper` and 0 <= kSpecial <= `special_upper`.
LpProblem specialRowLp(Real special_cost, Real special_upper, Real lower, Real upper) {
    LpProblem lp = baseLp(special_cost);
    lp.col_upper[kSpecial] = special_upper;
    lp.row_lower[kCoverRows] = lower;
    lp.row_upper[kCoverRows] = upper;
    return lp;
}

/// The most that row's columns other than kSpecial add up to.
Real specialRowRoom() {
    return 10.0 * static_cast<Real>(baseLp().matrix.row(kCoverRows).size() - 1);
}

/// `lp` presolved as the store does it, the columns of `keep` not substituted.
Presolver storePresolve(const LpProblem& lp, std::vector<uint8_t> keep = {}) {
    Presolver pr;
    pr.setOptions(PresolveOptions::dualSimplex());
    pr.setNoSubstitution(std::move(keep));
    (void)pr.presolve(lp);
    return pr;
}

bool substitutesSpecial(const LpProblem& lp) {
    const auto pairs = storePresolve(lp).substitutedCols();
    return std::any_of(pairs.begin(), pairs.end(),
                       [](const auto& p) { return p.col == kSpecial && p.row == kCoverRows; });
}

}  // namespace

TEST_CASE("BasisStore: the key holds across costs, sides and bounds", "[basis_store]") {
    const LpProblem base = baseLp();
    const auto key = BasisStore::structureKey(base);
    CHECK(BasisStore::structureKey(member(base, 7, 0.3)) == key);

    SECTION("an upper bound that becomes infinite changes it") {
        LpProblem lp = base;
        lp.col_upper[3] = kInf;
        CHECK(BasisStore::structureKey(lp) != key);
    }
    SECTION("a fixed column changes it") {
        LpProblem lp = base;
        lp.col_upper[3] = 0.0;
        CHECK(BasisStore::structureKey(lp) != key);
    }
    SECTION("a row that becomes an equation changes it") {
        LpProblem lp = base;
        lp.row_upper[0] = lp.row_lower[0];
        CHECK(BasisStore::structureKey(lp) != key);
    }
    SECTION("a different pattern changes it") {
        LpProblem lp = base;
        std::vector<Triplet> entries;
        for (Index i = 0; i < lp.num_rows; ++i) {
            const auto row = lp.matrix.row(i);
            for (Index e = 0; e < row.size(); ++e) {
                entries.push_back({i, row.indices[e], row.values[e]});
            }
        }
        const auto first = lp.matrix.row(0);
        Index absent = 0;
        while (std::find(first.indices.begin(), first.indices.end(), absent) !=
               first.indices.end()) {
            ++absent;
        }
        entries.push_back({0, absent, 1.0});
        lp.matrix = SparseMatrix(lp.num_rows, lp.num_cols, entries);
        CHECK(BasisStore::structureKey(lp) != key);
    }
    SECTION("the sense changes it") {
        LpProblem lp = base;
        lp.sense = Sense::Maximize;
        CHECK(BasisStore::structureKey(lp) != key);
    }
}

TEST_CASE("BasisStore: each member gets the cold answer, warm from the family", "[basis_store]") {
    const LpProblem base = baseLp();
    for (const auto pick : {BasisStoreOptions::Pick::Latest, BasisStoreOptions::Pick::Nearest}) {
        BasisStoreOptions opts;
        opts.pick = pick;
        BasisStore store(opts);
        for (std::uint64_t s = 1; s <= 8; ++s) {
            const LpProblem lp = member(base, s, 0.1);
            const BasisStoreResult got = store.solve(lp);
            checkAgainstCold(lp, got);
            CHECK(got.key_matched == (s > 1));
            CHECK(got.warm_started == (s > 1));
            CHECK(got.presolved);  // dual fixing removes kSpecial
            CHECK_FALSE(got.guard_fired);
        }
        CHECK(store.numKeys() == 1);
        CHECK(store.size(BasisStore::structureKey(base)) == opts.capacity);
    }
}

TEST_CASE("BasisStore: keeps the last K bases", "[basis_store]") {
    const LpProblem base = baseLp();
    const LpProblem a = member(base, 11, 0.2);
    const LpProblem b = member(base, 12, 0.2);
    const LpProblem c = member(base, 13, 0.2);
    const auto key = BasisStore::structureKey(base);
    BasisStoreOptions opts;
    opts.pick = BasisStoreOptions::Pick::Nearest;

    SECTION("K = 2 evicts the first") {
        opts.capacity = 2;
        BasisStore store(opts);
        for (const LpProblem* lp : {&a, &b, &c}) {
            checkAgainstCold(*lp, store.solve(*lp));
        }
        CHECK(store.size(key) == 2);
        const BasisStoreResult again = store.solve(a);
        checkAgainstCold(a, again);
        CHECK(again.pick_distance > 1e-3);
    }
    SECTION("K = 3 keeps it") {
        opts.capacity = 3;
        BasisStore store(opts);
        for (const LpProblem* lp : {&a, &b, &c}) {
            checkAgainstCold(*lp, store.solve(*lp));
        }
        CHECK(store.size(key) == 3);
        const BasisStoreResult again = store.solve(a);
        checkAgainstCold(a, again);
        CHECK(again.picked_age == 2);
        CHECK(again.pick_distance == 0.0);
        CHECK(store.size(key) == 3);
    }
}

TEST_CASE("BasisStore: picks the latest or the nearest", "[basis_store]") {
    const LpProblem base = baseLp();
    const LpProblem a = member(base, 21, 0.2);
    const LpProblem b = member(base, 22, 0.2);
    BasisStoreOptions opts;

    SECTION("latest") {
        opts.pick = BasisStoreOptions::Pick::Latest;
        BasisStore store(opts);
        store.solve(a);
        store.solve(b);
        const BasisStoreResult got = store.solve(a);
        checkAgainstCold(a, got);
        CHECK(got.picked_age == 0);
        CHECK(got.pick_distance > 1e-3);
    }
    SECTION("nearest") {
        opts.pick = BasisStoreOptions::Pick::Nearest;
        BasisStore store(opts);
        store.solve(a);
        store.solve(b);
        const BasisStoreResult got = store.solve(a);
        checkAgainstCold(a, got);
        CHECK(got.picked_age == 1);
        CHECK(got.pick_distance == 0.0);
        // Its own optimal basis: no pivot needed.
        CHECK(got.warm_iterations == 0);
    }
}

TEST_CASE("BasisStore: a bound-type change solves cold under a new key", "[basis_store]") {
    const LpProblem base = baseLp();
    BasisStore store;
    checkAgainstCold(base, store.solve(base));
    LpProblem lp = member(base, 31, 0.1);
    lp.col_upper[5] = kInf;
    const BasisStoreResult got = store.solve(lp);
    checkAgainstCold(lp, got);
    CHECK_FALSE(got.key_matched);
    CHECK_FALSE(got.warm_started);
    CHECK(store.numKeys() == 2);
    CHECK(store.size(BasisStore::structureKey(lp)) == 1);
}

TEST_CASE("BasisStore: a member whose presolve keeps other columns", "[basis_store]") {
    // kSpecial's cost sign decides whether dual fixing removes it.
    const LpProblem removed = baseLp(1.0);
    const LpProblem kept = baseLp(-1.0);
    REQUIRE(BasisStore::structureKey(removed) == BasisStore::structureKey(kept));
    Presolver pr;
    (void)pr.presolve(removed);
    const std::vector<Index> removed_cols = pr.colMapping();
    (void)pr.presolve(kept);
    const std::vector<Index> kept_cols = pr.colMapping();
    REQUIRE(std::find(removed_cols.begin(), removed_cols.end(), kSpecial) == removed_cols.end());
    REQUIRE(std::find(kept_cols.begin(), kept_cols.end(), kSpecial) != kept_cols.end());

    SECTION("the stored basis lacks a column the member keeps") {
        BasisStore store;
        checkAgainstCold(removed, store.solve(removed));
        const BasisStoreResult got = store.solve(kept);
        checkAgainstCold(kept, got);
        CHECK(got.warm_started);
    }
    SECTION("the member lacks a column the stored basis has") {
        BasisStore store;
        checkAgainstCold(kept, store.solve(kept));
        const BasisStoreResult got = store.solve(removed);
        checkAgainstCold(removed, got);
        CHECK(got.warm_started);
    }
}

TEST_CASE("BasisStore: a member whose presolve keeps other rows", "[basis_store]") {
    // Capacity row 1 with room past every column's bound is redundant.
    const Index cap_row = kCoverRows + 1;
    const LpProblem binding = baseLp();
    LpProblem loose = baseLp();
    loose.row_upper[cap_row] = 1e6;
    REQUIRE(BasisStore::structureKey(binding) == BasisStore::structureKey(loose));
    Presolver pr;
    (void)pr.presolve(binding);
    const std::vector<Index> binding_rows = pr.rowMapping();
    (void)pr.presolve(loose);
    const std::vector<Index> loose_rows = pr.rowMapping();
    REQUIRE(std::find(binding_rows.begin(), binding_rows.end(), cap_row) != binding_rows.end());
    REQUIRE(std::find(loose_rows.begin(), loose_rows.end(), cap_row) == loose_rows.end());

    SECTION("the stored basis lacks a row the member keeps") {
        BasisStore store;
        checkAgainstCold(loose, store.solve(loose));
        const BasisStoreResult got = store.solve(binding);
        checkAgainstCold(binding, got);
        CHECK(got.warm_started);
    }
    SECTION("the member lacks a row the stored basis has") {
        BasisStore store;
        checkAgainstCold(binding, store.solve(binding));
        const BasisStoreResult got = store.solve(loose);
        checkAgainstCold(loose, got);
        CHECK(got.warm_started);
    }
}

TEST_CASE("BasisStore: a member presolve leaves whole after one it reduced", "[basis_store]") {
    // Three dense >= rows over x0..x2 with positive costs leave presolve
    // nothing; x3, only in x0 + x1 + x3 <= 8, goes with a cost of +1 (dual
    // fixing) and stays with -1 (in a row of two entries, dual implied
    // equations would remove it).
    const auto lpWith = [](Real cost3) {
        LpProblem lp;
        lp.num_cols = 4;
        lp.num_rows = 4;
        lp.obj = {3.0, 2.0, 4.0, cost3};
        lp.col_lower.assign(4, 0.0);
        lp.col_upper.assign(4, 10.0);
        lp.col_type.assign(4, VarType::Continuous);
        lp.row_lower = {4.0, 5.0, 6.0, -kInf};
        lp.row_upper = {kInf, kInf, kInf, 8.0};
        lp.matrix = SparseMatrix(4, 4,
                                 {{0, 0, 1.0},
                                  {0, 1, 2.0},
                                  {0, 2, 1.0},
                                  {1, 0, 2.0},
                                  {1, 1, 1.0},
                                  {1, 2, 3.0},
                                  {2, 0, 1.0},
                                  {2, 1, 3.0},
                                  {2, 2, 2.0},
                                  {3, 0, 1.0},
                                  {3, 1, 1.0},
                                  {3, 3, 1.0}});
        return lp;
    };
    const LpProblem reduced = lpWith(1.0);
    const LpProblem whole = lpWith(-1.0);
    BasisStore store;
    const BasisStoreResult first = store.solve(reduced);
    checkAgainstCold(reduced, first);
    REQUIRE(first.presolved);
    const BasisStoreResult got = store.solve(whole);
    checkAgainstCold(whole, got);
    REQUIRE_FALSE(got.presolved);
    CHECK(got.warm_started);
    // And back: the identity-mapped basis onto a reduced member.
    const BasisStoreResult back = store.solve(lpWith(2.0));
    checkAgainstCold(lpWith(2.0), back);
    CHECK(back.presolved);
    CHECK(back.warm_started);
}

TEST_CASE("BasisStore: only columns substituted out of the start's member are (#866)",
          "[basis_store]") {
    // sum x + kSpecial = room + 1, so kSpecial is in [1, room + 1]. The first
    // member's bound of room / 2 keeps it from being substituted; the second's
    // is past that range, so presolve would substitute it, and the reduced LP
    // would have one row and one basic variable less than the start.
    const Real room = specialRowRoom();
    const auto check = [room](Real cost, Real value) {
        const LpProblem stored = specialRowLp(cost, 0.5 * room, room + 1.0, room + 1.0);
        const LpProblem next = specialRowLp(cost, room + 2.0, room + 1.0, room + 1.0);
        REQUIRE(BasisStore::structureKey(stored) == BasisStore::structureKey(next));
        REQUIRE_FALSE(substitutesSpecial(stored));
        REQUIRE(substitutesSpecial(next));

        BasisStore store;
        const BasisStoreResult first = store.solve(stored);
        checkAgainstCold(stored, first);
        REQUIRE(std::abs(first.primals[kSpecial] - value) <= 1e-6);
        const BasisStoreResult got = store.solve(next);
        checkAgainstCold(next, got);
        CHECK(got.warm_started);
        CHECK(got.start_basics_dropped == 0);
        std::vector<uint8_t> keep(kCols, 1);
        for (const auto& pair : storePresolve(stored).substitutedCols()) {
            keep[pair.col] = 0;
        }
        const Presolver masked = storePresolve(next, keep);
        const auto& cols = masked.colMapping();
        REQUIRE(std::find(cols.begin(), cols.end(), kSpecial) != cols.end());
        CHECK(got.start_basics_kept == static_cast<Index>(masked.rowMapping().size()));
    };
    SECTION("one nonbasic in the start, at its bound") {
        check(-20.0, 0.5 * room);
    }
    SECTION("one basic in the start") {
        check(20.0, 1.0);
    }
}

TEST_CASE("BasisStore: a substituted column is stored basic, its row nonbasic (#866)",
          "[basis_store]") {
    // kSpecial's cost takes the other columns of its row to their bounds and
    // kSpecial to 0, its own: its value alone reads as nonbasic. The first
    // member's presolve substitutes it out, the second's does not, as the row
    // no longer holds it within its bounds.
    const Real room = specialRowRoom();
    const auto check = [](LpProblem stored, LpProblem next) {
        for (Index i = kCoverRows + 1; i < kCoverRows + kCapRows; ++i) {
            stored.row_upper[i] = 1e6;
            next.row_upper[i] = 1e6;
        }
        REQUIRE(BasisStore::structureKey(stored) == BasisStore::structureKey(next));
        REQUIRE(substitutesSpecial(stored));
        REQUIRE_FALSE(substitutesSpecial(next));

        BasisStore store;
        const BasisStoreResult first = store.solve(stored);
        checkAgainstCold(stored, first);
        REQUIRE(std::abs(first.primals[kSpecial]) <= 1e-9);
        const BasisStoreResult got = store.solve(next);
        checkAgainstCold(next, got);
        CHECK(got.warm_started);
        CHECK(got.start_basics_dropped == 0);
        CHECK(got.start_basics_kept == static_cast<Index>(storePresolve(next).rowMapping().size()));
        return got;
    };
    SECTION("an equation") {
        const BasisStoreResult got = check(specialRowLp(20.0, room + 2.0, room, room),
                                           specialRowLp(20.0, 0.5 * room, room, room));
        CHECK(got.warm_iterations == 0);  // the same optimal basis
    }
    SECTION("an inequality") {
        // x0 + kSpecial >= lower, which presolve turns into an equation while
        // x0's bound of 10 leaves no slack in it.
        const auto pairRow = [](Real lower) {
            LpProblem lp = specialRowLp(20.0, kInf, lower, kInf);
            std::vector<Triplet> entries{{kCoverRows, 0, 1.0}, {kCoverRows, kSpecial, 1.0}};
            for (Index i = 0; i < lp.num_rows; ++i) {
                const auto row = lp.matrix.row(i);
                for (Index e = 0; e < row.size() && i != kCoverRows; ++e) {
                    entries.push_back({i, row.indices[e], row.values[e]});
                }
            }
            lp.matrix = SparseMatrix(lp.num_rows, lp.num_cols, entries);
            return lp;
        };
        check(pairRow(10.0), pairRow(5.0));
    }
}

TEST_CASE("BasisStore: the row of a substituted column is nonbasic whatever its activity (#866)",
          "[basis_store]") {
    // x0 + x1 - kSpecial = -0.1, with x0 at its bound of 1e8: the postsolved
    // activity misses the side by rounding, so its value reads as basic.
    const auto lpWith = [](Real special_upper) {
        LpProblem lp = baseLp(0.1);
        lp.obj[0] = -1.0;
        lp.col_upper[0] = 1e8;
        lp.col_upper[kSpecial] = special_upper;
        std::vector<Triplet> entries{
            {kCoverRows, 0, 1.0}, {kCoverRows, 1, 1.0}, {kCoverRows, kSpecial, -1.0}};
        for (Index i = 0; i < lp.num_rows; ++i) {
            const auto row = lp.matrix.row(i);
            for (Index e = 0; e < row.size() && i != kCoverRows; ++e) {
                entries.push_back({i, row.indices[e], row.values[e]});
            }
        }
        lp.matrix = SparseMatrix(lp.num_rows, lp.num_cols, entries);
        std::fill(lp.row_upper.begin() + kCoverRows, lp.row_upper.end(), 1e10);
        lp.row_lower[kCoverRows] = lp.row_upper[kCoverRows] = -0.1;
        return lp;
    };
    const LpProblem stored = lpWith(2e8);
    const LpProblem next = lpWith(0.5e8);
    REQUIRE(BasisStore::structureKey(stored) == BasisStore::structureKey(next));
    REQUIRE(substitutesSpecial(stored));
    REQUIRE_FALSE(substitutesSpecial(next));

    BasisStore store;
    const BasisStoreResult first = store.solve(stored);
    checkAgainstCold(stored, first);
    REQUIRE(first.primals[0] == 1e8);
    const Real activity = first.primals[0] + first.primals[1] - first.primals[kSpecial];
    REQUIRE(std::abs(activity + 0.1) > 1e-9);
    const BasisStoreResult got = store.solve(next);
    checkAgainstCold(next, got);
    CHECK(got.warm_started);
    CHECK(got.start_basics_dropped == 0);
}

TEST_CASE("BasisStore: solves the LP relaxation of a model with integers", "[basis_store]") {
    const LpProblem base = baseLp();
    LpProblem mip = base;
    mip.col_type.assign(mip.col_type.size(), VarType::Integer);
    BasisStore store;
    for (std::uint64_t s = 1; s <= 3; ++s) {
        const BasisStoreResult got = store.solve(member(mip, s, 0.1));
        checkAgainstCold(member(base, s, 0.1), got);
    }
    LpProblem semi = base;
    semi.col_type[0] = VarType::SemiContinuous;
    CHECK_THROWS_AS(store.solve(semi), std::invalid_argument);
    LpProblem sos = base;
    sos.native_sos1.push_back({0, 1});
    CHECK_THROWS_AS(store.solve(sos), std::invalid_argument);
}

TEST_CASE("BasisStore: checks an Infeasible of the final primal tolerance (#695)",
          "[basis_store]") {
    // #599's seed 45619, optimum -0.01 at (1, 0, 0): presolve's rounding
    // leaves its reduced LP infeasible by 1.2e-9 (test_presolve.cpp).
    LpProblem lp;
    lp.num_cols = 3;
    lp.num_rows = 5;
    lp.obj = {-0.01, 0.0, 0.0};
    lp.col_lower = {-kInf, -100.0, -100.0};
    lp.col_upper = {1.0, 0.001, kInf};
    lp.col_type.assign(3, VarType::Continuous);
    lp.row_lower = {-10.0, -kInf, 10.0, -kInf, 0.0};
    lp.row_upper = {-10.0, 1.0, 10.0, -0.00999999, kInf};
    const std::vector<Triplet> entries = {
        {0, 0, -10.0}, {0, 1, -49.0}, {0, 2, -2.0}, {1, 0, 1.0},    {1, 1, 2.0},
        {1, 2, 7.0},   {2, 0, 10.0},  {2, 1, -1.0}, {2, 2, -7.0},   {3, 0, -0.01},
        {3, 1, -49.0}, {3, 2, -49.0}, {4, 1, 1.0},  {4, 2, 10000.0}};
    lp.matrix = SparseMatrix(5, 3, entries);
    {
        // Presolve stops before that rounding, as its later rounds would
        // only move bounds (#844).
        BasisStore store;
        const auto out = store.solve(lp);
        REQUIRE(out.result.status == Status::Optimal);
        CHECK(std::abs(out.result.objective + 0.01) <= 1e-9);
        CHECK_FALSE(out.resolved_without_presolve);
    }
    // Beside it, w_k + w_(k+1) + w_(k+2) = 3 with the last two w fixed at 1
    // by the last rows: each round fixes the next w or two, so presolve goes
    // on tightening the seed's bounds too.
    constexpr Index kChain = 60;
    std::vector<Triplet> chained = entries;
    for (Index k = 0; k < kChain; ++k) {
        lp.obj.push_back(0.0);
        lp.col_lower.push_back(-kInf);
        lp.col_upper.push_back(kInf);
        lp.col_type.push_back(VarType::Continuous);
        const Index length = k + 2 < kChain ? 3 : 1;
        for (Index c = 0; c < length; ++c) {
            chained.push_back({5 + k, 3 + k + c, 1.0});
        }
        lp.row_lower.push_back(static_cast<Real>(length));
        lp.row_upper.push_back(static_cast<Real>(length));
    }
    lp.num_cols += kChain;
    lp.num_rows += kChain;
    lp.matrix = SparseMatrix(lp.num_rows, lp.num_cols, chained);
    BasisStore store;
    const auto out = store.solve(lp);
    REQUIRE(out.result.status == Status::Optimal);
    CHECK(std::abs(out.result.objective + 0.01) <= 1e-9);
    CHECK(out.resolved_without_presolve);
    CHECK_FALSE(out.presolved);
}

TEST_CASE("BasisStore: capacity 0 stores nothing, a bad share throws", "[basis_store]") {
    const LpProblem base = baseLp();
    BasisStoreOptions opts;
    opts.capacity = 0;
    BasisStore store(opts);
    for (std::uint64_t s = 1; s <= 2; ++s) {
        const LpProblem lp = member(base, s, 0.1);
        const BasisStoreResult got = store.solve(lp);
        checkAgainstCold(lp, got);
        CHECK_FALSE(got.key_matched);
    }
    CHECK(store.size(BasisStore::structureKey(base)) == 0);

    BasisStoreOptions bad;
    bad.guard_share = std::nan("");
    CHECK_THROWS_AS(BasisStore(bad), std::invalid_argument);
    bad.guard_share = -0.1;
    CHECK_THROWS_AS(BasisStore(bad), std::invalid_argument);
    for (const double factor : {0.5, static_cast<double>(kInf), std::nan("")}) {
        BasisStoreOptions o;
        o.guard_proven_factor = factor;
        CHECK_THROWS_AS(BasisStore(o), std::invalid_argument);
    }
    BasisStoreOptions o;
    o.guard_retry = -1;
    CHECK_THROWS_AS(BasisStore(o), std::invalid_argument);
    for (const double growth : {0.9, std::nan("")}) {
        BasisStoreOptions g;
        g.guard_presolve_growth = growth;
        CHECK_THROWS_AS(BasisStore(g), std::invalid_argument);
    }
}

TEST_CASE("BasisStore: a dropped start's larger LP is presolved again (#866)", "[basis_store]") {
    // The first member's presolve substitutes kSpecial out, the second's
    // cannot, so the third's may not: its LP has a row and a column more than
    // the first's, the family's only one presolved without a start.
    const Real room = specialRowRoom();
    const auto lpWith = [](LpProblem lp) {
        for (Index i = kCoverRows + 1; i < kCoverRows + kCapRows; ++i) {
            lp.row_upper[i] = 1e6;
        }
        return lp;
    };
    const LpProblem small = lpWith(specialRowLp(20.0, room + 2.0, room, room));
    const LpProblem large = lpWith(specialRowLp(20.0, 0.5 * room, room, room));
    LpProblem far = small;
    std::reverse(far.obj.begin(), far.obj.begin() + kSpecial);
    REQUIRE(BasisStore::structureKey(small) == BasisStore::structureKey(large));
    REQUIRE(BasisStore::structureKey(small) == BasisStore::structureKey(far));
    REQUIRE(substitutesSpecial(small));
    REQUIRE_FALSE(substitutesSpecial(large));
    REQUIRE(substitutesSpecial(far));
    const Int cold_iterations = BasisStore().solve(far).result.iterations;

    for (const bool again : {true, false}) {
        INFO("again " << again);
        BasisStoreOptions opts;
        opts.capacity = 1;
        opts.guard_floor = 1;
        // Setup alone takes over a cold solve of this small LP.
        opts.guard_share = 1.5;
        opts.guard_proven_factor = 1.0;
        opts.guard_presolve_growth = again ? 1.0 : static_cast<double>(kInf);
        BasisStore store(opts);
        CHECK_FALSE(store.solve(small).presolved_again);
        const BasisStoreResult second = store.solve(large);
        checkAgainstCold(large, second);
        REQUIRE(second.warm_started);
        REQUIRE_FALSE(second.guard_fired);
        CHECK_FALSE(second.presolved_again);
        const BasisStoreResult got = store.solve(far);
        checkAgainstCold(far, got);
        REQUIRE(got.guard_fired);
        CHECK(got.presolved_again == again);
        if (again) {
            CHECK(got.result.iterations == got.warm_iterations + cold_iterations);
        }
        // Only presolved again does its basis let the next member reduce as far.
        const BasisStoreResult next = store.solve(far);
        checkAgainstCold(far, next);
        REQUIRE(next.warm_started);
        const auto rows = static_cast<Index>(storePresolve(far).rowMapping().size());
        CHECK((next.start_basics_kept == rows) == again);
    }
}

TEST_CASE("BasisStore: the guard's larger cap goes to families whose starts work (#866)",
          "[basis_store]") {
    // `base` again ends within the larger cap, a member far from it does not.
    const LpProblem base = baseLp();
    const LpProblem far = member(base, 41, 0.6);
    BasisStoreOptions opts;
    opts.guard_floor = 0;
    opts.capacity = 1;
    std::optional<BasisStore> store;

    double cold_work = 0.0;
    double cold_solves = 0.0;
    const auto next = [&](const LpProblem& lp, double share) {
        const double cap = cold_solves > 0.0 ? std::ceil(share * (cold_work / cold_solves)) : 0.0;
        const BasisStoreResult got = store->solve(lp);
        checkAgainstCold(lp, got);
        REQUIRE_FALSE(got.resolved_without_presolve);
        CHECK(got.work_cap == static_cast<std::uint64_t>(cap));
        if (got.guard_fired || !got.warm_started) {
            cold_work += static_cast<double>(got.work - got.warm_work);
            cold_solves += 1.0;
        }
        return got;
    };
    const auto missed = [](const BasisStoreResult& r) { return r.guard_fired || r.warm_skipped; };
    SECTION("again after guard_retry misses") {
        opts.guard_share = 0.05;
        opts.guard_proven_factor = 6.0;
        opts.guard_retry = 3;
        store.emplace(opts);
        const double small = opts.guard_share;
        const double large = opts.guard_share * opts.guard_proven_factor;
        (void)next(base, 0.0);
        CHECK_FALSE(missed(next(base, large)));  // the family's first warm solve
        CHECK_FALSE(missed(next(base, large)));  // the last one worked
        CHECK(next(far, large).guard_fired);
        CHECK(missed(next(base, small)));
        CHECK(missed(next(far, small)));
        CHECK_FALSE(missed(next(far, large)));  // three misses: tried again
        CHECK_FALSE(missed(next(far, large)));  // and it worked
    }
    SECTION("again after a start that works under the small one") {
        opts.guard_share = 0.3;
        opts.guard_proven_factor = 1.5;
        opts.guard_retry = 0;
        store.emplace(opts);
        const double small = opts.guard_share;
        const double large = opts.guard_share * opts.guard_proven_factor;
        (void)next(base, 0.0);
        CHECK_FALSE(missed(next(base, large)));
        CHECK(next(far, large).guard_fired);
        CHECK_FALSE(missed(next(far, small)));
        CHECK_FALSE(missed(next(far, large)));
    }
}

TEST_CASE("BasisStore: the guard drops the start and returns the cold answer", "[basis_store]") {
    const LpProblem base = baseLp();
    BasisStoreOptions opts;
    opts.guard_share = 0.0;
    opts.guard_floor = 1;
    BasisStore store(opts);
    checkAgainstCold(base, store.solve(base));
    // Far from the stored member: the start needs more than one pivot.
    const LpProblem lp = member(base, 41, 0.6);
    const BasisStoreResult got = store.solve(lp);
    checkAgainstCold(lp, got);
    CHECK(got.warm_started);
    CHECK(got.cap == 1);
    CHECK(got.guard_fired);
    // The work cap (one mean cold iteration's work here) can fire first.
    CHECK(got.warm_iterations <= 1);
    CHECK(got.result.iterations > got.warm_iterations);
}

TEST_CASE("BasisStore: the work cap fires before the iteration cap", "[basis_store]") {
    // The warm start's own factorization costs more than a mean cold
    // iteration, so a warm solve far from the stored member reaches
    // guard_floor * W / E work before guard_floor iterations.
    const LpProblem base = baseLp();
    BasisStoreOptions opts;
    opts.guard_share = 0.0;
    opts.guard_floor = 5;
    BasisStore store(opts);
    const BasisStoreResult first = store.solve(base);
    checkAgainstCold(base, first);
    REQUIRE_FALSE(first.resolved_without_presolve);  // one cold solve
    REQUIRE(first.result.iterations > 0);
    CHECK(first.work_cap == 0);  // no family yet
    const LpProblem lp = member(base, 41, 0.6);
    const BasisStoreResult got = store.solve(lp);
    checkAgainstCold(lp, got);
    CHECK(got.cap == 5);
    CHECK(got.work_cap == static_cast<std::uint64_t>(5.0 * static_cast<double>(first.work) /
                                                     first.result.iterations));
    CHECK(got.guard_fired);
    CHECK(got.work_cap_fired);
    CHECK(got.warm_iterations < got.cap);
    CHECK(got.warm_work >= got.work_cap);
    CHECK(got.work > got.warm_work);  // the cold solve's work added
}

TEST_CASE("BasisStore: the same family twice gives the same work, picks and answers",
          "[basis_store]") {
    const LpProblem base = baseLp();
    for (const auto pick : {BasisStoreOptions::Pick::Latest, BasisStoreOptions::Pick::Nearest}) {
        BasisStoreOptions opts;
        opts.pick = pick;
        opts.guard_floor = 3;  // some members fire the guard
        std::vector<BasisStoreResult> runs[2];
        for (auto& run : runs) {
            BasisStore store(opts);
            for (std::uint64_t s = 1; s <= 8; ++s) {
                run.push_back(store.solve(member(base, 60 + s, 0.4)));
            }
        }
        CHECK(std::any_of(runs[0].begin(), runs[0].end(),
                          [](const BasisStoreResult& r) { return r.work_cap_fired; }));
        for (std::size_t k = 0; k < runs[0].size(); ++k) {
            const BasisStoreResult& a = runs[0][k];
            const BasisStoreResult& b = runs[1][k];
            CHECK(a.work == b.work);
            CHECK(a.warm_work == b.warm_work);
            CHECK(a.work_cap == b.work_cap);
            CHECK(a.work_cap_fired == b.work_cap_fired);
            CHECK(a.warm_setup_work == b.warm_setup_work);
            CHECK(a.warm_skipped == b.warm_skipped);
            CHECK(a.guard_fired == b.guard_fired);
            CHECK(a.picked_age == b.picked_age);
            CHECK(a.pick_distance == b.pick_distance);
            CHECK(a.result.status == b.result.status);
            CHECK(a.result.iterations == b.result.iterations);
            CHECK(a.result.objective == b.result.objective);
            CHECK(a.primals == b.primals);
            CHECK(a.work > 0);
        }
    }
}

TEST_CASE("BasisStore: a family whose warm setup reaches the work cap is solved cold",
          "[basis_store]") {
    // A work cap of 1: the first warm solve reaches it at its first
    // iteration's check, so its setup work alone is the cap; the next member
    // skips the warm attempt.
    const LpProblem base = baseLp();
    BasisStoreOptions opts;
    opts.guard_share = 1e-12;
    opts.guard_floor = 0;
    BasisStore store(opts);
    checkAgainstCold(base, store.solve(base));
    const LpProblem lp1 = member(base, 51, 0.6);
    const BasisStoreResult first = store.solve(lp1);
    checkAgainstCold(lp1, first);
    REQUIRE(first.work_cap == 1);
    CHECK(first.warm_started);
    CHECK_FALSE(first.warm_skipped);
    CHECK(first.work_cap_fired);
    CHECK(first.warm_iterations == 0);
    CHECK(first.warm_setup_work >= 1);
    CHECK(first.warm_setup_work <= first.warm_work);  // then the work after the loop
    const LpProblem lp2 = member(base, 52, 0.6);
    const BasisStoreResult second = store.solve(lp2);
    checkAgainstCold(lp2, second);
    CHECK(second.key_matched);
    CHECK(second.warm_skipped);
    CHECK_FALSE(second.warm_started);
    CHECK_FALSE(second.guard_fired);
    CHECK(second.picked_age == -1);
    CHECK(second.warm_iterations == 0);
    CHECK(second.work_cap > 0);
}

TEST_CASE("DualSimplexSolver: setupWork is W up to the first iteration's check",
          "[basis_store][dual_simplex]") {
    const LpProblem lp = baseLp();
    DualSimplexOptions opts;
    opts.actual_work_counter = true;
    DualSimplexSolver solver;
    solver.setVerbose(false);
    solver.setOptions(opts);
    solver.load(lp);
    const LpResult res = solver.solve();
    REQUIRE(res.status == Status::Optimal);
    REQUIRE(res.iterations > 0);
    CHECK(solver.setupWork() > 0);
    CHECK(solver.setupWork() < solver.solveWork());
    // A cap at the setup's work stops the solve at its first check.
    DualSimplexSolver capped;
    capped.setVerbose(false);
    capped.setOptions(opts);
    capped.load(lp);
    capped.setWorkLimit(solver.setupWork());
    const LpResult stopped = capped.solve();
    CHECK(stopped.status == Status::IterLimit);
    CHECK(stopped.iterations == 0);
    CHECK(capped.setupWork() == solver.setupWork());
    // With the counter closed and no limit, no W is counted.
    opts.actual_work_counter = false;
    DualSimplexSolver closed;
    closed.setVerbose(false);
    closed.setOptions(opts);
    closed.load(lp);
    REQUIRE(closed.solve().iterations == res.iterations);
    CHECK(closed.solveWork() == 0);
    CHECK(closed.setupWork() == 0);
}

TEST_CASE("DualSimplexSolver: the work limit ends a solve as the iteration limit does",
          "[basis_store][dual_simplex]") {
    const LpProblem lp = baseLp();
    const auto solved = [&](std::uint64_t limit) {
        auto solver = std::make_unique<DualSimplexSolver>();
        solver->setVerbose(false);
        DualSimplexOptions opts;
        opts.actual_work_counter = true;  // W counted without a limit too
        solver->setOptions(opts);
        solver->load(lp);
        if (limit > 0) {
            solver->setWorkLimit(limit);
        }
        const LpResult res = solver->solve();
        return std::pair{res, std::move(solver)};
    };
    const auto [free_res, free_solver] = solved(0);
    REQUIRE(free_res.status == Status::Optimal);
    CHECK(free_solver->workLimit() == 0);
    const std::uint64_t w = free_solver->solveWork();
    REQUIRE(w > 0);
    REQUIRE(free_res.iterations > 2);

    SECTION("W is the same on every run") {
        const auto [res, solver] = solved(0);
        CHECK(solver->solveWork() == w);
        CHECK(res.iterations == free_res.iterations);
    }
    SECTION("a limit past W changes nothing") {
        const auto [res, solver] = solved(w + 1);
        CHECK(res.status == Status::Optimal);
        CHECK(res.iterations == free_res.iterations);
        CHECK(solver->solveWork() == w);
    }
    SECTION("a limit under W stops the solve early") {
        const auto [res, solver] = solved(w / 2);
        CHECK(res.status == Status::IterLimit);
        CHECK(res.iterations < free_res.iterations);
        CHECK(solver->solveWork() >= w / 2);
        // The next solve goes on from where it stopped, under no limit.
        solver->setWorkLimit(0);
        const LpResult rest = solver->solve();
        CHECK(rest.status == Status::Optimal);
        CHECK(std::abs(rest.objective - free_res.objective) <=
              1e-9 * (1.0 + std::abs(free_res.objective)));
    }
}

TEST_CASE("completeBasis: makes any start one setBasis takes", "[basis_store]") {
    // Rows: x0 + x1 >= 1, x0 + x1 <= 4 (the same columns), x2 <= 3.
    // x0 in [0, 5], x1 in [0, inf), x2 free.
    LpProblem lp;
    lp.num_cols = 3;
    lp.num_rows = 3;
    lp.obj = {1.0, 2.0, 0.0};
    lp.col_lower = {0.0, 0.0, -kInf};
    lp.col_upper = {5.0, kInf, kInf};
    lp.col_type.assign(3, VarType::Continuous);
    lp.row_lower = {1.0, -kInf, -kInf};
    lp.row_upper = {kInf, 4.0, 3.0};
    lp.matrix =
        SparseMatrix(3, 3, {{0, 0, 1.0}, {0, 1, 1.0}, {1, 0, 1.0}, {1, 1, 1.0}, {2, 2, 1.0}});
    using B = BasisStatus;
    const auto basics = [](const std::vector<B>& basis) {
        return std::count(basis.begin(), basis.end(), B::Basic);
    };
    const auto loads = [&](const std::vector<B>& basis) {
        DualSimplexSolver solver;
        solver.setVerbose(false);
        solver.load(lp);
        solver.setBasis(basis);
        return solver.getBasis() == basis;
    };

    SECTION("too many basics") {
        std::vector<B> basis(6, B::Basic);
        const Index kept = completeBasis(lp, basis);
        CHECK(kept == 3);
        CHECK(basics(basis) == 3);
        CHECK(loads(basis));
    }
    SECTION("no basics: the slack basis") {
        std::vector<B> basis(6, B::AtLower);
        CHECK(completeBasis(lp, basis) == 0);
        CHECK(basis[3] == B::Basic);
        CHECK(basis[4] == B::Basic);
        CHECK(basis[5] == B::Basic);
        CHECK(loads(basis));
    }
    SECTION("dependent columns: x0 and x1 on two parallel rows") {
        std::vector<B> basis = {B::Basic, B::Basic, B::AtLower, B::AtLower, B::AtUpper, B::AtUpper};
        // x0 and x1 have the same column in rows 0 and 1: one is dropped,
        // and the logicals of rows 1 or 0 and 2 fill in.
        const Index kept = completeBasis(lp, basis);
        CHECK(kept == 1);
        CHECK(basics(basis) == 3);
        CHECK(basis[5] == B::Basic);
        CHECK(loads(basis));
    }
    SECTION("statuses at bounds the model lacks move to one it has") {
        std::vector<B> basis = {B::AtUpper, B::AtUpper, B::AtLower, B::Basic, B::Basic, B::Basic};
        CHECK(completeBasis(lp, basis) == 3);
        CHECK(basis[0] == B::AtUpper);  // x0 has an upper bound
        CHECK(basis[1] == B::AtLower);  // x1 has none
        CHECK(basis[2] == B::Free);     // x2 has neither
        CHECK(loads(basis));
    }
    SECTION("a wrong size throws") {
        std::vector<B> basis(5, B::Basic);
        CHECK_THROWS(completeBasis(lp, basis));
    }
}
