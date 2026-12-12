// Lifted covers of a base inequality (src/cuts/cover_lifting.h) and their
// choice against the CMIR cut (src/cuts/cut_generation.h), #757.

#include "cuts/cover_lifting.h"
#include "cuts/cut_generation.h"
#include "mipx/mip_solver.h"

#include <algorithm>
#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_floating_point.hpp>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <random>
#include <vector>

using namespace mipx;
using namespace mipx::cut_generation;
using Catch::Matchers::WithinAbs;

namespace {

const std::function<bool()> kNoDeadline = [] { return false; };

struct Column {
    Real val;
    Real upper;
    Real solval;
    bool integral = true;
};

BaseInequality makeBase(const std::vector<Column>& columns, Real rhs) {
    BaseInequality base;
    for (const Column& c : columns) {
        base.cols.push_back(static_cast<Index>(base.cols.size()));
        base.vals.push_back(c.val);
        base.upper.push_back(c.upper);
        base.solval.push_back(c.solval);
        base.sign.push_back(1.0);
        base.offset.push_back(0.0);
        base.integral.push_back(c.integral ? 1 : 0);
    }
    base.rhs = rhs;
    return base;
}

/// The columns' values in the unflipped space that `cut` was built from.
Real cutActivity(const BaseInequality& cut, const std::vector<Real>& x) {
    Real sum = 0.0;
    for (std::size_t i = 0; i < cut.size(); ++i) {
        sum += cut.vals[i] * (cut.sign[i] * x[cut.cols[i]] + cut.offset[i]);
    }
    return sum;
}

enum class Kind : std::uint8_t { Binary, MixedBinary, Integer, MixedInteger };

/// A random base inequality over 3 to 6 integer columns and, for the mixed
/// kinds, a last continuous one of negative coefficient and no upper bound,
/// with a fractional point that meets it.
BaseInequality randomBase(std::mt19937& rng, Kind kind) {
    auto draw = [&](int lo, int hi) {
        return static_cast<Real>(std::uniform_int_distribution<int>(lo, hi)(rng));
    };
    const bool general = kind == Kind::Integer || kind == Kind::MixedInteger;
    const bool continuous = kind == Kind::MixedBinary || kind == Kind::MixedInteger;
    const int n = static_cast<int>(draw(3, general ? 5 : 6));
    std::vector<Column> columns;
    Real weight = 0.0;
    for (int j = 0; j < n; ++j) {
        const Real upper = general ? draw(1, 3) : 1.0;
        // Equal coefficients, and multiples of each other, are the cases
        // where the lifting functions meet their breakpoints.
        const Real val = draw(1, 12) / (draw(0, 3) == 0.0 ? 8.0 : 4.0);
        columns.push_back({val, upper, 0.0});
        weight += val * upper;
    }
    const Real rhs = std::max(0.25, std::floor(weight * draw(2, 9) / 10.0 * 4.0) / 4.0);
    // Fill columns in random order up to the right-hand side: at most one is
    // fractional, as at a knapsack's LP optimum, others at their bounds.
    std::vector<std::size_t> order(columns.size());
    for (std::size_t j = 0; j < order.size(); ++j) {
        order[j] = j;
    }
    std::ranges::shuffle(order, rng);
    Real room = rhs;
    for (std::size_t j : order) {
        columns[j].solval = std::min(columns[j].upper, room / columns[j].val);
        room -= columns[j].solval * columns[j].val;
    }
    if (continuous) {
        columns.push_back({-draw(1, 4) / 2.0, kInf, 0.0, false});
    }
    return makeBase(columns, rhs);
}

/// Largest violation of `cut` over the points of `base`: every integer
/// assignment, with the continuous column, last if any, as small as the base
/// inequality lets it be, which is where a cut of negative coefficient on it
/// is most violated.
Real worstViolation(const BaseInequality& base, const BaseInequality& cut) {
    std::vector<Real> x(base.size(), 0.0);
    const bool continuous = base.integral.back() == 0;
    const std::size_t num_ints = base.size() - (continuous ? 1 : 0);
    Real worst = -kInf;
    std::function<void(std::size_t, Real)> visit = [&](std::size_t j, Real activity) {
        if (j == num_ints) {
            const Real excess = std::max(0.0, activity - base.rhs);
            if (continuous) {
                x[j] = excess / -base.vals[j];
            } else if (excess > 0.0) {
                return;
            }
            worst = std::max(worst, cutActivity(cut, x) - cut.rhs);
            return;
        }
        for (x[j] = 0.0; x[j] <= base.upper[j]; ++x[j]) {
            visit(j + 1, activity + base.vals[j] * x[j]);
        }
    };
    visit(0, 0.0);
    return worst;
}

}  // namespace

TEST_CASE("Lifted cover: a binary knapsack lifts its cover", "[cuts][cover]") {
    // 5 x0 + 5 x1 + 5 x2 + 8 x3 + 10 x4 <= 14 at x0 = x1 = 1, x2 = 0.8. The cover
    // {x0, x1, x2} gives x0 + x1 + x2 <= 2, and lifting adds x3 + 2 x4.
    BaseInequality base = makeBase(
        {{5.0, 1.0, 1.0}, {5.0, 1.0, 1.0}, {5.0, 1.0, 0.8}, {8.0, 1.0, 0.0}, {10.0, 1.0, 0.0}},
        14.0);
    const BaseInequality original = base;
    REQUIRE(liftedCover(base, 0, kNoDeadline) == CoverResult::IntegralCut);
    CHECK(base.vals == std::vector<Real>{1.0, 1.0, 1.0, 1.0, 2.0});
    CHECK(base.rhs == 2.0);
    CHECK(worstViolation(original, base) == 0.0);
}

TEST_CASE("Lifted cover: a column past the whole cover keeps HiGHS's coefficient",
          "[cuts][cover]") {
    // x0 + x1 + 10 x2 <= 1.5: abar = 0.75, and x2 gets round(10 / 0.75) - 1.
    BaseInequality base = makeBase({{1.0, 1.0, 1.0}, {1.0, 1.0, 0.5}, {10.0, 1.0, 0.0}}, 1.5);
    REQUIRE(liftedCover(base, 0, kNoDeadline) == CoverResult::IntegralCut);
    CHECK(base.vals == std::vector<Real>{1.0, 1.0, 12.0});
    CHECK(base.rhs == 1.0);
}

TEST_CASE("Lifted cover: no cover, no cut", "[cuts][cover]") {
    // The columns off zero fit under the right-hand side at their bounds.
    BaseInequality base = makeBase({{2.0, 1.0, 0.5}, {3.0, 1.0, 1.0}, {9.0, 1.0, 0.0}}, 6.0);
    CHECK(liftedCover(base, 0, kNoDeadline) == CoverResult::None);
    BaseInequality no_room = makeBase({{2.0, 1.0, 0.5}, {3.0, 1.0, 1.0}}, 0.0);
    CHECK(liftedCover(no_room, 0, kNoDeadline) == CoverResult::None);
}

TEST_CASE("Lifted cover: covers keep every feasible point", "[cuts][cover]") {
    for (const Kind kind : {Kind::Binary, Kind::MixedBinary, Kind::Integer, Kind::MixedInteger}) {
        std::mt19937 rng(757 + static_cast<unsigned>(kind));
        Int cuts = 0;
        Int violated = 0;
        Int tight = 0;
        for (int trial = 0; trial < 4000; ++trial) {
            const BaseInequality base = randomBase(rng, kind);
            BaseInequality cut = base;
            const CoverResult result =
                liftedCover(cut, static_cast<std::uint64_t>(trial), kNoDeadline);
            if (result == CoverResult::None) {
                continue;
            }
            ++cuts;
            const Real worst = worstViolation(base, cut);
            INFO("kind " << static_cast<int>(kind) << " trial " << trial << " worst " << worst);
            REQUIRE(worst <= 1e-9);
            tight += worst >= -1e-9 ? 1 : 0;
            violated += cutActivity(cut, base.solval) > cut.rhs + 1e-6 ? 1 : 0;
            // Only a knapsack of binaries gives an integral cover, and it always.
            const bool binary = std::ranges::all_of(base.integral, [](char c) { return c != 0; }) &&
                                std::ranges::all_of(base.upper, [](Real u) { return u == 1.0; });
            REQUIRE((result == CoverResult::IntegralCut) == binary);
            if (binary) {
                REQUIRE(std::ranges::all_of(cut.vals, [](Real v) { return v == std::round(v); }));
                REQUIRE(cut.rhs == std::round(cut.rhs));
            }
        }
        INFO("kind " << static_cast<int>(kind) << ": " << cuts << " cuts, " << violated
                     << " violated, " << tight << " tight");
        CHECK(cuts > 1000);
        CHECK(violated > 500);
        CHECK(tight > 500);
    }
}

TEST_CASE("Cut generation: the better of cover and CMIR cut is kept", "[cuts][cover]") {
    // Trials with a usable cover where no CMIR cut was found, where a CMIR cut
    // of lower efficacy was passed over, and where a better one was taken.
    Int no_cmir = 0;
    Int cmir_passed_over = 0;
    Int cmir_taken = 0;
    auto efficacy = [](const BaseInequality& cut) {
        Real violation = -cut.rhs;
        Real norm = 0.0;
        for (std::size_t i = 0; i < cut.size(); ++i) {
            cut.updateViolationAndNorm(i, cut.vals[i], violation, norm);
        }
        return violation / std::sqrt(norm);
    };
    for (const Kind kind : {Kind::Binary, Kind::MixedBinary, Kind::Integer, Kind::MixedInteger}) {
        std::mt19937 rng(7570 + static_cast<unsigned>(kind));
        for (int trial = 0; trial < 2000; ++trial) {
            const BaseInequality base = randomBase(rng, kind);
            BaseInequality scaled = base;
            Real scale = 1.0;
            if (!preprocessBase(scaled, 100, scale)) {
                continue;
            }
            INFO("kind " << static_cast<int>(kind) << " trial " << trial);

            BaseInequality cmir = scaled;
            Real cmir_scale = scale;
            const bool has_cmir =
                tryGenerateCut(cmir, cmir_scale, CmirScales::All, false, 0, kNoDeadline);
            CHECK(cmir_scale == scale);
            BaseInequality cover = scaled;
            const CoverResult result = liftedCover(cover, 0, kNoDeadline);
            const bool has_cover = result != CoverResult::None && efficacy(cover) > kMinEfficacy;

            BaseInequality cut = scaled;
            Real cut_scale = scale;
            const bool has_cut =
                tryGenerateCut(cut, cut_scale, CmirScales::All, true, 0, kNoDeadline);
            REQUIRE(has_cut == (has_cover || has_cmir));
            if (!has_cut) {
                continue;
            }
            REQUIRE(worstViolation(base, cut) <= 1e-9);
            if (!has_cover) {
                continue;
            }
            REQUIRE(efficacy(cut) >= efficacy(cover) - 1e-12);
            const bool took_cover = cut.vals == cover.vals && cut.rhs == cover.rhs;
            if (took_cover) {
                REQUIRE(cut_scale == (result == CoverResult::IntegralCut ? 1.0 : scale));
                no_cmir += has_cmir ? 0 : 1;
                cmir_passed_over += has_cmir && efficacy(cmir) < efficacy(cover) - 1e-6 ? 1 : 0;
            } else {
                REQUIRE(cut_scale == scale);
                REQUIRE(efficacy(cut) > efficacy(cover) + kMinEfficacy / 2.0);
                ++cmir_taken;
            }
        }
    }
    INFO("no CMIR cut " << no_cmir << ", passed over " << cmir_passed_over << ", taken "
                        << cmir_taken);
    CHECK(cmir_passed_over > 50);
    CHECK(cmir_taken > 50);
}

TEST_CASE("Cut generation: covers are off by default", "[cuts][cover]") {
    CHECK_FALSE(CutFamilyConfig{}.cut_generation_covers);
    MipSolver solver;
    CHECK_FALSE(solver.getCutFamilyConfig().cut_generation_covers);
    solver.setCutGenerationCovers(true);
    CHECK(solver.getCutFamilyConfig().cut_generation_covers);
}
