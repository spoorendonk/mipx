#include "lurking_bounds.h"

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstddef>
#include <tuple>

namespace mipx {

namespace {

constexpr Real kFeasTol = 1e-6;     // mip_feasibility_tolerance
constexpr Real kMaxBound = 1e9;     // Columns bounded beyond it are left out.
constexpr Real kLargeDomain = 512;  // addRootRedcost's "large" column domain.
constexpr Int kMaxStepsExponent = 10;

bool isInteger(VarType type) {
    return type == VarType::Integer || type == VarType::Binary;
}

/// The number of bounds recorded per column is at most 2 to this: 10, or
/// fewer when many columns have a large domain.
Int stepsExponent(std::span<const VarType> types, std::span<const Real> lower,
                  std::span<const Real> upper, std::span<const Real> reduced_costs) {
    std::uint64_t large = 0;
    for (std::size_t j = 0; j < types.size(); ++j) {
        if (isInteger(types[j]) && upper[j] - lower[j] >= kLargeDomain &&
            std::abs(reduced_costs[j]) > kFeasTol) {
            ++large;
        }
    }
    const Int shift = std::bit_width(large / 10);  // frexp's exponent
    return shift > 5 ? kMaxStepsExponent - std::min(shift, kMaxStepsExponent) + 5
                     : kMaxStepsExponent;
}

}  // namespace

void LurkingBounds::record(std::span<const VarType> types, std::span<const Real> lower,
                           std::span<const Real> upper, std::span<const Real> reduced_costs,
                           Real objective) {
    const std::size_t n = types.size();
    if (reduced_costs.size() < n) {
        return;
    }
    lower_.resize(n);
    upper_.resize(n);
    const Int exponent = stepsExponent(types, lower, upper, reduced_costs);
    const std::int64_t max_steps = std::int64_t{1} << exponent;

    // `direction` 1 records upper bounds of a column at its lower bound
    // `from`, -1 lower bounds of one at its upper bound.
    const auto findLurkingBounds = [&](std::int64_t direction, Real from, Real to, Real cost,
                                       Steps& steps) {
        if (std::abs(from) >= kMaxBound) {
            return;
        }
        const auto sign = static_cast<Real>(direction);
        const auto first = static_cast<std::int64_t>(std::llround(from));
        const std::int64_t last = sign * to >= kMaxBound
                                      ? first + direction * max_steps
                                      : static_cast<std::int64_t>(std::llround(to)) - direction;
        const std::int64_t range = direction * (last - first);
        const std::int64_t step =
            direction * (range > max_steps ? (range + max_steps - 1) >> exponent : 1);
        const Real shift = sign * (1.0 - 10.0 * kFeasTol);
        // addRootRedcost compares each bound with every later step, then with
        // every earlier one. The steps loosen strictly as the cutoff rises, so
        // the nearest ones decide: a bound goes in only where every later step
        // is looser, and takes out the earlier ones as loose as it. The new
        // cutoffs rise too, so one pass merges them.
        merged_.clear();
        auto next = steps.cbegin();
        for (std::int64_t bound = first; direction * bound <= direction * last; bound += step) {
            const Real cutoff = (static_cast<Real>(bound - first) + shift) * cost + objective;
            if (cutoff < objective + kFeasTol) {
                continue;
            }
            for (; next != steps.cend() && next->cutoff < cutoff; ++next) {
                merged_.push_back(*next);
            }
            // Only this call's last bound can be in already at this cutoff,
            // and it is tighter.
            if ((!merged_.empty() && merged_.back().cutoff >= cutoff) ||
                (next != steps.cend() && direction * next->bound < direction * (bound + step))) {
                continue;
            }
            while (!merged_.empty() && direction * merged_.back().bound >= direction * bound) {
                merged_.pop_back();
            }
            merged_.push_back({cutoff, bound});
        }
        merged_.insert(merged_.end(), next, steps.cend());
        steps.assign(merged_.begin(), merged_.end());
    };

    for (std::size_t j = 0; j < n; ++j) {
        if (!isInteger(types[j]) || lower[j] >= upper[j]) {
            continue;
        }
        if (reduced_costs[j] > kFeasTol) {
            findLurkingBounds(1, lower[j], upper[j], reduced_costs[j], upper_[j]);
        } else if (reduced_costs[j] < -kFeasTol) {
            findLurkingBounds(-1, upper[j], lower[j], reduced_costs[j], lower_[j]);
        }
    }
}

std::vector<LurkingBounds::Change> LurkingBounds::collect(std::span<const Real> lower,
                                                          std::span<const Real> upper) const {
    std::vector<Change> changes;
    for (std::size_t j = 0; j < lower_.size(); ++j) {
        const auto col = static_cast<Index>(j);
        for (const auto& [cutoff, bound] : lower_[j]) {
            if (static_cast<Real>(bound) > lower[j]) {
                changes.push_back({cutoff, col, static_cast<Real>(bound), false});
            }
        }
        for (const auto& [cutoff, bound] : upper_[j]) {
            if (static_cast<Real>(bound) < upper[j]) {
                changes.push_back({cutoff, col, static_cast<Real>(bound), true});
            }
        }
    }
    std::ranges::sort(changes, [](const Change& a, const Change& b) {
        return std::tie(b.cutoff, a.col, a.is_upper, a.bound) <
               std::tie(a.cutoff, b.col, b.is_upper, b.bound);
    });
    return changes;
}

}  // namespace mipx
