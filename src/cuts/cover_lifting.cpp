// Translated from HiGHS 1.16.1, highs/mip/HighsCutGeneration.cpp; see
// cover_lifting.h.
//
// Deviations from HiGHS, none a correctness matter:
// - determineCover's order compares contributions and coefficients rounded to
//   the tolerance, where HiGHS compares them within it. That is not a strict
//   weak order, which std::sort needs.
// - Ties are broken by a hash of the column and the caller's seed; HiGHS seeds
//   its hash from the LP iteration and cut counts.
// - Only the LP point's cover: HiGHS's other order is for conflict cuts.

#include "cover_lifting.h"

#include "../presolve/cdouble.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <tuple>
#include <vector>

namespace mipx::cut_generation {

namespace {

using cdouble_detail::CDouble;

/// A cover of the base inequality: integer columns whose weight at their upper
/// bounds exceeds the right-hand side, by `lambda`.
struct Cover {
    std::vector<std::size_t> items;
    CDouble lambda = 0.0;
};

/// The splitmix64 finalizer.
std::uint64_t mix(std::uint64_t x) {
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}

/// HighsCutGeneration::determineCover, for the LP point.
bool determineCover(const BaseInequality& base, std::uint64_t tie_seed, Cover& cover) {
    if (base.rhs <= 10.0 * kFeasTol) {
        return false;
    }
    std::vector<std::size_t>& items = cover.items;
    items.clear();
    for (std::size_t j = 0; j < base.size(); ++j) {
        if (base.integral[j] != 0 && base.solval[j] > kFeasTol) {
            items.push_back(j);
        }
    }

    // Every column at its upper bound goes into the cover.
    const auto rest = std::partition(items.begin(), items.end(), [&](std::size_t j) {
        return base.solval[j] >= base.upper[j] - kFeasTol;
    });
    CDouble weight = 0.0;
    for (auto it = items.begin(); it != rest; ++it) {
        weight += CDouble(base.vals[*it]) * base.upper[*it];
    }

    // The others by their contribution to the activity, binaries first; for
    // equal ones the larger coefficient, which makes a facet more likely.
    std::vector<std::tuple<bool, Real, Real, std::uint64_t, std::size_t>> order;
    for (auto it = rest; it != items.end(); ++it) {
        const std::size_t j = *it;
        order.emplace_back(base.upper[j] >= 1.5,
                           -std::round(base.solval[j] * base.vals[j] / kFeasTol),
                           -std::round(base.vals[j] / kFeasTol),
                           mix(tie_seed ^ mix(static_cast<std::uint64_t>(base.cols[j]))), j);
    }
    std::ranges::sort(order);
    std::ranges::transform(order, rest, [](const auto& entry) { return std::get<4>(entry); });

    const Real min_lambda = std::max(10.0 * kFeasTol, kFeasTol * std::abs(base.rhs));
    auto cover_end = rest;
    while (cover_end != items.end() && !(weight - base.rhs > min_lambda)) {
        weight += CDouble(base.vals[*cover_end]) * base.upper[*cover_end];
        ++cover_end;
    }
    items.erase(cover_end, items.end());
    cover.lambda = weight - base.rhs;
    return !items.empty() && cover.lambda > min_lambda;
}

void sortByCoefficient(const BaseInequality& base, std::vector<std::size_t>& items) {
    std::ranges::stable_sort(
        items, [&](std::size_t a, std::size_t b) { return base.vals[a] > base.vals[b]; });
}

/// HighsCutGeneration::separateLiftedKnapsackCover: binaries only.
void liftKnapsackCover(BaseInequality& base, Cover& cover) {
    std::vector<std::size_t>& items = cover.items;
    sortByCoefficient(base, items);
    const std::size_t cover_size = items.size();

    // abar: the sum of min(abar, a_j) over the cover is the right-hand side.
    CDouble abar_exact = base.vals[items[0]];
    CDouble sigma = cover.lambda;
    for (std::size_t i = 1; i < cover_size; ++i) {
        const CDouble delta = abar_exact - base.vals[items[i]];
        const CDouble kdelta = static_cast<Real>(i) * delta;
        if (kdelta < sigma) {
            abar_exact = base.vals[items[i]];
            sigma -= kdelta;
        } else {
            abar_exact -= sigma * (1.0 / static_cast<Real>(i));
            sigma = 0.0;
            break;
        }
    }
    if (sigma > 0.0) {
        abar_exact = CDouble(base.rhs) / static_cast<Real>(cover_size);
    }
    const Real abar = static_cast<Real>(abar_exact);

    enum class Role : std::uint8_t { Outside, Large, Small };
    std::vector<Role> role(base.size(), Role::Outside);
    std::vector<Real> partial(cover_size);
    CDouble sum = 0.0;
    Real num_large = 0.0;
    for (std::size_t i = 0; i < cover_size; ++i) {
        const Real val = base.vals[items[i]];
        sum += std::min(abar, val);
        partial[i] = static_cast<Real>(sum);
        if (val > abar + kFeasTol) {
            ++num_large;
            role[items[i]] = Role::Large;
        } else {
            role[items[i]] = Role::Small;
        }
    }

    bool half_integral = false;
    auto lift = [&](Real z) {
        const Real hfrac = z / abar;
        Real coef = 0.0;
        const Real nearest = std::floor(hfrac + 0.5);
        if (nearest != 0.0 && std::abs(hfrac - nearest) * std::max(1.0, abar) <= kEpsilon &&
            nearest <= num_large - 1.0) {
            half_integral = true;
            coef = 0.5;
        }
        // The first h from here on with z <= partial[h]; past the cover's end
        // it stays where it started, as the column must be 0.
        const Real start = std::max(nearest - 1.0, 0.0);
        if (start >= static_cast<Real>(cover_size)) {
            return coef + start;
        }
        const auto h =
            std::partition_point(partial.begin() + static_cast<std::ptrdiff_t>(start),
                                 partial.end(), [&](Real sum_h) { return z > sum_h + kFeasTol; });
        return coef + static_cast<Real>(h - partial.begin());
    };

    base.rhs = static_cast<Real>(cover_size) - 1.0;
    for (std::size_t i = 0; i < base.size(); ++i) {
        base.vals[i] = role[i] == Role::Small ? 1.0 : lift(base.vals[i]);
    }
    if (half_integral) {
        base.rhs *= 2.0;
        for (Real& v : base.vals) {
            v *= 2.0;
        }
    }
}

/// HighsCutGeneration::separateLiftedMixedBinaryCover: binaries and continuous
/// columns.
bool liftMixedBinaryCover(BaseInequality& base, Cover& cover,
                          const std::function<bool()>& past_deadline) {
    std::vector<std::size_t>& items = cover.items;
    std::vector<char> in_cover(base.size(), 0);
    for (std::size_t j : items) {
        in_cover[j] = 1;
    }
    sortByCoefficient(base, items);

    // Partial sums of the cover's coefficients above lambda.
    const CDouble lambda = cover.lambda;
    std::vector<Real> partial;
    CDouble sum = 0.0;
    for (std::size_t j : items) {
        if (base.vals[j] - lambda <= kEpsilon) {
            break;
        }
        sum += base.vals[j];
        partial.push_back(static_cast<Real>(sum));
    }
    if (partial.empty()) {
        return false;
    }

    auto phi = [&](Real a) {
        for (std::size_t i = 0; i < partial.size(); ++i) {
            if (a <= partial[i] - lambda) {
                return static_cast<Real>(static_cast<Real>(i) * lambda);
            }
            if (a <= partial[i]) {
                return static_cast<Real>(static_cast<Real>(i + 1) * lambda +
                                         (CDouble(a) - partial[i]));
            }
        }
        return static_cast<Real>(static_cast<Real>(partial.size()) * lambda +
                                 (CDouble(a) - partial.back()));
    };

    CDouble rhs = -lambda;
    for (std::size_t i = 0; i < base.size(); ++i) {
        if (base.integral[i] == 0) {
            base.vals[i] = std::min(base.vals[i], 0.0);
        } else if (in_cover[i] != 0) {
            base.vals[i] = std::min(base.vals[i], static_cast<Real>(lambda));
            rhs += base.vals[i];
        } else {
            if (past_deadline()) {
                return false;
            }
            base.vals[i] = phi(base.vals[i]);
        }
    }
    base.rhs = static_cast<Real>(rhs);
    return true;
}

/// The cover column an integer cover's MIR inequality is built from.
struct MirColumn {
    std::size_t pos = 0;         // in the cover, sorted by coefficient
    std::size_t cplus_size = 0;  // the cover's leading columns above its threshold
};

/// The cover is sorted by coefficient, with prefix sums `m` of its weights.
/// Prefer a column off its upper bound, then one likely to meet the facet
/// conditions of the lifting function. False when none is usable.
bool selectMirColumn(const BaseInequality& base, const Cover& cover, const std::vector<CDouble>& m,
                     MirColumn& best) {
    const std::vector<std::size_t>& items = cover.items;
    bool found = false;
    bool best_at_upper = true;
    Real best_val = 0.0;
    for (std::size_t i = 0; i < items.size(); ++i) {
        const std::size_t j = items[i];
        const Real val = base.vals[j];
        const Real ub = base.upper[j];
        const bool at_upper = base.solval[j] >= ub - kFeasTol;
        if (at_upper && !best_at_upper) {
            continue;
        }
        const Real weight = ub * val;
        const CDouble mu = weight - cover.lambda;
        if (mu <= 10.0 * kFeasTol || std::abs(val) < 1000.0 * kFeasTol) {
            continue;
        }
        const Real mu_div_val = static_cast<Real>(mu / val);
        if (std::abs(mu_div_val - std::round(mu_div_val)) <= kFeasTol) {
            continue;
        }
        const Real eta = std::ceil(mu_div_val);
        const Real threshold = static_cast<Real>((CDouble(ub) - eta + 1.0) * val);
        const auto cplus_size = static_cast<std::size_t>(
            std::ranges::partition_point(items,
                                         [&](std::size_t k) { return base.vals[k] >= threshold; }) -
            items.begin());
        CDouble mcplus = m[cplus_size];
        if (i < cplus_size) {
            mcplus -= weight;
        }
        const Real lifted = static_cast<Real>(mcplus + eta * val);
        if (lifted > best_val || (!at_upper && best_at_upper)) {
            best = {i, cplus_size};
            best_val = lifted;
            best_at_upper = at_upper;
            found = true;
        }
    }
    return found;
}

/// HighsCutGeneration::separateLiftedMixedIntegerCover: general integers, and
/// maybe continuous columns.
bool liftMixedIntegerCover(BaseInequality& base, Cover& cover,
                           const std::function<bool()>& past_deadline) {
    std::vector<std::size_t>& items = cover.items;
    std::vector<char> in_cover(base.size(), 0);
    for (std::size_t j : items) {
        in_cover[j] = 1;
    }
    sortByCoefficient(base, items);

    // The coefficients, which the lifting overwrites, and the prefix sums of
    // the upper bounds and of the weights at them.
    std::vector<Real> a;
    std::vector<CDouble> u{0.0};
    std::vector<CDouble> m{0.0};
    for (std::size_t j : items) {
        a.push_back(base.vals[j]);
        u.push_back(u.back() + base.upper[j]);
        m.push_back(m.back() + CDouble(base.upper[j]) * base.vals[j]);
    }

    MirColumn mir;
    if (!selectMirColumn(base, cover, m, mir)) {
        return false;
    }
    const CDouble lambda = cover.lambda;
    const std::size_t l = items[mir.pos];
    const CDouble al = base.vals[l];
    const Real upperl = base.upper[l];
    const CDouble mlu = upperl * al;
    const CDouble mu = mlu - lambda;

    // Keep the columns above l's threshold, other than l itself.
    items.resize(mir.cplus_size);
    a.resize(mir.cplus_size);
    u.resize(mir.cplus_size + 1);
    m.resize(mir.cplus_size + 1);
    if (mir.pos < mir.cplus_size) {
        const auto pos = static_cast<std::ptrdiff_t>(mir.pos);
        items.erase(items.begin() + pos);
        a.erase(a.begin() + pos);
        u.erase(u.begin() + pos + 1);
        m.erase(m.begin() + pos + 1);
        for (std::size_t i = mir.pos + 1; i < mir.cplus_size; ++i) {
            u[i] -= upperl;
            m[i] -= mlu;
        }
    }

    const Real mu_div_al = static_cast<Real>(mu / al);
    const Real eta = std::ceil(mu_div_al);
    // r multiplies below: it must not be negative by a rounding error.
    CDouble r = mu - std::floor(mu_div_al) * al;
    if (r < 0.0) {
        r = 0.0;
    }
    const CDouble step = CDouble(upperl) - eta + 1.0;
    const CDouble threshold = step * al;
    const CDouble height = al - r;

    // The multipliers h, k and p are integers kept as reals.
    const Real kmin = std::floor(eta - upperl - 0.5);
    auto phi = [&](Real z) {
        for (Real k = std::min(std::trunc(z / static_cast<Real>(al)), -1.0); k >= kmin; --k) {
            if (z >= k * al + r) {
                return static_cast<Real>(z - (k + 1.0) * r);
            }
            if (z >= k * al) {
                return static_cast<Real>(k * height);
            }
        }
        return static_cast<Real>(kmin * height);
    };

    const Real kmax = std::floor(upperl - eta + 0.5);
    auto gamma = [&](Real z) {
        for (std::size_t i = 0; i < items.size(); ++i) {
            const Real upperi = std::trunc(base.upper[items[i]]);
            for (Real h = 0.0; h <= upperi; ++h) {
                const CDouble mih = m[i] + h * a[i];
                const CDouble uih = u[i] + h;
                const CDouble shifted = mih + a[i] - threshold;
                if (z <= shifted) {
                    return static_cast<Real>(uih * step * height);
                }
                for (Real k = std::trunc(static_cast<Real>((z - shifted) / al)) - 1.0; k <= kmax;
                     ++k) {
                    if (z <= shifted + k * al + r) {
                        return static_cast<Real>((uih * step + k) * height);
                    }
                    if (z <= shifted + (k + 1.0) * al) {
                        return static_cast<Real>(uih * step * height + z - mih - a[i] + threshold -
                                                 (k + 1.0) * r);
                    }
                }
            }
        }
        const CDouble& mlast = m[items.size()];
        const CDouble& ulast = u[items.size()];
        for (Real p = std::trunc(static_cast<Real>((z - mlast) / al)) - 1.0;; ++p) {
            if (z <= mlast + p * al + r) {
                return static_cast<Real>((ulast * step + p) * height);
            }
            if (z <= mlast + (p + 1.0) * al) {
                return static_cast<Real>(ulast * step * height + z - mlast - (p + 1.0) * r);
            }
        }
    };

    CDouble rhs = (CDouble(upperl) - eta) * r - lambda;
    for (std::size_t i = 0; i < base.size(); ++i) {
        if (base.integral[i] == 0) {
            base.vals[i] = std::min(base.vals[i], 0.0);
        } else if (in_cover[i] != 0) {
            base.vals[i] = -phi(-base.vals[i]);
            rhs += CDouble(base.vals[i]) * base.upper[i];
        } else {
            if (past_deadline()) {
                return false;
            }
            base.vals[i] = gamma(base.vals[i]);
        }
    }
    base.rhs = static_cast<Real>(rhs);
    return true;
}

}  // namespace

CoverResult liftedCover(BaseInequality& base, std::uint64_t tie_seed,
                        const std::function<bool()>& past_deadline) {
    Cover cover;
    if (!determineCover(base, tie_seed, cover)) {
        return CoverResult::None;
    }
    bool has_continuous = false;
    bool has_general_ints = false;
    for (std::size_t i = 0; i < base.size(); ++i) {
        has_continuous = has_continuous || base.integral[i] == 0;
        has_general_ints = has_general_ints || (base.integral[i] != 0 && base.upper[i] != 1.0);
    }
    if (!has_continuous && !has_general_ints) {
        liftKnapsackCover(base, cover);
        return CoverResult::IntegralCut;
    }
    const bool lifted = has_general_ints ? liftMixedIntegerCover(base, cover, past_deadline)
                                         : liftMixedBinaryCover(base, cover, past_deadline);
    return lifted ? CoverResult::Cut : CoverResult::None;
}

}  // namespace mipx::cut_generation
