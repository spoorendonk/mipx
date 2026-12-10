#include "mipx/lp_problem.h"
#include "mipx/separators.h"
#include "mir_rounding.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <map>
#include <optional>
#include <unordered_map>
#include <utility>
#include <vector>

namespace mipx {
namespace {

constexpr Index kRowLimit = 50'000;
constexpr Index kNnzLimit = 250'000;
constexpr Index kWidth = 512;
constexpr std::size_t kSideLimit = 2'048;
constexpr std::size_t kSeedLimit = 256;
constexpr Int kPairLimit = 256;
constexpr Int kNeighborLimit = 4;
constexpr Real kMagnitudeLimit = 1e10;

struct Side {
    Index row;
    Real sign;
    Real rhs;
    Real score;
};

// Original column = offset + coeff * binary + direction * residual, where
// residual is nonnegative. Binary is absent for a simple column bound.
struct Bound {
    Real direction = 0.0;
    Real offset = 0.0;
    Index binary = -1;
    Real coeff = 0.0;

    Real distance(Index col, std::span<const Real> point) const {
        if (direction == 0.0 || !std::isfinite(offset)) {
            return kInf;
        }
        const Real value = offset + (binary < 0 ? 0.0 : coeff * point[binary]);
        return std::abs(point[col] - value);
    }
};

using Links = std::unordered_map<Index, Bound>;
using Coefficients = std::map<Index, Real>;

Real fractionality(Real x) {
    return std::abs(x - std::round(x));
}

void recordLink(const LpProblem& problem, std::span<const Real> point, SparseVectorView row,
                const Side& side, Links& links) {
    if (row.size() != 2) {
        return;
    }
    const Index continuous = problem.col_type[row.indices[0]] == VarType::Continuous ? 0 : 1;
    const Index col = row.indices[continuous];
    const Index binary = row.indices[1 - continuous];
    if (problem.col_type[col] != VarType::Continuous || !isBinaryColumn(problem, binary)) {
        return;
    }
    const Real a = row.values[continuous];
    if (std::abs(a) < 1e-10) {
        return;
    }
    const Bound bound{side.sign * a < 0 ? 1.0 : -1.0, side.sign * side.rhs / a, binary,
                      -row.values[1 - continuous] / a};
    if (std::max(std::abs(bound.offset), std::abs(bound.coeff)) > kMagnitudeLimit) {
        return;
    }
    // Keep the link closest to the separation point. Either direction can
    // supply the nonnegative residual used in the transformed inequality.
    auto& best = links[col];
    if (bound.distance(col, point) < best.distance(col, point)) {
        best = bound;
    }
}

struct PivotSides {
    std::array<std::vector<std::size_t>, 2> by_sign;
};

bool isPivot(const LpProblem& problem, std::span<const Real> point, Index col) {
    return problem.col_type[col] == VarType::Continuous || fractionality(point[col]) > 1e-5;
}

struct Term {
    Index col;
    Real coeff;
    Bound bound;
    bool continuous;
};

struct TransformedRow {
    std::vector<Term> terms;
    Real rhs;
};

Bound chooseBound(const LpProblem& problem, std::span<const Real> point, const Links& links,
                  Index col, bool continuous) {
    const Bound lower{1.0, continuous ? problem.col_lower[col] : std::ceil(problem.col_lower[col])};
    const Bound upper{-1.0,
                      continuous ? problem.col_upper[col] : std::floor(problem.col_upper[col])};
    Bound best = upper.distance(col, point) < lower.distance(col, point) ? upper : lower;
    if (continuous) {
        const auto link = links.find(col);
        if (link != links.end() && link->second.distance(col, point) < best.distance(col, point)) {
            best = link->second;
        }
    }
    return best;
}

std::optional<TransformedRow> transform(Coefficients coeffs, Real rhs, const LpProblem& problem,
                                        std::span<const Real> point, const Links& links) {
    TransformedRow result{{}, rhs};
    // Substitute continuous columns first so their linking coefficients are
    // combined with any existing binary coefficients before shifting integers.
    for (auto it = coeffs.begin(); it != coeffs.end();) {
        const auto [col, a] = *it;
        if (a == 0.0) {
            it = coeffs.erase(it);
        } else if (problem.col_type[col] == VarType::Continuous) {
            const Bound bound = chooseBound(problem, point, links, col, true);
            if (!std::isfinite(bound.offset)) {
                return std::nullopt;
            }
            result.rhs -= a * bound.offset;
            if (bound.binary >= 0) {
                coeffs[bound.binary] += a * bound.coeff;
            }
            result.terms.push_back({col, a * bound.direction, bound, true});
            it = coeffs.erase(it);
        } else {
            ++it;
        }
    }

    bool fractional_integer = false;
    for (const auto& [col, a] : coeffs) {
        if (a == 0.0) {
            continue;
        }
        const Bound bound = chooseBound(problem, point, links, col, false);
        if (!std::isfinite(bound.offset)) {
            return std::nullopt;
        }
        result.rhs -= a * bound.offset;
        result.terms.push_back({col, a * bound.direction, bound, false});
        fractional_integer |= fractionality(point[col]) > 1e-5;
    }
    if (!fractional_integer || result.terms.size() > kWidth ||
        !(std::abs(result.rhs) <= kMagnitudeLimit) ||
        std::ranges::any_of(result.terms, [](const auto& term) {
            return !(std::abs(term.coeff) <= kMagnitudeLimit);
        })) {
        return std::nullopt;
    }
    return result;
}

class CutBuilder {
public:
    explicit CutBuilder(Real rhs) : rhs_(rhs) {}

    void add(const Term& term, Real coeff) {
        if (coeff == 0.0) {
            return;
        }
        const auto& bound = term.bound;
        const Real a = coeff * bound.direction;
        coeffs_[term.col] += a;
        rhs_ += a * bound.offset;
        if (bound.binary >= 0) {
            coeffs_[bound.binary] -= a * bound.coeff;
        }
    }

    Cut finish(const LpProblem& problem, std::span<const Real> point) const {
        Cut cut;
        cut.family = CutFamily::Aggregate;
        cut.upper = rhs_;
        for (const auto& [col, a] : coeffs_) {
            if (a == 0.0) {
                continue;
            }
            if (std::abs(a) <= 1e-12) {
                // Relax the row by the term's minimum before removing it.
                const Real bound = a > 0.0 ? problem.col_lower[col] : problem.col_upper[col];
                if (!std::isfinite(bound)) {
                    return {};
                }
                cut.upper -= a * bound;
            } else {
                cut.indices.push_back(col);
                cut.values.push_back(a);
            }
        }
        if (!std::isfinite(cut.upper) || !isNumericallySafeCut(cut)) {
            return {};
        }
        Real norm_sq = 0.0;
        for (const Real a : cut.values) {
            norm_sq += a * a;
        }
        cut.efficacy = cutViolation(cut, point) / std::sqrt(norm_sq);
        return cut;
    }

private:
    Coefficients coeffs_;
    Real rhs_;
};

Cut cmir(const TransformedRow& row, const LpProblem& problem, std::span<const Real> point) {
    // Scaling by a fractional column's weight makes its coefficient integral
    // in the MIR formula. Try the three largest fractional weights.
    std::array<Real, 3> weights{};
    Real largest = std::abs(row.rhs);
    for (const auto& term : row.terms) {
        largest = std::max(largest, std::abs(term.coeff));
        if (!term.continuous && fractionality(point[term.col]) > 1e-5) {
            const Real weight = std::abs(term.coeff);
            if (weight > weights.back() && std::ranges::find(weights, weight) == weights.end()) {
                weights.back() = weight;
                std::ranges::sort(weights, std::greater{});
            }
        }
    }
    std::array<Real, 8> scales{1.0, 0.5};
    for (std::size_t i = 0; i < weights.size(); ++i) {
        if (weights[i] > 1e-8) {
            scales[2 + 2 * i] = 1.0 / weights[i];
            scales[3 + 2 * i] = 2.0 / weights[i];
        }
    }

    Cut best;
    for (const Real scale : scales) {
        if (scale * largest > kMagnitudeLimit) {
            continue;
        }
        const Real rhs = row.rhs * scale;
        const Real floor = std::floor(rhs);
        const Real fraction = rhs - floor;
        if (fraction < 1e-5 || fraction > 1.0 - 1e-5) {
            continue;
        }
        CutBuilder builder(floor);
        for (const auto& term : row.terms) {
            builder.add(term, mirCoefficient(term.coeff * scale, fraction, term.continuous));
        }
        auto cut = builder.finish(problem, point);
        if (cut.efficacy > best.efficacy) {
            best = std::move(cut);
        }
    }
    return best;
}

Cut mixedCover(const TransformedRow& row, const LpProblem& problem, std::span<const Real> point) {
    struct Item {
        const Term* term;
        Real weight;
        Real score;
    };
    Real capacity = row.rhs;
    std::vector<Item> items;
    for (const auto& term : row.terms) {
        if (term.continuous) {
            continue;
        }
        const Index col = term.col;
        if (std::ceil(problem.col_lower[col]) == 0.0 && std::floor(problem.col_upper[col]) == 1.0) {
            const Real value = term.bound.direction * (point[col] - term.bound.offset);
            const Real weight = std::abs(term.coeff);
            const Real unused = term.coeff > 0.0 ? 1.0 - value : value;
            items.push_back({&term, weight, unused / weight});
            capacity -= std::min(term.coeff, 0.0);
        } else if (term.coeff < 0.0) {
            // Relax a general integer term by its minimum over its bounds.
            const Real opposite = term.bound.direction > 0.0 ? std::floor(problem.col_upper[col])
                                                             : std::ceil(problem.col_lower[col]);
            if (!std::isfinite(opposite)) {
                return {};
            }
            capacity -= term.coeff * term.bound.direction * (opposite - term.bound.offset);
        }
    }
    if (items.empty() || !(capacity >= 0.0 && capacity <= kMagnitudeLimit)) {
        return {};
    }
    std::ranges::sort(items, [](const Item& a, const Item& b) {
        return a.score == b.score ? a.term->col < b.term->col : a.score < b.score;
    });
    const Real tolerance = 1e-8 * std::max(1.0, capacity);
    Real weight = 0.0;
    std::size_t size = 0;
    while (size < items.size() && weight - capacity <= tolerance) {
        weight += items[size++].weight;
    }
    if (weight - capacity <= tolerance) {
        return {};
    }
    items.resize(size);
    for (auto& item : items) {
        if (weight - item.weight - capacity > tolerance) {
            weight -= item.weight;
            item.term = nullptr;
            --size;
        }
    }

    // With every cover item on, the negative continuous terms must supply
    // at least the excess weight. Otherwise at most |C|-1 items are on.
    const Real excess = weight - capacity - tolerance;
    Real rhs = static_cast<Real>(size) - 1.0;
    for (const auto& item : items) {
        if (item.term != nullptr && item.term->coeff < 0.0) {
            rhs -= 1.0;
        }
    }
    CutBuilder builder(rhs);
    for (const auto& item : items) {
        if (item.term != nullptr) {
            builder.add(*item.term, item.term->coeff > 0.0 ? 1.0 : -1.0);
        }
    }
    for (const auto& term : row.terms) {
        if (term.continuous && term.coeff < 0.0) {
            builder.add(term, term.coeff / excess);
        }
    }
    return builder.finish(problem, point);
}

void addSide(Coefficients& coeffs, SparseVectorView row, Real weight, Index skip = -1) {
    for (Index pos = 0; pos < row.size(); ++pos) {
        const Index col = row.indices[pos];
        if (col != skip) {
            coeffs[col] += weight * row.values[pos];
        }
    }
}

}  // namespace

Int SeparatorManager::separateAggregates(const LpProblem& problem, std::span<const Real> point,
                                         CutPool& pool, CutFamilyStats& stats) {
    std::vector<Side> sides;
    Links links;
    Index nnz = 0;
    const Index rows =
        std::min(problem.num_rows, global_row_count_ < 0 ? problem.num_rows : global_row_count_);
    for (Index i = 0; i < std::min(rows, kRowLimit) && !pastDeadline(); ++i) {
        const auto row = problem.matrix.row(i);
        if (row.size() < 2 || row.size() > kWidth || std::ranges::binary_search(local_rows_, i)) {
            continue;
        }
        nnz += row.size();
        if (nnz > kNnzLimit) {
            break;
        }
        Real activity = 0.0;
        for (Index pos = 0; pos < row.size(); ++pos) {
            activity += row.values[pos] * point[row.indices[pos]];
        }
        for (const Real sign : {1.0, -1.0}) {
            const Real rhs = sign > 0.0 ? problem.row_upper[i] : -problem.row_lower[i];
            if (!std::isfinite(rhs)) {
                continue;
            }
            const Side side{i, sign, rhs, 0.0};
            recordLink(problem, point, row, side, links);
            if (std::abs(rhs - sign * activity) <= 1e-6 * std::max(1.0, std::abs(rhs)) &&
                sides.size() < kSideLimit) {
                sides.push_back(side);
            }
        }
    }

    for (auto& side : sides) {
        for (const Index col : problem.matrix.row(side.row).indices) {
            if (problem.col_type[col] != VarType::Continuous) {
                side.score += fractionality(point[col]);
            } else if (const auto link = links.find(col); link != links.end()) {
                side.score += fractionality(point[link->second.binary]);
            }
        }
    }
    std::ranges::stable_sort(sides, std::greater{}, &Side::score);
    std::unordered_map<Index, PivotSides> pivots;
    for (std::size_t i = 0; i < sides.size() && !pastDeadline(); ++i) {
        const auto row = problem.matrix.row(sides[i].row);
        for (Index pos = 0; pos < row.size(); ++pos) {
            const Index col = row.indices[pos];
            if (!isPivot(problem, point, col)) {
                continue;
            }
            auto& neighbors = pivots[col].by_sign[sides[i].sign * row.values[pos] > 0.0];
            if (neighbors.size() < kNeighborLimit) {
                neighbors.push_back(i);
            }
        }
    }

    std::array<std::vector<Cut>, 2> candidates;
    auto separateRow = [&](Coefficients coeffs, Real rhs) {
        ++stats.attempted;
        auto row = transform(std::move(coeffs), rhs, problem, point, links);
        if (row) {
            auto first = cmir(*row, problem, point);
            auto second = mixedCover(*row, problem, point);
            if (first.efficacy > 0.0) {
                candidates[0].push_back(std::move(first));
            }
            if (second.efficacy > 0.0) {
                candidates[1].push_back(std::move(second));
            }
        }
    };

    Int pairs = 0;
    for (std::size_t i = 0; i < std::min(kSeedLimit, sides.size()) && !pastDeadline(); ++i) {
        const auto& seed = sides[i];
        const auto row = problem.matrix.row(seed.row);
        Coefficients coeffs;
        addSide(coeffs, row, seed.sign);
        separateRow(std::move(coeffs), seed.rhs);

        std::vector<std::size_t> paired;
        for (Index pos = 0; pos < row.size() && pairs < kPairLimit &&
                            paired.size() < kNeighborLimit && !pastDeadline();
             ++pos) {
            const Index col = row.indices[pos];
            const auto pivot = pivots.find(col);
            if (pivot == pivots.end()) {
                continue;
            }
            const Real a = seed.sign * row.values[pos];
            for (const auto j : pivot->second.by_sign[a < 0.0]) {
                const auto& neighbor = sides[j];
                if (j <= i || seed.row == neighbor.row ||
                    std::ranges::find(paired, j) != paired.end()) {
                    continue;
                }
                const Real b = neighbor.sign * problem.matrix.coeff(neighbor.row, col);
                const Real scale = -a / b;
                if (!(scale >= 1e-4 && scale <= 1e4)) {
                    continue;
                }
                Coefficients aggregate;
                addSide(aggregate, row, seed.sign, col);
                addSide(aggregate, problem.matrix.row(neighbor.row), scale * neighbor.sign, col);
                paired.push_back(j);
                ++pairs;
                if (aggregate.size() <= kWidth) {
                    separateRow(std::move(aggregate), seed.rhs + scale * neighbor.rhs);
                }
                if (paired.size() == kNeighborLimit || pairs == kPairLimit || pastDeadline()) {
                    break;
                }
            }
        }
    }

    Int accepted = 0;
    for (auto& cuts : candidates) {
        std::ranges::stable_sort(cuts, std::greater{}, &Cut::efficacy);
        // Leave room in the shared ranking for the other root families.
        Int from_generator = 0;
        for (std::size_t i = 0; i < std::min<std::size_t>(cuts.size(), 25) && from_generator < 2 &&
                                accepted < max_cuts_per_family_ && !pastDeadline();
             ++i) {
            if (addViolatedCut(std::move(cuts[i]), point, pool, stats)) {
                ++from_generator;
                ++accepted;
            }
        }
    }
    return accepted;
}

}  // namespace mipx
