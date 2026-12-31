#include "conflict_ray.h"

#include "mipx/bnb_node.h"
#include "mipx/domain.h"
#include "mipx/lp_problem.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <map>
#include <numeric>
#include <ranges>
#include <unordered_set>
#include <utility>

namespace mipx {
namespace {

using Wide = long double;
constexpr Wide kWideInf = std::numeric_limits<Wide>::infinity();
/// A weight or coefficient this small next to the largest weight is round-off.
constexpr Real kRoundOff = 1e-9;

Wide down(Wide value) {
    return std::nextafter(value, -kWideInf);
}
Wide up(Wide value) {
    return std::nextafter(value, kWideInf);
}

Real roundUp(Wide value) {
    const Real rounded = static_cast<Real>(value);
    return rounded < value ? std::nextafter(rounded, std::numeric_limits<Real>::infinity())
                           : rounded;
}

struct Interval {
    Wide lower = 0.0L;
    Wide upper = 0.0L;

    void addProduct(Real a, Real b) {
        if (a != 0.0 && b != 0.0) {
            const Wide value = static_cast<Wide>(a) * b;
            lower = down(lower + down(value));
            upper = up(upper + up(value));
        }
    }
};

// A lower bound on d*x over both the enclosure of d and the column box.
// An uncertain sign cannot price a free side, even if the nominal sum is zero.
Wide minimumProduct(Interval coefficient, Real lower, Real upper) {
    if (!std::isfinite(coefficient.lower) || !std::isfinite(coefficient.upper)) {
        return -kWideInf;
    }
    Wide result = kWideInf;
    if (coefficient.upper > 0.0L) {
        if (!std::isfinite(lower)) {
            return -kWideInf;
        }
        const Wide d = lower < 0.0 ? coefficient.upper : std::max(0.0L, coefficient.lower);
        result = down(d * lower);
    }
    if (coefficient.lower < 0.0L) {
        if (!std::isfinite(upper)) {
            return -kWideInf;
        }
        const Wide d = upper > 0.0 ? coefficient.lower : std::min(0.0L, coefficient.upper);
        result = std::min(result, down(d * upper));
    }
    return result == kWideInf ? 0.0L : result;
}

/// The box, with an infinite bound that only round-off prices replaced by one
/// that a global row or the cutoff implies over the box, where there is one.
/// Cancellation leaves round-off on the coefficient of a basic column, which no
/// infinite bound can price (#823).
class PricingBox {
public:
    std::vector<Real> lower;
    std::vector<Real> upper;

    /// `objective_side` is the cutoff less the offset, rounded up, if any.
    PricingBox(const LpProblem& rows, std::span<const Interval> coefficients,
               std::span<const Real> global_lower, std::span<const Real> global_upper,
               std::optional<Wide> objective_side, Wide round_off)
        : lower(global_lower.begin(), global_lower.end()),
          upper(global_upper.begin(), global_upper.end()),
          global_lower_(global_lower),
          global_upper_(global_upper),
          needed_(coefficients.size()) {
        bool any = false;
        for (std::size_t j = 0; j < coefficients.size(); ++j) {
            const auto& c = coefficients[j];
            needed_[j] = c.lower >= -round_off && c.upper <= round_off &&
                         ((c.upper > 0.0L && !std::isfinite(lower[j])) ||
                          (c.lower < 0.0L && !std::isfinite(upper[j])));
            any = any || needed_[j];
        }
        if (!any) {
            return;
        }
        for (Index row = 0; row < rows.num_rows; ++row) {
            const auto entries = rows.matrix.row(row);
            if (std::ranges::any_of(entries.indices, [&](Index j) { return needed_[j]; })) {
                imply(entries.indices, entries.values, 1.0, rows.row_upper[row]);
                imply(entries.indices, entries.values, -1.0, -rows.row_lower[row]);
            }
        }
        if (objective_side) {
            std::vector<Index> columns(rows.obj.size());
            std::iota(columns.begin(), columns.end(), 0);
            imply(columns, rows.obj, 1.0, *objective_side);
        }
    }

private:
    /// Use sign*a*x <= side.
    void imply(std::span<const Index> indices, std::span<const Real> values, Real sign, Wide side) {
        if (!std::isfinite(side)) {
            return;
        }
        const auto minimum = [&](std::size_t k) {
            const Real a = sign * values[k];
            const Index j = indices[k];
            return a == 0.0 ? 0.0L
                            : down(static_cast<Wide>(a) *
                                   (a > 0.0 ? global_lower_[j] : global_upper_[j]));
        };
        // The least activity of the other columns, as the sum of those before
        // and those after: subtracting one would not round safely.
        suffix_.assign(indices.size() + 1, 0.0L);
        for (std::size_t k = indices.size(); k-- > 0;) {
            suffix_[k] = down(suffix_[k + 1] + minimum(k));
        }
        Wide prefix = 0.0L;
        for (std::size_t k = 0; k < indices.size(); ++k) {
            const Index j = indices[k];
            const Real a = sign * values[k];
            const Wide others = down(prefix + suffix_[k + 1]);
            prefix = down(prefix + minimum(k));
            if (!needed_[j] || a == 0.0 || !std::isfinite(others)) {
                continue;
            }
            const Wide room = up(side - others);
            if (a > 0.0 && !std::isfinite(global_upper_[j])) {
                upper[j] = std::min(upper[j], roundUp(up(room / a)));
            } else if (a < 0.0 && !std::isfinite(global_lower_[j])) {
                lower[j] = std::max(lower[j], -roundUp(-down(room / a)));
            }
        }
    }

    std::span<const Real> global_lower_;
    std::span<const Real> global_upper_;
    std::vector<bool> needed_;
    std::vector<Wide> suffix_;
};

/// A separation must exceed this share of the proof's terms. The ray API can
/// return a marginal certificate within simplex tolerances.
constexpr Wide kMinSeparation = 1e-9L;

/// The inequality coefficients*x <= beta that the weights combine from the
/// global rows and, in an objective proof, the cutoff.
struct ProofRow {
    std::vector<Interval> coefficients;
    Interval beta;
    Wide magnitude = 0.0L;
    std::optional<Wide> objective_side;
    Real round_off = 0.0;
};

std::optional<ProofRow> combineRows(const LpProblem& global_rows, std::span<const Real> weights,
                                    std::span<const Index> local_rows, std::optional<Real> cutoff) {
    const auto cols = static_cast<std::size_t>(global_rows.num_cols);
    if ((!cutoff && weights.empty()) ||
        weights.size() != static_cast<std::size_t>(global_rows.num_rows) + local_rows.size()) {
        return std::nullopt;
    }

    // Each row contributes y*A*x <= y*side. In an objective proof add
    // c*x <= cutoff - offset, so separation of the box proves a lower bound
    // on the original objective. Enclose coefficients left by cancellation.
    ProofRow proof;
    auto& [coefficients, beta, row_magnitude, objective_side, round_off] = proof;
    coefficients.resize(cols);
    if (cutoff) {
        if (global_rows.sense != Sense::Minimize || global_rows.obj.size() != cols ||
            !std::isfinite(*cutoff) || !std::isfinite(global_rows.obj_offset)) {
            return std::nullopt;
        }
        for (std::size_t j = 0; j < cols; ++j) {
            coefficients[j] = {global_rows.obj[j], global_rows.obj[j]};
        }
        const Wide rhs = static_cast<Wide>(*cutoff) - global_rows.obj_offset;
        beta = {down(rhs), up(rhs)};
        objective_side = beta.upper;
        row_magnitude = std::abs(rhs);
    }
    Real largest_weight = cutoff ? 1.0 : 0.0;  // the objective's own weight
    for (const Real weight : weights) {
        largest_weight = std::max(largest_weight, std::abs(weight));
    }
    round_off = kRoundOff * largest_weight;
    std::size_t local = 0;
    Index row = 0;
    for (Index i = 0; i < static_cast<Index>(weights.size()); ++i) {
        const Real y = cutoff ? -weights[i] : weights[i];
        if (local < local_rows.size() && i == local_rows[local]) {
            if (y != 0.0) {
                return std::nullopt;
            }
            ++local;
            continue;
        }
        if (row >= global_rows.num_rows || !std::isfinite(y)) {
            return std::nullopt;
        }
        const Index global_row = row++;
        if (y == 0.0) {
            continue;
        }
        const Real side =
            y > 0.0 ? global_rows.row_upper[global_row] : global_rows.row_lower[global_row];
        if (!std::isfinite(side)) {
            // Round-off in a dual can point at a side the row does not have.
            // The proof is rechecked below, so it may leave any row out.
            if (std::abs(y) > round_off) {
                return std::nullopt;
            }
            continue;
        }
        beta.addProduct(y, side);
        row_magnitude += std::abs(static_cast<Wide>(y) * side);
        const auto entries = global_rows.matrix.row(global_row);
        for (Index k = 0; k < entries.size(); ++k) {
            coefficients[entries.indices[k]].addProduct(y, entries.values[k]);
        }
    }
    if (!std::isfinite(beta.upper) || local != local_rows.size()) {
        return std::nullopt;
    }
    return proof;
}

bool shortenConflictWithProof(const LpProblem& global_rows, std::span<const Real> weights,
                              std::span<const Index> local_rows, std::span<const Real> box_lower,
                              std::span<const Real> box_upper, std::vector<BranchDecision>& path,
                              std::optional<Real> cutoff) {
    const auto cols = static_cast<std::size_t>(global_rows.num_cols);
    if (box_lower.size() != cols || box_upper.size() != cols || path.empty()) {
        return false;
    }
    const auto row = combineRows(global_rows, weights, local_rows, cutoff);
    if (!row) {
        return false;
    }
    const auto& [coefficients, beta, row_magnitude, objective_side, round_off] = *row;
    const PricingBox box(global_rows, coefficients, box_lower, box_upper, objective_side,
                         round_off);
    const auto& global_lower = box.lower;
    const auto& global_upper = box.upper;

    struct PathColumn {
        Index index;
        Real lower;
        Real upper;
    };
    std::vector<PathColumn> columns;
    std::vector<std::size_t> positions;
    columns.reserve(path.size());
    positions.reserve(path.size());
    for (std::size_t i = 0; i < path.size(); ++i) {
        const auto& literal = path[i];
        const Index j = literal.variable;
        if (j < 0 || static_cast<std::size_t>(j) >= cols || !std::isfinite(literal.bound)) {
            return false;
        }
        if (i > 0 && (path[i - 1].variable > j ||
                      (path[i - 1].variable == j && path[i - 1].is_upper >= literal.is_upper))) {
            return false;
        }
        if (columns.empty() || columns.back().index != j) {
            columns.push_back({j, global_lower[j], global_upper[j]});
        }
        positions.push_back(columns.size() - 1);
        auto& column = columns.back();
        if (literal.is_upper) {
            column.upper = std::min(column.upper, literal.bound);
        } else {
            column.lower = std::max(column.lower, literal.bound);
        }
    }

    auto accumulate = [&](Index j, Real lower, Real upper, Wide& alpha, Wide& magnitude) {
        if (!(lower <= upper)) {
            return false;
        }
        const auto& coefficient = coefficients[j];
        if (coefficient.lower != 0.0L || coefficient.upper != 0.0L) {
            const Wide term = minimumProduct(coefficient, lower, upper);
            if (!std::isfinite(term)) {
                return false;
            }
            alpha = down(alpha + term);
            magnitude += std::abs(term);
        }
        return true;
    };

    // The minimum on columns absent from the path is the same for every
    // trial. Compute it once even when the rest of the model is large.
    Wide global_alpha = 0.0L;
    Wide global_magnitude = row_magnitude;
    auto path_column = columns.begin();
    for (Index j = 0; j < global_rows.num_cols; ++j) {
        if (path_column != columns.end() && path_column->index == j) {
            ++path_column;
        } else if (!accumulate(j, global_lower[j], global_upper[j], global_alpha,
                               global_magnitude)) {
            return false;
        }
    }
    auto proves = [&]() {
        Wide alpha = global_alpha;
        Wide magnitude = global_magnitude;
        for (const auto& column : columns) {
            if (!accumulate(column.index, column.lower, column.upper, alpha, magnitude)) {
                return false;
            }
        }
        return std::isfinite(alpha) && alpha - beta.upper > kMinSeparation * magnitude;
    };

    if (!proves()) {
        return false;
    }
    std::size_t kept = 0;
    for (std::size_t i = 0; i < path.size(); ++i) {
        const auto& literal = path[i];
        const Index j = literal.variable;
        auto& column = columns[positions[i]];
        Real& bound = literal.is_upper ? column.upper : column.lower;
        const Real saved = bound;
        bound = literal.is_upper ? global_upper[j] : global_lower[j];
        if ((kept == 0 && i + 1 == path.size()) || !proves()) {
            bound = saved;
            path[kept++] = literal;
        }
    }
    path.resize(kept);
    return true;
}

bool entails(Real bound, bool is_upper, Real condition) {
    return is_upper ? bound <= condition : bound >= condition;
}

/// The strongest bound needed on each column side, in the order the proof
/// recheck takes its path: by column, lower side first.
class NeededBounds {
public:
    using Map = std::map<std::pair<Index, bool>, BranchDecision>;

    void require(const BranchDecision& literal) {
        const auto [it, inserted] =
            bounds_.try_emplace({literal.variable, literal.is_upper}, literal);
        if (!inserted && !entails(it->second.bound, literal.is_upper, literal.bound)) {
            it->second = literal;
        }
    }

    [[nodiscard]] Map& map() { return bounds_; }

private:
    Map bounds_;
};

/// The bounds a trail explains, split into those that hold at every node under
/// the cutoff and those that follow from the node's decisions.
struct ExplainedBounds {
    std::vector<Real> lower;  // the bounds of every node
    std::vector<Real> upper;
    std::vector<BranchDecision> node;    // by column, lower side first
    std::vector<BoundReasonId> reasons;  // of `node`
    BoundReasonScope scope;              // of `lower` and `upper`

    ExplainedBounds(const BoundReasonTrail& trail, Index cols, Real cutoff,
                    BoundReasonId before = kNoBoundReason)
        : lower(cols), upper(cols), scope{.cutoff = cutoff} {
        for (Index col = 0; col < cols; ++col) {
            for (const bool is_upper : {false, true}) {
                auto id = trail.explained(col, is_upper, before);
                if (trail.reason(id).level > 0) {
                    node.push_back(
                        {col, trail.reason(id).endpoint.value, is_upper, trail.reason(id).level});
                    reasons.push_back(id);
                    while (trail.reason(id).level > 0 || trail.reason(id).scope.node_local) {
                        id = trail.reason(id).previous;
                    }
                }
                const auto& global = trail.reason(id);
                (is_upper ? upper : lower)[col] = global.endpoint.value;
                scope.cutoff = std::min(scope.cutoff, global.scope.cutoff);
            }
        }
    }
};

/// The least activity of a proof row under the bounds a trail explains, split
/// by what each column's node bounds add to it. Bounds on a side the row does
/// not price are left out from the start, and the rest are dropped by prefix
/// sums, so the cost stays near-linear in the number of bounds (#828).
class ProofActivity {
public:
    ProofActivity(const LpProblem& rows, const ProofRow& row, const ExplainedBounds& bounds)
        : box(rows, row.coefficients, bounds.lower, bounds.upper, row.objective_side,
              row.round_off),
          terms_(row.coefficients.size()),
          magnitude_(row.magnitude) {
        auto next = bounds.node.begin();
        for (Index j = 0; j < rows.num_cols; ++j) {
            const auto& coefficient = row.coefficients[j];
            auto& term = terms_[j];
            Real lower = box.lower[j];
            Real upper = box.upper[j];
            const Wide global = minimumProduct(coefficient, lower, upper);
            for (; next != bounds.node.end() && next->variable == j; ++next) {
                if (next->is_upper ? coefficient.lower < 0.0L : coefficient.upper > 0.0L) {
                    Real& bound = next->is_upper ? upper : lower;
                    bound = next->is_upper ? std::min(bound, next->bound)
                                           : std::max(bound, next->bound);
                    term.supports.push_back(bounds.reasons[next - bounds.node.begin()]);
                }
            }
            term.node = minimumProduct(coefficient, lower, upper);
            term.worth = std::isfinite(global) ? up(term.node - global) : kWideInf;
            if (term.node > global) {
                worth_.push_back(j);
            }
            if (std::isfinite(term.node)) {
                alpha_ = down(alpha_ + term.node);
                magnitude_ += std::abs(term.node);
            } else {
                ++unbounded_;
            }
        }
        // The node's bounds that the proof gains the least from go first.
        std::ranges::sort(worth_, {}, [&](Index j) { return std::pair{terms_[j].worth, j}; });
        lost_.push_back(0.0L);
        for (std::size_t k = 0; k < worth_.size(); ++k) {
            terms_[worth_[k]].position = k;
            lost_.push_back(up(lost_.back() + terms_[worth_[k]].worth));
        }
    }

    /// The least activity of the columns other than `own`, and the size of the
    /// terms in it. Nothing if one of those columns is unbounded.
    struct Rest {
        Wide alpha;
        Wide magnitude;
    };
    [[nodiscard]] std::optional<Rest> without(Index own) const {
        const bool bounded = own < 0 || std::isfinite(terms_[own].node);
        if (unbounded_ > (bounded ? 0 : 1)) {
            return std::nullopt;
        }
        // alpha is at most the sum of the terms added to it, so taking one of
        // them away again leaves at most the sum of the others.
        return Rest{own >= 0 && bounded ? down(alpha_ - terms_[own].node) : alpha_, magnitude_};
    }

    /// How many columns' node bounds can go, the cheapest first, with
    /// separates(alpha, magnitude) still true of the columns other than `own`.
    template <typename Separates>
    [[nodiscard]] std::size_t droppable(Index own, const Rest& rest, Separates&& separates) const {
        // What is lost only grows with the number dropped, so bisect it.
        std::size_t low = 0;
        std::size_t high = worth_.size();
        while (low < high) {
            const std::size_t k = low + (high - low + 1) / 2;
            Wide lost = lost_[k];
            if (own >= 0 && terms_[own].position < k && std::isfinite(lost)) {
                lost = up(lost - terms_[own].worth);
            }
            // A column's term without its node bounds is at most |node| + lost.
            if (std::isfinite(lost) && separates(down(rest.alpha - lost), rest.magnitude + lost)) {
                low = k;
            } else {
                high = k - 1;
            }
        }
        return low;
    }

    /// The reasons of the node bounds left on the columns other than `own`.
    [[nodiscard]] std::vector<BoundReasonId> supports(Index own, std::size_t dropped) const {
        std::vector<BoundReasonId> result;
        for (const Index j : std::span(worth_).subspan(dropped)) {
            if (j != own) {
                result.insert(result.end(), terms_[j].supports.begin(), terms_[j].supports.end());
            }
        }
        return result;
    }

    const PricingBox box;

private:
    struct Term {
        Wide node = 0.0L;   // its least value under the node's bounds
        Wide worth = 0.0L;  // how much less it is under those of every node
        std::size_t position = std::numeric_limits<std::size_t>::max();  // in worth_
        std::vector<BoundReasonId> supports;
    };
    std::vector<Term> terms_;
    std::vector<Index> worth_;  // columns whose node bounds count, the least first
    std::vector<Wide> lost_;    // by how many of them are dropped
    Wide alpha_ = 0.0L;
    Wide magnitude_;
    Index unbounded_ = 0;
};

/// Support ids that the fixings of one node may copy between them. Beyond it
/// the rest stay without a reason.
constexpr std::size_t kMaxFixingSupports = std::size_t{1} << 18;

}  // namespace

bool shortenConflictWithRay(const LpProblem& global_rows, std::span<const Real> ray,
                            std::span<const Index> local_rows, std::span<const Real> global_lower,
                            std::span<const Real> global_upper, std::vector<BranchDecision>& path) {
    return shortenConflictWithProof(global_rows, ray, local_rows, global_lower, global_upper, path,
                                    std::nullopt);
}

bool shortenConflictWithClauseBounds(const LpProblem& global_rows, std::span<const Real> ray,
                                     std::span<const Index> local_rows,
                                     std::span<const Real> global_lower,
                                     std::span<const Real> global_upper,
                                     const ClauseBoundTrail& trail,
                                     std::vector<BranchDecision>& path) {
    if (trail.entries().empty()) {
        return false;
    }
    NeededBounds node_bounds;
    for (const auto& literal : path) {
        node_bounds.require(literal);
    }
    for (const auto& entry : trail.entries()) {
        const auto [col, is_upper, value] = entry.endpoint;
        node_bounds.require({.variable = col, .bound = value, .is_upper = is_upper});
    }
    std::vector<BranchDecision> proof;
    proof.reserve(node_bounds.map().size());
    for (const auto& literal : node_bounds.map() | std::views::values) {
        proof.push_back(literal);
    }
    if (!shortenConflictWithRay(global_rows, ray, local_rows, global_lower, global_upper, proof)) {
        return false;
    }

    return resolveThroughClauseBounds(proof, global_lower, global_upper, trail, path);
}

bool resolveThroughClauseBounds(std::span<const BranchDecision> conditions,
                                std::span<const Real> global_lower,
                                std::span<const Real> global_upper, const ClauseBoundTrail& trail,
                                std::vector<BranchDecision>& path) {
    // Going back in time, the premises of a clause bound can only need bounds
    // set before it, so one pass resolves them all.
    NeededBounds needed;
    for (const auto& literal : conditions) {
        needed.require(literal);
    }
    for (const auto& entry : trail.entries() | std::views::reverse) {
        const auto [col, is_upper, value] = entry.endpoint;
        const auto it = needed.map().find({col, is_upper});
        if (it == needed.map().end() || entails(entry.previous, is_upper, it->second.bound)) {
            continue;
        }
        needed.map().erase(it);
        for (const auto& premise : trail.premises(entry)) {
            needed.require(premise);
        }
    }

    std::vector<BranchDecision> resolved;
    resolved.reserve(needed.map().size());
    for (const auto& literal : needed.map() | std::views::values) {
        const Index col = literal.variable;
        const bool is_upper = literal.is_upper;
        if (entails(is_upper ? global_upper[col] : global_lower[col], is_upper, literal.bound)) {
            continue;
        }
        const auto source = std::ranges::find_if(path, [&](const BranchDecision& decision) {
            return decision.variable == col && decision.is_upper == is_upper &&
                   entails(decision.bound, is_upper, literal.bound);
        });
        if (source == path.end()) {
            return false;  // Symmetry or SOS2 set it, which the trail does not explain.
        }
        resolved.push_back({col, literal.bound, is_upper, source->level});
    }
    if (resolved.empty()) {
        return false;
    }
    path = std::move(resolved);
    return true;
}

std::optional<LearnedBoundConflict> shortenConflictWithReasons(const LpProblem& global_rows,
                                                               std::span<const Real> ray,
                                                               std::span<const Index> local_rows,
                                                               const BoundReasonTrail& trail,
                                                               Real cutoff) {
    if (trail.hasDeferred()) {
        return std::nullopt;
    }
    const auto row = combineRows(global_rows, ray, local_rows, std::nullopt);
    if (!row) {
        return std::nullopt;
    }
    const ExplainedBounds bounds(trail, global_rows.num_cols, cutoff);
    const ProofActivity activity(global_rows, *row, bounds);
    const auto separates = [&](Wide alpha, Wide magnitude) {
        return std::isfinite(alpha) && alpha - row->beta.upper > kMinSeparation * magnitude;
    };
    const auto rest = activity.without(-1);
    if (!rest || !separates(rest->alpha, rest->magnitude)) {
        return std::nullopt;
    }

    LearnedBoundConflict result;
    result.scope = bounds.scope;
    auto pending = activity.supports(-1, activity.droppable(-1, *rest, separates));
    // Reasons form an acyclic graph, so any order finds the decisions below it.
    NeededBounds decisions;
    std::unordered_set<BoundReasonId> seen(pending.begin(), pending.end());
    while (!pending.empty()) {
        const auto& reason = trail.reason(pending.back());
        pending.pop_back();
        result.scope.cutoff = std::min(result.scope.cutoff, reason.scope.cutoff);
        if (reason.source == BoundReasonSource::Branch) {
            const auto [col, is_upper, value] = reason.endpoint;
            decisions.require({col, value, is_upper, reason.level});
            continue;
        }
        for (const auto support : reason.supports.ids()) {
            if (trail.reason(support).level > 0 && seen.insert(support).second) {
                pending.push_back(support);
            }
        }
    }
    for (const auto& literal : decisions.map() | std::views::values) {
        result.literals.push_back(literal);
    }
    if (result.literals.empty()) {
        return std::nullopt;
    }
    return result;
}

std::vector<ReducedCostReason> explainReducedCostBounds(const LpProblem& global_rows,
                                                        std::span<const Real> dual,
                                                        std::span<const Index> local_rows,
                                                        const BoundReasonTrail& trail, Real cutoff,
                                                        std::span<const BoundEndpoint> fixings,
                                                        BoundReasonId before) {
    std::vector<ReducedCostReason> result;
    if (fixings.empty() || dual.empty()) {
        return result;
    }
    const auto row = combineRows(global_rows, dual, local_rows, cutoff);
    if (!row) {
        return result;
    }
    const ExplainedBounds bounds(trail, global_rows.num_cols, cutoff, before);
    const ProofActivity activity(global_rows, *row, bounds);
    std::size_t copied = 0;
    for (const auto& [col, is_upper, value] : fixings) {
        const auto type = global_rows.col_type[col];
        const bool integral = type == VarType::Binary || type == VarType::Integer;
        if (!integral && type != VarType::Continuous) {
            continue;
        }
        const auto rest = activity.without(col);
        if (!rest) {
            continue;
        }
        const auto& d = row->coefficients[col];
        BoundEndpoint endpoint{col, is_upper, value};
        std::size_t dropped = 0;
        if (integral) {
            // The other side of the bound must contradict the cutoff.
            const Real other = value + (is_upper ? 1.0 : -1.0);
            if (value != std::floor(value) || std::abs(other - value) != 1.0) {
                continue;
            }
            const Wide term = minimumProduct(d, is_upper ? other : activity.box.lower[col],
                                             is_upper ? activity.box.upper[col] : other);
            const auto separates = [&](Wide alpha, Wide magnitude) {
                const Wide total = down(alpha + term);
                return std::isfinite(total) &&
                       total - row->beta.upper > kMinSeparation * (magnitude + std::abs(term));
            };
            if (!separates(rest->alpha, rest->magnitude)) {
                continue;
            }
            dropped = activity.droppable(col, *rest, separates);
        } else {
            if (is_upper ? !(d.lower > 0.0L) : !(d.upper < 0.0L)) {
                continue;
            }
            // d*x <= room, where the sign of the room decides which end of the
            // enclosure of d gives the weakest bound.
            const Wide room =
                up(up(row->beta.upper - rest->alpha) + kMinSeparation * rest->magnitude);
            const Wide limit = is_upper ? up(room / (room > 0.0L ? d.lower : d.upper))
                                        : down(room / (room > 0.0L ? d.upper : d.lower));
            if (!std::isfinite(limit)) {
                continue;
            }
            endpoint.value = is_upper ? roundUp(limit) : -roundUp(-limit);
        }
        auto supports = activity.supports(col, dropped);
        copied += supports.size();
        if (copied > kMaxFixingSupports) {
            break;
        }
        result.push_back({endpoint, std::move(supports), bounds.scope});
    }
    return result;
}

Int DeferredFixings::set(std::vector<Real> dual, std::span<const Index> local_rows, Real cutoff,
                         std::span<const BoundEndpoint> fixings) {
    dual_ = std::move(dual);
    local_rows_.assign(local_rows.begin(), local_rows.end());
    cutoff_ = cutoff;
    for (auto fixing : fixings) {
        // A whole bound leaves room: explain() rounds the reason's bound to it.
        if (rows_->col_type[fixing.col] == VarType::Continuous &&
            !dp_.isImpliedInteger(fixing.col)) {
            const Real slack = kContinuousSlack * std::max<Real>(1.0, std::abs(fixing.value));
            fixing.value += fixing.is_upper ? slack : -slack;
        }
        const auto id =
            dp_.setDeferredBound(fixing, BoundReasonSource::ReducedCost, {.cutoff = cutoff});
        if (id != kNoBoundReason) {
            before_ = std::min(before_, id);
            fixings_.push_back(fixing);
            ids_.push_back(id);
        }
    }
    return static_cast<Int>(ids_.size());
}

DeferredFixings::Counts DeferredFixings::explain() {
    if (ids_.empty()) {
        return {};
    }
    auto found =
        explainReducedCostBounds(*rows_, dual_, local_rows_, trail(), cutoff_, fixings_, before_);
    std::vector<std::optional<DeferredBoundReason>> reasons(ids_.size());
    const Counts counts{.explained = static_cast<Int>(found.size()),
                        .unexplained = static_cast<Int>(ids_.size() - found.size())};
    // The reasons come in the order of the fixings, less those not explained.
    auto next = found.begin();
    for (std::size_t k = 0; k < ids_.size(); ++k) {
        if (next != found.end() && next->endpoint.col == fixings_[k].col &&
            next->endpoint.is_upper == fixings_[k].is_upper) {
            const auto [col, is_upper, explained] = next->endpoint;
            Real value = explained;
            if (dp_.isImpliedInteger(col)) {
                constexpr Real kTol = DomainPropagator::kImpliedRoundTol;
                value = is_upper ? std::floor(value + kTol) : std::ceil(value - kTol);
            }
            reasons[k] = DeferredBoundReason{value, std::move(next->supports), next->scope};
            ++next;
        }
    }
    dp_.settleDeferredBounds(ids_, reasons);
    ids_.clear();
    return counts;
}

const BoundReasonTrail& DeferredFixings::trail() const {
    return *dp_.boundReasons();
}

bool shortenConflictWithCutoff(const LpProblem& global_rows, std::span<const Real> dual,
                               std::span<const Index> local_rows,
                               std::span<const Real> global_lower,
                               std::span<const Real> global_upper, Real cutoff,
                               std::vector<BranchDecision>& path) {
    return shortenConflictWithProof(global_rows, dual, local_rows, global_lower, global_upper, path,
                                    cutoff);
}

std::optional<LearnedBoundConflict> checkCombinedLpConflict(
    const LpProblem& global_rows, std::span<const Real> weights, std::span<const Index> local_rows,
    const BoundReasonTrail& trail, BoundReasonScope scope, bool objective_proof) {
    if (trail.hasDeferred()) {
        return std::nullopt;
    }
    std::vector<BranchDecision> bounds;
    for (Index col = 0; col < global_rows.num_cols; ++col) {
        for (const bool is_upper : {false, true}) {
            const auto id = trail.current(col, is_upper);
            if (id == kNoBoundReason) {
                continue;
            }
            const auto& reason = trail.reason(id);
            if (reason.source == BoundReasonSource::Model || reason.scope.node_local ||
                reason.source == BoundReasonSource::Opaque ||
                !(scope.cutoff <= reason.scope.cutoff)) {
                continue;
            }
            bounds.push_back({col, reason.endpoint.value, is_upper, reason.level});
        }
    }
    const auto cutoff = objective_proof ? std::optional<Real>{scope.cutoff} : std::nullopt;
    if (!shortenConflictWithProof(global_rows, weights, local_rows, global_rows.col_lower,
                                  global_rows.col_upper, bounds, cutoff)) {
        return std::nullopt;
    }

    std::vector<BoundReasonId> supports;
    bool uses_propagation = false;
    for (const auto& bound : bounds) {
        const auto id = trail.current(bound.variable, bound.is_upper);
        uses_propagation |= trail.reason(id).source != BoundReasonSource::Branch;
        supports.push_back(id);
    }
    if (!uses_propagation) {
        return std::nullopt;
    }
    return analyzeBoundConflict(trail, BoundReasonSupports(std::move(supports)), scope);
}

}  // namespace mipx
