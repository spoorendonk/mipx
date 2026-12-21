#include "mipx/orbital_fixing_propagator.h"

#include "mipx/symmetry_detection.h"

#include <algorithm>
#include <cmath>
#include <cstddef>

namespace mipx {

namespace {

constexpr Real kBoundTol = 1e-9;

}  // namespace

void OrbitalFixingPropagator::load(std::span<const ColumnPermutation> generators,
                                   std::span<const Real> lower, std::span<const Real> upper,
                                   std::span<const VarType> types) {
    clear();
    num_cols_ = static_cast<Index>(lower.size());
    lower_.assign(lower.begin(), lower.end());
    upper_.assign(upper.begin(), upper.end());
    types_.assign(types.begin(), types.end());
    moves_start_.assign(static_cast<std::size_t>(num_cols_) + 1, 0);
    for (const auto& gen : generators) {
        for (const Index col : gen.cols) {
            ++moves_start_[static_cast<std::size_t>(col) + 1];
        }
    }
    for (Index j = 0; j < num_cols_; ++j) {
        moves_start_[j + 1] += moves_start_[j];
    }
    moves_gen_.resize(static_cast<std::size_t>(moves_start_.back()));
    moves_image_.resize(moves_gen_.size());
    std::vector<Index> next(moves_start_.begin(), moves_start_.end() - 1);
    for (std::size_t g = 0; g < generators.size(); ++g) {
        const auto& gen = generators[g];
        for (std::size_t k = 0; k < gen.cols.size(); ++k) {
            const Index at = next[gen.cols[k]]++;
            moves_gen_[at] = static_cast<Index>(g);
            moves_image_[at] = gen.images[k];
        }
    }
    num_generators_ = static_cast<Index>(generators.size());
}

void OrbitalFixingPropagator::clear() {
    num_cols_ = 0;
    num_generators_ = 0;
    moves_start_.clear();
    moves_gen_.clear();
    moves_image_.clear();
    lower_.clear();
    upper_.clear();
    types_.clear();
}

bool OrbitalFixingPropagator::fixable(Index col) const {
    const VarType type = types_[col];
    return (type == VarType::Integer || type == VarType::Binary) && std::isfinite(lower_[col]) &&
           std::isfinite(upper_[col]);
}

OrbitalFixingPropagator::Result OrbitalFixingPropagator::apply(std::span<const BranchDecision> path,
                                                               std::span<const Real> lower,
                                                               std::span<Real> upper,
                                                               std::vector<Index>& tightened,
                                                               Scratch& scratch) const {
    Result result;
    if (num_generators_ == 0 || path.empty()) {
        return result;
    }
    if (scratch.col_mark.size() != static_cast<std::size_t>(num_cols_) ||
        scratch.gen_mark.size() != static_cast<std::size_t>(num_generators_) ||
        scratch.epoch == UINT32_MAX) {
        scratch.col_mark.assign(static_cast<std::size_t>(num_cols_), 0);
        scratch.visit_mark.assign(static_cast<std::size_t>(num_cols_), 0);
        scratch.gen_mark.assign(static_cast<std::size_t>(num_generators_), 0);
        scratch.col_kind.assign(static_cast<std::size_t>(num_cols_), kNone);
        scratch.path_lower.assign(static_cast<std::size_t>(num_cols_), 0.0);
        scratch.path_upper.assign(static_cast<std::size_t>(num_cols_), 0.0);
        scratch.epoch = 0;
    }
    const std::uint32_t epoch = ++scratch.epoch;
    auto& path_cols = scratch.path_cols;
    path_cols.clear();

    // The bounds the decisions give each column of the path.
    for (const auto& decision : path) {
        const Index col = decision.variable;
        if (col < 0 || col >= num_cols_) {
            continue;
        }
        if (scratch.col_mark[col] != epoch) {
            scratch.col_mark[col] = epoch;
            scratch.path_lower[col] = lower_[col];
            scratch.path_upper[col] = upper_[col];
            path_cols.push_back(col);
        }
        if (decision.is_upper) {
            scratch.path_upper[col] = std::min(scratch.path_upper[col], decision.bound);
        } else {
            scratch.path_lower[col] = std::max(scratch.path_lower[col], decision.bound);
        }
    }
    result.work += path.size();

    bool any_seed = false;
    for (const Index col : path_cols) {
        signed char kind = kOther;
        if (fixable(col) && scratch.path_lower[col] <= scratch.path_upper[col]) {
            if (scratch.path_upper[col] <= lower_[col] + kBoundTol) {
                kind = kAtLower;
                any_seed = true;
            } else if (scratch.path_lower[col] >= upper_[col] - kBoundTol) {
                kind = kAtUpper;
            }
        }
        scratch.col_kind[col] = kind;
    }
    if (!any_seed) {
        return result;
    }

    // Refuse the generators outside the stabilizer: those that move a column
    // of the third kind or map a column of B1 out of B1.
    const auto kindOf = [&](Index col) -> signed char {
        return scratch.col_mark[col] == epoch ? scratch.col_kind[col]
                                              : static_cast<signed char>(kNone);
    };
    for (const Index col : path_cols) {
        const signed char kind = scratch.col_kind[col];
        if (kind == kAtLower) {
            continue;
        }
        for (Index k = moves_start_[col]; k < moves_start_[col + 1]; ++k) {
            if (kind == kOther || kindOf(moves_image_[k]) != kAtUpper) {
                scratch.gen_mark[moves_gen_[k]] = epoch;
            }
        }
        result.work += static_cast<std::uint64_t>(moves_start_[col + 1] - moves_start_[col]);
    }

    // The orbits of B0 under the generators kept, by search from B0.
    auto& queue = scratch.queue;
    queue.clear();
    for (const Index col : path_cols) {
        if (scratch.col_kind[col] == kAtLower) {
            scratch.visit_mark[col] = epoch;
            queue.push_back(col);
        }
    }
    for (std::size_t head = 0; head < queue.size(); ++head) {
        const Index col = queue[head];
        for (Index k = moves_start_[col]; k < moves_start_[col + 1]; ++k) {
            const Index image = moves_image_[k];
            if (scratch.gen_mark[moves_gen_[k]] == epoch || scratch.visit_mark[image] == epoch) {
                continue;
            }
            scratch.visit_mark[image] = epoch;
            queue.push_back(image);
            // A symmetry maps a column to one of its own type and bounds.
            if (!fixable(image)) {
                continue;
            }
            const Real fixed_at = lower_[image];
            if (lower[image] > fixed_at + kBoundTol) {
                result.feasible = false;
                return result;
            }
            if (upper[image] > fixed_at + kBoundTol) {
                upper[image] = std::max(fixed_at, lower[image]);
                tightened.push_back(image);
                ++result.fixed;
            }
        }
        result.work += static_cast<std::uint64_t>(moves_start_[col + 1] - moves_start_[col]) + 1;
    }
    return result;
}

}  // namespace mipx
