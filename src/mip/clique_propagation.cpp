#include "mipx/clique_propagation.h"

#include <algorithm>
#include <limits>

namespace mipx {

namespace {

bool isTrue(const Literal& literal, std::span<const Real> lower, std::span<const Real> upper) {
    return literal.complemented ? upper[literal.var] < 0.5 : lower[literal.var] > 0.5;
}

bool isFalse(const Literal& literal, std::span<const Real> lower, std::span<const Real> upper) {
    return literal.complemented ? lower[literal.var] > 0.5 : upper[literal.var] < 0.5;
}

/// The bound that makes a literal one, or zero.
BranchDecision literalBound(const Literal& literal, bool value) {
    const bool column_value = value != literal.complemented;
    return {.variable = literal.var, .bound = column_value ? 1.0 : 0.0, .is_upper = !column_value};
}

}  // namespace

void CliquePropagation::reset(const CliqueTable& table, Index num_cols) {
    if (column_epoch_.size() != static_cast<std::size_t>(num_cols) ||
        watches_.size() != static_cast<std::size_t>(table.numCliques()) ||
        epoch_ == std::numeric_limits<std::uint32_t>::max()) {
        column_epoch_.assign(num_cols, 0);
        watches_.assign(table.numCliques(), {});
        epoch_ = 0;
    }
    ++epoch_;
    next_touched_ = 0;
    fixings_.clear();
    conflict_ = {};
    literals_read_ = 0;
}

bool CliquePropagation::propagate(const CliqueTable& table, std::span<Real> lower,
                                  std::span<Real> upper, std::vector<Index>& touched) {
    fixings_.clear();
    conflict_ = {};
    literals_read_ = 0;
    for (; next_touched_ < touched.size(); ++next_touched_) {
        const Index col = touched[next_touched_];
        if (column_epoch_[col] == epoch_) {
            continue;
        }
        const bool one = lower[col] > 0.5;
        if (!one && upper[col] >= 0.5) {
            continue;  // Not fixed yet: it is appended again when it is.
        }
        column_epoch_[col] = epoch_;
        const Literal true_literal{col, !one};
        for (const Index clique : table.cliquesOf(true_literal)) {
            if (!setOthersToZero(table, clique, true_literal, lower, upper, touched)) {
                return false;
            }
        }
        for (const Index clique : table.cliquesOf({col, one})) {
            if (table.clique(clique).is_equality &&
                !checkEquality(table, clique, lower, upper, touched)) {
                return false;
            }
        }
    }
    return true;
}

bool CliquePropagation::setOthersToZero(const CliqueTable& table, Index clique, Literal one,
                                        std::span<Real> lower, std::span<Real> upper,
                                        std::vector<Index>& touched) {
    const auto& literals = table.clique(clique).literals;
    literals_read_ += static_cast<std::int64_t>(literals.size());
    const auto cause = static_cast<Index>(
        std::ranges::find_if(literals,
                             [&](const Literal& literal) { return literal.id() == one.id(); }) -
        literals.begin());
    auto& watch = watches_[clique];
    watch.epoch = epoch_;
    watch.satisfied = true;
    for (Index k = 0; k < static_cast<Index>(literals.size()); ++k) {
        if (k == cause || isFalse(literals[k], lower, upper)) {
            continue;
        }
        if (isTrue(literals[k], lower, upper)) {
            conflict_ = {.clique = clique, .one = cause, .other = k};
            return false;
        }
        fix(table, clique, cause, k, false, lower, upper, touched);
    }
    return true;
}

bool CliquePropagation::checkEquality(const CliqueTable& table, Index clique, std::span<Real> lower,
                                      std::span<Real> upper, std::vector<Index>& touched) {
    const auto& literals = table.clique(clique).literals;
    auto& watch = watches_[clique];
    if (watch.epoch != epoch_) {
        watch = {.epoch = epoch_};
    }
    if (watch.satisfied) {
        return true;
    }
    literals_read_ += 2;
    if (watch.second >= 0 && isFalse(literals[watch.second], lower, upper)) {
        watch.second = -1;
    }
    if (watch.first >= 0 && isFalse(literals[watch.first], lower, upper)) {
        watch.first = watch.second;
        watch.second = -1;
    }
    for (; watch.second < 0 && watch.next < static_cast<Index>(literals.size()); ++watch.next) {
        ++literals_read_;
        if (!isFalse(literals[watch.next], lower, upper)) {
            (watch.first < 0 ? watch.first : watch.second) = watch.next;
        }
    }
    if (watch.second >= 0) {
        return true;
    }
    if (watch.first < 0) {
        conflict_ = {.clique = clique};
        return false;
    }
    watch.satisfied = true;
    if (!isTrue(literals[watch.first], lower, upper)) {
        fix(table, clique, -1, watch.first, true, lower, upper, touched);
    }
    return true;
}

void CliquePropagation::fix(const CliqueTable& table, Index clique, Index one, Index target,
                            bool value, std::span<Real> lower, std::span<Real> upper,
                            std::vector<Index>& touched) {
    const auto bound = literalBound(table.clique(clique).literals[target], value);
    Real& current = (bound.is_upper ? upper : lower)[bound.variable];
    fixings_.push_back(
        {.clique = clique, .one = one, .target = target, .bound = bound, .previous = current});
    current = bound.bound;
    touched.push_back(bound.variable);
}

void CliquePropagation::appendPremises(const CliqueTable& table, const Fixing& fixing,
                                       std::vector<BranchDecision>& premises) {
    const auto& literals = table.clique(fixing.clique).literals;
    if (fixing.one >= 0) {
        premises.push_back(literalBound(literals[fixing.one], true));
        return;
    }
    for (Index k = 0; k < static_cast<Index>(literals.size()); ++k) {
        if (k != fixing.target) {
            premises.push_back(literalBound(literals[k], false));
        }
    }
}

void CliquePropagation::appendPremises(const CliqueTable& table, const Conflict& conflict,
                                       std::vector<BranchDecision>& premises) {
    const auto& literals = table.clique(conflict.clique).literals;
    if (conflict.one >= 0) {
        premises.push_back(literalBound(literals[conflict.one], true));
        premises.push_back(literalBound(literals[conflict.other], true));
        return;
    }
    for (const auto& literal : literals) {
        premises.push_back(literalBound(literal, false));
    }
}

}  // namespace mipx
