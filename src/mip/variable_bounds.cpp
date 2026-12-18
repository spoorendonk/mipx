#include "mipx/variable_bounds.h"

#include "mipx/deadline.h"
#include "mipx/lp_problem.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <utility>
#include <vector>

namespace mipx {

const std::vector<VariableUpperBound> VariableBoundStore::kEmptyVUB{};
const std::vector<VariableLowerBound> VariableBoundStore::kEmptyVLB{};

void VariableBoundStore::init(Index num_cols) {
    num_cols_ = num_cols;
    vubs_.assign(static_cast<std::size_t>(num_cols), {});
    vlbs_.assign(static_cast<std::size_t>(num_cols), {});
    num_vubs_ = 0;
    num_vlbs_ = 0;
}

void VariableBoundStore::clear() {
    for (auto& v : vubs_)
        v.clear();
    for (auto& v : vlbs_)
        v.clear();
    num_vubs_ = 0;
    num_vlbs_ = 0;
}

void VariableBoundStore::addVUB(Index var, Index binary_var, Real coeff, Real constant,
                                Index source_row) {
    if (var < 0 || var >= num_cols_)
        return;
    if (!std::isfinite(coeff) || !std::isfinite(constant))
        return;

    // Check for duplicate or dominated VUBs.
    auto& vubs = vubs_[var];
    for (auto& existing : vubs) {
        if (existing.binary_var == binary_var) {
            // Same binary variable: keep the tighter one.
            // VUB: x <= a*y + b. Tighter means smaller bound values.
            // When y=0: bound = b. When y=1: bound = a + b.
            Real old_at0 = existing.constant;
            Real old_at1 = existing.coeff + existing.constant;
            Real new_at0 = constant;
            Real new_at1 = coeff + constant;
            if (new_at0 <= old_at0 && new_at1 <= old_at1) {
                existing.coeff = coeff;
                existing.constant = constant;
                existing.source_row = source_row;
            }
            return;
        }
    }

    vubs.push_back({binary_var, coeff, constant, source_row});
    ++num_vubs_;
}

void VariableBoundStore::addVLB(Index var, Index binary_var, Real coeff, Real constant,
                                Index source_row) {
    if (var < 0 || var >= num_cols_)
        return;
    if (!std::isfinite(coeff) || !std::isfinite(constant))
        return;

    // Check for duplicate or dominated VLBs.
    auto& vlbs = vlbs_[var];
    for (auto& existing : vlbs) {
        if (existing.binary_var == binary_var) {
            // Same binary variable: keep the tighter one.
            // VLB: x >= a*y + b. Tighter means larger bound values.
            Real old_at0 = existing.constant;
            Real old_at1 = existing.coeff + existing.constant;
            Real new_at0 = constant;
            Real new_at1 = coeff + constant;
            if (new_at0 >= old_at0 && new_at1 >= old_at1) {
                existing.coeff = coeff;
                existing.constant = constant;
                existing.source_row = source_row;
            }
            return;
        }
    }

    vlbs.push_back({binary_var, coeff, constant, source_row});
    ++num_vlbs_;
}

namespace {

/// HiGHS's primal feasibility tolerance and epsilon.
constexpr Real kRowBoundFeasTol = 1e-6;
constexpr Real kRowBoundEpsilon = 1e-9;

/// A bound of column `col` read from a row. Negated (col >= ... as
/// -col <= ...) for a lower bound, so that the smaller extreme is the tighter.
struct RowBound {
    Index col = -1;
    Index binary = -1;
    Real coeff = 0.0;
    Real constant = 0.0;
    Index row = -1;

    [[nodiscard]] Real minValue() const { return constant + std::min(coeff, 0.0); }
};

/// The variable bounds of one side of a row, as sum(a_j x_j) <= side with
/// each column shifted to the bound that minimises the activity.
class RowBoundReader {
public:
    RowBoundReader(const LpProblem& problem, std::size_t max_bounds)
        : problem_(problem), max_bounds_(max_bounds) {}

    void read(Index i, Real side, Real direction) {
        const Real bound = direction * side;
        if (!std::isfinite(bound) || full()) {
            return;
        }
        binaries_.clear();
        others_.clear();
        long double rhs = bound;
        const auto row = problem_.matrix.row(i);
        ticks_ += static_cast<std::uint64_t>(row.size());
        for (Index k = 0; k < row.size(); ++k) {
            const Index col = row.indices[k];
            const Real val = direction * row.values[k];
            if (val == 0.0) {
                continue;
            }
            const Real at = val > 0.0 ? problem_.col_lower[col] : problem_.col_upper[col];
            if (!std::isfinite(at)) {
                return;
            }
            rhs -= static_cast<long double>(val) * at;
            if (std::abs(val) >= kRowBoundEpsilon) {
                (isBinary(col) ? binaries_ : others_).push_back({col, val});
            }
        }
        // The larger the binary's coefficient, the tighter the bound: the
        // first binary that gives a column none ends its scan, so a long row
        // costs no more than its entries and the bounds it gives.
        std::ranges::stable_sort(binaries_, std::ranges::greater{},
                                 [](const Term& t) { return std::abs(t.val); });
        ticks_ += binaries_.size() + others_.size();
        for (const Term& x : others_) {
            for (const Term& y : binaries_) {
                ++ticks_;
                if (full() || !addBound(i, rhs, x, y)) {
                    break;
                }
            }
        }
    }

    /// Row entries and pairs visited.
    [[nodiscard]] std::uint64_t ticks() const { return ticks_; }

    std::vector<RowBound> upper;
    std::vector<RowBound> lower;

private:
    struct Term {
        Index col = -1;
        Real val = 0.0;
    };

    [[nodiscard]] bool full() const { return upper.size() + lower.size() >= max_bounds_; }
    [[nodiscard]] bool isBinary(Index col) const {
        return problem_.col_type[col] != VarType::Continuous && problem_.col_lower[col] == 0.0 &&
               problem_.col_upper[col] == 1.0;
    }
    /// The shifted column x' >= 0 of x has |a_x| x' <= rhs - |a_y| when the
    /// shifted binary is 1, and |a_x| x' <= rhs when it is 0. False if that
    /// bounds x no tighter than its own bounds and the row do already.
    bool addBound(Index i, long double rhs, const Term& x, const Term& y) {
        const Real col_lower = problem_.col_lower[x.col];
        const Real col_upper = problem_.col_upper[x.col];
        if (col_lower == col_upper) {
            return false;
        }
        const long double a = std::abs(x.val);
        // x' is integral only if the bound it is shifted by is.
        const Real shift = x.val < 0.0 ? col_upper : col_lower;
        const bool integral =
            problem_.col_type[x.col] != VarType::Continuous && std::floor(shift) == shift;
        const auto implied = [&](long double activity) {
            const long double value = activity / a;
            return integral ? std::floor(value + kRowBoundFeasTol) : value;
        };
        const long double range =
            std::min(static_cast<long double>(col_upper) - col_lower, implied(rhs));
        const long double at_one = implied(rhs - std::abs(y.val));
        if (!(at_one < range - kRowBoundFeasTol)) {
            return false;
        }
        // x' <= constant + coeff * y, in the binary's own value.
        const bool complemented = y.val < 0.0;
        const long double coeff = complemented ? range - at_one : at_one - range;
        const long double constant = complemented ? at_one : range;
        // x = lower + x', or x = upper - x' for a negative coefficient.
        const bool negated = x.val < 0.0;
        (negated ? lower : upper)
            .push_back({x.col, y.col, static_cast<Real>(coeff),
                        static_cast<Real>(negated ? constant - col_upper : constant + col_lower),
                        i});
        return true;
    }

    const LpProblem& problem_;
    std::size_t max_bounds_;
    std::uint64_t ticks_ = 0;
    std::vector<Term> binaries_;
    std::vector<Term> others_;
};

/// Merge the bounds read from the rows into the store's, `sign` -1 for lower
/// bounds (see RowBound); returns how many the store gained.
template <typename Bound>
Int mergeRowBounds(std::vector<RowBound>& found, Real sign,
                   std::vector<std::vector<Bound>>& stored) {
    Int gained = 0;
    std::ranges::stable_sort(found, [](const RowBound& a, const RowBound& b) {
        return std::pair(a.col, a.binary) < std::pair(b.col, b.binary);
    });
    std::vector<RowBound> merged;
    for (std::size_t begin = 0; begin < found.size();) {
        const Index col = found[begin].col;
        std::size_t end = begin;
        merged.clear();
        auto& bounds = stored[static_cast<std::size_t>(col)];
        for (const Bound& b : bounds) {
            merged.push_back({col, b.binary_var, sign * b.coeff, sign * b.constant, b.source_row});
        }
        for (; end < found.size() && found[end].col == col; ++end) {
            merged.push_back(found[end]);
        }
        std::ranges::stable_sort(merged, {}, &RowBound::binary);
        const std::size_t before = bounds.size();
        bounds.clear();
        for (std::size_t p = 0; p < merged.size();) {
            RowBound best = merged[p];
            for (++p; p < merged.size() && merged[p].binary == best.binary; ++p) {
                if (merged[p].minValue() < best.minValue() - kRowBoundFeasTol) {
                    best = merged[p];
                }
            }
            bounds.push_back({best.binary, sign * best.coeff, sign * best.constant, best.row});
        }
        gained += static_cast<Int>(bounds.size()) - static_cast<Int>(before);
        begin = end;
    }
    return gained;
}

}  // namespace

std::uint64_t VariableBoundStore::addFromRows(const LpProblem& problem, const Deadline& deadline) {
    RowBoundReader reader(problem, 5000000 + 10 * static_cast<std::size_t>(problem.num_cols));
    for (Index i = 0; i < problem.num_rows && !deadline.passed(); ++i) {
        const auto row = problem.matrix.row(i);
        const bool semi = std::ranges::any_of(row.indices, [&](Index j) {
            return problem.col_type[j] == VarType::SemiContinuous ||
                   problem.col_type[j] == VarType::SemiInteger;
        });
        if (!semi) {
            reader.read(i, problem.row_upper[i], 1.0);
            reader.read(i, problem.row_lower[i], -1.0);
        }
    }
    num_vubs_ += mergeRowBounds(reader.upper, 1.0, vubs_);
    num_vlbs_ += mergeRowBounds(reader.lower, -1.0, vlbs_);
    return reader.ticks();
}

const std::vector<VariableUpperBound>& VariableBoundStore::vubs(Index var) const {
    if (var < 0 || var >= num_cols_)
        return kEmptyVUB;
    return vubs_[var];
}

const std::vector<VariableLowerBound>& VariableBoundStore::vlbs(Index var) const {
    if (var < 0 || var >= num_cols_)
        return kEmptyVLB;
    return vlbs_[var];
}

bool VariableBoundStore::hasVUB(Index var) const {
    if (var < 0 || var >= num_cols_)
        return false;
    return !vubs_[var].empty();
}

bool VariableBoundStore::hasVLB(Index var) const {
    if (var < 0 || var >= num_cols_)
        return false;
    return !vlbs_[var].empty();
}

Real VariableBoundStore::bestVUB(Index var, const std::vector<Real>& primals) const {
    if (var < 0 || var >= num_cols_)
        return kInf;
    Real best = kInf;
    for (const auto& vub : vubs_[var]) {
        if (vub.binary_var < 0 || vub.binary_var >= static_cast<Index>(primals.size()))
            continue;
        Real y = primals[vub.binary_var];
        Real bound = vub.coeff * y + vub.constant;
        best = std::min(best, bound);
    }
    return best;
}

Real VariableBoundStore::bestVLB(Index var, const std::vector<Real>& primals) const {
    if (var < 0 || var >= num_cols_)
        return -kInf;
    Real best = -kInf;
    for (const auto& vlb : vlbs_[var]) {
        if (vlb.binary_var < 0 || vlb.binary_var >= static_cast<Index>(primals.size()))
            continue;
        Real y = primals[vlb.binary_var];
        Real bound = vlb.coeff * y + vlb.constant;
        best = std::max(best, bound);
    }
    return best;
}

Real VariableBoundStore::impliedUpper(Index var, Index binary_var, bool binary_val) const {
    if (var < 0 || var >= num_cols_)
        return kInf;
    Real best = kInf;
    for (const auto& vub : vubs_[var]) {
        if (vub.binary_var != binary_var)
            continue;
        const Real bound = binary_val ? vub.coeff + vub.constant : vub.constant;
        if (std::isfinite(bound))
            best = std::min(best, bound);
    }
    return best;
}

Real VariableBoundStore::impliedLower(Index var, Index binary_var, bool binary_val) const {
    if (var < 0 || var >= num_cols_)
        return -kInf;
    Real best = -kInf;
    for (const auto& vlb : vlbs_[var]) {
        if (vlb.binary_var != binary_var)
            continue;
        const Real bound = binary_val ? vlb.coeff + vlb.constant : vlb.constant;
        if (std::isfinite(bound))
            best = std::max(best, bound);
    }
    return best;
}

VariableBoundStore::CoefficientStrengthening VariableBoundStore::strengthenCoefficient(
    Index binary_var, Real coeff, Real rhs, std::span<const Index> row_indices,
    std::span<const Real> row_values, const std::vector<Real>& col_lower,
    const std::vector<Real>& col_upper) const {
    constexpr Real kTol = 1e-8;

    CoefficientStrengthening result{coeff, 0.0, false};

    if (binary_var < 0 || binary_var >= num_cols_)
        return result;
    if (!std::isfinite(coeff) || !std::isfinite(rhs))
        return result;
    if (std::abs(coeff) <= kTol)
        return result;
    if (row_indices.size() != row_values.size())
        return result;

    // Branch in which the row has to be slack: y = 0 for a positive
    // coefficient, y = 1 for a negative one (i.e. complementing y).
    const bool branch_val = coeff < 0.0;

    // Maximum activity of the remaining terms in that branch, using the
    // implied bounds contributed by the VUBs/VLBs keyed on `binary_var`.
    Real max_activity = 0.0;
    for (std::size_t k = 0; k < row_indices.size(); ++k) {
        const Index j = row_indices[k];
        if (j == binary_var)
            continue;
        if (j < 0 || j >= static_cast<Index>(col_lower.size()) ||
            j >= static_cast<Index>(col_upper.size())) {
            return result;
        }
        const Real a = row_values[k];
        if (a == 0.0)
            continue;

        const Real lo = std::max(col_lower[j], impliedLower(j, binary_var, branch_val));
        const Real hi = std::min(col_upper[j], impliedUpper(j, binary_var, branch_val));
        if (lo > hi + kTol)
            return result;  // Branch is infeasible; not our job.

        const Real contrib = (a > 0.0) ? a * hi : a * lo;
        if (!std::isfinite(contrib))
            return result;
        max_activity += contrib;
    }

    // Right-hand side left to the other terms once y's own contribution in the
    // branch is accounted for (0 when y = 0, `coeff` when y = 1).
    const Real branch_rhs = (coeff > 0.0) ? rhs : rhs - coeff;
    const Real delta = branch_rhs - max_activity;
    const Real magnitude = std::abs(coeff);
    if (!(delta > kTol && delta < magnitude - kTol))
        return result;

    if (coeff > 0.0) {
        result.new_coeff = coeff - delta;
        result.rhs_delta = -delta;
    } else {
        result.new_coeff = coeff + delta;
        result.rhs_delta = 0.0;
    }
    result.strengthened = true;
    return result;
}

}  // namespace mipx
