// Translated from HiGHS 1.16.1; see transformed_lp.h.

#include "transformed_lp.h"

#include "cut_generation.h"
#include "mipx/dual_simplex.h"
#include "mipx/variable_bounds.h"

#include <algorithm>
#include <cmath>

namespace mipx {

using cut_generation::kEpsilon;
using cut_generation::kFeasTol;

namespace {

/// A distance from a bound, zeroed within the feasibility tolerance.
Real distance(Real d) {
    return d <= kFeasTol ? 0.0 : d;
}

}  // namespace

TransformedLp::TransformedLp(const DualSimplexSolver& lp, const LpProblem& problem,
                             std::span<const Real> primals, const VariableBoundStore* vb_store,
                             const tableau_detail::RowProvenance& provenance)
    : num_cols_(problem.num_cols), num_rows_(lp.numRows()) {
    const auto n = static_cast<std::size_t>(num_cols_);
    const std::size_t total = n + static_cast<std::size_t>(num_rows_);
    lower_.resize(total);
    upper_.resize(total);
    integral_.resize(total);
    best_vlb_.resize(total);
    best_vub_.resize(total);
    bound_types_.resize(total, BoundType::Unused);
    simple_lb_dist_.resize(total, 0.0);
    simple_ub_dist_.resize(total, 0.0);
    sum_.values.resize(total, 0.0);
    sum_.listed.resize(total, 0);

    for (std::size_t j = 0; j < n; ++j) {
        integral_[j] = tableau_detail::isIntegerValued(problem.col_type[j]) ? 1 : 0;
        lower_[j] = problem.col_lower[j];
        upper_[j] = problem.col_upper[j];
        if (integral_[j] != 0) {
            // A shift to a bound keeps an integer column integer only if the
            // bound is one.
            lower_[j] = std::ceil(lower_[j] - tableau_detail::kDataIntTol);
            upper_[j] = std::floor(upper_[j] + tableau_detail::kDataIntTol);
        }
    }
    loadRows(lp, problem, primals, provenance);

    for (std::size_t j = 0; j < total; ++j) {
        const Real value = j < n ? primals[j] : activity_[j - n];
        simple_lb_dist_[j] = distance(value - lower_[j]);
        simple_ub_dist_[j] = distance(upper_[j] - value);
    }
    lb_dist_ = simple_lb_dist_;
    ub_dist_ = simple_ub_dist_;
    bound_dist_.resize(total);
    for (std::size_t j = 0; j < total; ++j) {
        bound_dist_[j] = std::min(lb_dist_[j], ub_dist_[j]);
    }
    if (vb_store != nullptr) {
        setBoundDistances(vb_store, primals, lp.getReducedCosts());
    }
}

void TransformedLp::loadRows(const DualSimplexSolver& lp, const LpProblem& problem,
                             std::span<const Real> primals,
                             const tableau_detail::RowProvenance& provenance) {
    const auto n = static_cast<std::size_t>(num_cols_);
    const auto m = static_cast<std::size_t>(num_rows_);
    row_start_.reserve(m + 1);
    row_start_.push_back(0);
    usable_.resize(m, 0);
    activity_.resize(m, 0.0);
    has_lower_side_.resize(m, 0);
    has_upper_side_.resize(m, 0);

    std::vector<Index> indices;
    std::vector<Real> values;
    for (Index i = 0; i < num_rows_; ++i) {
        Real row_lower = 0.0;
        Real row_upper = 0.0;
        lp.getRowExternal(i, indices, values, row_lower, row_upper);

        bool semi = false;
        bool integral = true;
        Real activity = 0.0;
        Real min_activity = 0.0;
        Real max_activity = 0.0;
        for (std::size_t p = 0; p < indices.size(); ++p) {
            const Index j = indices[p];
            const Real a = values[p];
            if (a == 0.0) {
                continue;
            }
            const VarType type = problem.col_type[j];
            semi = semi || type == VarType::SemiContinuous || type == VarType::SemiInteger;
            // Exactly: an error in a coefficient scales with the column.
            integral = integral && integral_[j] != 0 && a == std::round(a);
            activity += a * primals[j];
            min_activity += a * (a > 0.0 ? lower_[j] : upper_[j]);
            max_activity += a * (a > 0.0 ? upper_[j] : lower_[j]);
            row_indices_.push_back(j);
            row_values_.push_back(a);
        }
        row_start_.push_back(row_indices_.size());
        usable_[i] = !provenance.isLocal(i) && !semi ? 1 : 0;
        activity_[i] = activity;
        has_lower_side_[i] = std::isfinite(row_lower) ? 1 : 0;
        has_upper_side_[i] = std::isfinite(row_upper) ? 1 : 0;

        const std::size_t slack = n + static_cast<std::size_t>(i);
        integral_[slack] = integral ? 1 : 0;
        lower_[slack] = std::isfinite(row_lower) ? row_lower : min_activity;
        upper_[slack] = std::isfinite(row_upper) ? row_upper : max_activity;
        if (integral) {
            lower_[slack] = std::ceil(lower_[slack] - tableau_detail::kDataIntTol);
            upper_[slack] = std::floor(upper_[slack] + tableau_detail::kDataIntTol);
        }
    }
}

TransformedLp::Row TransformedLp::row(Index i) const {
    const std::size_t begin = row_start_[i];
    const std::size_t len = row_start_[static_cast<std::size_t>(i) + 1] - begin;
    return {std::span(row_indices_).subspan(begin, len),
            std::span(row_values_).subspan(begin, len)};
}

bool TransformedLp::isFreeBinary(Index j) const {
    return integral_[j] != 0 && lower_[j] == 0.0 && upper_[j] == 1.0;
}

TransformedLp::VariableBound TransformedLp::bestVub(const VariableBoundStore& store, Index j,
                                                    std::span<const Real> primals,
                                                    std::span<const Real> reduced_costs,
                                                    Real& best) const {
    VariableBound found;
    Real min_best = best;
    Real best_dist = kInf;
    const Real range = upper_[j] - lower_[j];
    const Real scale = range == kInf ? 1.0 : 1.0 / range;
    for (const VariableUpperBound& vub : store.vubs(j)) {
        const Index y = vub.binary_var;
        if (y == j || y < 0 || y >= num_cols_ || !isFreeBinary(y)) {
            continue;
        }
        Real at0 = std::min(vub.constant, upper_[j]);
        Real at1 = std::min(vub.constant + vub.coeff, upper_[j]);
        if (integral_[j] != 0) {
            at0 = std::floor(at0 + tableau_detail::kDataIntTol);
            at1 = std::floor(at1 + tableau_detail::kDataIntTol);
        }
        const Real coef = at1 - at0;
        // NaN, infinite or constant: no variable bound.
        if (!std::isfinite(coef) || coef == 0.0) {
            continue;
        }
        const Real value = primals[y] * coef + at0;
        Real dist = std::max(0.0, value - primals[j]);
        // Skip a bound farther away than the point where the binary relaxes it
        // the most.
        const Real y_dist = kFeasTol + (coef > 0.0 ? 1.0 - primals[y] : primals[y]);
        if (dist * dist > y_dist * y_dist * (1.0 + coef * coef)) {
            continue;
        }
        dist *= scale;
        if (dist > best_dist + kFeasTol) {
            continue;
        }
        const Real min_value = std::min(at0, at1);
        if (dist < best_dist - kFeasTol || min_value < min_best - kFeasTol ||
            (min_value <= min_best + kFeasTol && found.col >= 0 &&
             reduced_costs[y] / coef - reduced_costs[found.col] / found.coef > kFeasTol)) {
            best = value;
            min_best = min_value;
            best_dist = dist;
            found = {y, coef, at0};
        }
    }
    return found;
}

TransformedLp::VariableBound TransformedLp::bestVlb(const VariableBoundStore& store, Index j,
                                                    std::span<const Real> primals,
                                                    std::span<const Real> reduced_costs,
                                                    Real& best) const {
    VariableBound found;
    Real max_best = best;
    Real best_dist = kInf;
    const Real range = upper_[j] - lower_[j];
    const Real scale = range == kInf ? 1.0 : 1.0 / range;
    for (const VariableLowerBound& vlb : store.vlbs(j)) {
        const Index y = vlb.binary_var;
        if (y == j || y < 0 || y >= num_cols_ || !isFreeBinary(y)) {
            continue;
        }
        Real at0 = std::max(vlb.constant, lower_[j]);
        Real at1 = std::max(vlb.constant + vlb.coeff, lower_[j]);
        if (integral_[j] != 0) {
            at0 = std::ceil(at0 - tableau_detail::kDataIntTol);
            at1 = std::ceil(at1 - tableau_detail::kDataIntTol);
        }
        const Real coef = at1 - at0;
        if (!std::isfinite(coef) || coef == 0.0) {
            continue;
        }
        const Real value = primals[y] * coef + at0;
        Real dist = std::max(0.0, primals[j] - value);
        const Real y_dist = kFeasTol + (coef > 0.0 ? primals[y] : 1.0 - primals[y]);
        if (dist * dist > y_dist * y_dist * (1.0 + coef * coef)) {
            continue;
        }
        dist *= scale;
        if (dist > best_dist + kFeasTol) {
            continue;
        }
        const Real max_value = std::max(at0, at1);
        if (dist < best_dist - kFeasTol || max_value > max_best + kFeasTol ||
            (max_value >= max_best - kFeasTol && found.col >= 0 &&
             reduced_costs[y] / coef - reduced_costs[found.col] / found.coef < -kFeasTol)) {
            best = value;
            max_best = max_value;
            best_dist = dist;
            found = {y, coef, at0};
        }
    }
    return found;
}

void TransformedLp::setBoundDistances(const VariableBoundStore* vb_store,
                                      std::span<const Real> primals,
                                      std::span<const Real> reduced_costs) {
    for (Index j = 0; j < num_cols_; ++j) {
        if (upper_[j] - lower_[j] < kEpsilon || (!vb_store->hasVUB(j) && !vb_store->hasVLB(j))) {
            continue;
        }
        const Real simple_dist = bound_dist_[j];
        if (integral_[j] != 0 &&
            (simple_dist == 0.0 || std::abs(std::round(primals[j]) - primals[j]) >= kFeasTol)) {
            continue;
        }
        Real ub = upper_[j];
        Real lb = lower_[j];
        best_vub_[j] = bestVub(*vb_store, j, primals, reduced_costs, ub);
        best_vlb_[j] = bestVlb(*vb_store, j, primals, reduced_costs, lb);
        lb_dist_[j] = distance(primals[j] - lb);
        ub_dist_[j] = distance(ub - primals[j]);
        bound_dist_[j] = std::min(lb_dist_[j], ub_dist_[j]);
        if (integral_[j] != 0 && bound_dist_[j] > simple_dist + kFeasTol) {
            lb_dist_[j] = simple_lb_dist_[j];
            ub_dist_[j] = simple_ub_dist_[j];
            bound_dist_[j] = simple_dist;
            best_vub_[j] = {};
            best_vlb_[j] = {};
        }
    }
}

bool TransformedLp::collectSum(std::vector<Index>& inds, std::vector<Real>& vals, long double& rhs,
                               Real tolerance, bool must_relax) {
    inds.clear();
    vals.clear();
    bool ok = true;
    for (Index j : sum_.nonzeros) {
        const long double val = sum_.values[j];
        if (val == 0.0) {
            continue;
        }
        if (std::abs(val) <= tolerance) {
            const Real bound = val > 0.0 ? lower_[j] : upper_[j];
            if (std::isfinite(bound)) {
                rhs -= val * bound;
                continue;
            }
            if (must_relax) {
                ok = false;
                break;
            }
        }
        inds.push_back(j);
        vals.push_back(static_cast<Real>(val));
    }
    sum_.clear();
    return ok;
}

// Ticks per row entry summed, collected and cleared again.
static constexpr std::uint64_t kAggregateTicks = 8;

void TransformedLp::aggregate(std::span<const RowWeight> weights, bool negate,
                              std::vector<Index>& inds, std::vector<Real>& vals, Real& rhs) {
    for (const RowWeight& w : weights) {
        const long double weight = negate ? -w.weight : w.weight;
        const Row r = row(w.row);
        work_ += kAggregateTicks * (r.indices.size() + 1);
        for (std::size_t p = 0; p < r.indices.size(); ++p) {
            sum_.add(r.indices[p], weight * r.values[p]);
        }
        sum_.add(num_cols_ + w.row, -weight);
    }
    long double exact_rhs = 0.0;
    collectSum(inds, vals, exact_rhs, kEpsilon, false);
    rhs = static_cast<Real>(exact_rhs);
}

bool TransformedLp::usesSimpleBound(Index j) const {
    return upper_[j] - lower_[j] <= 1.5 || bound_dist_[j] != 0.0 || simple_lb_dist_[j] == 0.0 ||
           simple_ub_dist_[j] == 0.0;
}

TransformedLp::BoundType TransformedLp::chooseIntegerBound(Index j, Real val) const {
    if (usesSimpleBound(j)) {
        if (simple_lb_dist_[j] < simple_ub_dist_[j] - kFeasTol) {
            return BoundType::SimpleLb;
        }
        if (simple_ub_dist_[j] < simple_lb_dist_[j] - kFeasTol) {
            return BoundType::SimpleUb;
        }
        return val > 0.0 ? BoundType::SimpleLb : BoundType::SimpleUb;
    }
    // bound_dist_ is zero and no simple distance is, so a variable bound is
    // tight.
    if (best_vlb_[j].col < 0 || ub_dist_[j] < lb_dist_[j] - kFeasTol) {
        return BoundType::VariableUb;
    }
    if (best_vub_[j].col < 0 || lb_dist_[j] < ub_dist_[j] - kFeasTol) {
        return BoundType::VariableLb;
    }
    return val > 0.0 ? BoundType::VariableUb : BoundType::VariableLb;
}

TransformedLp::BoundType TransformedLp::chooseContinuousBound(Index j, Real val,
                                                              bool prefer_vbds) const {
    const bool has_vlb = best_vlb_[j].col >= 0;
    const bool has_vub = best_vub_[j].col >= 0;
    if (lb_dist_[j] < ub_dist_[j] - kFeasTol) {
        return has_vlb && (prefer_vbds || val > 0.0 || simple_lb_dist_[j] > lb_dist_[j] + kFeasTol)
                   ? BoundType::VariableLb
                   : BoundType::SimpleLb;
    }
    if (ub_dist_[j] < lb_dist_[j] - kFeasTol) {
        return has_vub && (prefer_vbds || val < 0.0 || simple_ub_dist_[j] > ub_dist_[j] + kFeasTol)
                   ? BoundType::VariableUb
                   : BoundType::SimpleUb;
    }
    if (val > 0.0) {
        if (has_vlb) {
            return BoundType::VariableLb;
        }
        return prefer_vbds && has_vub ? BoundType::VariableUb : BoundType::SimpleLb;
    }
    if (has_vub) {
        return BoundType::VariableUb;
    }
    return prefer_vbds && has_vlb ? BoundType::VariableLb : BoundType::SimpleUb;
}

bool TransformedLp::transform(std::vector<Index>& inds, std::vector<Real>& vals, Real& rhs,
                              std::vector<Real>& upper, std::vector<Real>& solval,
                              bool& ints_positive, bool prefer_vbds, bool keep_bounds) {
    long double exact_rhs = rhs;
    std::size_t num_nz = inds.size();
    auto remove = [&](std::size_t i) {
        --num_nz;
        inds[i] = inds[num_nz];
        vals[i] = vals[num_nz];
    };

    std::size_t i = 0;
    while (i < num_nz) {
        const Index col = inds[i];
        const Real lb = lower_[col];
        const Real ub = upper_[col];
        const Real val = vals[i];

        if (ub - lb < kEpsilon) {
            exact_rhs -= static_cast<long double>(val > 0.0 ? lb : ub) * val;
            remove(i);
            continue;
        }
        if (lb == -kInf && ub == kInf) {
            sum_.clear();
            return false;
        }

        const BoundType old_type = bound_types_[col];
        const bool kept = keep_bounds && old_type != BoundType::Unused;
        if (isIntegral(col) && usesSimpleBound(col)) {
            // Set below, once the variable bounds are substituted.
            if (!kept) {
                setBoundType(col, chooseIntegerBound(col, val));
            }
            ++i;
            continue;
        }
        BoundType type = old_type;
        if (!kept) {
            type = isIntegral(col) ? chooseIntegerBound(col, val)
                                   : chooseContinuousBound(col, val, prefer_vbds);
        } else if (old_type == BoundType::SimpleLb || old_type == BoundType::SimpleUb) {
            // The other simple bound is fine where it relaxes the column away.
            if (lb_dist_[col] < ub_dist_[col] && val > 0.0) {
                type = BoundType::SimpleLb;
            } else if (ub_dist_[col] < lb_dist_[col] && val < 0.0) {
                type = BoundType::SimpleUb;
            }
        }
        // The column's nonnegative distance from its bound has a nonnegative
        // coefficient: relax it away. Its old bound type stays, as another
        // base row may have kept the column under that type.
        bool relaxed = false;
        switch (type) {
            case BoundType::SimpleLb:
                relaxed = val > 0.0;
                if (relaxed) {
                    exact_rhs -= static_cast<long double>(lb) * val;
                }
                break;
            case BoundType::SimpleUb:
                relaxed = val < 0.0;
                if (relaxed) {
                    exact_rhs -= static_cast<long double>(ub) * val;
                }
                break;
            case BoundType::VariableLb:
            case BoundType::VariableUb: {
                const bool at_lb = type == BoundType::VariableLb;
                const VariableBound& vb = at_lb ? best_vlb_[col] : best_vub_[col];
                exact_rhs -= static_cast<long double>(vb.constant) * val;
                sum_.add(vb.col, static_cast<long double>(vb.coef) * val);
                vals[i] = at_lb ? val : -val;
                relaxed = vals[i] > 0.0;
                break;
            }
            case BoundType::Unused:
                break;
        }
        if (relaxed) {
            remove(i);
            continue;
        }
        setBoundType(col, type);
        ++i;
    }

    inds.resize(num_nz);
    vals.resize(num_nz);
    if (!sum_.nonzeros.empty()) {
        for (std::size_t j = 0; j < num_nz; ++j) {
            sum_.add(inds[j], vals[j]);
        }
        // Only a substituted binary's coefficient is a sum, so only those can
        // be round-off, and their bounds are finite. A negligible coefficient
        // of any other column may be one on a bound distance, which the
        // column's own bounds do not bound, so it stays.
        collectSum(inds, vals, exact_rhs, 0.0, false);
        num_nz = inds.size();
    }

    for (std::size_t j = 0; j < num_nz; ++j) {
        const Index col = inds[j];
        const BoundType type = bound_types_[col];
        if (keep_bounds && type != BoundType::Unused) {
            continue;
        }
        if ((!isIntegral(col) && type != BoundType::Unused) || type == BoundType::VariableLb ||
            type == BoundType::VariableUb) {
            continue;
        }
        // Not by lb_dist_ and ub_dist_: a variable bound closer by may be on
        // the side whose simple bound is infinite.
        bool at_lb = simple_lb_dist_[col] < simple_ub_dist_[col];
        if (ints_positive) {
            at_lb = (lower_[col] != -kInf && vals[j] > 0.0) || upper_[col] == kInf;
        }
        setBoundType(col, at_lb ? BoundType::SimpleLb : BoundType::SimpleUb);
    }

    upper.resize(num_nz);
    solval.resize(num_nz);
    for (std::size_t j = 0; j < num_nz; ++j) {
        const Index col = inds[j];
        upper[j] = upper_[col] - lower_[col];
        switch (bound_types_[col]) {
            case BoundType::SimpleLb:
                exact_rhs -= static_cast<long double>(lower_[col]) * vals[j];
                // Not lb_dist_: an integer column that uses its simple bound
                // may have a variable bound closer by.
                solval[j] = simple_lb_dist_[col];
                break;
            case BoundType::SimpleUb:
                exact_rhs -= static_cast<long double>(upper_[col]) * vals[j];
                vals[j] = -vals[j];
                solval[j] = simple_ub_dist_[col];
                break;
            case BoundType::VariableLb:
                solval[j] = lb_dist_[col];
                break;
            case BoundType::VariableUb:
                solval[j] = ub_dist_[col];
                break;
            case BoundType::Unused:
                return false;
        }
        if (isIntegral(col)) {
            ints_positive = ints_positive && vals[j] > 0.0;
        }
    }

    rhs = static_cast<Real>(exact_rhs);
    return num_nz > 0 || rhs < -kFeasTol;
}

void TransformedLp::setBoundType(Index col, BoundType type) {
    if (bound_types_[col] == BoundType::Unused) {
        typed_cols_.push_back(col);
    }
    bound_types_[col] = type;
}

void TransformedLp::resetBounds() {
    for (Index col : typed_cols_) {
        bound_types_[col] = BoundType::Unused;
    }
    typed_cols_.clear();
}

bool TransformedLp::untransform(std::vector<Index>& inds, std::vector<Real>& vals, Real& rhs) {
    long double exact_rhs = rhs;
    for (std::size_t i = 0; i < inds.size(); ++i) {
        const Index col = inds[i];
        const long double val = vals[i];
        if (val == 0.0) {
            continue;
        }
        const BoundType type = bound_types_[col];
        if (type == BoundType::Unused) {
            sum_.clear();
            return false;
        }
        if (type == BoundType::VariableLb || type == BoundType::VariableUb) {
            // z' = x - (coef y + constant), or its negation.
            const bool at_lb = type == BoundType::VariableLb;
            const VariableBound& vb = at_lb ? best_vlb_[col] : best_vub_[col];
            const long double signed_val = at_lb ? val : -val;
            exact_rhs += signed_val * vb.constant;
            sum_.add(vb.col, -signed_val * vb.coef);
            sum_.add(col, signed_val);
            continue;
        }
        // z' = z - lb, or ub - z.
        const bool at_lb = type == BoundType::SimpleLb;
        const long double signed_val = at_lb ? val : -val;
        exact_rhs += signed_val * (at_lb ? lower_[col] : upper_[col]);
        if (col < num_cols_) {
            sum_.add(col, signed_val);
            continue;
        }
        const Row r = row(col - num_cols_);
        for (std::size_t p = 0; p < r.indices.size(); ++p) {
            sum_.add(r.indices[p], signed_val * r.values[p]);
        }
    }
    const bool ok = collectSum(inds, vals, exact_rhs, kFeasTol, true);
    rhs = static_cast<Real>(exact_rhs);
    return ok;
}

}  // namespace mipx
