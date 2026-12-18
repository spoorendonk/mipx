#include "presolve_proof.h"

#include <algorithm>
#include <cmath>

namespace mipx::presolve_detail {
namespace {

// Working activity tests interpret these finite sentinels as unbounded.
constexpr Real kHugeBound = 1e20;

ProofInterval loadedRange(Real lower, Real upper) {
    if (std::isnan(lower) || std::isnan(upper) || lower > upper) {
        return {};
    }
    return {lower <= -kHugeBound ? -kInf : lower, upper >= kHugeBound ? kInf : upper};
}

ProofInterval relaxInput(ProofInterval range, Real tolerance) {
    return {proofOutward(range.lower - tolerance, -kInf),
            proofOutward(range.upper + tolerance, kInf)};
}

bool finite(ProofInterval range) {
    return std::isfinite(range.lower) && std::isfinite(range.upper);
}

constexpr ProofInterval kZero{0.0, 0.0};

}  // namespace

PresolveProof::PresolveProof(const LpProblem& problem, Real bound_tolerance)
    : rows_(problem.num_rows), bounds_(problem.num_cols) {
    for (Index col = 0; col < problem.num_cols; ++col) {
        auto range = loadedRange(problem.col_lower[col], problem.col_upper[col]);
        // A column fixed by the input supplies its exact value. A bound on
        // a movable column can already be tight to within kTol.
        if (bound_tolerance > 0.0 && range.lower != range.upper) {
            range = relaxInput(range, bound_tolerance);
        }
        bounds_[col] = range;
    }
    for (Index row = 0; row < problem.num_rows; ++row) {
        Row& proof = rows_[row];
        proof.sides = loadedRange(problem.row_lower[row], problem.row_upper[row]);
        if (bound_tolerance > 0.0) {
            // A side displaced by just one ulp in the input can acquire a
            // much larger miss after subtracting another row.
            proof.sides = relaxInput(proof.sides, 0.0);
        }
        const auto loaded = problem.matrix.row(row);
        for (Index entry = 0; entry < loaded.size(); ++entry) {
            const Real a = loaded.values[entry];
            if (a != 0.0) {
                proof.coefficients.emplace_hint(proof.coefficients.end(), loaded.indices[entry],
                                                ProofInterval::point(a));
            }
        }
    }
}

PresolveProof::ReplayResult PresolveProof::replay(const LpProblem& problem,
                                                  const PresolveOptions& options, Index max_rounds,
                                                  Deadline deadline, Real bound_tolerance) {
    if (deadline.passed()) {
        return {};
    }
    PresolveProof proof(problem, bound_tolerance);
    Presolver presolver;
    presolver.setOptions(options);
    presolver.setMaxRounds(max_rounds);
    presolver.setDeadline(deadline);
    presolver.presolveImpl(problem, &proof);
    const auto& stats = presolver.stats();
    return deadline.passed() ? ReplayResult{}
                             : ReplayResult{proof.certified_excess_, stats.doubleton_eq_changes,
                                            stats.forcing_row_changes, stats.aggregator_changes};
}

void PresolveProof::fold(Index row, Index col) {
    Row& target = rows_[row];
    const auto term = target.coefficients.find(col);
    if (term != target.coefficients.end()) {
        target.sides = subtractProduct(target.sides, term->second, bounds_[col]);
        target.coefficients.erase(term);
    }
}

void PresolveProof::substitute(Index row, Index pivot, Index col) {
    Row& target = rows_[row];
    const Row& source = rows_[pivot];
    const auto term = target.coefficients.find(col);
    const auto divisor = source.coefficients.find(col);
    if (term == target.coefficients.end() || divisor == source.coefficients.end() ||
        !finite(divisor->second)) {
        return;
    }
    const ProofInterval multiplier = boundFromResidual(term->second, divisor->second);
    if (!finite(multiplier)) {
        return;  // Keep the original variable if the interval pivot is unusable.
    }

    // a_rj/a_ij times the full activity interval of the pivot, even when
    // the working pivot used one side of a ranged row as an equality.
    target.sides = subtractProduct(target.sides, multiplier, source.sides);
    target.coefficients.erase(term);
    for (const auto& [other, coefficient] : source.coefficients) {
        if (other != col) {
            auto entry = target.coefficients.try_emplace(other, kZero).first;
            // Keep the interval even if the working coefficient is now zero.
            entry->second = subtractProduct(entry->second, multiplier, coefficient);
        }
    }
}

void PresolveProof::addMultiple(Index row, Index source_row, Real scale) {
    if (row == source_row || !std::isfinite(scale)) {
        return;
    }
    Row& target = rows_[row];
    const Row& source = rows_[source_row];
    // The source's whole activity interval, as substitute takes it: every
    // feasible point keeps the source's activity in it, so the sum's stays
    // in the sum of the intervals.
    const ProofInterval multiplier = ProofInterval::point(-scale);
    target.sides = subtractProduct(target.sides, multiplier, source.sides);
    for (const auto& [col, coefficient] : source.coefficients) {
        auto entry = target.coefficients.try_emplace(col, kZero).first;
        entry->second = subtractProduct(entry->second, multiplier, coefficient);
    }
}

void PresolveProof::intersectBound(Index col, ProofInterval implied) {
    auto& bound = bounds_[col];
    const Real lower = std::max(bound.lower, implied.lower);
    const Real upper = std::min(bound.upper, implied.upper);
    // Keep an interval usable in a later row even if this inference crossed.
    // Only the emptied-row check decides whether a miss is large enough.
    if (lower <= upper && lower < kInf && upper > -kInf) {
        bound = {lower, upper};
    }
}

ProofInterval PresolveProof::impliedBound(Index row, Index col) const {
    const Row& proof = rows_[row];
    const auto term = proof.coefficients.find(col);
    if (term == proof.coefficients.end() || !finite(term->second)) {
        return {};
    }
    auto residual = proof.sides;
    for (const auto& [other, coefficient] : proof.coefficients) {
        if (other != col) {
            residual = subtractProduct(residual, coefficient, bounds_[other]);
        }
    }
    return boundFromResidual(residual, term->second);
}

void PresolveProof::tightenFromRow(Index row, Index col) {
    intersectBound(col, impliedBound(row, col));
}

void PresolveProof::tightenAllFromRow(Index row) {
    const Row& proof = rows_[row];
    // Prefix residuals and suffix activity give every leave-one-out bound in
    // two linear scans. Both use the bounds from before this inference.
    std::vector<ProofInterval> prefixes;
    prefixes.reserve(proof.coefficients.size());
    auto prefix = proof.sides;
    for (const auto& [col, coefficient] : proof.coefficients) {
        prefixes.push_back(prefix);
        prefix = subtractProduct(prefix, coefficient, bounds_[col]);
    }
    auto suffix = kZero;
    for (auto it = proof.coefficients.rbegin(); it != proof.coefficients.rend(); ++it) {
        const auto& [col, coefficient] = *it;
        const auto residual = subtractProduct(prefixes.back(), {-1.0, -1.0}, suffix);
        prefixes.pop_back();
        suffix = subtractProduct(suffix, coefficient, bounds_[col]);
        if (finite(coefficient)) {
            intersectBound(col, boundFromResidual(residual, coefficient));
        }
    }
}

void PresolveProof::observeEmptiedRow(Index row, Real lower, Real upper, Real tolerance) {
    const Row& proof = rows_[row];
    auto residual = proof.sides;
    for (const auto& [col, coefficient] : proof.coefficients) {
        residual = subtractProduct(residual, coefficient, bounds_[col]);
    }
    if (lower > tolerance && residual.lower > 0.0) {
        certified_excess_ = std::max(certified_excess_, std::min(lower, residual.lower));
    }
    if (-upper > tolerance && residual.upper < 0.0) {
        certified_excess_ = std::max(certified_excess_, std::min(-upper, -residual.upper));
    }
}

void PresolveProof::observeCrossedBounds(Index row, Index col, Real miss, Real scale) {
    // Every feasible point has the column in both intervals, so a gap between
    // them proves there is none. intersectBound kept the earlier one.
    const ProofInterval implied = impliedBound(row, col);
    const ProofInterval& bound = bounds_[col];
    const Real gap = std::max(implied.lower - bound.upper, bound.lower - implied.upper);
    if (gap > 0.0) {
        certified_excess_ = std::max(certified_excess_, std::min(miss, gap * scale));
    }
}

}  // namespace mipx::presolve_detail
