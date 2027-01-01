#include "presolve_proof.h"

#include "integral_scale.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <numeric>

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

// Each pass can feed the next one's bounds, and a cycle of rows may converge
// only in the limit.
constexpr int kMaxCheckPasses = 10;

constexpr Index kRowsPerDeadlineCheck = 1024;

// Doubles past it skip integers.
constexpr Real kExactInteger = 0x1p53;

// How far off an integer a scaled coefficient may be, relative to itself: the
// rounding of a decimal read into a double and of the scaling.
constexpr Real kScaledRounding = 4.0 * std::numeric_limits<Real>::epsilon();

// integralScale's own tolerance, to find the scale that rounding is checked at.
constexpr Real kCoefficientTol = 1e-9;

// The largest term whose coefficient rounding the decimal lattice gives room
// for. Past it a double no longer resolves the row to the feasibility
// tolerance, so no solver could hold a point to the row.
constexpr Real kLargestTerm = 1e9;

}  // namespace

PresolveProof::PresolveProof(const LpProblem& problem, Real bound_tolerance, bool use_integrality)
    : rows_(problem.num_rows),
      bounds_(problem.num_cols),
      integer_(problem.num_cols, false),
      off_integer_(problem.num_cols, 0.0),
      tolerance_(bound_tolerance) {
    for (Index col = 0; col < problem.num_cols; ++col) {
        const Real lower = problem.col_lower[col];
        const Real upper = problem.col_upper[col];
        auto range = loadedRange(lower, upper);
        if (use_integrality && lower - upper > Presolver::kTol) {
            bound_gaps_[col] = lower - upper;  // Crossed as loaded, past presolve's own slack.
        }
        // A column fixed by the input supplies its exact value. A bound on
        // a movable column can already be tight to within kTol.
        if (bound_tolerance > 0.0 && range.lower != range.upper) {
            range = relaxInput(range, bound_tolerance);
        }
        bounds_[col] = range;
        if (use_integrality && problem.col_type[col] != VarType::Continuous) {
            // The rounded range replaces the loaded one: kept beside it, a
            // column fixed at 1 - 1e-12 would cross its own rounding.
            integer_[col] = true;
            for (const Real bound : {lower, upper}) {
                const Real off = std::abs(bound - std::round(bound));
                if (off <= bound_tolerance) {
                    off_integer_[col] = std::max(off_integer_[col], off);
                }
            }
            bounds_[col] = roundInward(col, range);
            if (bounds_[col].lower > bounds_[col].upper) {
                bound_gaps_[col] = bounds_[col].lower - bounds_[col].upper;
                bounds_[col] = range;
            }
        }
    }
    for (Index row = 0; row < problem.num_rows; ++row) {
        Row& proof = rows_[row];
        proof.sides = loadedRange(problem.row_lower[row], problem.row_upper[row]);
        sides_crossed_ =
            sides_crossed_ ||
            (use_integrality && problem.row_lower[row] - problem.row_upper[row] > Presolver::kTol);
        if (bound_tolerance > 0.0) {
            // A side displaced by just one ulp in the input can acquire a
            // much larger miss after subtracting another row. A proof of
            // infeasibility gives the sides what the bounds get: fixed and
            // integer columns have no room of their own.
            proof.sides = relaxInput(proof.sides, use_integrality ? bound_tolerance : 0.0);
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
                                                  Deadline deadline, Real bound_tolerance,
                                                  bool prove_infeasible,
                                                  const std::vector<uint8_t>& no_substitution) {
    if (deadline.passed()) {
        return {};
    }
    PresolveProof proof(problem, bound_tolerance, prove_infeasible);
    Presolver presolver;
    presolver.setOptions(options);
    presolver.setMaxRounds(max_rounds);
    presolver.setNoSubstitution(no_substitution);
    presolver.setDeadline(deadline);
    presolver.presolveImpl(problem, &proof);
    const auto& stats = presolver.stats();
    return deadline.passed()
               ? ReplayResult{}
               : ReplayResult{proof.certified_excess_,
                              prove_infeasible && proof.provesInfeasible(problem, deadline),
                              stats.doubleton_eq_changes,
                              stats.forcing_row_changes,
                              stats.aggregator_changes,
                              stats.parallel_integer_col_changes};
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

ProofInterval PresolveProof::roundInward(Index col, ProofInterval range) const {
    return {proofOutward(std::ceil(range.lower - tolerance_) - off_integer_[col], -kInf),
            proofOutward(std::floor(range.upper + tolerance_) + off_integer_[col], kInf)};
}

void PresolveProof::intersectBound(Index col, ProofInterval implied) {
    auto& bound = bounds_[col];
    if (integer_[col]) {
        implied = roundInward(col, implied);
    }
    const Real lower = std::max(bound.lower, implied.lower);
    const Real upper = std::min(bound.upper, implied.upper);
    diverged_ = diverged_ || (lower >= kHugeBound && bound.lower < kHugeBound) ||
                (upper <= -kHugeBound && bound.upper > -kHugeBound);
    // Keep an interval usable in a later row even if this inference crossed.
    // Only the checks below decide whether a miss is large enough.
    if (lower <= upper && lower < kInf && upper > -kInf) {
        tightened_ = tightened_ || lower > bound.lower || upper < bound.upper;
        bound = {lower, upper};
    } else if (lower > upper) {
        Real& gap = bound_gaps_[col];
        gap = std::max(gap, lower - upper);
    }
}

void PresolveProof::tightenFromRow(Index row, Index col) {
    const Row& proof = rows_[row];
    const auto term = proof.coefficients.find(col);
    if (term == proof.coefficients.end() || !finite(term->second)) {
        return;
    }
    auto residual = proof.sides;
    for (const auto& [other, coefficient] : proof.coefficients) {
        if (other != col) {
            residual = subtractProduct(residual, coefficient, bounds_[other]);
        }
    }
    intersectBound(col, boundFromResidual(residual, term->second));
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

bool PresolveProof::provesInfeasible(const LpProblem& problem, const Deadline& deadline) {
    if (sides_crossed_ || propagatesToInfeasible(deadline)) {
        return true;
    }
    if (deadline.passed()) {
        return false;
    }
    // A substitution widens the rows it fills, so the rows as loaded can show
    // what the transformed ones no longer do. Every bound is on an original
    // column and holds for them too.
    PresolveProof loaded(problem, tolerance_, true);
    loaded.bounds_ = bounds_;
    return loaded.propagatesToInfeasible(deadline);
}

bool PresolveProof::missesLattice(Index row) const {
    // Integer coefficients on integer columns give a multiple of their gcd.
    // The other terms move to the sides.
    auto sides = rows_[row].sides;
    // The sides less only the terms that no scale makes integral.
    auto scaled_sides = sides;
    std::int64_t divisor = 0;
    std::vector<Real> coefficients;
    bool fractional = false;
    Real terms = 0.0;  // The size of the candidates' terms.
    Real off = 0.0;    // How far off_integer_ lets them leave the lattice.
    for (const auto& [col, coefficient] : rows_[row].coefficients) {
        const Real a = coefficient.lower;
        // Free: room for two integers, not one and what off_integer_ adds.
        const bool candidate = integer_[col] && bounds_[col].upper - bounds_[col].lower > 0.5 &&
                               a == coefficient.upper && std::abs(a) < kExactInteger;
        if (candidate) {
            coefficients.push_back(a);
            off += std::abs(a) * off_integer_[col];
            const Real largest = std::max(std::abs(bounds_[col].lower), bounds_[col].upper);
            terms += std::min(std::abs(a) * largest, kLargestTerm);
        } else {
            scaled_sides = subtractProduct(scaled_sides, coefficient, bounds_[col]);
        }
        if (candidate && a == std::trunc(a)) {
            divisor = std::gcd(divisor, static_cast<std::int64_t>(a));
        } else {
            fractional = fractional || candidate;
            sides = subtractProduct(sides, coefficient, bounds_[col]);
        }
    }
    const auto noInteger = [](Real below, Real above) {
        return std::ceil(proofOutward(below, -kInf)) > std::floor(proofOutward(above, kInf));
    };
    if (divisor != 0 && finite(sides)) {
        const Real unit = static_cast<Real>(divisor);
        if (noInteger((sides.lower - off) / unit, (sides.upper + off) / unit)) {
            return true;
        }
    }
    if (!fractional || !finite(scaled_sides)) {
        return false;
    }
    // 0.7 x - 7 y is a multiple of 0.7. The double nearest 0.7 stands for it,
    // as the model was written in decimals, so the sides get room for what
    // its rounding can add to the terms.
    const Real scale =
        integral_scale_detail::integralScale(coefficients, kCoefficientTol, kCoefficientTol);
    if (scale <= 0.0 || !std::ranges::all_of(coefficients, [scale](Real a) {
            const Real scaled = a * scale;
            return std::abs(scaled - std::round(scaled)) <= kScaledRounding * std::abs(scaled);
        })) {
        return false;
    }
    const Real room = off + kScaledRounding * terms;
    return noInteger((scaled_sides.lower - room) * scale, (scaled_sides.upper + room) * scale);
}

bool PresolveProof::propagatesToInfeasible(const Deadline& deadline) {
    const auto empty = [this] { return diverged_ || !bound_gaps_.empty(); };
    for (int pass = 0; pass < kMaxCheckPasses && !empty(); ++pass) {
        tightened_ = false;
        for (Index row = 0; row < static_cast<Index>(rows_.size()) && !empty(); ++row) {
            if (row % kRowsPerDeadlineCheck == 0 && deadline.passed()) {
                return false;
            }
            auto residual = rows_[row].sides;
            for (const auto& [col, coefficient] : rows_[row].coefficients) {
                residual = subtractProduct(residual, coefficient, bounds_[col]);
            }
            if (residual.lower > 0.0 || residual.upper < 0.0 || missesLattice(row)) {
                return true;
            }
            tightenAllFromRow(row);
        }
        if (!tightened_) {
            break;
        }
    }
    return empty();
}

void PresolveProof::observeCrossedBounds(Index col, Real miss, Real scale) {
    // Every feasible point has the column in both intervals, so a gap between
    // them proves there is none.
    const auto gap = bound_gaps_.find(col);
    if (gap != bound_gaps_.end()) {
        certified_excess_ = std::max(certified_excess_, std::min(miss, gap->second * scale));
    }
}

}  // namespace mipx::presolve_detail
