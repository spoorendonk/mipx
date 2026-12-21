#include "mipx/orbitopal_fixing_propagator.h"

#include "mipx/symmetry_detection.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <ranges>

namespace mipx {

namespace {

constexpr Real kBoundTol = 1e-9;

/// The largest vector v with lo <= v <= hi that is lexicographically no
/// larger than `a`, or false when there is none. All values are integers.
bool lexMaxBelow(std::span<const Real> a, std::span<const Real> lo, std::span<const Real> hi,
                 std::span<Real> v) {
    const std::size_t k = a.size();
    std::size_t first_out = k;
    for (std::size_t i = 0; i < k; ++i) {
        if (a[i] < lo[i] || a[i] > hi[i]) {
            first_out = i;
            break;
        }
    }
    if (first_out == k) {
        std::copy(a.begin(), a.end(), v.begin());
        return true;
    }
    // Follow a as far as the bounds let it, drop below it at one row, and take
    // the upper bounds after. The later the drop, the larger v.
    std::size_t drop = first_out;
    if (a[first_out] < lo[first_out]) {
        // a's prefix is within the bounds; drop at the last row above lo.
        while (drop > 0 && !(a[drop - 1] > lo[drop - 1])) {
            --drop;
        }
        if (drop == 0) {
            return false;
        }
        --drop;
        std::copy(a.begin(), a.begin() + static_cast<std::ptrdiff_t>(drop), v.begin());
        v[drop] = a[drop] - 1.0;
    } else {
        std::copy(a.begin(), a.begin() + static_cast<std::ptrdiff_t>(drop), v.begin());
        v[drop] = hi[drop];
    }
    for (std::size_t i = drop + 1; i < k; ++i) {
        v[i] = hi[i];
    }
    return true;
}

/// The smallest vector v with lo <= v <= hi that is lexicographically no
/// smaller than `b`, or false when there is none. All values are integers.
bool lexMinAbove(std::span<const Real> b, std::span<const Real> lo, std::span<const Real> hi,
                 std::span<Real> v) {
    const std::size_t k = b.size();
    std::size_t first_out = k;
    for (std::size_t i = 0; i < k; ++i) {
        if (b[i] < lo[i] || b[i] > hi[i]) {
            first_out = i;
            break;
        }
    }
    if (first_out == k) {
        std::copy(b.begin(), b.end(), v.begin());
        return true;
    }
    std::size_t rise = first_out;
    if (b[first_out] > hi[first_out]) {
        while (rise > 0 && !(b[rise - 1] < hi[rise - 1])) {
            --rise;
        }
        if (rise == 0) {
            return false;
        }
        --rise;
        std::copy(b.begin(), b.begin() + static_cast<std::ptrdiff_t>(rise), v.begin());
        v[rise] = b[rise] + 1.0;
    } else {
        std::copy(b.begin(), b.begin() + static_cast<std::ptrdiff_t>(rise), v.begin());
        v[rise] = lo[rise];
    }
    for (std::size_t i = rise + 1; i < k; ++i) {
        v[i] = lo[i];
    }
    return true;
}

}  // namespace

void OrbitopalFixingPropagator::load(std::span<const Orbitope> orbitopes,
                                     std::span<const Real> lower, std::span<const Real> upper,
                                     std::span<const VarType> types) {
    clear();
    const auto num_cols = static_cast<Index>(lower.size());
    row_of_.assign(static_cast<std::size_t>(num_cols), -1);
    handled_.assign(static_cast<std::size_t>(num_cols), 0);
    const auto readable = [&](Index col) {
        return (types[col] == VarType::Integer || types[col] == VarType::Binary) &&
               std::isfinite(lower[col]) && std::isfinite(upper[col]);
    };
    for (const Orbitope& orbitope : orbitopes) {
        if (orbitope.rows < 1 || orbitope.cols < 2 ||
            orbitope.columns.size() !=
                static_cast<std::size_t>(orbitope.rows) * static_cast<std::size_t>(orbitope.cols)) {
            continue;
        }
        // A symmetry maps a column to one of its own type and bounds, so a
        // row's first column speaks for the row. Keep the orbitope if some
        // row can be read, wherever it is.
        const bool any_readable =
            std::ranges::any_of(std::views::iota(Index{0}, orbitope.rows), [&](Index r) {
                return readable(orbitope.columns[static_cast<std::size_t>(r) *
                                                 static_cast<std::size_t>(orbitope.cols)]);
            });
        if (!any_readable) {
            continue;
        }
        const auto id = static_cast<Index>(orbitope_cols_.size());
        orbitope_cols_.push_back(orbitope.cols);
        for (Index r = 0; r < orbitope.rows; ++r) {
            const auto row = static_cast<Index>(row_orbitope_.size());
            const auto* cols =
                orbitope.columns.data() + static_cast<std::ptrdiff_t>(r) * orbitope.cols;
            row_orbitope_.push_back(id);
            row_start_.push_back(static_cast<Index>(row_cols_.size()));
            bool row_readable = true;
            for (Index c = 0; c < orbitope.cols; ++c) {
                row_cols_.push_back(cols[c]);
                row_of_[cols[c]] = row;
                handled_[cols[c]] = 1;
                row_readable = row_readable && readable(cols[c]);
            }
            row_readable_.push_back(row_readable ? 1 : 0);
        }
    }
    row_start_.push_back(static_cast<Index>(row_cols_.size()));
}

void OrbitopalFixingPropagator::clear() {
    row_of_.clear();
    handled_.clear();
    row_orbitope_.clear();
    row_readable_.clear();
    row_start_.clear();
    row_cols_.clear();
    orbitope_cols_.clear();
}

OrbitopalFixingPropagator::Result OrbitopalFixingPropagator::apply(
    std::span<const BranchDecision> path, std::span<Real> lower, std::span<Real> upper,
    std::vector<Index>& tightened, Scratch& scratch) const {
    Result result;
    if (orbitope_cols_.empty() || path.empty()) {
        return result;
    }
    const std::size_t num_rows = row_orbitope_.size();
    if (scratch.row_mark.size() != num_rows ||
        scratch.closed_mark.size() != orbitope_cols_.size() || scratch.epoch == UINT32_MAX) {
        scratch.row_mark.assign(num_rows, 0);
        scratch.closed_mark.assign(orbitope_cols_.size(), 0);
        scratch.epoch = 0;
    }
    const std::uint32_t epoch = ++scratch.epoch;
    auto& rows = scratch.path_rows;
    rows.clear();
    const auto num_cols = static_cast<Index>(row_of_.size());
    for (const auto& decision : path) {
        const Index col = decision.variable;
        if (col < 0 || col >= num_cols || row_of_[col] < 0) {
            continue;
        }
        const Index row = row_of_[col];
        const Index orbitope = row_orbitope_[row];
        if (scratch.row_mark[row] == epoch || scratch.closed_mark[orbitope] == epoch) {
            continue;
        }
        scratch.row_mark[row] = epoch;
        if (row_readable_[row] == 0) {
            // The order goes on past a row that cannot be read; fixing reads
            // only the rows before it.
            scratch.closed_mark[orbitope] = epoch;
            continue;
        }
        rows.push_back(row);
    }
    result.work += path.size();
    if (rows.empty()) {
        return result;
    }
    // Each orbitope's rows together, each in the order of its first decision.
    std::stable_sort(rows.begin(), rows.end(),
                     [&](Index a, Index b) { return row_orbitope_[a] < row_orbitope_[b]; });
    for (std::size_t begin = 0; begin < rows.size();) {
        const Index orbitope = row_orbitope_[rows[begin]];
        std::size_t end = begin + 1;
        while (end < rows.size() && row_orbitope_[rows[end]] == orbitope) {
            ++end;
        }
        const Result one =
            fixOrbitope(orbitope, std::span<const Index>(rows).subspan(begin, end - begin), lower,
                        upper, tightened, scratch);
        result.fixed += one.fixed;
        result.work += one.work;
        if (!one.feasible) {
            result.feasible = false;
            return result;
        }
        begin = end;
    }
    return result;
}

OrbitopalFixingPropagator::Result OrbitopalFixingPropagator::fixOrbitope(
    Index orbitope, std::span<const Index> rows, std::span<Real> lower, std::span<Real> upper,
    std::vector<Index>& tightened, Scratch& scratch) const {
    Result result;
    const std::size_t k = rows.size();
    const auto q = static_cast<std::size_t>(orbitope_cols_[orbitope]);
    const std::size_t size = k * q;
    // Matrix column c is the k entries at c * k, one per row read.
    scratch.lo.resize(size);
    scratch.hi.resize(size);
    scratch.alpha.resize(size);
    scratch.beta.resize(size);
    const auto colOf = [&](std::size_t i, std::size_t c) {
        return row_cols_[static_cast<std::size_t>(row_start_[rows[i]]) + c];
    };
    for (std::size_t c = 0; c < q; ++c) {
        for (std::size_t i = 0; i < k; ++i) {
            const Index col = colOf(i, c);
            const Real lo = std::ceil(lower[col] - kBoundTol);
            const Real hi = std::floor(upper[col] + kBoundTol);
            if (lo > hi) {
                result.feasible = false;
                return result;
            }
            scratch.lo[c * k + i] = lo;
            scratch.hi[c * k + i] = hi;
        }
    }
    result.work += size;
    const auto part = [&](std::vector<Real>& values, std::size_t c) {
        return std::span<Real>(values).subspan(c * k, k);
    };
    std::copy_n(scratch.hi.begin(), k, scratch.alpha.begin());
    for (std::size_t c = 1; c < q; ++c) {
        if (!lexMaxBelow(part(scratch.alpha, c - 1), part(scratch.lo, c), part(scratch.hi, c),
                         part(scratch.alpha, c))) {
            result.feasible = false;
            return result;
        }
    }
    std::copy_n(scratch.lo.begin() + static_cast<std::ptrdiff_t>((q - 1) * k), k,
                scratch.beta.begin() + static_cast<std::ptrdiff_t>((q - 1) * k));
    for (std::size_t c = q - 1; c-- > 0;) {
        if (!lexMinAbove(part(scratch.beta, c + 1), part(scratch.lo, c), part(scratch.hi, c),
                         part(scratch.beta, c))) {
            result.feasible = false;
            return result;
        }
    }
    result.work += 2 * size;

    const auto tighten = [&](Index col, Real lo, Real hi) {
        bool changed = false;
        if (lo > lower[col] + kBoundTol) {
            lower[col] = lo;
            changed = true;
        }
        if (hi < upper[col] - kBoundTol) {
            upper[col] = hi;
            changed = true;
        }
        if (changed) {
            tightened.push_back(col);
            ++result.fixed;
        }
    };
    for (std::size_t c = 0; c < q; ++c) {
        const Real* alpha = scratch.alpha.data() + c * k;
        const Real* beta = scratch.beta.data() + c * k;
        std::size_t i = 0;
        for (; i < k && alpha[i] == beta[i]; ++i) {
            tighten(colOf(i, c), alpha[i], alpha[i]);
        }
        if (i < k) {
            if (beta[i] > alpha[i]) {
                result.feasible = false;
                return result;
            }
            tighten(colOf(i, c), beta[i], alpha[i]);
        }
    }
    result.work += size;
    return result;
}

}  // namespace mipx
