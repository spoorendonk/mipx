#pragma once

#include "cut_generation.h"
#include "mipx/cut_pool.h"
#include "path_mixing.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <map>
#include <span>
#include <utility>
#include <vector>

namespace mipx {

/// The violated cuts one separator found so far, without duplicates of each
/// other or of the pool's.
class CutCandidates {
public:
    /// The pool must not change before take().
    CutCandidates(const CutPool& pool, std::span<const Real> primals, CutFamily family)
        : pool_(pool), primals_(primals), family_(family) {}

    /// Take the cut `row`, over structural columns. False when it is unsafe,
    /// not violated enough or known.
    bool add(const PathRow& row) {
        std::vector<std::pair<Index, Real>> terms;
        terms.reserve(row.inds.size());
        for (std::size_t p = 0; p < row.inds.size(); ++p) {
            terms.emplace_back(row.inds[p], row.vals[p]);
        }
        std::ranges::sort(terms);
        Cut cut;
        cut.family = family_;
        cut.lower = -kInf;
        cut.upper = row.rhs;
        Real norm_sq = 0.0;
        for (const auto& [col, val] : terms) {
            cut.indices.push_back(col);
            cut.values.push_back(val);
            norm_sq += val * val;
        }
        if (!isNumericallySafeCut(cut)) {
            return false;
        }
        const Real norm = std::sqrt(norm_sq);
        cut.efficacy = cutViolation(cut, primals_) / norm;
        if (!(cut.efficacy > cut_generation::kMinEfficacy) || !isNew(cut, norm)) {
            return false;
        }
        cuts_.push_back(std::move(cut));
        return true;
    }

    [[nodiscard]] std::size_t size() const { return cuts_.size(); }

    /// The cuts, most efficacious first.
    std::vector<Cut> take() {
        std::ranges::stable_sort(
            cuts_, [](const Cut& a, const Cut& b) { return a.efficacy > b.efficacy; });
        return std::move(cuts_);
    }

    /// Ticks spent telling new cuts from known ones.
    [[nodiscard]] std::uint64_t work() const { return work_; }

private:
    // Ticks per entry of a cut recorded or looked up.
    static constexpr std::uint64_t kKnownTicks = 16;
    // Ticks per entry of a candidate compared with another on its columns.
    static constexpr std::uint64_t kCompareTicks = 3;

    /// HighsCutPool::isDuplicate: a known cut has the same support and is
    /// parallel. Records the cut if not. The pool's cuts are looked up one
    /// candidate at a time: gathering them here first would compare every two
    /// pooled cuts on the same columns, at each separation (#917).
    bool isNew(const Cut& cut, Real norm) {
        work_ += kKnownTicks * cut.indices.size();
        if (pool_.hasParallelSide(cut, norm, work_)) {
            return false;
        }
        std::vector<Real> unit;
        unit.reserve(cut.values.size());
        for (Real v : cut.values) {
            unit.push_back(v / norm);
        }
        auto& known = known_[cut.indices];
        for (const std::vector<Real>& other : known) {
            work_ += kCompareTicks * unit.size();
            Real cosine = 0.0;
            for (std::size_t p = 0; p < unit.size(); ++p) {
                cosine += unit[p] * other[p];
            }
            if (cosine >= 1.0 - 1e-6) {
                return false;
            }
        }
        known.push_back(std::move(unit));
        return true;
    }

    const CutPool& pool_;
    std::span<const Real> primals_;
    CutFamily family_;
    std::vector<Cut> cuts_;
    std::uint64_t work_ = 0;
    std::map<std::vector<Index>, std::vector<std::vector<Real>>> known_;
};

/// The splitmix64 output function: a hash for breaking ties the same way on
/// every platform.
inline std::uint64_t splitMixHash(std::uint64_t x) {
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}

}  // namespace mipx
