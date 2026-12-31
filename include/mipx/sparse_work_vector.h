#pragma once

#include "mipx/core.h"

#include <algorithm>
#include <bit>
#include <cassert>
#include <cstdint>
#include <memory>
#include <new>
#include <span>
#include <utility>
#include <vector>

namespace mipx {

// Puts a list of distinct indices in ascending order. A bitmap with one
// summary bit per word costs O(count + size / 4096), where a comparison sort's
// k log k mispredicts its way through the list (#815).
class IndexSorter {
public:
    // Every index must be in [0, size) and listed once.
    void sort(std::span<Index> indices, Index size) {
        assert(size >= 0);
        if (indices.size() <= kComparisonSortMax) {
            std::sort(indices.begin(), indices.end());
            return;
        }
        const std::size_t words = (static_cast<std::size_t>(size) + 63) / 64;
        if (bits_.size() != words) {
            bits_.assign(words, 0);
            summary_.assign((words + 63) / 64, 0);
        }
        uint64_t* const bits = bits_.data();
        uint64_t* const summary = summary_.data();
        for (const Index i : indices) {
            assert(i >= 0 && i < size);
            const auto u = static_cast<std::size_t>(i);
            bits[u >> 6] |= uint64_t{1} << (u & 63);
            summary[u >> 12] |= uint64_t{1} << ((u >> 6) & 63);
        }
        Index* out = indices.data();
        for (std::size_t s = 0; s < summary_.size(); ++s) {
            for (uint64_t in_summary = summary[s]; in_summary != 0; in_summary &= in_summary - 1) {
                const std::size_t w =
                    (s << 6) | static_cast<std::size_t>(std::countr_zero(in_summary));
                for (uint64_t in_word = bits[w]; in_word != 0; in_word &= in_word - 1) {
                    *out++ = static_cast<Index>(
                        (w << 6) | static_cast<std::size_t>(std::countr_zero(in_word)));
                }
                bits[w] = 0;
            }
            summary[s] = 0;
        }
        assert(out == indices.data() + indices.size());
    }

private:
    // Up to this many entries sort() compares.
    static constexpr std::size_t kComparisonSortMax = 32;
    // All zero between calls: a bit per index, and a bit per word of those.
    std::vector<uint64_t> bits_;
    std::vector<uint64_t> summary_;
};

// An allocator whose new elements hold no set value until they are written:
// resize() then costs nothing for entries that are about to be overwritten.
template <class T>
struct UninitializedAllocator : std::allocator<T> {
    template <class U>
    struct rebind {
        using other = UninitializedAllocator<U>;
    };

    UninitializedAllocator() = default;
    template <class U>
    UninitializedAllocator(const UninitializedAllocator<U>&) noexcept {}

    template <class U>
    void construct(U* p) noexcept {
        ::new (static_cast<void*>(p)) U;
    }
    template <class U, class... Args>
    void construct(U* p, Args&&... args) {
        ::new (static_cast<void*>(p)) U(std::forward<Args>(args)...);
    }
};

// Dense-addressable work vector with sparse touched-entry tracking.
// This is intended for hot simplex scratch state where most iterations touch
// only a small subset of entries, but O(1) random access is still needed.
//
// A touched entry is one whose value is not zero: set(), add() and addScaled()
// store kCancelled where a touched entry's value comes out as zero. So a first
// touch shows in the value they load anyway, with no second array to read and
// write per entry (#815). A later add() to kCancelled gives what it would have
// given on zero.
//
// `List` holds the touched indices: SparseWorkVector's grows without zeroing,
// which the row price needs, as it grows the list by every row it adds
// (#1171), and LuWorkVector's is the one that the LU's pattern solves take.
template <class List>
class BasicSparseWorkVector {
public:
    // Stands for zero in a touched entry: far below every tolerance, and its
    // square is zero.
    static constexpr Real kCancelled = 1e-300;

    // Slots that the touched list has beyond size(): addScaled() writes one
    // past the list, nonzeroIndices() up to eight.
    static constexpr std::size_t kSpareSlots = 8;

    BasicSparseWorkVector() = default;
    explicit BasicSparseWorkVector(Index size) { setup(size); }

    // All zero, at `size` entries. Memory that is there stays, and only what
    // was touched is zeroed.
    void setup(Index size) {
        assert(size >= 0);
        if (touched_indices_.size() > values_.size() / 2) {
            clearDense();
        } else {
            clear();
        }
        values_.resize(static_cast<std::size_t>(size), 0.0);
        touched_indices_.reserve(static_cast<std::size_t>(size) + kSpareSlots);
    }

    [[nodiscard]] Index size() const { return static_cast<Index>(values_.size()); }

    void clear() {
        for (Index i : touched_indices_) {
            values_[static_cast<std::size_t>(i)] = 0.0;
        }
        touched_indices_.clear();
    }

    // As clear(), but zeroes the values with one dense fill: cheaper once the
    // touched entries are a large share of the size.
    void clearDense() {
        std::fill(values_.begin(), values_.end(), 0.0);
        touched_indices_.clear();
    }

    void set(Index i, Real value) {
        assert(i >= 0 && i < size());
        if (value == 0.0 && !isTouched(i)) {
            return;
        }
        store(i, value);
    }

    void add(Index i, Real delta) {
        assert(i >= 0 && i < size());
        if (delta == 0.0) {
            return;
        }
        store(i, values_[static_cast<std::size_t>(i)] + delta);
    }

    // add(indices[p], scale * values[p]) for every p, in order: the same values
    // and touched list, without reloading the vectors' pointers per entry or
    // branching on the first touch (#815).
    void addScaled(Real scale, std::span<const Index> indices, std::span<const Real> values) {
        assert(indices.size() == values.size());
        const std::size_t old_count = touched_indices_.size();
        // The list holds each index once, so it never passes size(); the slot
        // after it takes the writes that are not kept.
        touched_indices_.resize(std::min(old_count + indices.size(), values_.size()) + 1);
        Index* const touched = touched_indices_.data();
        Real* const dense = values_.data();
        std::size_t count = old_count;
        for (std::size_t p = 0; p < indices.size(); ++p) {
            const Index i = indices[p];
            assert(i >= 0 && i < size());
            const Real delta = scale * values[p];
            if (delta == 0.0) [[unlikely]] {
                continue;
            }
            const Real before = dense[i];
            const Real sum = before + delta;
            touched[count] = i;
            count += static_cast<std::size_t>(before == 0.0);
            dense[i] = sum == 0.0 ? kCancelled : sum;
        }
        touched_indices_.resize(count);
    }

    // Puts the touched list in ascending order. It must hold each index once,
    // which an external solver's list (touchedMut()) has to see to.
    void sortTouched() { sorter_.sort(touched_indices_, size()); }

    [[nodiscard]] Real operator[](Index i) const {
        assert(i >= 0 && i < size());
        return values_[static_cast<std::size_t>(i)];
    }

    [[nodiscard]] Real* data() { return values_.data(); }
    [[nodiscard]] const Real* data() const { return values_.data(); }

    [[nodiscard]] std::span<Real> dense() { return values_; }
    [[nodiscard]] std::span<const Real> dense() const { return values_; }

    [[nodiscard]] std::span<const Index> touched() const { return touched_indices_; }

    /// Mutable access to the touched-index list for external solvers (e.g.
    /// BTRAN) that write directly into dense() and track nonzeros themselves.
    /// The list must cover every nonzero of dense(): clear() zeroes by it.
    [[nodiscard]] List& touchedMut() { return touched_indices_; }

    // False for an entry an external solver listed with the value zero.
    [[nodiscard]] bool isTouched(Index i) const {
        assert(i >= 0 && i < size());
        return values_[static_cast<std::size_t>(i)] != 0.0;
    }

private:
    void store(Index i, Real value) {
        if (!isTouched(i)) {
            touched_indices_.push_back(i);
        }
        values_[static_cast<std::size_t>(i)] = value == 0.0 ? kCancelled : value;
    }

    std::vector<Real> values_;
    List touched_indices_;
    IndexSorter sorter_;
};

using SparseWorkVector = BasicSparseWorkVector<std::vector<Index, UninitializedAllocator<Index>>>;
using LuWorkVector = BasicSparseWorkVector<std::vector<Index>>;

}  // namespace mipx
