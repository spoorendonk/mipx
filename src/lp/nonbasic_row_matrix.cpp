#include "nonbasic_row_matrix.h"

#include <algorithm>
#include <cstddef>
#include <stdexcept>
#include <vector>

namespace mipx {

void NonbasicRowMatrix::build(const SparseMatrix& a, std::span<const char> is_nonbasic) {
    const Index m = a.numRows();
    const auto rs = a.csr_row_starts();
    starts_.assign(rs.begin(), rs.end());
    split_.assign(static_cast<std::size_t>(m), 0);
    const auto nnz = static_cast<std::size_t>(a.numNonzeros());
    indices_.resize(nnz);
    values_.resize(nnz);
    offset_.resize(nnz);
    for (Index i = 0; i < m; ++i) {
        const auto rv = a.row(i);
        auto out = static_cast<std::size_t>(starts_[static_cast<std::size_t>(i)]);
        // Nonbasic entries first, in row order, then the basic ones.
        for (int pass = 0; pass < 2; ++pass) {
            const char want_nonbasic = pass == 0 ? 1 : 0;
            for (Index p = 0; p < rv.size(); ++p) {
                const Index j = rv.indices[p];
                if ((is_nonbasic[static_cast<std::size_t>(j)] != 0 ? 1 : 0) != want_nonbasic) {
                    continue;
                }
                indices_[out] = j;
                values_[out] = rv.values[p];
                offset_[out] = p;
                ++out;
            }
            if (pass == 0) {
                split_[static_cast<std::size_t>(i)] = static_cast<Index>(out);
            }
        }
    }
}

void NonbasicRowMatrix::makeBasic(const SparseMatrix& a, Index j) {
    const auto cv = a.col(j);
    for (Index q = 0; q < cv.size(); ++q) {
        const auto i = static_cast<std::size_t>(cv.indices[q]);
        const auto b = static_cast<std::size_t>(starts_[i]);
        const auto s = static_cast<std::size_t>(split_[i]);
        const auto it = std::find(indices_.begin() + static_cast<std::ptrdiff_t>(b),
                                  indices_.begin() + static_cast<std::ptrdiff_t>(s), j);
        if (it == indices_.begin() + static_cast<std::ptrdiff_t>(s)) {
            throw std::logic_error("NonbasicRowMatrix::makeBasic: column is not nonbasic");
        }
        const auto pos = static_cast<std::size_t>(it - indices_.begin());
        const Real v = values_[pos];
        const Index off = offset_[pos];
        // Close the gap, keeping the nonbasic part in row order, and park the
        // entry at the head of the basic part.
        std::copy(indices_.begin() + static_cast<std::ptrdiff_t>(pos + 1),
                  indices_.begin() + static_cast<std::ptrdiff_t>(s),
                  indices_.begin() + static_cast<std::ptrdiff_t>(pos));
        std::copy(values_.begin() + static_cast<std::ptrdiff_t>(pos + 1),
                  values_.begin() + static_cast<std::ptrdiff_t>(s),
                  values_.begin() + static_cast<std::ptrdiff_t>(pos));
        std::copy(offset_.begin() + static_cast<std::ptrdiff_t>(pos + 1),
                  offset_.begin() + static_cast<std::ptrdiff_t>(s),
                  offset_.begin() + static_cast<std::ptrdiff_t>(pos));
        indices_[s - 1] = j;
        values_[s - 1] = v;
        offset_[s - 1] = off;
        --split_[i];
    }
}

void NonbasicRowMatrix::makeNonbasic(const SparseMatrix& a, Index j) {
    const auto cv = a.col(j);
    for (Index q = 0; q < cv.size(); ++q) {
        const auto i = static_cast<std::size_t>(cv.indices[q]);
        const auto b = static_cast<std::size_t>(starts_[i]);
        const auto s = static_cast<std::size_t>(split_[i]);
        const auto e = static_cast<std::size_t>(starts_[i + 1]);
        const auto it = std::find(indices_.begin() + static_cast<std::ptrdiff_t>(s),
                                  indices_.begin() + static_cast<std::ptrdiff_t>(e), j);
        if (it == indices_.begin() + static_cast<std::ptrdiff_t>(e)) {
            throw std::logic_error("NonbasicRowMatrix::makeNonbasic: column is not basic");
        }
        const auto pos = static_cast<std::size_t>(it - indices_.begin());
        const Real v = values_[pos];
        const Index off = offset_[pos];
        // The basic part is unordered: its head fills the entry's slot.
        indices_[pos] = indices_[s];
        values_[pos] = values_[s];
        offset_[pos] = offset_[s];
        // Back at its offset in the row: shift the later nonbasic entries up
        // into the slot the basic part's head left.
        const auto ins = static_cast<std::size_t>(
            std::lower_bound(offset_.begin() + static_cast<std::ptrdiff_t>(b),
                             offset_.begin() + static_cast<std::ptrdiff_t>(s), off) -
            offset_.begin());
        std::copy_backward(indices_.begin() + static_cast<std::ptrdiff_t>(ins),
                           indices_.begin() + static_cast<std::ptrdiff_t>(s),
                           indices_.begin() + static_cast<std::ptrdiff_t>(s + 1));
        std::copy_backward(values_.begin() + static_cast<std::ptrdiff_t>(ins),
                           values_.begin() + static_cast<std::ptrdiff_t>(s),
                           values_.begin() + static_cast<std::ptrdiff_t>(s + 1));
        std::copy_backward(offset_.begin() + static_cast<std::ptrdiff_t>(ins),
                           offset_.begin() + static_cast<std::ptrdiff_t>(s),
                           offset_.begin() + static_cast<std::ptrdiff_t>(s + 1));
        indices_[ins] = j;
        values_[ins] = v;
        offset_[ins] = off;
        ++split_[i];
    }
}

bool NonbasicRowMatrix::consistentWith(const SparseMatrix& a,
                                       std::span<const char> is_nonbasic) const {
    if (numRows() != a.numRows() || indices_.size() != static_cast<std::size_t>(a.numNonzeros())) {
        return false;
    }
    for (Index i = 0; i < a.numRows(); ++i) {
        const auto rv = a.row(i);
        const auto b = static_cast<std::size_t>(starts_[static_cast<std::size_t>(i)]);
        const auto s = static_cast<std::size_t>(split_[static_cast<std::size_t>(i)]);
        const auto e = static_cast<std::size_t>(starts_[static_cast<std::size_t>(i) + 1]);
        if (e - b != static_cast<std::size_t>(rv.size())) {
            return false;
        }
        std::size_t out = b;
        for (Index p = 0; p < rv.size(); ++p) {
            const Index j = rv.indices[p];
            if (is_nonbasic[static_cast<std::size_t>(j)] == 0) {
                continue;
            }
            if (out >= s || indices_[out] != j || values_[out] != rv.values[p] ||
                offset_[out] != p) {
                return false;
            }
            ++out;
        }
        if (out != s) {
            return false;
        }
        // The basic part: each of the row's other entries exactly once.
        std::vector<char> seen(static_cast<std::size_t>(rv.size()), 0);
        for (std::size_t t = s; t < e; ++t) {
            const Index p = offset_[t];
            if (is_nonbasic[static_cast<std::size_t>(indices_[t])] != 0 || p < 0 ||
                p >= rv.size() || rv.indices[p] != indices_[t] || rv.values[p] != values_[t] ||
                seen[static_cast<std::size_t>(p)] != 0) {
                return false;
            }
            seen[static_cast<std::size_t>(p)] = 1;
        }
    }
    return true;
}

}  // namespace mipx
