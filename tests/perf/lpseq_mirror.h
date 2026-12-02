#pragma once

// An LpProblem kept as an LP sequence's ops leave it (#267): the mirror that
// mipx-lpseq-replay's cold arms load, and the members mipx-basis-store-bench
// takes from a sequence (#648). See lpseq_format.h for the format.

#include "lpseq_format.h"
#include "mipx/io.h"
#include "mipx/lp_problem.h"

#include <cstdint>
#include <string>
#include <unordered_set>
#include <utility>
#include <vector>

namespace mipx::lpseq {

/// A sequence's master_0000.mps, checked as the format requires.
inline mipx::LpProblem readMaster(const std::string& path) {
    mipx::LpProblem lp = mipx::readMps(path);
    checkNames(lp.row_names, lp.num_rows, 'r', path);
    checkNames(lp.col_names, lp.num_cols, 'c', path);
    if (lp.sense != mipx::Sense::Minimize) {
        fail(path + ": the format minimises");
    }
    return lp;
}

namespace detail {

inline void rebuild(mipx::LpProblem& lp, std::vector<mipx::Triplet> trips) {
    lp.matrix = mipx::SparseMatrix(lp.num_rows, lp.num_cols, std::move(trips));
}

inline std::vector<mipx::Triplet> triplets(const mipx::LpProblem& lp) {
    std::vector<mipx::Triplet> t;
    t.reserve(static_cast<std::size_t>(lp.matrix.numNonzeros()));
    for (mipx::Index i = 0; i < lp.num_rows; ++i) {
        auto row = lp.matrix.row(i);
        for (mipx::Index p = 0; p < row.size(); ++p) {
            t.push_back({i, row.indices[p], row.values[p]});
        }
    }
    return t;
}

}  // namespace detail

inline void mirrorAddRows(mipx::LpProblem& lp, const Op& op) {
    using mipx::Index;
    auto t = detail::triplets(lp);
    const auto k = static_cast<Index>(op.lower.size());
    for (Index r = 0; r < k; ++r) {
        const Index end = (r + 1 < k) ? op.starts[r + 1] : static_cast<Index>(op.indices.size());
        for (Index p = op.starts[r]; p < end; ++p) {
            t.push_back({lp.num_rows + r, op.indices[p], op.values[p]});
        }
        lp.row_lower.push_back(op.lower[r]);
        lp.row_upper.push_back(op.upper[r]);
        lp.row_names.push_back("r" + std::to_string(lp.num_rows + r));
    }
    lp.num_rows += k;
    detail::rebuild(lp, std::move(t));
}

inline void mirrorDelRows(mipx::LpProblem& lp, const std::vector<mipx::Index>& sorted_rows) {
    using mipx::Index;
    using mipx::Real;
    std::vector<Index> map(static_cast<std::size_t>(lp.num_rows), 0);
    Index next = 0;
    std::size_t r = 0;
    for (Index i = 0; i < lp.num_rows; ++i) {
        if (r < sorted_rows.size() && sorted_rows[r] == i) {
            map[i] = -1;
            ++r;
        } else {
            map[i] = next++;
        }
    }
    std::vector<mipx::Triplet> t;
    for (const auto& e : detail::triplets(lp)) {
        if (map[e.row] >= 0) {
            t.push_back({map[e.row], e.col, e.val});
        }
    }
    std::vector<Real> lo, up;
    for (Index i = 0; i < lp.num_rows; ++i) {
        if (map[i] >= 0) {
            lo.push_back(lp.row_lower[i]);
            up.push_back(lp.row_upper[i]);
        }
    }
    lp.row_lower = std::move(lo);
    lp.row_upper = std::move(up);
    lp.num_rows = next;
    lp.row_names.resize(static_cast<std::size_t>(next));
    detail::rebuild(lp, std::move(t));
}

// One pass: drop the entries at the changed positions (unique per op, which
// readOp checks), then add the changes that are not 0.
inline void mirrorSetCoeffs(mipx::LpProblem& lp, const Op& op) {
    using mipx::Index;
    const auto key = [&](Index i, Index j) {
        return static_cast<std::int64_t>(i) * static_cast<std::int64_t>(lp.num_cols) + j;
    };
    std::unordered_set<std::int64_t> changed;
    for (std::size_t t = 0; t < op.at.size(); ++t) {
        changed.insert(key(op.at[t], op.col[t]));
    }
    auto t = detail::triplets(lp);
    std::erase_if(t, [&](const mipx::Triplet& e) { return changed.contains(key(e.row, e.col)); });
    for (std::size_t c = 0; c < op.at.size(); ++c) {
        if (op.values[c] != 0.0) {
            t.push_back({op.at[c], op.col[c], op.values[c]});
        }
    }
    detail::rebuild(lp, std::move(t));
}

/// Applies an edit op to the mirror; a solve op changes nothing.
inline void applyToMirror(const Op& op, mipx::LpProblem& lp) {
    switch (op.kind) {
        case OpKind::AddCols:
            mipx::appendColumns(lp, op.starts, op.indices, op.values, op.cost, op.lower, op.upper);
            break;
        case OpKind::AddRows:
            mirrorAddRows(lp, op);
            break;
        case OpKind::DelCols:
            mipx::removeColumns(lp, op.indices);
            break;
        case OpKind::DelRows:
            mirrorDelRows(lp, op.indices);
            break;
        case OpKind::ColBounds:
        case OpKind::RowBounds:
            for (std::size_t t = 0; t < op.at.size(); ++t) {
                auto& lo = op.kind == OpKind::ColBounds ? lp.col_lower : lp.row_lower;
                auto& up = op.kind == OpKind::ColBounds ? lp.col_upper : lp.row_upper;
                lo[op.at[t]] = op.lower[t];
                up[op.at[t]] = op.upper[t];
            }
            break;
        case OpKind::ColCosts:
            for (std::size_t t = 0; t < op.at.size(); ++t) {
                lp.obj[op.at[t]] = op.cost[t];
            }
            break;
        case OpKind::Coeffs:
            mirrorSetCoeffs(lp, op);
            break;
        case OpKind::Solve:
            break;
    }
}

}  // namespace mipx::lpseq
