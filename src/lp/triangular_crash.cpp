#include "triangular_crash.h"

#include <algorithm>
#include <cmath>
#include <numeric>

namespace mipx::detail {

namespace {

// Tolerance on log2 of the row scale two linked rows ask for.
constexpr Real kScaleTol = 1e-9;

// Row scales relative to the component root: log2 of the size, and the sign.
struct RowScale {
    Real lg = 0.0;
    bool negative = false;
};

// Union-find over rows with a scale on each link.
class ScaledComponents {
public:
    explicit ScaledComponents(Index n)
        : parent_(static_cast<std::size_t>(n)), scale_(static_cast<std::size_t>(n)) {
        std::iota(parent_.begin(), parent_.end(), 0);
    }

    // The root of i, with scale_[i] made relative to it.
    Index find(Index i) {
        path_.clear();
        Index root = i;
        while (parent_[root] != root) {
            path_.push_back(root);
            root = parent_[root];
        }
        // From the root down, so each parent already points at the root.
        for (auto it = path_.rbegin(); it != path_.rend(); ++it) {
            const Index p = parent_[*it];
            if (p != root) {
                scale_[*it].lg += scale_[p].lg;
                scale_[*it].negative = scale_[*it].negative != scale_[p].negative;
                parent_[*it] = root;
            }
        }
        return root;
    }

    [[nodiscard]] RowScale scale(Index i) const { return scale_[i]; }

    void link(Index root, Index new_root, RowScale scale) {
        parent_[root] = new_root;
        scale_[root] = scale;
    }

private:
    std::vector<Index> parent_;
    std::vector<RowScale> scale_;
    std::vector<Index> path_;
};

std::vector<Index> disjointRows(const SparseMatrix& matrix, const std::vector<Index>& order,
                                std::uint64_t& visited) {
    std::vector<std::uint8_t> used(static_cast<std::size_t>(matrix.numCols()), 0);
    std::vector<Index> rows;
    for (const Index r : order) {
        const auto row = matrix.row(r);
        visited += static_cast<std::uint64_t>(row.size());
        if (row.size() == 0 || std::ranges::any_of(row.indices, [&](Index j) {
                return used[static_cast<std::size_t>(j)] != 0;
            })) {
            continue;
        }
        for (const Index j : row.indices) {
            used[static_cast<std::size_t>(j)] = 1;
        }
        rows.push_back(r);
    }
    return rows;
}

// A column with entries a in row r and b in row s of the set needs row scales
// with rho_r a = -rho_s b; one with a single entry is free to scale. So a row
// joins the set if, per component of it touched, all its columns ask for the
// same rho_r: components rescale and reflect freely against each other.
std::vector<Index> networkRows(const SparseMatrix& matrix, const std::vector<Index>& order,
                               std::uint64_t& visited) {
    struct Use {
        Index row = -1;
        Real value = 0.0;
        int count = 0;
    };
    const auto num_rows = static_cast<std::size_t>(matrix.numRows());
    ScaledComponents components(matrix.numRows());
    std::vector<Use> use(static_cast<std::size_t>(matrix.numCols()));
    std::vector<Index> asked_by(num_rows, -1);
    std::vector<RowScale> asked(num_rows);
    std::vector<Index> roots;
    std::vector<Index> rows;

    const auto fits = [&](Index r, const SparseVectorView& row) {
        for (Index k = 0; k < row.size(); ++k) {
            const Use& u = use[row.indices[k]];
            if (u.count == 0) {
                continue;
            }
            if (u.count == 2) {
                return false;
            }
            const Index root = components.find(u.row);
            const RowScale s = components.scale(u.row);
            const Real a = row.values[k];
            if (a == 0.0 || u.value == 0.0) {
                return false;
            }
            const bool same_sign = (a > 0.0) == (u.value > 0.0);
            const RowScale t{s.lg + std::log2(std::abs(u.value)) - std::log2(std::abs(a)),
                             s.negative != same_sign};
            if (asked_by[root] != r) {
                asked_by[root] = r;
                asked[root] = t;
                roots.push_back(root);
            } else if (asked[root].negative != t.negative ||
                       std::abs(asked[root].lg - t.lg) > kScaleTol) {
                return false;
            }
        }
        return true;
    };

    for (const Index r : order) {
        const auto row = matrix.row(r);
        visited += static_cast<std::uint64_t>(row.size());
        roots.clear();
        if (row.size() == 0 || !fits(r, row)) {
            continue;
        }
        for (const Index root : roots) {
            components.link(root, r, {-asked[root].lg, asked[root].negative});
        }
        for (Index k = 0; k < row.size(); ++k) {
            Use& u = use[row.indices[k]];
            if (u.count++ == 0) {
                u.row = r;
                u.value = row.values[k];
            }
        }
        rows.push_back(r);
    }
    return rows;
}

}  // namespace

std::vector<Index> triangularCrashRows(const SparseMatrix& matrix, TriangularCrash mode,
                                       std::uint64_t& visited) {
    if (mode == TriangularCrash::Off) {
        return {};
    }
    const Index num_rows = matrix.numRows();
    std::vector<std::int64_t> col_count(static_cast<std::size_t>(matrix.numCols()), 0);
    for (Index r = 0; r < num_rows; ++r) {
        for (const Index j : matrix.row(r).indices) {
            ++col_count[j];
        }
    }
    std::vector<std::int64_t> conflicts(static_cast<std::size_t>(num_rows), 0);
    for (Index r = 0; r < num_rows; ++r) {
        for (const Index j : matrix.row(r).indices) {
            conflicts[r] += col_count[j] - 1;
        }
    }
    visited += 2 * static_cast<std::uint64_t>(matrix.numNonzeros());
    std::vector<Index> order(static_cast<std::size_t>(num_rows));
    std::iota(order.begin(), order.end(), 0);
    std::ranges::stable_sort(order, {}, [&](Index r) { return conflicts[r]; });
    return mode == TriangularCrash::Gub ? disjointRows(matrix, order, visited)
                                        : networkRows(matrix, order, visited);
}

TriangularCrashResult triangularCrash(const TriangularCrashLp& lp, std::span<const Real> x,
                                      TriangularCrash mode, const TriangularCrashTolerances& tol) {
    TriangularCrashResult res;
    res.reduced_cost.assign(lp.obj.begin(), lp.obj.end());
    res.col_at_upper.assign(x.size(), 0);
    for (std::size_t j = 0; j < x.size(); ++j) {
        res.col_at_upper[j] = lp.col_upper[j] != kInf && x[j] == lp.col_upper[j] ? 1 : 0;
    }
    const std::vector<Index> rows = triangularCrashRows(lp.matrix, mode, res.visited);
    res.set_rows = static_cast<Index>(rows.size());
    if (rows.empty()) {
        return res;
    }

    std::vector<Real> activity(lp.row_lower.size(), 0.0);
    const auto moveColumn = [&](Index j, Real delta) {
        const auto col = lp.matrix.col(j);
        res.visited += static_cast<std::uint64_t>(col.size());
        for (Index k = 0; k < col.size(); ++k) {
            activity[col.indices[k]] += col.values[k] * delta;
        }
    };
    for (Index j = 0; j < static_cast<Index>(x.size()); ++j) {
        if (x[j] != 0.0) {
            moveColumn(j, x[j]);
        }
    }

    // Rows a pivot column has an entry in: their logicals stay basic, so that
    // column's reduced cost stays zero.
    std::vector<std::uint8_t> blocked(lp.row_lower.size(), 0);
    struct Candidate {
        Real ratio;  // negative: dual infeasible, and the step makes it worse
        Real alpha;  // d_j falls by alpha times the dual step
        Index col;
    };
    std::vector<Candidate> candidates;
    for (const Index r : rows) {
        if (blocked[r] != 0) {
            ++res.blocked_rows;
            continue;
        }
        const bool below = activity[r] < lp.row_lower[r] - tol.primal;
        const bool above = activity[r] > lp.row_upper[r] + tol.primal;
        if (!below && !above) {
            continue;
        }
        ++res.infeasible_rows;
        const auto row = lp.matrix.row(r);
        res.visited += static_cast<std::uint64_t>(row.size());
        // y_r rises for a row below its lower bound and falls for one above
        // its upper: d_j moves by -a_rj times it.
        const Real sign = below ? 1.0 : -1.0;
        candidates.clear();
        for (Index k = 0; k < row.size(); ++k) {
            const Index j = row.indices[k];
            const Real lo = lp.col_lower[j];
            const Real up = lp.col_upper[j];
            const Real alpha = sign * row.values[k];
            if (lo == up || alpha == 0.0) {
                continue;  // fixed: any reduced cost will do
            }
            // A falling d_j blocks a column at its lower bound and a rising
            // one a column at its upper bound; either blocks a free column.
            const bool free = lo == -kInf && up == kInf;
            if (!free && (alpha > 0.0) == (res.col_at_upper[j] != 0)) {
                continue;
            }
            candidates.push_back({res.reduced_cost[j] / alpha, alpha, j});
        }
        std::ranges::sort(candidates, [](const Candidate& a, const Candidate& b) {
            return a.ratio != b.ratio ? a.ratio < b.ratio : a.col < b.col;
        });
        // Long step: a boxed column is passed by flipping it while the row
        // stays infeasible.
        Real slope = below ? lp.row_lower[r] - activity[r] : activity[r] - lp.row_upper[r];
        std::size_t entering = 0;
        for (; entering < candidates.size(); ++entering) {
            const Candidate& c = candidates[entering];
            const Real range = lp.col_upper[c.col] - lp.col_lower[c.col];
            const Real left = slope - std::abs(c.alpha) * range;
            if (!(left > tol.primal)) {
                break;
            }
            slope = left;
        }
        if (entering == candidates.size()) {
            continue;  // no finite dual step: left to the simplex
        }
        const Candidate enter = candidates[entering];
        // A negative ratio is a step the wrong way: both the column's reduced
        // cost and the step (the logical's) must be within the tolerance.
        if (std::abs(enter.alpha) < tol.pivot ||
            enter.ratio * std::max(1.0, std::abs(enter.alpha)) < -tol.dual) {
            continue;
        }
        for (std::size_t k = 0; k < entering; ++k) {
            const Index j = candidates[k].col;
            const Real range = lp.col_upper[j] - lp.col_lower[j];
            moveColumn(j, res.col_at_upper[j] != 0 ? -range : range);
            res.col_at_upper[j] ^= 1;
        }
        const Real pivot = sign * enter.alpha;  // a_rj
        const Real y = res.reduced_cost[enter.col] / pivot;
        res.visited += static_cast<std::uint64_t>(row.size());
        for (Index k = 0; k < row.size(); ++k) {
            res.reduced_cost[row.indices[k]] -= row.values[k] * y;
        }
        res.reduced_cost[enter.col] = 0.0;
        const Real bound = below ? lp.row_lower[r] : lp.row_upper[r];
        moveColumn(enter.col, (bound - activity[r]) / pivot);
        const auto entering_col = lp.matrix.col(enter.col);
        res.visited += static_cast<std::uint64_t>(entering_col.size());
        for (const Index i : entering_col.indices) {
            blocked[i] = 1;
        }
        res.pivots.push_back({r, enter.col, above});
    }
    return res;
}

}  // namespace mipx::detail
