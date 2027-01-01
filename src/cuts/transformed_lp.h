#pragma once

// The LP relaxation shifted to its bounds at a point, translated from HiGHS
// 1.16.1's highs/mip/HighsTransformedLp.{h,cpp} (#755). HiGHS's licence is in
// src/presolve/presolve_clique_table.h.
//
// Deviations from HiGHS. The first two keep every step a relaxation; no other
// is a matter of a cut's validity:
// - A negligible coefficient is relaxed against a bound, where HiGHS drops it.
// - A variable bound is clamped to the column's bounds (and, on an integer
//   column, rounded) when it is read, so its slack is within [0, ub - lb] and
//   integral on an integer column. HiGHS cleans its stored bounds instead.
// - Ties between variable bounds are not broken by the node queue's counts,
//   which are all zero at the root.
// - Sums are in long double where HiGHS uses its double-double HighsCDouble.
// - An integer column measured from a simple bound takes the closer simple
//   bound, and its value is the distance from it. HiGHS uses the distances
//   from the variable bounds for both where those are closer by, so a base
//   inequality's violation at the point is off, and the bound chosen may be
//   infinite (#810).

#include "mipx/core.h"
#include "mipx/lp_problem.h"
#include "tableau_cut.h"

#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

namespace mipx {

class DualSimplexSolver;
class VariableBoundStore;

/// Columns j < numCols() are the structural ones; numCols() + i is the slack
/// s_i = a_i x of LP row i. transform() rewrites an inequality over them in
/// nonnegative columns measured from a bound, and untransform() rewrites a
/// cut over those back to structural columns. A transformed column keeps the
/// bound it was last measured from, so one object serves one point.
class TransformedLp {
public:
    /// @param provenance  which LP rows hold in the whole tree; the others are
    ///                    not usable().
    /// @param vb_store    variable bounds to substitute, or null.
    TransformedLp(const DualSimplexSolver& lp, const LpProblem& problem,
                  std::span<const Real> primals, const VariableBoundStore* vb_store,
                  const tableau_detail::RowProvenance& provenance);

    struct Row {
        std::span<const Index> indices;
        std::span<const Real> values;
    };

    [[nodiscard]] Index numCols() const { return num_cols_; }
    [[nodiscard]] Index numRows() const { return num_rows_; }
    [[nodiscard]] Row row(Index i) const;
    /// A cut may use row i: it holds globally and has no semicontinuous or
    /// semi-integer column, whose bounds do not contain 0.
    [[nodiscard]] bool usable(Index i) const { return usable_[i] != 0; }
    [[nodiscard]] Real rowActivity(Index i) const { return activity_[i]; }
    /// Whether row i's own side is finite; if not, the slack's bound there is
    /// the row's activity bound.
    [[nodiscard]] bool hasLowerSide(Index i) const { return has_lower_side_[i] != 0; }
    [[nodiscard]] bool hasUpperSide(Index i) const { return has_upper_side_[i] != 0; }
    /// Column (or slack) j takes integer values only. Its bounds are integers.
    [[nodiscard]] bool isIntegral(Index j) const { return integral_[j] != 0; }
    /// Distance of j from its closest bound at the point, variable bounds
    /// included, zeroed at or below the feasibility tolerance.
    [[nodiscard]] Real boundDistance(Index j) const { return bound_dist_[j]; }

    // Global bounds and integrality, over columns and slacks. A row's
    // infinite side is replaced by its activity bound.
    [[nodiscard]] std::span<const Real> lower() const { return lower_; }
    [[nodiscard]] std::span<const Real> upper() const { return upper_; }
    [[nodiscard]] std::span<const char> integral() const { return integral_; }

    struct RowWeight {
        Index row = -1;
        Real weight = 0.0;
    };

    /// The base inequality sum_i w_i (a_i x - s_i) <= 0, or with `negate` its
    /// negation: HighsLpAggregator. Every row must be usable().
    void aggregate(std::span<const RowWeight> weights, bool negate, std::vector<Index>& inds,
                   std::vector<Real>& vals, Real& rhs);

    /// Rewrite sum vals * z[inds] <= rhs over nonnegative columns with upper
    /// bounds `upper` and values `solval` at the point. Continuous columns
    /// whose coefficient allows it are relaxed away. With `ints_positive`,
    /// integers are complemented to get positive coefficients, and it reports
    /// whether all did; otherwise to the closer bound. `prefer_vbds` prefers
    /// variable bounds over simple ones. False when a column is free or
    /// nothing is left. With `keep_bounds` (HiGHS's enforceSameBds), a column
    /// kept by an earlier call since resetBounds() is measured from the same
    /// bound again, so that the inequalities share their columns and one
    /// untransform() serves a cut from several of them.
    bool transform(std::vector<Index>& inds, std::vector<Real>& vals, Real& rhs,
                   std::vector<Real>& upper, std::vector<Real>& solval, bool& ints_positive,
                   bool prefer_vbds, bool keep_bounds = false);

    /// Forget the bounds the columns were measured from, before a series of
    /// transform() calls with `keep_bounds`: HiGHS's initMultiRowTransform.
    void resetBounds();

    /// Rewrite the cut sum vals * z'[inds] <= rhs over columns transform()
    /// made to structural columns. False when a small coefficient cannot be
    /// relaxed away.
    bool untransform(std::vector<Index>& inds, std::vector<Real>& vals, Real& rhs);

    /// Ticks (work_units.h) spent in aggregate().
    [[nodiscard]] std::uint64_t work() const { return work_; }

private:
    enum class BoundType : std::uint8_t { Unused, SimpleLb, SimpleUb, VariableLb, VariableUb };

    /// coef * x[col] + constant, col = -1 for none.
    struct VariableBound {
        Index col = -1;
        Real coef = 0.0;
        Real constant = 0.0;
    };

    /// A sparse vector under construction. A cancelled entry stays listed.
    struct SparseSum {
        std::vector<long double> values;
        std::vector<std::uint8_t> listed;
        std::vector<Index> nonzeros;

        void add(Index j, long double v) {
            if (listed[j] == 0) {
                listed[j] = 1;
                nonzeros.push_back(j);
            }
            values[j] += v;
        }
        void clear() {
            for (Index j : nonzeros) {
                values[j] = 0.0;
                listed[j] = 0;
            }
            nonzeros.clear();
        }
    };

    void loadRows(const DualSimplexSolver& lp, const LpProblem& problem,
                  std::span<const Real> primals, const tableau_detail::RowProvenance& provenance);
    void setBoundDistances(const VariableBoundStore* vb_store, std::span<const Real> primals,
                           std::span<const Real> reduced_costs);
    /// HighsImplications::getBestVub / getBestVlb. `best` is the column's
    /// simple bound on entry and the returned bound's value on exit.
    VariableBound bestVub(const VariableBoundStore& store, Index j, std::span<const Real> primals,
                          std::span<const Real> reduced_costs, Real& best) const;
    VariableBound bestVlb(const VariableBoundStore& store, Index j, std::span<const Real> primals,
                          std::span<const Real> reduced_costs, Real& best) const;
    /// A binary column that is not fixed.
    [[nodiscard]] bool isFreeBinary(Index j) const;
    /// transform() leaves an integer column's variable bounds alone.
    [[nodiscard]] bool usesSimpleBound(Index j) const;
    [[nodiscard]] BoundType chooseIntegerBound(Index j, Real val) const;
    [[nodiscard]] BoundType chooseContinuousBound(Index j, Real val, bool prefer_vbds) const;
    void setBoundType(Index col, BoundType type);
    /// Move sum_'s entries to (inds, vals), relaxing those of magnitude at
    /// most `tolerance` against their bounds. Where that needs an infinite
    /// bound, the entry is kept, or, with `must_relax`, the result is false.
    bool collectSum(std::vector<Index>& inds, std::vector<Real>& vals, long double& rhs,
                    Real tolerance, bool must_relax);

    Index num_cols_ = 0;
    Index num_rows_ = 0;
    std::vector<std::size_t> row_start_;
    std::vector<Index> row_indices_;
    std::vector<Real> row_values_;
    std::vector<std::uint8_t> usable_;
    std::vector<Real> activity_;
    std::vector<std::uint8_t> has_lower_side_;
    std::vector<std::uint8_t> has_upper_side_;

    // Over columns and slacks.
    std::vector<Real> lower_;
    std::vector<Real> upper_;
    std::vector<char> integral_;
    std::vector<Real> simple_lb_dist_;
    std::vector<Real> simple_ub_dist_;
    std::vector<Real> lb_dist_;
    std::vector<Real> ub_dist_;
    std::vector<Real> bound_dist_;
    std::vector<VariableBound> best_vlb_;
    std::vector<VariableBound> best_vub_;
    std::vector<BoundType> bound_types_;
    std::vector<Index> typed_cols_;  // those whose bound type is not Unused
    SparseSum sum_;
    std::uint64_t work_ = 0;
};

}  // namespace mipx
