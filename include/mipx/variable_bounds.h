#pragma once

#include "mipx/core.h"
#include "mipx/deadline.h"

#include <cstdint>
#include <span>
#include <vector>

namespace mipx {

struct LpProblem;

/// A variable upper bound (VUB): x_j <= a * y_k + b, where y_k is binary.
/// When y_k = 0: x_j <= b.  When y_k = 1: x_j <= a + b.
struct VariableUpperBound {
    Index binary_var = -1;  // y_k
    Real coeff = 0.0;       // a
    Real constant = 0.0;    // b
    Index source_row = -1;  // Constraint that produced this VUB (-1 if from probing).
};

/// A variable lower bound (VLB): x_j >= a * y_k + b, where y_k is binary.
/// When y_k = 0: x_j >= b.  When y_k = 1: x_j >= a + b.
struct VariableLowerBound {
    Index binary_var = -1;  // y_k
    Real coeff = 0.0;       // a
    Real constant = 0.0;    // b
    Index source_row = -1;  // Constraint that produced this VLB (-1 if from probing).
};

/// Storage for variable-bound constraints indexed per variable.
///
/// For each continuous or general-integer variable, stores the best known
/// VUBs and VLBs involving binary variables. These are used for:
/// - Implied-bound cut generation (tighter coefficients)
/// - LP strengthening (substituting VUBs/VLBs into constraints)
/// - Coefficient strengthening
class VariableBoundStore {
public:
    VariableBoundStore() = default;

    /// Initialize for a problem with num_cols variables.
    void init(Index num_cols);

    /// Clear all stored bounds.
    void clear();

    /// Add a VUB for variable `var`: var <= coeff * binary_var + constant.
    void addVUB(Index var, Index binary_var, Real coeff, Real constant, Index source_row = -1);

    /// Add a VLB for variable `var`: var >= coeff * binary_var + constant.
    void addVLB(Index var, Index binary_var, Real coeff, Real constant, Index source_row = -1);

    /// Add the variable bounds that single rows of `problem` give under its
    /// column bounds (#910), as HiGHS's HighsCliqueTable::extractCliques and
    /// HighsImplications::addVUB / addVLB: for each binary and each unfixed
    /// other column of a row, the bound the row's other columns leave the
    /// column when the binary takes its costly value. Of the bounds of one
    /// column by one binary the one with the tighter extreme value stays.
    /// Stops at the deadline, or after 5000000 + 10 * num_cols bounds. The
    /// store must have the problem's columns (init). Returns the work in
    /// ticks: row entries and pairs visited.
    ///
    /// Deviations from HiGHS: a column's range is cut to the one the row
    /// itself implies, where HiGHS's propagated domain already has it; rows
    /// with a semicontinuous column are left out; a coefficient below 1e-9
    /// still counts in the row's activity; a pair that several rows bound
    /// counts towards the limit each time, not once, so that the limit holds
    /// the work too; HiGHS's rounding of a fractional constant on an integer
    /// column (strengthenVarBound) is left out, as integer column bounds
    /// leave none.
    std::uint64_t addFromRows(const LpProblem& problem, const Deadline& deadline = {});

    /// Get all VUBs for a variable.
    [[nodiscard]] const std::vector<VariableUpperBound>& vubs(Index var) const;

    /// Get all VLBs for a variable.
    [[nodiscard]] const std::vector<VariableLowerBound>& vlbs(Index var) const;

    /// Check if a variable has any VUBs.
    [[nodiscard]] bool hasVUB(Index var) const;

    /// Check if a variable has any VLBs.
    [[nodiscard]] bool hasVLB(Index var) const;

    /// Total number of VUBs stored.
    [[nodiscard]] Int numVUBs() const { return num_vubs_; }

    /// Total number of VLBs stored.
    [[nodiscard]] Int numVLBs() const { return num_vlbs_; }

private:
    Index num_cols_ = 0;
    std::vector<std::vector<VariableUpperBound>> vubs_;
    std::vector<std::vector<VariableLowerBound>> vlbs_;
    Int num_vubs_ = 0;
    Int num_vlbs_ = 0;

    static const std::vector<VariableUpperBound> kEmptyVUB;
    static const std::vector<VariableLowerBound> kEmptyVLB;
};

}  // namespace mipx
