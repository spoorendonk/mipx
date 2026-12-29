#pragma once

#include "mipx/core.h"
#include "mipx/lp_problem.h"
#include "mipx/sparse_matrix.h"

#include <cstdint>
#include <span>
#include <vector>

namespace mipx {

/// A literal represents a binary variable at a specific value (0 or 1).
/// For binary variable j: literal 2*j represents x_j = 1, literal 2*j+1
/// represents x_j = 0 (i.e., complement).
struct Literal {
    Index var;
    bool complemented;  // true means (1 - x_j), false means x_j.

    [[nodiscard]] Index id() const { return 2 * var + (complemented ? 1 : 0); }
    [[nodiscard]] Literal complement() const { return {var, !complemented}; }
    [[nodiscard]] static Literal fromId(Index id) { return {id / 2, id % 2 != 0}; }
    bool operator==(const Literal&) const = default;
};

/// A clique is a set of literals that are mutually conflicting.
/// At most one of the literals in a clique can be 1 simultaneously.
struct Clique {
    std::vector<Literal> literals;
    bool is_equality = false;  // If true, exactly one literal must be 1.
    bool from_sos1 = false;    // If true, originated from an SOS1 constraint.
};

/// Conflict graph for binary variables.
///
/// Two literals conflict if they cannot both be 1 simultaneously.
/// Equivalently, a conflict between x_i and x_j means x_i + x_j <= 1.
/// The graph also handles complemented literals: a conflict between x_i
/// and (1 - x_j) means x_i + (1 - x_j) <= 1, i.e., x_i <= x_j.
///
/// The edges are implicit: the graph keeps the rows that hold conflicts, each
/// as sum(a_p y_p) <= rhs over literals y_p, and two literals conflict when a
/// row holds both and their coefficients sum to more than its right-hand side.
/// So its memory is that of the rows' nonzeros, not of the pairs.
class ConflictGraph {
public:
    /// A row that holds a literal, and the literal's coefficient there.
    struct Incidence {
        Index row;
        Real coeff;
    };

    /// Up to this many binaries a model's own rows are read without a limit,
    /// here and in CliqueTable, so that numEdges() and the table are exact.
    static constexpr Index kUnlimitedBinaries = 2000;

    ConflictGraph() = default;

    /// Build the conflict graph from the constraint matrix.
    /// Detects conflicts from:
    ///  - Set-packing/partitioning rows (all binary, all coeffs ~1, rhs ~1)
    ///  - Knapsack analysis (pairs of binaries whose coefficients exceed rhs)
    /// over the 0/1 columns of @p problem (isBinaryColumn: typed Binary, or
    /// Integer over [0, 1] by @p problem's bounds).
    void build(const LpProblem& problem);

    /// Add a conflict edge between two literals.
    void addConflict(Literal a, Literal b);

    /// Add the conflicts of cliques known from elsewhere, each as one row.
    /// Those with a column the graph does not track are left out.
    void addCliques(std::span<const Clique> cliques);

    /// Number of binary variables tracked.
    [[nodiscard]] Index numBinaries() const { return num_binaries_; }

    /// Number of conflict edges (undirected). On a graph whose rows hold too
    /// many pairs to look for repeated ones, an edge counts once per row.
    [[nodiscard]] Index numEdges() const { return num_edges_; }

    /// Row entries stored, and read so far to count the edges.
    [[nodiscard]] std::int64_t numReads() const { return reads_; }

    /// Return all literals conflicting with the given literal, each once, in
    /// the order of the rows and of the literals in a row.
    [[nodiscard]] std::vector<Literal> neighbors(Literal lit) const;

    /// Append the ids of the literals conflicting with @p lit to @p out, in
    /// the order of neighbors(), leaving out those with mark[id] == stamp and
    /// stamping the others. @p mark has numLiterals() entries. Returns the
    /// number of row entries read.
    std::int64_t collectNeighbors(Literal lit, std::vector<std::uint32_t>& mark,
                                  std::uint32_t stamp, std::vector<Index>& out) const;

    /// Check if two literals conflict.
    [[nodiscard]] bool conflicts(Literal a, Literal b) const;

    /// The rows holding a literal, by ascending index.
    [[nodiscard]] std::span<const Incidence> rowsOf(Literal lit) const;

    /// Number of rows that hold conflicts.
    [[nodiscard]] Index numRows() const { return static_cast<Index>(rows_.size()); }

    /// True when two literals with these coefficients in @p row conflict.
    [[nodiscard]] bool conflictInRow(Index row, Real a, Real b) const {
        return exceeds(a, b, rows_[static_cast<std::size_t>(row)].rhs);
    }

    /// Number of literal ids. Literal ids are formed from the ORIGINAL
    /// column index (Literal::id() == 2*var + complemented), not from the
    /// compacted binary index, so arrays over them must span every column.
    [[nodiscard]] Index numLiterals() const { return 2 * num_cols_; }

    /// Mapping from original variable index to internal binary index.
    /// Returns -1 if the variable is not binary.
    [[nodiscard]] Index toBinaryIndex(Index col) const;

    /// True when the graph tracks column @p col as binary.
    [[nodiscard]] bool isBinary(Index col) const { return toBinaryIndex(col) >= 0; }

    /// Mapping from internal binary index to original variable index.
    [[nodiscard]] Index toOriginalIndex(Index bin_idx) const;

    /// Find connected components. Returns component id per binary variable.
    [[nodiscard]] std::vector<Index> connectedComponents(Index& num_components) const;

    /// Fix a variable during tree search, updating adjacency info.
    /// This does not structurally remove nodes; it marks them as fixed.
    void fixVariable(Index col, Real value);

    /// Unfix a variable (backtrack).
    void unfixVariable(Index col);

    /// Check if a variable is fixed.
    [[nodiscard]] bool isFixed(Index col) const;

    /// Get fixed value. Undefined if not fixed.
    [[nodiscard]] Real fixedValue(Index col) const;

private:
    struct Row {
        std::size_t start = 0;
        std::size_t end = 0;
        Real rhs = 0.0;
        bool clique = false;  // Every pair of the row conflicts.
    };
    struct Entry {
        Index id;  // Literal id.
        Real coeff;
    };

    /// The proof that two terms cannot both be 1: their sum, rounded down,
    /// is above the right-hand side.
    static bool exceeds(Real a, Real b, Real rhs);

    /// Append a row, leaving out the entries that conflict with no other.
    void addRow(std::vector<Entry>& entries, Real rhs);

    void countEdges(bool limited);

    /// Number of binary variables.
    Index num_binaries_ = 0;

    /// Number of columns in the problem the graph was built from.
    Index num_cols_ = 0;

    std::vector<Row> rows_;
    std::vector<Entry> entries_;

    /// Per literal id: the rows holding it.
    std::vector<std::vector<Incidence>> literal_rows_;

    /// Mapping: original col -> binary index (-1 if not binary).
    std::vector<Index> col_to_bin_;

    /// Mapping: binary index -> original col.
    std::vector<Index> bin_to_col_;

    /// Fixed status.
    std::vector<bool> fixed_;
    std::vector<Real> fixed_value_;

    Index num_edges_ = 0;
    std::int64_t reads_ = 0;
};

}  // namespace mipx
