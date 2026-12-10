// Translated from HiGHS 1.16: highs/presolve/HPresolveEnumeration.cpp
// (HPresolve::enumerateSolutions). HiGHS's licence:
//
// MIT License
//
// Copyright (c) 2026 HiGHS
//
// Permission is hereby granted, free of charge, to any person obtaining a copy
// of this software and associated documentation files (the "Software"), to deal
// in the Software without restriction, including without limitation the rights
// to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
// copies of the Software, and to permit persons to whom the Software is
// furnished to do so, subject to the following conditions:
//
// The above copyright notice and this permission notice shall be included in all
// copies or substantial portions of the Software.
//
// THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
// IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
// FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
// AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
// LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
// OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
// SOFTWARE.

#pragma once

#include "mipx/core.h"

#include <cstdint>
#include <limits>
#include <vector>

namespace mipx {

class Deadline;
class PresolveCliqueTable;
struct LpProblem;

/// What enumerateRowSolutions found.
struct RowEnumeration {
    /// Column bounds valid for every feasible point of the problem: the
    /// input bounds, tightened by the enumeration and by propagating its
    /// tightenings. Sized to the problem's columns.
    std::vector<Real> lower;
    std::vector<Real> upper;
    /// Some row has no assignment that propagation leaves feasible, or the
    /// propagation of the input bounds or of a tightening failed: the
    /// problem is infeasible. The bounds are then meaningless.
    bool infeasible = false;
    /// The deadline passed. The bounds hold what the rows enumerated in
    /// full had found; a row cut short contributes nothing.
    bool stopped_at_deadline = false;
    /// The row visit limit was reached; as at the deadline.
    bool stopped_at_work_limit = false;
    /// Row visits of the call's propagation (DomainPropagator's unit); left
    /// at 0 when the call proves the problem infeasible.
    std::uint64_t row_visits = 0;
    /// Rows whose assignments were enumerated in full.
    Index rows_enumerated = 0;
    /// Assignments propagated, feasible or not.
    Index assignments = 0;
    /// Cliques handed to the clique table (HiGHS's numCliquesFound).
    Index cliques_found = 0;
    /// x_substcol = x_replace (or 1 - x_replace when complement): the clique
    /// table's substitutions whose columns the bounds leave unfixed, in the
    /// order to apply them. Empty without a table.
    struct Substitution {
        Index substcol = -1;
        Index replace = -1;
        bool complement = false;
    };
    std::vector<Substitution> substitutions;
    /// With clique merging (#741): the set packing rows a merged clique
    /// dominates or a recorded substitution makes redundant (HiGHS's
    /// getDeletedRows; the latter only once the substitutions of the table
    /// are all applied), and the literals lifted into
    /// rows (getCliqueExtensions), x_col, or 1 - x_col when complement.
    /// Empty without merging.
    std::vector<Index> deleted_rows;
    struct Lifted {
        Index row = -1;
        Index col = -1;
        bool complement = false;
    };
    std::vector<Lifted> lifted;
};

/// Which of the problem's rows enumerateRowSolutions reads into its clique
/// table: HiGHS's extractCliques of prepareProbing and finaliseProbing (#734).
enum class CliqueExtraction {
    kNone,
    /// HiGHS's first call: every row, before the enumeration (and before
    /// the rows are scored).
    kAllRows,
    /// HiGHS's later calls: only the set packing and partitioning rows,
    /// after the enumeration.
    kSetPacking,
};

/// HiGHS's enumeration presolve (#715). Candidate rows have only binary
/// columns among their unfixed ones (an integer column at [0, 1]), between
/// one and eight of them. They are ranked by the mean over their columns of
/// a probing score (product of the column's implications when fixed up and
/// when fixed down, capped at 5000; their sum, capped at 100, breaks ties,
/// then a hash of the row), and a row that shares more than half of the
/// shorter row's columns with a better one is dropped; at most 400 rows are
/// kept. Every 0/1 assignment of a kept row's unfixed columns is propagated
/// through the whole problem; over the assignments propagation leaves
/// feasible, each column's least lower bound and greatest upper bound are
/// valid bounds of the problem, and replace its own where tighter. The pass
/// stops at the seventh consecutive row that tightens nothing (HiGHS's
/// numFails > maxNumFails, with maxNumFails = 6).
///
/// Deviations from HiGHS, none a correctness matter:
/// - without a clique table the implication counts come from cliques read
///   off the rows (each side of a pure binary row, negative coefficients
///   complemented, gives the literals of its largest coefficients whose
///   every pair exceeds the side); with one they are the table's, as HiGHS's,
///   but HiGHS's table also holds the cliques its probing and clique merging
///   found; HiGHS divides the score by one more than the column's probes so
///   far, mipx has none to count;
/// - the tie-break is a hash of the row index, not HiGHS's random stream;
/// - each tightening is propagated through the problem at once, where
///   HiGHS's next row propagates it under each of its assignments.
///
/// With a clique table (#733), as HiGHS: each assignment propagates through
/// the rows and the table's implications; a row whose feasible assignments
/// have at most one column at 1 (or at 0) adds the clique of all its
/// columns (an equation when the count never varies), and two columns equal
/// or complementary in every feasible assignment add a size-two equation
/// clique, which records a substitution once its complement is in the table
/// too; a row is productive when it changes a bound, the number of cliques
/// or the number of substitutions (HiGHS's numFails test). `extraction`
/// reads the rows' cliques into the table (see CliqueExtraction): all rows
/// after the input bounds are propagated, the set packing rows after HiGHS's
/// cleanupFixed at the end. The call ends with HiGHS's cleanupFixed, its
/// runCliqueMerging when `merge_cliques` (#741: the deleted rows and lifted
/// entries are returned and cleared from the table), and
/// fixSubstitutedCols, returns the substitutions of unfixed columns and
/// clears them from the table. The table's columns must be those of
/// `problem`. Without a table the pass is the bound part alone.
///
/// The enumeration stops between assignments once its propagation has made
/// `max_row_visits` row visits, or at the deadline (#736). The propagation
/// before and after it, which neither stops, visits a row only when a bound
/// change has queued it, as HiGHS's propagate does.
RowEnumeration enumerateRowSolutions(
    const LpProblem& problem, const Deadline& deadline, PresolveCliqueTable* table = nullptr,
    CliqueExtraction extraction = CliqueExtraction::kNone, bool merge_cliques = false,
    std::uint64_t max_row_visits = std::numeric_limits<std::uint64_t>::max());

}  // namespace mipx
