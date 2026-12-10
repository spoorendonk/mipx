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

#include <vector>

namespace mipx {

class Deadline;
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
    /// Rows whose assignments were enumerated in full.
    Index rows_enumerated = 0;
    /// Assignments propagated, feasible or not.
    Index assignments = 0;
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
/// - the implication counts come from cliques read off the rows (each side
///   of a pure binary row, negative coefficients complemented, gives the
///   literals of its largest coefficients whose every pair exceeds the side),
///   where HiGHS reads its clique table, which also merges cliques and holds
///   those that probing found; HiGHS divides the score by one more than the
///   column's probes so far, mipx has none to count;
/// - the tie-break is a hash of the row index, not HiGHS's random stream;
/// - HiGHS also adds a clique when no feasible assignment has two columns
///   at 1 (or two at 0), and substitutes a column out when two columns take
///   equal or complementary values in every feasible assignment; mipx's
///   presolve has no clique table and no such substitution, so neither is
///   done, and a row counts as productive only if it tightens a bound;
/// - each tightening is propagated through the problem at once, where
///   HiGHS's next row propagates it under each of its assignments.
RowEnumeration enumerateRowSolutions(const LpProblem& problem, const Deadline& deadline);

}  // namespace mipx
