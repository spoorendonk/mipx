#pragma once

#include "mipx/deadline.h"
#include "mipx/heuristics.h"

#include <cstdint>
#include <limits>
#include <optional>

namespace mipx::heuristic_detail {

struct SetLocalSearchResult {
    std::optional<HeuristicSolution> solution;
    std::uint64_t work = 0;
    std::int64_t descents = 0;  ///< Descents to a local optimum, one for each set of weights.
    bool timed_out = false;     ///< The deadline ended the search, not its work.
};

/// Whether the search below takes the model: every column is 0/1, and at least half of
/// the rows are set covering or partitioning rows, those of two columns included. The
/// model's last `added_rows` rows, the solver's symmetry rows, are not counted.
[[nodiscard]] bool setLocalSearchApplies(const LpProblem& problem, Index added_rows = 0);

/// A local search for set covering and partitioning models, without their LP: Umetani,
/// "Exploiting variable associations to configure efficient local search algorithms in
/// large-scale binary integer programs", EJOR 263 (2017) 72-81. It starts from 0, flips
/// one column, swaps a column at 1 for a neighbour at 0, or makes two such swaps, and
/// weighs the rows' violations anew at each local optimum.
///
/// The model is a minimization, as MipSolver holds it, and one that the search takes. It
/// ends at the deadline or after `max_work` nonzeros visited. The point returned is the
/// best one found below `cutoff`, and holds the rows within 1e-6 on row sums computed
/// afresh. It draws no random numbers.
SetLocalSearchResult runSetLocalSearch(const LpProblem& problem, Deadline deadline,
                                       std::uint64_t max_work,
                                       Real cutoff = std::numeric_limits<Real>::infinity());

}  // namespace mipx::heuristic_detail
