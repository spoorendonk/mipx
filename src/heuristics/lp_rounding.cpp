#include "common.h"
#include "mipx/dual_simplex.h"
#include "mipx/heuristics.h"
#include "rounded_point.h"

#include <cmath>
#include <cstdint>
#include <utility>

namespace mipx {

using namespace heuristic_detail;

namespace {

/// splitmix64's next value in [0.1, 0.9), HiGHS's range for the threshold.
Real nextThreshold(uint64_t& state) {
    state += 0x9e3779b97f4a7c15ULL;
    uint64_t z = state;
    z = (z ^ (z >> 30U)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27U)) * 0x94d049bb133111ebULL;
    z ^= z >> 31U;
    return 0.1 + 0.8 * static_cast<Real>(z >> 11U) * 0x1.0p-53;
}

}  // namespace

std::optional<HeuristicSolution> LpRoundingHeuristic::run(const LpProblem& problem,
                                                          DualSimplexSolver& lp,
                                                          std::span<const Real> primals,
                                                          Real incumbent) {
    const RowLocks locks = countRowLocks(problem);
    uint64_t state = seed_;
    auto result = completeRoundedPoint(
        problem, lp, integerColumnsByLocks(problem, locks),
        [&](Index j) {
            if (locks.up[j] == 0) {
                return std::ceil(primals[j] - kFeasTol);
            }
            if (locks.down[j] == 0) {
                return std::floor(primals[j] + kFeasTol);
            }
            return std::floor(primals[j] + nextThreshold(state));
        },
        incumbent,
        {.lp_iterations = subproblem_iter_limit_, .propagation_rounds = propagation_rounds_});
    last_executed_solve_ = result.executed_solve;
    last_lp_iterations_ = result.lp_iterations;
    last_row_visits_ = result.row_visits;
    last_work_units_ = result.work_units;
    return std::move(result.solution);
}

}  // namespace mipx
