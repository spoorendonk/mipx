#pragma once

#include "mipx/cut_pool.h"
#include "mipx/deadline.h"
#include "mipx/lp_problem.h"
#include "mipx/separators.h"
#include "mipx/variable_bounds.h"

#include <cstdint>
#include <span>
#include <vector>

namespace mipx {

class DualSimplexSolver;

/// New cuts at the nodes of the serial tree that hold in the whole tree (#946),
/// as HiGHS 1.16.1's HighsSeparation derives them: from the global column
/// bounds and from rows that hold everywhere, whatever the node's own bounds.
/// The node gives only the LP point, its duals and its basis, which steer the
/// choice. Path cuts, and tableau cuts if asked for (#953).
class NodeCutSeparator {
public:
    /// `model` must have the column bounds from before any fixing that depends
    /// on the incumbent. `bounds` holds the variable bounds known so far;
    /// `row_bounds` adds those of the model's rows, as the root cut loop does.
    /// `tableau` adds the tableau separator.
    NodeCutSeparator(const LpProblem& model, const VariableBoundStore& bounds, bool row_bounds,
                     const CutFamilyConfig& config, bool tableau, bool strengthen,
                     const Deadline& deadline);
    // separators_ points to bounds_.
    NodeCutSeparator(const NodeCutSeparator&) = delete;
    NodeCutSeparator& operator=(const NodeCutSeparator&) = delete;

    /// Cuts that the LP's point violates. Every row of `lp` must hold in the
    /// whole tree. Adds the work units spent to `work`.
    [[nodiscard]] std::vector<Cut> separate(DualSimplexSolver& lp, std::span<const Real> primals,
                                            double& work);

    /// Count cuts added to the LP. Their number is limited to the model's number
    /// of rows, also when some have left the LP since: without it, a long
    /// search makes many times as many cuts, and the nodes cost more (#952).
    void countRows(Int rows) { rows_ += rows; }
    [[nodiscard]] bool atRowLimit() const { return rows_ >= row_limit_; }

    /// Count the work of a node's first LP, which separate()'s is held against.
    void countLpWork(double work) { lp_work_ += work; }
    /// Count all of a node's LP iterations, the branching probes' included: the
    /// tableau separator's tries are held against them.
    void countLpIterations(Int iterations) { lp_iterations_ += iterations; }
    /// Whether separate() may spend more: a fixed amount and a share of the LPs'.
    [[nodiscard]] bool withinWorkBudget() const;
    [[nodiscard]] double separationWork() const { return work_; }
    [[nodiscard]] double lpWork() const { return lp_work_; }

    /// Work units of the constructor.
    [[nodiscard]] double setupWork() const { return setup_work_; }

private:
    LpProblem model_;
    VariableBoundStore bounds_;
    SeparatorManager separators_;
    double setup_work_ = 0.0;
    double work_ = 0.0;
    double lp_work_ = 0.0;
    std::int64_t lp_iterations_ = 0;
    Int rows_ = 0;
    Int row_limit_;
};

}  // namespace mipx
