#pragma once

#include "mipx/cut_pool.h"
#include "mipx/dual_simplex.h"

#include <cstdint>
#include <map>
#include <memory>
#include <span>
#include <vector>

namespace mipx {

/// Drop these ascending rows from a problem in one pass.
void dropRows(LpProblem& problem, std::span<const Index> rows);

/// The cuts that are rows of the root LP, in row order after the model's own
/// rows, and the ones taken out again (#766). Follows HiGHS 1.16.1's
/// HighsLpRelaxation::performAging() and removeObsoleteRows().
class RootCutRows {
public:
    explicit RootCutRows(Index model_rows) : model_rows_(model_rows) {}

    /// These pooled cuts are now the last rows of the LP.
    void append(const CutPool& pool, std::span<const Index> indices);

    /// After a cut round's re-solve: a row ages while its logical is basic
    /// and is new again once it has a dual. Every fifth round, take the rows
    /// older than ten rounds out of the LP and give their cuts back to the pool.
    LpResult ageRows(DualSimplexSolver& lp, LpProblem* certificate, CutPool& pool,
                     double seconds_left);

    /// After the last round: take every cut whose logical is basic out of the LP.
    LpResult removeSlack(DualSimplexSolver& lp, LpProblem* certificate, double seconds_left);

    /// The LP is back to the model's own rows, and the cuts are not to be used.
    void clear();

    [[nodiscard]] Index size() const { return static_cast<Index>(rows_.size()); }
    /// Rows taken out so far.
    [[nodiscard]] Int numRemoved() const { return num_removed_; }
    /// The removed cuts that are not a row of the LP now.
    [[nodiscard]] std::vector<Cut> removedCuts() const;

private:
    struct Row {
        std::uint64_t id;
        Cut cut;
        Int age = 0;
    };

    /// Take these rows (positions in rows_, ascending) out of the LP and of
    /// its certificate mirror, and re-solve from what is left of the basis.
    /// Nothing changes if that does not end Optimal.
    LpResult remove(DualSimplexSolver& lp, LpProblem* certificate, std::span<const Index> positions,
                    CutPool* pool, double seconds_left);

    Index model_rows_;
    Int rounds_ = 0;
    Int num_removed_ = 0;
    std::vector<Row> rows_;
    std::map<std::uint64_t, Cut> removed_;
};

/// The removed root cuts, separated again in the tree when an LP point
/// violates them (#766), and the cuts made at tree nodes (#946). Follows HiGHS
/// 1.16.1's HighsCutPool::separate(), without its soft limit on the pool's size.
class SlackCutPool {
public:
    SlackCutPool() = default;
    explicit SlackCutPool(std::vector<Cut> cuts);

    /// The violated cuts to add to the LP, which leave the pool. A cut not
    /// violated ages, and is dropped at 30. `lower` and `upper` are the column
    /// bounds of the LP that `primals` solves.
    [[nodiscard]] std::vector<std::shared_ptr<const Cut>> separate(std::span<const Real> primals,
                                                                   std::span<const Real> lower,
                                                                   std::span<const Real> upper);

    /// Pool a cut made at a tree node, which must hold in the whole tree. Of it
    /// and a parallel cut on the same columns only the tighter one stays.
    /// Returns whether the pool changed. In place of a removed root cut it counts
    /// as one.
    bool addNodeCut(const Cut& cut);
    /// Of the cuts the last separate() returned, the ones made at tree nodes
    /// that were no rows before.
    [[nodiscard]] Int numNodeCutsTaken() const { return num_node_cuts_taken_; }
    /// Of the cuts the last separate() returned, the ones from takeBack().
    [[nodiscard]] Int numTakenAgain() const { return num_taken_again_; }

    /// Pool a cut that a tree node's LP no longer holds (#952).
    void takeBack(std::shared_ptr<const Cut> cut);
    /// Drop the cuts made at tree nodes that were no rows yet.
    void dropNodeCuts();
    /// Take this very cut out of the pool, if it is there.
    void remove(const Cut* cut);

    [[nodiscard]] bool empty() const { return cuts_.empty(); }
    [[nodiscard]] Index size() const { return static_cast<Index>(cuts_.size()); }

private:
    enum class Origin : std::uint8_t { Root, Node, TreeRow };
    struct Entry {
        std::shared_ptr<const Cut> cut;
        Int age = 1;
        Origin origin = Origin::Root;
    };

    std::vector<Entry> cuts_;
    Int num_node_cuts_taken_ = 0;
    Int num_taken_again_ = 0;
    Real best_score_ = 0.0;
    Real min_score_factor_ = 0.9;
};

}  // namespace mipx
