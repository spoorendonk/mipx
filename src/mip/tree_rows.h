#pragma once

#include "mipx/bnb_node.h"
#include "mipx/dual_simplex.h"
#include "mipx/lp_problem.h"

#include <cstddef>
#include <memory>
#include <span>
#include <vector>

namespace mipx {

class SlackCutPool;

/// The global cuts that the serial tree has in its LP, the last rows there, and
/// their removal once they go unused (#952). An open node keeps the cuts that
/// its basis needs, so a removal leaves every stored basis usable: install()
/// adds the missing ones again, and every other cut gets a basic logical.
class TreeRows {
public:
    /// A row may leave once it was unused in this many node LPs in a row, as in
    /// HiGHS (its mip_lp_age_limit).
    static constexpr Int kAgeLimit = 10;

    /// The LP's first `first_row` rows stay.
    explicit TreeRows(Index first_row) : first_row_(first_row) {}

    /// These cuts are now the last rows of the LP.
    void append(std::span<const std::shared_ptr<const Cut>> cuts);

    /// After a node LP, with its cut rounds, that ended optimal: a row ages
    /// while its logical is basic and is new again once it is not.
    void age(const DualSimplexSolver& lp);

    /// Keep the LP's basis in `node`, for its children.
    void store(const DualSimplexSolver& lp, BnbNode& node) const;

    struct Installed {
        Int removed = 0;
        /// The cuts of `node` that were no rows any more. They are the last now.
        std::vector<std::shared_ptr<const Cut>> added;
    };
    /// Start the LP from the basis that store() kept in `node`. Rows unused for
    /// too long that it does not need leave the LP and its mirror `certificate`
    /// (may be null) for the pool.
    Installed install(DualSimplexSolver& lp, const BnbNode& node, SlackCutPool& pool,
                      LpProblem* certificate);

    [[nodiscard]] Index size() const { return static_cast<Index>(rows_.size()); }

private:
    struct Row {
        std::shared_ptr<const Cut> cut;
        Int age = 0;
    };

    // A cut that the node's basis needs, install()'s.
    struct Needed {
        const Cut* cut;
        std::size_t place;  // in the node's list
        BasisStatus status;
        bool is_row;
    };
    /// The entry of `cut` in needed_, or null.
    [[nodiscard]] Needed* findNeeded(const Cut* cut);

    Index first_row_;
    std::vector<Row> rows_;
    // install()'s scratch, whose memory stays from node to node: the needed
    // cuts, each once, by address for the search alone, and the basis.
    std::vector<Needed> needed_;
    std::vector<BasisStatus> basis_;
};

}  // namespace mipx
