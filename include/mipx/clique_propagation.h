#pragma once

#include "mipx/branch_decision.h"
#include "mipx/clique_table.h"

#include <cstdint>
#include <span>
#include <vector>

namespace mipx {

// Propagates a clique table from the columns a node has changed. When a literal
// becomes one, the other literals of its cliques become zero; when one becomes
// zero, an equality clique with a single free literal left sets that to one.
// The work is that of the cliques of the columns fixed, not of the table.
class CliquePropagation {
public:
    // Why a clique sets a literal: `one` is the literal of the clique that is
    // one, or -1 if all the others of an equality clique are zero. Literals are
    // positions in the clique.
    struct Fixing {
        Index clique;
        Index one;
        Index target;
        BranchDecision bound;  // The bound set.
        Real previous;         // The bound it replaced.
    };
    // Two literals of a clique that are one, or both -1 for an equality clique
    // whose literals are all zero.
    struct Conflict {
        Index clique = -1;
        Index one = -1;
        Index other = -1;
    };

    // Start a node, whose list of touched columns is empty.
    void reset(const CliqueTable& table, Index num_cols);

    // Propagate the columns appended to `touched` since the last call, and those
    // this appends in turn. Every column whose bounds have changed since reset()
    // must be in the list. Returns false on a conflict.
    bool propagate(const CliqueTable& table, std::span<Real> lower, std::span<Real> upper,
                   std::vector<Index>& touched);

    // What the last propagate() did.
    [[nodiscard]] std::span<const Fixing> fixings() const { return fixings_; }
    [[nodiscard]] const Conflict& conflict() const { return conflict_; }
    [[nodiscard]] std::int64_t literalsRead() const { return literals_read_; }

    // Append the bounds that a fixing or a conflict follows from.
    static void appendPremises(const CliqueTable& table, const Fixing& fixing,
                               std::vector<BranchDecision>& premises);
    static void appendPremises(const CliqueTable& table, const Conflict& conflict,
                               std::vector<BranchDecision>& premises);

private:
    // An equality clique's first two literals not seen to be zero, and where to
    // look for the next. Literals only become zero within a node, so all scans
    // of a clique at one node read each literal about once.
    struct Watch {
        std::uint32_t epoch = 0;
        Index first = -1;
        Index second = -1;
        Index next = 0;
        bool satisfied = false;
    };

    bool setOthersToZero(const CliqueTable& table, Index clique, Literal one, std::span<Real> lower,
                         std::span<Real> upper, std::vector<Index>& touched);
    bool checkEquality(const CliqueTable& table, Index clique, std::span<Real> lower,
                       std::span<Real> upper, std::vector<Index>& touched);
    void fix(const CliqueTable& table, Index clique, Index one, Index target, bool value,
             std::span<Real> lower, std::span<Real> upper, std::vector<Index>& touched);

    std::size_t next_touched_ = 0;
    std::uint32_t epoch_ = 0;
    std::vector<std::uint32_t> column_epoch_;  // Of the node that handled the column.
    std::vector<Watch> watches_;
    std::vector<Fixing> fixings_;
    Conflict conflict_;
    std::int64_t literals_read_ = 0;
};

}  // namespace mipx
