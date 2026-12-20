// Translated from HiGHS 1.16: highs/presolve/HPresolveProbing.cpp
// (HPresolve::runProbing, computeProbingScore) and highs/mip/
// HighsImplications.cpp (HighsImplications::runProbing,
// computeImplications). HiGHS's licence is in enumeration.h.

#pragma once

#include "mipx/core.h"
#include "table_reductions.h"

#include <cstdint>
#include <limits>
#include <vector>

namespace mipx {

class Deadline;
class PresolveCliqueTable;
struct LpProblem;

/// HiGHS's probing members of HPresolve, kept over the calls of one presolve:
/// the probe budget, the probes so far, the columns probing deleted, and
/// each column's probes (indexed by the problem's columns, which must stay
/// the same over the calls). Also mipx's own work limit (#926).
struct ProbingState {
    std::int64_t probing_contingent = 1000;
    Index num_probed = 0;
    Index num_del_col = 0;
    std::vector<Index> num_probes;
    /// The probe loops' work so far, and where they stop: entries the
    /// propagator read + 2 x its row visits + 4 x clique entries walked + 32 x
    /// common-clique lookups. The weights are fitted to the time of the models
    /// that probe for over 0.3 s, which it follows roughly (#926).
    std::int64_t work = 0;
    double work_limit = std::numeric_limits<double>::infinity();
    /// What the late rounds' calls (#982) may still do, set at the first of
    /// them (#985): the value of `work` where their probe loops stop, and the
    /// entries their clique merging may still lift into rows, of which the
    /// last row lifted may take more. Neither is HiGHS's. -1 before that call.
    std::int64_t late_work_end = -1;
    std::int64_t late_lifts_left = -1;
};

/// What probeBinaries found: the table's reductions and the call's counts.
struct BinaryProbing : TableReductions {
    /// Binaries probed (HiGHS's numProbed - oldNumProbed).
    Index probed = 0;
    /// Literals whose probe failed, fixed to the other value.
    Index failed_literals = 0;
    /// Size-two cliques handed to the table from the probes' implications.
    Index cliques_added = 0;
    /// Bounds of non-binary columns tightened to the hull of both probes, in
    /// the probes' domain (presolve counts what it applies).
    Index bounds_tightened = 0;
    /// The probe loop stopped at HiGHS's early abort (probingEarlyAbort):
    /// the deletions so far passed its threshold.
    bool early_abort = false;
};

/// HiGHS's presolve probing (#726), on `table`, whose columns must be those
/// of `problem`. HiGHS's prepareProbing (see prepareCliqueTable), then each
/// binary in order of its probing score (the product of the table's
/// implications of its two literals, capped at 5000 and divided by one more
/// than its earlier probes; their sum, capped at 100; then a hash of the
/// column) is probed at 1 and at 0:
/// - a literal whose propagation (rows and table) fails is infeasible:
///   vertexInfeasible fixes the column to the other value;
/// - each binary the probe fixes, other than through the table's own
///   implications of the probed literal (or through any of the table's
///   implications once it holds 100,000 entries plus the nonzeros), gives
///   the size-two clique of the probed literal and the complement of the
///   implied one;
/// - a non-binary column both probes fix, at values that differ, is
///   substituted, x_j = lb_down + (lb_up - lb_down) x_col
///   (implied_substitutions; once per column in the call);
/// - any other non-binary column both probes tighten takes the hull of the
///   two bounds.
/// HiGHS's limits stop the loop: its early abort (the newly fixed columns,
/// the implication substitutions and the table's substitutions pass
/// max(1000, (rows + cols) / 20), or
/// min of those after 2500 probes in the call), a full table or more than
/// max(1e6, 2 nnz) new cliques or implications, the neighbourhood queries
/// past their contingent, or the probes past `state.probing_contingent`. So
/// do `state.work_limit`, checked between probes, and the deadline. Then
/// HiGHS's finaliseProbing (see finaliseCliqueTable), whose merging lifts at
/// most `max_lifted` entries and what the last row adds.
///
/// Deviations from HiGHS:
/// - the table's implications of a binary a row fixes wait for the rows'
///   fixpoint (HiGHS applies them at the fixing), so a binary that such an
///   implication and another row both fix counts as the row's: once the
///   table is so large that all its implications are left out, the probe
///   keeps it (a valid, redundant clique). The probed literal's own
///   implications come first, as in HiGHS;
/// - a continuous column takes only the hull bounds, on the sides the hull
///   set, not its propagated ones (HiGHS applies those its domain accepts,
///   at least 30% of the range);
/// - the ties are broken by a hash of the column, not HiGHS's random stream;
/// - HiGHS's dual-fix probing and lifting for probing (off by default) and
///   its variable bounds are not ported.
BinaryProbing probeBinaries(const LpProblem& problem, const Deadline& deadline,
                            PresolveCliqueTable& table, CliqueExtraction extraction,
                            bool merge_cliques, ProbingState& state,
                            std::int64_t max_lifted = std::numeric_limits<std::int64_t>::max());

}  // namespace mipx
