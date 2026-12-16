// Cuts from rows aggregated along paths, translated from HiGHS 1.16.1's
// highs/mip/HighsPathSeparator.cpp (#761). HiGHS's licence is in
// src/presolve/presolve_clique_table.h.
//
// A path starts at a tight row and adds, one at a time, a row that cancels the
// continuous column furthest from its bounds. A row is an arc of the columns it
// may cancel: in-arc rows have a negative coefficient on the column in their
// <= form, out-arc rows a positive one, equations are both. Every aggregation
// on the way goes through the cut generation in both signs, up to the first one
// that gives a cut. A path of two or more aggregations, with a cut or not, may
// also give a mixing cut of them (path_mixing.h).
//
// Deviations from HiGHS, none a correctness matter:
// - The lifted cover HiGHS tries first on each aggregation is opt-in
//   (CutFamilyConfig::cut_generation_covers, #757).
// - A family may offer far fewer cuts here than HiGHS puts in its pool. The
//   violated cuts of all rows are collected, and the most efficacious ones that
//   the pool takes fill the family's budget.
// - The random start in findRow() comes from splitmix64, seeded by the LP's row
//   count, so that it is the same on every platform.
// - aggregate() keeps a coefficient up to 1e-9 on a column without the bound to
//   relax it; the walk does not try to cancel such a column.
// - The walks stop at the deadline.

#include "cut_generation.h"
#include "mipx/dual_simplex.h"
#include "mipx/lp_problem.h"
#include "mipx/separators.h"
#include "path_mixing.h"
#include "transformed_lp.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <map>
#include <span>
#include <utility>
#include <vector>

namespace mipx {

using cut_generation::BaseInequality;
using cut_generation::CmirScales;
using cut_generation::kEpsilon;
using cut_generation::kFeasTol;

namespace {

constexpr std::size_t kMaxPathLen = 6;

enum class RowType : std::int8_t { Unusable, Geq, Eq, Leq };

/// A row a column may be cancelled with, and the column's coefficient in it.
struct Arc {
    Index row = -1;
    Real coef = 0.0;
};

/// The rows of the LP as arcs of its continuous columns off their bounds.
struct PathNetwork {
    std::vector<RowType> row_type;
    // The equation that always cancels the column, or row = -1.
    std::vector<Arc> substitution;
    std::vector<std::vector<Arc>> in_arcs;
    std::vector<std::vector<Arc>> out_arcs;
};

bool isPathColumn(const TransformedLp& trans_lp, Index j) {
    return j < trans_lp.numCols() && !trans_lp.isIntegral(j) && trans_lp.boundDistance(j) != 0.0;
}

RowType rowType(const TransformedLp& trans_lp, Index i) {
    if (!trans_lp.usable(i)) {
        return RowType::Unusable;
    }
    const Index slack = trans_lp.numCols() + i;
    const Real lower = trans_lp.hasLowerSide(i) ? trans_lp.lower()[slack] : -kInf;
    const Real upper = trans_lp.hasUpperSide(i) ? trans_lp.upper()[slack] : kInf;
    if (lower == upper) {
        return RowType::Eq;
    }
    const Real lower_slack = trans_lp.rowActivity(i) - lower;
    const Real upper_slack = upper - trans_lp.rowActivity(i);
    if (lower_slack > kFeasTol && upper_slack > kFeasTol) {
        return RowType::Unusable;
    }
    return lower_slack < upper_slack ? RowType::Geq : RowType::Leq;
}

PathNetwork buildNetwork(const TransformedLp& trans_lp) {
    const auto num_cols = static_cast<std::size_t>(trans_lp.numCols());
    PathNetwork net;
    net.row_type.reserve(static_cast<std::size_t>(trans_lp.numRows()));
    net.substitution.resize(num_cols);
    net.in_arcs.resize(num_cols);
    net.out_arcs.resize(num_cols);

    // An equation with a single such column always substitutes it, and starts
    // no path.
    for (Index i = 0; i < trans_lp.numRows(); ++i) {
        net.row_type.push_back(rowType(trans_lp, i));
        if (net.row_type.back() != RowType::Eq) {
            continue;
        }
        const TransformedLp::Row row = trans_lp.row(i);
        Int count = 0;
        Index col = -1;
        Real coef = 0.0;
        for (std::size_t p = 0; p < row.indices.size() && count < 2; ++p) {
            if (isPathColumn(trans_lp, row.indices[p])) {
                ++count;
                col = row.indices[p];
                coef = row.values[p];
            }
        }
        if (count == 1 && std::abs(coef) > kEpsilon && net.substitution[col].row < 0) {
            net.substitution[col] = {i, coef};
            net.row_type.back() = RowType::Unusable;
        }
    }

    for (Index i = 0; i < trans_lp.numRows(); ++i) {
        const RowType type = net.row_type[i];
        if (type == RowType::Unusable) {
            continue;
        }
        const TransformedLp::Row row = trans_lp.row(i);
        for (std::size_t p = 0; p < row.indices.size(); ++p) {
            const Index j = row.indices[p];
            if (!isPathColumn(trans_lp, j) || net.substitution[j].row >= 0) {
                continue;
            }
            const Arc arc{i, row.values[p]};
            const bool negative_in_leq = (type == RowType::Leq) == (arc.coef < 0.0);
            if (type == RowType::Eq || negative_in_leq) {
                net.in_arcs[j].push_back(arc);
            }
            if (type == RowType::Eq || !negative_in_leq) {
                net.out_arcs[j].push_back(arc);
            }
        }
    }
    return net;
}

/// The splitmix64 generator.
class SplitMix {
public:
    explicit SplitMix(std::uint64_t seed) : state_(seed) {}

    std::size_t below(std::size_t n) {
        state_ += 0x9e3779b97f4a7c15ULL;
        std::uint64_t x = state_;
        x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
        x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
        return static_cast<std::size_t>((x ^ (x >> 31)) % n);
    }

private:
    std::uint64_t state_;
};

/// The violated cuts found so far, without duplicates of each other or of the
/// pool's.
class Candidates {
public:
    Candidates(const CutPool& pool, std::span<const Real> primals) : primals_(primals) {
        // As <= cuts, the form of the new ones: some families store >= cuts.
        for (Index c = 0; c < pool.size(); ++c) {
            Cut cut = pool[c];
            if (cut.upper != kInf) {
                isNew(cut);
            }
            if (cut.lower != -kInf) {
                for (Real& v : cut.values) {
                    v = -v;
                }
                isNew(cut);
            }
        }
    }

    bool add(const PathRow& row) {
        std::vector<std::pair<Index, Real>> terms;
        terms.reserve(row.inds.size());
        for (std::size_t p = 0; p < row.inds.size(); ++p) {
            terms.emplace_back(row.inds[p], row.vals[p]);
        }
        std::ranges::sort(terms);
        Cut cut;
        cut.family = CutFamily::Path;
        cut.lower = -kInf;
        cut.upper = row.rhs;
        Real norm_sq = 0.0;
        for (const auto& [col, val] : terms) {
            cut.indices.push_back(col);
            cut.values.push_back(val);
            norm_sq += val * val;
        }
        if (!isNumericallySafeCut(cut)) {
            return false;
        }
        cut.efficacy = cutViolation(cut, primals_) / std::sqrt(norm_sq);
        if (!(cut.efficacy > cut_generation::kMinEfficacy) || !isNew(cut)) {
            return false;
        }
        cuts_.push_back(std::move(cut));
        return true;
    }

    /// The cuts, most efficacious first.
    std::vector<Cut> take() {
        std::ranges::stable_sort(
            cuts_, [](const Cut& a, const Cut& b) { return a.efficacy > b.efficacy; });
        return std::move(cuts_);
    }

    /// Ticks spent telling new cuts from known ones.
    [[nodiscard]] std::uint64_t work() const { return work_; }

private:
    // Ticks per entry of a cut recorded or looked up.
    static constexpr std::uint64_t kKnownTicks = 16;

    /// HighsCutPool::isDuplicate: a known cut has the same support and is
    /// parallel. Records the cut if not.
    bool isNew(const Cut& cut) {
        work_ += kKnownTicks * cut.indices.size();
        Real norm_sq = 0.0;
        for (Real v : cut.values) {
            norm_sq += v * v;
        }
        std::vector<Real> unit;
        unit.reserve(cut.values.size());
        for (Real v : cut.values) {
            unit.push_back(v / std::sqrt(norm_sq));
        }
        auto& known = known_[cut.indices];
        for (const std::vector<Real>& other : known) {
            Real cosine = 0.0;
            for (std::size_t p = 0; p < unit.size(); ++p) {
                cosine += unit[p] * other[p];
            }
            if (cosine >= 1.0 - 1e-6) {
                return false;
            }
        }
        known.push_back(std::move(unit));
        return true;
    }

    std::span<const Real> primals_;
    std::vector<Cut> cuts_;
    std::uint64_t work_ = 0;
    std::map<std::vector<Index>, std::vector<std::vector<Real>>> known_;
};

class PathSearch {
public:
    PathSearch(TransformedLp& trans_lp, const PathNetwork& net, Candidates& candidates,
               CutFamilyStats& stats, bool lifted_covers,
               const std::function<bool()>& past_deadline)
        : trans_lp_(trans_lp),
          net_(net),
          candidates_(candidates),
          stats_(stats),
          lifted_covers_(lifted_covers),
          past_deadline_(past_deadline),
          random_(static_cast<std::uint64_t>(trans_lp.numRows())) {}

    /// Walk from row `start` times `scale`. True when the walk from its
    /// negation may differ.
    bool walk(Index start, Real scale);

    [[nodiscard]] std::uint64_t work() const { return scratch_.work; }

private:
    /// The column to cancel next, in one direction.
    struct Choice {
        Index col = -1;
        Real val = 0.0;
        Real dist = 0.0;
    };

    [[nodiscard]] bool inPath(Index row) const {
        return std::ranges::find(path_, row) != path_.end();
    }
    bool generate(PathRow& row);
    bool skipColumn(const std::vector<Arc>& arcs, const std::vector<Arc>& other_arcs);
    /// Extend the path by a row of `arcs` that cancels the chosen column.
    bool findRow(const Choice& choice, const std::vector<Arc>& arcs);

    TransformedLp& trans_lp_;
    const PathNetwork& net_;
    Candidates& candidates_;
    CutFamilyStats& stats_;
    bool lifted_covers_;
    const std::function<bool()>& past_deadline_;
    SplitMix random_;
    BaseInequality scratch_;

    // The current walk.
    std::vector<Index> path_;
    std::vector<TransformedLp::RowWeight> weights_;  // path_ and the substitutions
    bool try_negated_ = false;
};

bool PathSearch::generate(PathRow& row) {
    ++stats_.attempted;
    return cut_generation::generateCut(
               trans_lp_, row.inds, row.vals, row.rhs, scratch_, CmirScales::All, lifted_covers_,
               static_cast<std::uint64_t>(stats_.attempted), past_deadline_) &&
           candidates_.add(row);
}

/// No row outside the path has the column in the other direction. Also notes
/// that a row other than the start does in this one, for the negated walk.
bool PathSearch::skipColumn(const std::vector<Arc>& arcs, const std::vector<Arc>& other_arcs) {
    if (path_.size() == 1 && !try_negated_) {
        try_negated_ =
            std::ranges::any_of(arcs, [&](const Arc& arc) { return arc.row != path_.front(); });
    }
    return std::ranges::all_of(other_arcs, [&](const Arc& arc) { return inPath(arc.row); });
}

bool PathSearch::findRow(const Choice& choice, const std::vector<Arc>& arcs) {
    const std::size_t first = random_.below(arcs.size());
    for (std::size_t k = 0; k < arcs.size(); ++k) {
        // From a random row to the end, then from the beginning.
        const Arc& arc = arcs[(first + k) % arcs.size()];
        const Real weight = -choice.val / arc.coef;
        if (!inPath(arc.row) && std::abs(weight) <= 1.0 / kFeasTol &&
            std::abs(weight) >= kFeasTol) {
            path_.push_back(arc.row);
            weights_.push_back({arc.row, weight});
            return true;
        }
    }
    return false;
}

bool PathSearch::walk(Index start, Real scale) {
    path_.assign(1, start);
    weights_.assign(1, {start, scale});
    try_negated_ = false;
    std::vector<PathRow> aggregated;
    PathRow row;

    while (path_.size() != kMaxPathLen && !past_deadline_()) {
        trans_lp_.aggregate(weights_, false, row.inds, row.vals, row.rhs);
        bool substituted = false;
        Choice out;
        Choice in;
        for (std::size_t p = 0; p < row.inds.size(); ++p) {
            const Index col = row.inds[p];
            const Real val = row.vals[p];
            if (!isPathColumn(trans_lp_, col) || std::abs(val) <= kEpsilon) {
                continue;
            }
            if (const Arc& eq = net_.substitution[col]; eq.row >= 0) {
                substituted = true;
                weights_.push_back({eq.row, -val / eq.coef});
                continue;
            }
            if (substituted) {
                continue;
            }
            const bool is_out = val < 0.0;
            const std::vector<Arc>& out_arcs = net_.out_arcs[col];
            const std::vector<Arc>& in_arcs = net_.in_arcs[col];
            if (is_out ? skipColumn(out_arcs, in_arcs) : skipColumn(in_arcs, out_arcs)) {
                continue;
            }
            Choice& best = is_out ? out : in;
            if (best.col < 0 || trans_lp_.boundDistance(col) > best.dist) {
                best = {col, val, trans_lp_.boundDistance(col)};
            }
        }
        if (substituted) {
            continue;
        }

        bool success = generate(row);
        trans_lp_.aggregate(weights_, true, row.inds, row.vals, row.rhs);
        if (!aggregated.empty() || out.col >= 0 || in.col >= 0) {
            aggregated.push_back(row);
        }
        success = generate(row) || success;
        if (success || (out.col < 0 && in.col < 0)) {
            break;
        }

        // An out-arc column where the distances tie, for diversity.
        const bool prefer_out = in.col < 0 || (out.col >= 0 && out.dist >= in.dist - kFeasTol);
        bool extended = prefer_out && findRow(out, net_.in_arcs[out.col]);
        if (!extended && in.col >= 0) {
            extended = findRow(in, net_.out_arcs[in.col]);
        }
        if (!extended) {
            break;
        }
    }

    if (aggregated.size() > 1 && !past_deadline_()) {
        ++stats_.attempted;
        if (pathMixingCut(trans_lp_, aggregated, row)) {
            candidates_.add(row);
        }
    }
    return try_negated_;
}

}  // namespace

Int SeparatorManager::separatePath(DualSimplexSolver& lp, const LpProblem& problem,
                                   std::span<const Real> primals, CutPool& pool,
                                   CutFamilyStats& stats) {
    if (static_cast<Index>(primals.size()) < problem.num_cols) {
        return 0;
    }
    const std::function<bool()> past_deadline = [this] { return pastDeadline(); };
    TransformedLp trans_lp(
        lp, problem, primals, vb_store_,
        tableau_detail::makeRowProvenance(lp, problem, global_row_count_, local_rows_));
    const PathNetwork net = buildNetwork(trans_lp);
    const std::vector<Real> duals = lp.getDualValues();

    Candidates candidates(pool, primals);
    PathSearch search(trans_lp, net, candidates, stats, config_.cut_generation_covers,
                      past_deadline);
    for (Index i = 0; i < trans_lp.numRows() && !pastDeadline(); ++i) {
        const RowType type = net.row_type[i];
        if (type == RowType::Unusable) {
            continue;
        }
        const bool as_leq = type == RowType::Leq || (type == RowType::Eq && duals[i] <= kEpsilon);
        const Real scale = as_leq ? 1.0 : -1.0;
        if (search.walk(i, scale)) {
            search.walk(i, -scale);
        }
    }

    work_ += trans_lp.work() + search.work() + candidates.work();

    Int accepted = 0;
    for (Cut& cut : candidates.take()) {
        if (accepted >= max_cuts_per_family_) {
            break;
        }
        if (addViolatedCut(std::move(cut), primals, pool, stats)) {
            ++accepted;
        }
    }
    return accepted;
}

}  // namespace mipx
