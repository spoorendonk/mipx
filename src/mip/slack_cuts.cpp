#include "slack_cuts.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <numeric>
#include <utility>

namespace mipx {

namespace {

constexpr Int kRowAgeLimit = 10;       // HiGHS's mip_lp_age_limit.
constexpr Int kPoolAgeLimit = 30;      // HiGHS's mip_pool_age_limit.
constexpr Real kDualTol = 1e-7;        // HiGHS's dual_feasibility_tolerance.
constexpr Real kFeasTol = 1e-6;        // HiGHS's mip_feasibility_tolerance.
constexpr Real kMaxParallelism = 0.1;  // Between cuts added together.
constexpr Real kParallelTol = 1e-6;    // Between two forms of one cut, as CutPool's.

Real squaredNorm(const Cut& cut) {
    return std::inner_product(cut.values.begin(), cut.values.end(), cut.values.begin(), 0.0);
}

/// The cosine between two cuts with sorted indices, as rows a^T x <= b: a
/// `sign` of -1 says that the cut's lower side is the violated one.
Real cosine(const Cut& a, Real sign_a, const Cut& b, Real sign_b) {
    Real dot = 0.0;
    std::size_t i = 0;
    std::size_t j = 0;
    while (i < a.indices.size() && j < b.indices.size()) {
        if (a.indices[i] == b.indices[j]) {
            dot += a.values[i++] * b.values[j++];
        } else if (a.indices[i] < b.indices[j]) {
            ++i;
        } else {
            ++j;
        }
    }
    return sign_a * sign_b * dot / std::sqrt(squaredNorm(a) * squaredNorm(b));
}

}  // namespace

void dropRows(LpProblem& problem, std::span<const Index> rows) {
    // A model built without row names has fewer names than rows.
    problem.row_names.resize(static_cast<std::size_t>(problem.num_rows));
    const auto old_values = problem.matrix.csr_values();
    const auto old_cols = problem.matrix.csr_col_indices();
    const auto old_starts = problem.matrix.csr_row_starts();
    std::vector<Real> values;
    std::vector<Index> cols;
    std::vector<Index> starts{0};
    values.reserve(old_values.size());
    cols.reserve(old_cols.size());
    Index kept = 0;
    std::size_t next = 0;
    for (Index i = 0; i < problem.num_rows; ++i) {
        if (next < rows.size() && rows[next] == i) {
            ++next;
            continue;
        }
        values.insert(values.end(), old_values.begin() + old_starts[i],
                      old_values.begin() + old_starts[i + 1]);
        cols.insert(cols.end(), old_cols.begin() + old_starts[i],
                    old_cols.begin() + old_starts[i + 1]);
        starts.push_back(static_cast<Index>(values.size()));
        if (kept != i) {
            problem.row_lower[kept] = problem.row_lower[i];
            problem.row_upper[kept] = problem.row_upper[i];
            problem.row_names[kept] = std::move(problem.row_names[i]);
        }
        ++kept;
    }
    problem.matrix =
        SparseMatrix(kept, problem.num_cols, std::move(values), std::move(cols), std::move(starts));
    problem.row_lower.resize(static_cast<std::size_t>(kept));
    problem.row_upper.resize(static_cast<std::size_t>(kept));
    problem.row_names.resize(static_cast<std::size_t>(kept));
    problem.num_rows = kept;
}

void RootCutRows::append(const CutPool& pool, std::span<const Index> indices) {
    for (const Index index : indices) {
        removed_.erase(pool.id(index));
        rows_.push_back({pool.id(index), pool[index]});
    }
}

LpResult RootCutRows::ageRows(DualSimplexSolver& lp, LpProblem* certificate, CutPool& pool,
                              double seconds_left) {
    ++rounds_;
    const Int limit = rounds_ % (kRowAgeLimit / 2) == 0 ? std::min(kRowAgeLimit, rounds_)
                                                        : std::numeric_limits<Int>::max();
    const auto basis = lp.getBasis();
    const auto duals = lp.getDualValues();
    std::vector<Index> old;
    for (Index k = 0; k < size(); ++k) {
        const Index row = model_rows_ + k;
        if (basis[lp.numCols() + row] == BasisStatus::Basic) {
            if (++rows_[k].age > limit) {
                old.push_back(k);
            }
        } else if (std::abs(duals[row]) > kDualTol) {
            rows_[k].age = 0;
        }
    }
    return remove(lp, certificate, old, &pool, seconds_left);
}

LpResult RootCutRows::removeSlack(DualSimplexSolver& lp, LpProblem* certificate,
                                  double seconds_left) {
    const auto basis = lp.getBasis();
    std::vector<Index> slack;
    for (Index k = 0; k < size(); ++k) {
        if (basis[lp.numCols() + model_rows_ + k] == BasisStatus::Basic) {
            slack.push_back(k);
        }
    }
    return remove(lp, certificate, slack, nullptr, seconds_left);
}

void RootCutRows::clear() {
    rows_.clear();
    removed_.clear();
    rounds_ = 0;
    num_removed_ = 0;
}

std::vector<Cut> RootCutRows::removedCuts() const {
    std::vector<Cut> cuts;
    cuts.reserve(removed_.size());
    for (const auto& [id, cut] : removed_) {
        cuts.push_back(cut);
    }
    return cuts;
}

LpResult RootCutRows::remove(DualSimplexSolver& lp, LpProblem* certificate,
                             std::span<const Index> positions, CutPool* pool, double seconds_left) {
    const LpResult unchanged{Status::Optimal, lp.getObjective(), 0};
    if (positions.empty()) {
        return unchanged;
    }
    // The removed logicals are all basic, so the statuses that are left are a
    // basis of the smaller LP, and an optimal one.
    const auto basis = lp.getBasis();
    std::vector<Index> lp_rows;
    std::vector<BasisStatus> kept(basis.begin(), basis.begin() + lp.numCols());
    std::size_t next = 0;
    for (Index i = 0; i < lp.numRows(); ++i) {
        if (next < positions.size() && model_rows_ + positions[next] == i) {
            lp_rows.push_back(i);
            ++next;
        } else {
            kept.push_back(basis[lp.numCols() + i]);
        }
    }
    auto trial = lp;
    trial.removeRows(lp_rows);
    trial.setBasis(kept);
    auto options = trial.getOptions();
    options.max_solve_seconds = std::max(0.0, seconds_left);
    trial.setOptions(options);
    const LpResult result = trial.solve();
    if (result.status != Status::Optimal) {
        return {Status::Optimal, lp.getObjective(), result.iterations, result.work_units};
    }
    options.max_solve_seconds = lp.getOptions().max_solve_seconds;
    trial.setOptions(options);
    lp = std::move(trial);
    if (certificate != nullptr) {
        dropRows(*certificate, lp_rows);
    }

    std::vector<Row> removed;
    std::vector<Row> left;
    for (Index k = 0; k < size(); ++k) {
        const bool out = removed.size() < positions.size() && positions[removed.size()] == k;
        (out ? removed : left).push_back(std::move(rows_[k]));
    }
    rows_ = std::move(left);
    num_removed_ += static_cast<Int>(removed.size());
    for (auto& row : removed) {
        // The default cut selection can add a cut twice. Its other row may stay.
        if (std::ranges::find(rows_, row.id, &Row::id) != rows_.end()) {
            continue;
        }
        if (pool != nullptr) {
            pool->takeBack(row.id, row.cut);
        }
        removed_.insert_or_assign(row.id, std::move(row.cut));
    }
    return result;
}

SlackCutPool::SlackCutPool(std::vector<Cut> cuts) {
    cuts_.reserve(cuts.size());
    for (auto& cut : cuts) {
        cuts_.push_back({std::make_shared<const Cut>(std::move(cut))});
    }
}

bool SlackCutPool::addNodeCut(const Cut& cut) {
    const Real cut_norm_sq = squaredNorm(cut);
    for (auto& entry : cuts_) {
        if (entry.cut->indices != cut.indices ||
            cosine(*entry.cut, 1.0, cut, 1.0) < 1.0 - kParallelTol) {
            continue;
        }
        const Real scale = std::sqrt(cut_norm_sq / squaredNorm(*entry.cut));
        const Real lower = entry.cut->lower * scale;
        const Real upper = entry.cut->upper * scale;
        if (lower >= cut.lower && upper <= cut.upper) {
            return false;
        }
        if (lower <= cut.lower && upper >= cut.upper) {
            // In place of a former row it is a new cut, as it was no row itself.
            entry = {.cut = std::make_shared<const Cut>(cut),
                     .origin = entry.origin == Origin::Root ? Origin::Root : Origin::Node};
            return true;
        }
    }
    cuts_.push_back({.cut = std::make_shared<const Cut>(cut), .origin = Origin::Node});
    return true;
}

void SlackCutPool::takeBack(std::shared_ptr<const Cut> cut) {
    cuts_.push_back({.cut = std::move(cut), .origin = Origin::TreeRow});
}

void SlackCutPool::dropNodeCuts() {
    std::erase_if(cuts_, [](const Entry& entry) { return entry.origin == Origin::Node; });
}

void SlackCutPool::remove(const Cut* cut) {
    std::erase_if(cuts_, [cut](const Entry& entry) { return entry.cut.get() == cut; });
}

std::vector<std::shared_ptr<const Cut>> SlackCutPool::separate(std::span<const Real> primals,
                                                               std::span<const Real> lower,
                                                               std::span<const Real> upper) {
    struct Candidate {
        Real score;
        Index index;
        Real sign;
    };
    std::vector<Candidate> violated;
    for (Index i = 0; i < size(); ++i) {
        const Cut& cut = *cuts_[i].cut;
        Int& age = cuts_[i].age;
        Real activity = 0.0;
        for (std::size_t k = 0; k < cut.indices.size(); ++k) {
            activity += cut.values[k] * primals[cut.indices[k]];
        }
        const Real above = cut.upper < kInf ? activity - cut.upper : -kInf;
        const Real below = cut.lower > -kInf ? cut.lower - activity : -kInf;
        const Real violation = std::max(above, below);
        if (violation <= kFeasTol) {
            ++age;
            continue;
        }
        age = 0;
        // HiGHS counts only the entries that are not at their minimal
        // activity, so that entries at zero do not weaken a cut's score.
        const Real sign = above >= below ? 1.0 : -1.0;
        Real norm_sq = 0.0;
        Int active = 0;
        for (std::size_t k = 0; k < cut.indices.size(); ++k) {
            const Index j = cut.indices[k];
            if (sign * cut.values[k] > 0.0 ? primals[j] > lower[j] + kFeasTol
                                           : primals[j] < upper[j] - kFeasTol) {
                norm_sq += cut.values[k] * cut.values[k];
                ++active;
            }
        }
        if (active == 0) {
            // Violated at its minimal activity: the node is infeasible. An
            // infinite score would shut every later cut out, so use all entries.
            norm_sq = squaredNorm(cut);
            active = static_cast<Int>(cut.indices.size());
        }
        violated.push_back({violation / (static_cast<Real>(active) * std::sqrt(norm_sq)), i, sign});
    }

    std::vector<const Candidate*> chosen;
    if (!violated.empty()) {
        std::ranges::sort(violated, [](const Candidate& a, const Candidate& b) {
            return a.score != b.score ? a.score > b.score : a.index < b.index;
        });
        best_score_ = std::max(best_score_, violated.front().score);
        const auto count = violated.size();
        const Real min_score = min_score_factor_ * best_score_;
        auto good = static_cast<std::size_t>(std::ranges::count_if(
            violated, [min_score](const Candidate& c) { return c.score >= min_score; }));
        if (good <= count / 20) {
            good = std::max<std::size_t>(count / 2, 1);
            min_score_factor_ = violated[good - 1].score / best_score_;
        } else if (good == count) {
            min_score_factor_ = violated.back().score / best_score_;
        }
        for (const auto& candidate : std::span(violated).first(good)) {
            const bool parallel = std::ranges::any_of(chosen, [&](const Candidate* other) {
                return cosine(*cuts_[other->index].cut, other->sign, *cuts_[candidate.index].cut,
                              candidate.sign) > kMaxParallelism;
            });
            if (!parallel) {
                chosen.push_back(&candidate);
            }
        }
    }

    std::vector<std::shared_ptr<const Cut>> cuts;
    cuts.reserve(chosen.size());
    num_node_cuts_taken_ = 0;
    num_taken_again_ = 0;
    for (const Candidate* candidate : chosen) {
        auto& entry = cuts_[candidate->index];
        num_node_cuts_taken_ += entry.origin == Origin::Node ? 1 : 0;
        num_taken_again_ += entry.origin == Origin::TreeRow ? 1 : 0;
        cuts.push_back(std::move(entry.cut));
        entry.age = kPoolAgeLimit;
    }
    std::erase_if(cuts_, [](const Entry& entry) { return entry.age >= kPoolAgeLimit; });
    return cuts;
}

}  // namespace mipx
