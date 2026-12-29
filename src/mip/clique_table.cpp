#include "mipx/clique_table.h"

#include <algorithm>
#include <cmath>
#include <utility>

namespace mipx {

void CliqueTable::build(const LpProblem& problem, const ConflictGraph& graph,
                        std::span<const Clique> known) {
    num_cols_ = problem.num_cols;
    cliques_.clear();
    // The table's binaries are the graph's, so the two always agree on which
    // columns count.
    binary_.assign(static_cast<std::size_t>(num_cols_), false);
    for (Index j = 0; j < num_cols_; ++j) {
        binary_[static_cast<std::size_t>(j)] = graph.isBinary(j);
    }
    // Literal id space: 2 * num_cols (one for each polarity of each column).
    lit_to_cliques_.assign(2 * num_cols_, {});
    num_literals_ = 0;
    limited_ = graph.numBinaries() > ConflictGraph::kUnlimitedBinaries || !known.empty();
    max_literals_ =
        limited_ ? kMinLiteralLimit + 10 * static_cast<std::int64_t>(problem.matrix.numNonzeros())
                 : std::numeric_limits<std::int64_t>::max();
    reads_ = 0;
    last_read_ = std::numeric_limits<std::int64_t>::max();
    truncated_ = false;

    if (graph.numBinaries() < 2)
        return;

    // Phase 1: Extract cliques from constraint rows.
    // For set-packing rows (all binary, all coeffs ~1, rhs ~1), the entire
    // set of binaries forms a clique.
    for (Index i = 0; i < problem.num_rows; ++i) {
        if (problem.row_upper[i] >= kInf)
            continue;
        Real rhs = problem.row_upper[i];
        if (!std::isfinite(rhs) || rhs < 0.5 || rhs > 1.0 + 1e-9)
            continue;

        auto row = problem.matrix.row(i);
        bool valid = true;
        Clique clique;

        for (Index k = 0; k < row.size(); ++k) {
            Index j = row.indices[k];
            Real a = row.values[k];
            if (!graph.isBinary(j)) {
                valid = false;
                break;
            }
            if (std::abs(a - 1.0) > 1e-9) {
                valid = false;
                break;
            }
            if (problem.col_lower[j] < -1e-12) {
                valid = false;
                break;
            }
            const Literal literal{j, false};
            if (clique.literals.empty() || !(clique.literals.back() == literal)) {
                clique.literals.push_back(literal);  // Once, if stored twice.
            }
        }

        if (!valid || clique.literals.size() < 2)
            continue;

        // Check if this is an equality constraint (set partitioning).
        if (std::abs(problem.row_lower[i] - 1.0) < 1e-9 && std::abs(rhs - 1.0) < 1e-9) {
            clique.is_equality = true;
        }

        addClique(std::move(clique));
    }

    // Phase 2: Extract cliques from SOS1 constraints.
    for (const auto& sos : problem.sos_constraints) {
        if (sos.type != LpProblem::SosConstraint::Type::Sos1)
            continue;
        if (sos.vars.size() < 2)
            continue;

        Clique clique;
        clique.from_sos1 = true;
        bool all_binary = true;
        for (Index j : sos.vars) {
            if (j < 0 || j >= problem.num_cols) {
                all_binary = false;
                break;
            }
            if (!graph.isBinary(j)) {
                all_binary = false;
                break;
            }
            clique.literals.push_back({j, false});
        }
        if (all_binary && clique.literals.size() >= 2) {
            addClique(std::move(clique));
        }
    }

    for (const auto& clique : known) {
        if (num_literals_ >= max_literals_) {
            truncated_ = true;
            break;
        }
        if (std::ranges::all_of(clique.literals,
                                [&](const Literal& lit) { return graph.isBinary(lit.var); })) {
            addClique(clique);
        }
    }

    // Phase 3: Greedy maximal clique extension from conflict graph.
    // For each binary variable, try to extend a 1-clique into a maximal clique.
    // Use a simple heuristic: pick unprocessed binary, greedily extend.
    std::vector<bool> processed(graph.numBinaries(), false);
    const std::int64_t read_limit = readLimit(kMaxBuildReads);

    for (Index b = 0; b < graph.numBinaries(); ++b) {
        if (processed[b])
            continue;
        Literal seed = {graph.toOriginalIndex(b), false};
        if (graph.rowsOf(seed).empty())
            continue;
        if (num_literals_ >= max_literals_ || reads_ >= read_limit) {
            truncated_ = true;
            break;
        }

        Clique clique;
        clique.literals.push_back(seed);
        extendClique(clique, graph, read_limit);

        if (clique.literals.size() >= 2) {
            // Mark all variables in this clique as processed.
            for (const auto& lit : clique.literals) {
                Index bi = graph.toBinaryIndex(lit.var);
                if (bi >= 0)
                    processed[bi] = true;
            }
            addClique(std::move(clique));
        }
    }

    // Phase 4: Merge and subsume.
    mergeAndSubsume();
    if (limited_) {
        last_read_ = reads_ + kMaxLaterReads;
    }
}

Int CliqueTable::extractFromCut(const Cut& cut, const LpProblem& problem,
                                const ConflictGraph& graph, bool complemented) {
    // Check if the cut represents a clique inequality: sum of binary
    // variables <= 1, or sum(x_j) - sum(x_k) <= 1 - (number of x_k), which is
    // sum(x_j) + sum(1 - x_k) <= 1.
    const auto negative =
        complemented ? std::ranges::count_if(cut.values, [](Real v) { return v < 0.0; }) : 0;
    if (std::abs(cut.upper - (1.0 - static_cast<Real>(negative))) > 1e-9)
        return 0;
    // The table is global: a cut valid only in a subtree is no clique of it.
    if (!cut.isUnconditionalGlobal())
        return 0;

    Clique clique;
    for (Index k = 0; k < static_cast<Index>(cut.indices.size()); ++k) {
        Index j = cut.indices[k];
        Real v = cut.values[k];
        if (j < 0 || j >= problem.num_cols)
            return 0;
        if (!graph.isBinary(j))
            return 0;
        const bool negated = complemented && v < 0.0;
        if (std::abs((negated ? -v : v) - 1.0) > 1e-9)
            return 0;
        clique.literals.push_back({j, negated});
    }

    if (clique.literals.size() < 2)
        return 0;

    // Try to extend this clique using the conflict graph.
    const std::int64_t read_limit = readLimit(kMaxCutReads);
    if (num_literals_ < max_literals_ && reads_ < read_limit) {
        extendClique(clique, graph, read_limit);
    } else {
        truncated_ = true;
    }

    addClique(std::move(clique));
    return 1;
}

void CliqueTable::truncate(Index count) {
    while (count >= 0 && numCliques() > count) {
        for (const auto& literal : cliques_.back().literals) {
            lit_to_cliques_[literal.id()].pop_back();
        }
        num_literals_ -= static_cast<std::int64_t>(cliques_.back().literals.size());
        cliques_.pop_back();
    }
}

std::span<const Index> CliqueTable::cliquesOf(Literal lit) const {
    Index id = lit.id();
    if (id < 0 || id >= static_cast<Index>(lit_to_cliques_.size()))
        return {};
    return lit_to_cliques_[id];
}

Int CliqueTable::mergeAndSubsume(Index from) {
    from = std::max<Index>(from, 0);
    if (cliques_.size() < 2 || from >= numCliques())
        return 0;
    if (reads_ >= last_read_) {
        truncated_ = true;
        return 0;
    }
    reads_ += 2 * num_literals_;  // The signatures, and the lists built again.

    // A clique goes when another holds all of its literals, and of two equal
    // ones the later goes. That other clique is in the list of every literal
    // of this one, so the shortest of those lists is enough to find it.
    const auto count = static_cast<Index>(cliques_.size());
    std::vector<std::uint64_t> signature(cliques_.size(), 0);
    for (Index i = 0; i < count; ++i) {
        for (const auto& lit : cliques_[i].literals) {
            signature[i] |= std::uint64_t{1} << (static_cast<std::uint32_t>(lit.id()) % 64U);
        }
    }
    Int removed = 0;
    std::vector<bool> dead(cliques_.size(), false);
    std::vector<Index> mark(lit_to_cliques_.size(), -1);  // The last clique marking a literal.
    const std::int64_t read_limit = readLimit(kMaxSubsumptionReads);
    for (Index i = from; i < count; ++i) {
        const auto& literals = cliques_[i].literals;
        const std::vector<Index>* shortest = nullptr;
        for (const auto& lit : literals) {
            const auto& list = lit_to_cliques_[lit.id()];
            if (shortest == nullptr || list.size() < shortest->size()) {
                shortest = &list;
            }
            mark[lit.id()] = i;
        }
        reads_ += static_cast<std::int64_t>(literals.size() + shortest->size());
        for (const Index j : *shortest) {
            const auto& other = cliques_[j].literals;
            if (j == i || (signature[i] & ~signature[j]) != 0 || other.size() < literals.size() ||
                (other.size() == literals.size() && j > i)) {
                continue;
            }
            std::size_t held = 0;
            for (const auto& lit : other) {
                held += static_cast<std::size_t>(mark[lit.id()] == i);
            }
            reads_ += static_cast<std::int64_t>(other.size());
            if (held == literals.size()) {
                dead[i] = true;
                ++removed;
                break;
            }
        }
        if (reads_ >= read_limit) {
            truncated_ = true;  // The rest stay: valid, if repeated.
            break;
        }
    }

    // The cliques before `from` hold none of each other, so only a new one can
    // hold them: count, over its literals' lists, how much of each it has.
    if (from > 0) {
        std::vector<Index> held(static_cast<std::size_t>(from), 0);
        std::vector<Index> touched;
        for (Index i = from; i < count && reads_ < read_limit; ++i) {
            if (dead[i]) {
                continue;  // What holds it holds its subsets too.
            }
            const auto& literals = cliques_[i].literals;
            touched.clear();
            for (const auto& lit : literals) {
                const auto& list = lit_to_cliques_[lit.id()];
                reads_ += static_cast<std::int64_t>(list.size());
                for (const Index j : list) {
                    if (j < from && held[j]++ == 0) {
                        touched.push_back(j);
                    }
                }
            }
            for (const Index j : touched) {
                const auto size = cliques_[j].literals.size();
                if (!dead[j] && size < literals.size() && std::cmp_equal(held[j], size)) {
                    dead[j] = true;
                    ++removed;
                }
                held[j] = 0;
            }
        }
        truncated_ = truncated_ || reads_ >= read_limit;
    }

    if (removed > 0) {
        // Compact cliques and rebuild lit_to_cliques_.
        std::vector<Clique> new_cliques;
        new_cliques.reserve(cliques_.size() - removed);
        for (Index i = 0; i < static_cast<Index>(cliques_.size()); ++i) {
            if (!dead[i]) {
                new_cliques.push_back(std::move(cliques_[i]));
            }
        }
        cliques_ = std::move(new_cliques);

        // Rebuild lit_to_cliques_.
        for (auto& v : lit_to_cliques_)
            v.clear();
        num_literals_ = 0;
        for (Index i = 0; i < static_cast<Index>(cliques_.size()); ++i) {
            num_literals_ += static_cast<std::int64_t>(cliques_[i].literals.size());
            for (const auto& lit : cliques_[i].literals) {
                Index id = lit.id();
                if (id >= 0 && id < static_cast<Index>(lit_to_cliques_.size())) {
                    lit_to_cliques_[id].push_back(i);
                }
            }
        }
    }

    return removed;
}

Int CliqueTable::separateCliqueCover(const LpProblem& problem, std::span<const Real> primals,
                                     CutPool& pool, Real min_violation, Int max_cuts) const {
    (void)problem;
    Int accepted = 0;

    for (Index ci = 0; ci < static_cast<Index>(cliques_.size()) && accepted < max_cuts; ++ci) {
        const auto& clq = cliques_[ci];
        if (clq.literals.size() < 2)
            continue;

        // Compute the LHS of the clique inequality: sum of literal values.
        Real lhs = 0.0;
        for (const auto& lit : clq.literals) {
            if (lit.var < 0 || lit.var >= static_cast<Index>(primals.size()))
                continue;
            Real val = primals[lit.var];
            if (lit.complemented)
                val = 1.0 - val;
            lhs += val;
        }

        Real violation = lhs - 1.0;
        if (violation < min_violation)
            continue;

        // Build the cut: sum of literals <= 1.
        Cut cut;
        cut.family = CutFamily::Clique;
        cut.lower = -kInf;
        cut.upper = 1.0;

        // Sort literals by variable index for deterministic cut.
        auto sorted_lits = clq.literals;
        std::sort(sorted_lits.begin(), sorted_lits.end(),
                  [](const Literal& a, const Literal& b) { return a.var < b.var; });

        // For complemented literals: x_j' = 1 - x_j
        // sum(x_j) + sum(1 - x_k) <= 1
        // => sum(x_j) - sum(x_k) <= 1 - (number of complemented)
        Real rhs_adjust = 0.0;
        for (const auto& lit : sorted_lits) {
            cut.indices.push_back(lit.var);
            if (lit.complemented) {
                cut.values.push_back(-1.0);
                rhs_adjust -= 1.0;
            } else {
                cut.values.push_back(1.0);
            }
        }
        cut.upper = 1.0 + rhs_adjust;

        // Compute efficacy.
        Real norm_sq = 0.0;
        for (Real v : cut.values)
            norm_sq += v * v;
        Real lhs_cut = 0.0;
        for (Index k = 0; k < static_cast<Index>(cut.indices.size()); ++k) {
            if (cut.indices[k] < static_cast<Index>(primals.size())) {
                lhs_cut += cut.values[k] * primals[cut.indices[k]];
            }
        }
        Real cut_violation = lhs_cut - cut.upper;
        if (cut_violation < min_violation)
            continue;

        cut.efficacy = cut_violation / std::sqrt(norm_sq);
        if (!std::isfinite(cut.efficacy) || cut.efficacy <= 0.0)
            continue;

        if (pool.addCut(std::move(cut))) {
            ++accepted;
        }
    }

    return accepted;
}

std::vector<Clique> CliqueTable::findObjectiveCliques(const LpProblem& problem,
                                                      const ConflictGraph& graph) const {
    std::vector<Clique> result;

    // Identify binary variables with positive objective coefficients
    // (for minimization). If they conflict pairwise, they form an
    // objective clique.
    struct ObjBin {
        Index col;
        Real obj_coeff;
    };
    std::vector<ObjBin> pos_obj_bins;
    for (Index j = 0; j < problem.num_cols; ++j) {
        if (!graph.isBinary(j))
            continue;
        Real c = (problem.sense == Sense::Minimize) ? problem.obj[j] : -problem.obj[j];
        if (c > 1e-9) {
            pos_obj_bins.push_back({j, c});
        }
    }

    if (pos_obj_bins.size() < 2)
        return result;

    // Sort by objective coefficient descending for greedy clique building.
    std::sort(pos_obj_bins.begin(), pos_obj_bins.end(),
              [](const ObjBin& a, const ObjBin& b) { return a.obj_coeff > b.obj_coeff; });

    // Greedy: try to build a maximal clique from high-cost binaries.
    Clique clique;
    clique.literals.push_back({pos_obj_bins[0].col, false});

    for (Index i = 1; i < static_cast<Index>(pos_obj_bins.size()); ++i) {
        Literal candidate = {pos_obj_bins[i].col, false};
        bool conflicts_all = true;
        for (const auto& lit : clique.literals) {
            if (!graph.conflicts(lit, candidate)) {
                conflicts_all = false;
                break;
            }
        }
        if (conflicts_all) {
            clique.literals.push_back(candidate);
        }
    }

    if (clique.literals.size() >= 2) {
        result.push_back(std::move(clique));
    }

    return result;
}

std::vector<Clique> CliqueTable::cliquePartition(std::span<const Real> primals,
                                                 const LpProblem& problem) const {
    std::vector<Clique> partition;

    // Collect fractional binary variables.
    struct FracBin {
        Index col;
        Real frac;
    };
    std::vector<FracBin> frac_bins;
    for (Index j = 0; j < problem.num_cols; ++j) {
        if (j >= num_cols_ || !binary_[static_cast<std::size_t>(j)])
            continue;
        if (j >= static_cast<Index>(primals.size()))
            continue;
        Real val = primals[j];
        Real frac = val - std::floor(val);
        if (frac > 1e-6 && frac < 1.0 - 1e-6) {
            frac_bins.push_back({j, frac});
        }
    }

    if (frac_bins.empty())
        return partition;

    // Greedy: assign each fractional binary to the first clique that
    // contains it, or start a new singleton "clique".
    std::vector<bool> assigned(problem.num_cols, false);

    for (const auto& clq : cliques_) {
        Clique cover;
        for (const auto& lit : clq.literals) {
            if (lit.var >= 0 && lit.var < problem.num_cols && !assigned[lit.var] &&
                !lit.complemented) {
                // Check if this variable is fractional.
                if (lit.var < static_cast<Index>(primals.size())) {
                    Real val = primals[lit.var];
                    Real frac = val - std::floor(val);
                    if (frac > 1e-6 && frac < 1.0 - 1e-6) {
                        cover.literals.push_back(lit);
                        assigned[lit.var] = true;
                    }
                }
            }
        }
        if (cover.literals.size() >= 2) {
            partition.push_back(std::move(cover));
        }
    }

    return partition;
}

bool CliqueTable::propagate(std::span<const Real> lower, std::span<const Real> upper,
                            std::vector<BoundUpdate>& updates, PropagationFailure* failure) const {
    Index next = 0;
    return propagateImpl(lower, upper, updates, failure, nullptr, next);
}

bool CliqueTable::propagateWithBudget(std::span<const Real> lower, std::span<const Real> upper,
                                      std::vector<BoundUpdate>& updates,
                                      PropagationFailure* failure, Int& visits_left,
                                      Index& next) const {
    return propagateImpl(lower, upper, updates, failure, &visits_left, next);
}

bool CliqueTable::propagateImpl(std::span<const Real> lower, std::span<const Real> upper,
                                std::vector<BoundUpdate>& updates, PropagationFailure* failure,
                                Int* visits_left, Index& next,
                                std::span<const Index> selected) const {
    updates.clear();
    if (failure != nullptr) {
        *failure = {};
    }

    const Index count = selected.empty() ? numCliques() : static_cast<Index>(selected.size());
    if (next < 0 || next >= count) {
        next = 0;
    }
    for (Index i = 0; i < count; ++i) {
        if (visits_left != nullptr) {
            if (*visits_left <= 0) {
                break;
            }
            --*visits_left;
        }
        const Index current = selected.empty() ? next : selected[next];
        next = next + 1 == count ? 0 : next + 1;
        const auto& clq = cliques_[current];
        // Find which literal (if any) is fixed to 1.
        Index fixed_idx = -1;
        Index num_free = 0;
        Index last_free_idx = -1;

        for (Index k = 0; k < static_cast<Index>(clq.literals.size()); ++k) {
            const auto& lit = clq.literals[k];
            if (lit.var < 0 || lit.var >= static_cast<Index>(lower.size()))
                continue;

            Real lb = lower[lit.var];
            Real ub = upper[lit.var];

            // A literal is "fixed to 1" if:
            //   - non-complemented and lb >= 1 - eps
            //   - complemented and ub <= eps
            bool fixed_one = false;
            if (!lit.complemented) {
                fixed_one = (lb > 1.0 - 1e-8);
            } else {
                fixed_one = (ub < 1e-8);
            }

            // A literal is "fixed to 0" if:
            //   - non-complemented and ub <= eps
            //   - complemented and lb >= 1 - eps
            bool fixed_zero = false;
            if (!lit.complemented) {
                fixed_zero = (ub < 1e-8);
            } else {
                fixed_zero = (lb > 1.0 - 1e-8);
            }

            if (fixed_one) {
                if (fixed_idx >= 0) {
                    // Two literals fixed to 1 -- infeasible.
                    if (failure != nullptr) {
                        *failure = {.clique = current,
                                    .fixed_one = fixed_idx,
                                    .other_one = k,
                                    .crossing = {}};
                    }
                    return false;
                }
                fixed_idx = k;
            } else if (!fixed_zero) {
                ++num_free;
                last_free_idx = k;
            }
        }

        const auto addUpdate = [&](Index k, Real lb, Real ub) {
            const BoundUpdate update{clq.literals[k].var, lb, ub, current, fixed_idx, k};
            if (lb > ub + 1e-8) {
                if (failure != nullptr) {
                    failure->clique = current;
                    failure->fixed_one = fixed_idx;
                    failure->crossing = update;
                }
                return false;
            }
            updates.push_back(update);
            return true;
        };
        if (fixed_idx >= 0) {
            // One literal is fixed to 1: fix all others to 0.
            for (Index k = 0; k < static_cast<Index>(clq.literals.size()); ++k) {
                if (k == fixed_idx)
                    continue;
                const auto& lit = clq.literals[k];
                if (lit.var < 0 || lit.var >= static_cast<Index>(lower.size()))
                    continue;

                Real cur_lb = lower[lit.var];
                Real cur_ub = upper[lit.var];

                // Fix literal to 0:
                //   - non-complemented: set ub = 0
                //   - complemented: set lb = 1
                if (!lit.complemented) {
                    if (cur_ub > 1e-8) {
                        if (!addUpdate(k, cur_lb, 0.0))
                            return false;
                    }
                } else {
                    if (cur_lb < 1.0 - 1e-8) {
                        if (!addUpdate(k, 1.0, cur_ub))
                            return false;
                    }
                }
            }
        } else if (num_free == 1 && clq.is_equality) {
            // Equality clique with one free literal: force it to 1.
            const auto& lit = clq.literals[last_free_idx];
            if (lit.var >= 0 && lit.var < static_cast<Index>(lower.size())) {
                Real cur_lb = lower[lit.var];
                Real cur_ub = upper[lit.var];
                if (!lit.complemented) {
                    if (cur_lb < 1.0 - 1e-8) {
                        if (!addUpdate(last_free_idx, 1.0, cur_ub))
                            return false;
                    }
                } else {
                    if (cur_ub > 1e-8) {
                        if (!addUpdate(last_free_idx, cur_lb, 0.0))
                            return false;
                    }
                }
            }
        } else if (num_free == 0 && clq.is_equality && fixed_idx < 0) {
            // All literals fixed to 0 in an equality clique -- infeasible.
            if (failure != nullptr) {
                failure->clique = current;
            }
            return false;
        }
    }

    return true;
}

std::vector<CliqueTable::Substitution> CliqueTable::findSubstitutions(
    const LpProblem& problem) const {
    std::vector<Substitution> result;

    // Look for 2-cliques that are equalities: x_i + x_j = 1.
    // This means x_i = 1 - x_j, so we can substitute.
    for (const auto& clq : cliques_) {
        if (!clq.is_equality)
            continue;
        if (clq.literals.size() != 2)
            continue;

        const auto& a = clq.literals[0];
        const auto& b = clq.literals[1];

        // For the substitution to be valid, both must be non-complemented
        // binary variables.
        if (a.var < 0 || a.var >= problem.num_cols)
            continue;
        if (b.var < 0 || b.var >= problem.num_cols)
            continue;

        // x_a + x_b = 1 => x_a = 1 - x_b (or vice versa).
        // Eliminate the variable with the higher index.
        if (a.var > b.var) {
            bool comp = !(a.complemented ^ b.complemented);
            result.push_back({a.var, b.var, comp});
        } else {
            bool comp = !(a.complemented ^ b.complemented);
            result.push_back({b.var, a.var, comp});
        }
    }

    return result;
}

void CliqueTable::extendClique(Clique& clique, const ConflictGraph& graph,
                               std::int64_t read_limit) {
    // Greedy extension: repeatedly try to add a neighbor of the first literal
    // that conflicts with all current clique members.
    if (clique.literals.empty())
        return;

    auto& s = scratch_;
    s.mark.resize(static_cast<std::size_t>(graph.numLiterals()), 0);
    s.members.resize(static_cast<std::size_t>(graph.numRows()), 0);
    s.smallest.resize(static_cast<std::size_t>(graph.numRows()), 0.0);
    if (++s.stamp == 0) {
        std::ranges::fill(s.mark, 0U);
        s.stamp = 1;
    }

    // Per row of the graph: how many members it holds, and the smallest
    // coefficient among them.
    std::vector<Index> touched;
    const auto join = [&](Literal lit) {
        s.mark[lit.id()] = s.stamp;  // No candidate from here on.
        Index last = -1;
        for (const auto& [row, coeff] : graph.rowsOf(lit)) {
            if (row == last) {
                continue;  // An entry repeated in the row is one member.
            }
            last = row;
            if (s.members[row]++ == 0) {
                touched.push_back(row);
                s.smallest[row] = coeff;
            } else {
                s.smallest[row] = std::min(s.smallest[row], coeff);
            }
        }
    };
    for (const auto& lit : clique.literals) {
        join(lit);
    }

    s.candidates.clear();
    reads_ += graph.collectNeighbors(clique.literals[0], s.mark, s.stamp, s.candidates);
    for (const Index id : s.candidates) {
        if (reads_ >= read_limit) {
            truncated_ = true;
            break;
        }
        const Literal candidate = Literal::fromId(id);
        const auto rows = graph.rowsOf(candidate);
        reads_ += static_cast<std::int64_t>(rows.size());
        const auto size = static_cast<Index>(clique.literals.size());
        bool conflicts_all = false;
        std::int64_t held = 0;
        for (const auto& [row, coeff] : rows) {
            held += s.members[row];
            if (s.members[row] == size && graph.conflictInRow(row, coeff, s.smallest[row])) {
                conflicts_all = true;
                break;
            }
        }
        // No single row settles it: every member then needs a row of its own
        // with the candidate, which `held` can rule out.
        if (!conflicts_all && held >= size) {
            conflicts_all = std::ranges::all_of(clique.literals, [&](const Literal& lit) {
                reads_ += static_cast<std::int64_t>(rows.size() + graph.rowsOf(lit).size());
                return graph.conflicts(lit, candidate);
            });
        }
        if (conflicts_all) {
            clique.literals.push_back(candidate);
            join(candidate);
        }
    }
    for (const Index row : touched) {
        s.members[row] = 0;
    }
}

void CliqueTable::addClique(Clique clique) {
    if (clique.literals.size() < 2)
        return;

    Index idx = static_cast<Index>(cliques_.size());
    for (const auto& lit : clique.literals) {
        Index id = lit.id();
        if (id >= 0 && id < static_cast<Index>(lit_to_cliques_.size())) {
            lit_to_cliques_[id].push_back(idx);
        }
    }
    num_literals_ += static_cast<std::int64_t>(clique.literals.size());
    cliques_.push_back(std::move(clique));
}

}  // namespace mipx
