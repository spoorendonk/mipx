#include "sub_mip.h"

#include "../heuristics/common.h"
#include "mipx/deadline.h"
#include "mipx/domain.h"
#include "mipx/dual_simplex.h"
#include "mipx/heuristic_runtime.h"
#include "mipx/mip_solver.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <tuple>
#include <unordered_set>
#include <vector>

namespace mipx {

MipResult solveSubMip(const LpProblem& sub, const SubMipSettings& settings,
                      const Deadline& deadline) {
    MipSolver sub_solver;
    sub_solver.setDualRowPriceActualWork(settings.row_price_actual_work);
    sub_solver.setLpOptions(settings.lp_options);
    if (settings.retain_dse) {
        sub_solver.setDualRetainDseWeights(*settings.retain_dse);
    }
    sub_solver.setVerbose(false);
    sub_solver.setPresolve(settings.presolve);
    sub_solver.setCutsEnabled(settings.cuts);
    sub_solver.setNodeLimit(settings.node_limit);
    sub_solver.setGapTolerance(0.0);
    sub_solver.setNumThreads(1);
    sub_solver.setHeuristicMode(HeuristicRuntimeMode::Deterministic);
    sub_solver.setHeuristicSeed(settings.seed);
    sub_solver.setPreRootFeasibilityJumpEnabled(false);
    sub_solver.setPreRootLpFreeEnabled(false);
    sub_solver.setPreRootLpLightEnabled(false);
    sub_solver.setPreRootPortfolioEnabled(false);
    sub_solver.setSubMipRensEnabled(false);
    sub_solver.setIncumbentDive(0);
    // Measured on whole solves only (#764, #766).
    sub_solver.setRootRestart(false);
    sub_solver.setRootCutRemoval(false);
    if (deadline.isSet()) {
        sub_solver.setTimeLimit(deadline.remainingSeconds());
    }
    sub_solver.load(sub);
    return sub_solver.solve();
}

namespace {

// HiGHS 1.16's RENS (HighsPrimalHeuristics::RENS and solveSubMip), at the
// root. Its constants, by their HiGHS names:
constexpr Real kFeasTol = 1e-6;                // mip_feasibility_tolerance
constexpr Real kTargetFixingRate = 0.6;        // determineTargetFixingRate, no observations yet
constexpr Real kMinSubMipFixingRate = 0.1;     // below it HiGHS dives depth-first instead
constexpr Int kMaxBacktracks = 10;             // nbacktracks
constexpr Int kSubMipNodeLimit = 200;          // 200 + num_nodes / 20, num_nodes = 0 at the root
constexpr Int kRetryLpIterationBase = 100000;  // subMipShouldRetry

// A deterministic tie-break, where HiGHS uses HighsHashHelpers::hash.
std::uint64_t mixHash(std::uint64_t x) {
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}

// HiGHS's calcFixVal: keep moving away from the root LP point when the dive
// moved at least 0.4, else round against the objective, else to nearest.
Real calcFixVal(Real rootchange, Real fracval, Real cost) {
    if (rootchange >= 0.4) {
        return std::ceil(fracval);
    }
    if (rootchange <= -0.4) {
        return std::floor(fracval);
    }
    if (cost > 0.0) {
        return std::ceil(fracval);
    }
    if (cost < 0.0) {
        return std::floor(fracval);
    }
    return std::floor(fracval + 0.5);
}

bool isIntegerColumn(VarType type) {
    return type == VarType::Integer || type == VarType::Binary;
}

/// HiGHS's intcols order (setupIntCols): most up-times-down locks first, then
/// most clique implications, then the hash.
std::vector<Index> orderedIntegerColumns(const LpProblem& problem, const CliqueTable* cliques) {
    const Index n = problem.num_cols;
    std::vector<Int> uplocks(n, 0);
    std::vector<Int> downlocks(n, 0);
    for (Index i = 0; i < problem.num_rows; ++i) {
        const bool has_upper = problem.row_upper[i] < kInf;
        const bool has_lower = problem.row_lower[i] > -kInf;
        const auto row = problem.matrix.row(i);
        for (Index k = 0; k < row.size(); ++k) {
            const Index j = row.indices[k];
            const Real a = row.values[k];
            if (a > 0.0) {
                uplocks[j] += has_upper ? 1 : 0;
                downlocks[j] += has_lower ? 1 : 0;
            } else if (a < 0.0) {
                uplocks[j] += has_lower ? 1 : 0;
                downlocks[j] += has_upper ? 1 : 0;
            }
        }
    }
    // HighsCliqueTable::getNumImplications(col, val): one per two-literal
    // clique, (size - 1) * (1 + equality) per larger one.
    const auto implications = [&](Index j, bool value) -> Real {
        if (cliques == nullptr) {
            return 0.0;
        }
        Real count = 0.0;
        for (const Index c : cliques->cliquesOf(Literal{j, !value})) {
            const auto& clique = cliques->clique(c);
            const auto size = static_cast<Real>(clique.literals.size());
            count += size <= 2.0 ? 1.0 : (size - 1.0) * (clique.is_equality ? 2.0 : 1.0);
        }
        return count;
    };

    struct Keyed {
        Real lock_score;
        Real clique_score;
        std::uint64_t hash;
        Index col;
    };
    std::vector<Keyed> keyed;
    for (Index j = 0; j < n; ++j) {
        if (!isIntegerColumn(problem.col_type[j])) {
            continue;
        }
        keyed.push_back({(kFeasTol + uplocks[j]) * (kFeasTol + downlocks[j]),
                         (kFeasTol + implications(j, true)) * (kFeasTol + implications(j, false)),
                         mixHash(static_cast<std::uint64_t>(j)), j});
    }
    std::ranges::sort(keyed, [](const Keyed& a, const Keyed& b) {
        if (a.lock_score != b.lock_score) {
            return a.lock_score > b.lock_score;
        }
        return std::tie(a.clique_score, a.hash, a.col) > std::tie(b.clique_score, b.hash, b.col);
    });
    std::vector<Index> order;
    order.reserve(keyed.size());
    for (const auto& k : keyed) {
        order.push_back(k.col);
    }
    return order;
}

/// HiGHS's HighsSearch, cut down to what RENS uses: a stack of dive nodes,
/// each with the branching decision towards its child and how many of its
/// two children are still open. Every node but the first owns one domain
/// checkpoint, pushed when it was opened.
class RensDive {
public:
    RensDive(DomainPropagator& domain, Index num_int_total)
        : domain_(domain), start_(domain.numChanges()), num_total_(num_int_total) {
        stack_.push_back({});
    }

    [[nodiscard]] bool hasNode() const { return !stack_.empty(); }
    [[nodiscard]] Int depth() const { return static_cast<Int>(stack_.size()); }
    [[nodiscard]] bool infeasible() const { return infeasible_; }
    void cutoffNode() { stack_.back().open = 0; }
    [[nodiscard]] bool currentNodePruned() const { return stack_.back().open == 0; }

    void branchUpwards(Index col, Real lower) { openChild({col, false, lower}); }
    void branchDownwards(Index col, Real upper) { openChild({col, true, upper}); }

    bool propagate() {
        if (!infeasible_) {
            infeasible_ = !domain_.propagate();
        }
        return !infeasible_;
    }

    /// HighsSearch::backtrack: flip the deepest decision with an open other
    /// child, skipping a flip propagation rejects. False once the dive root
    /// is closed, leaving no node.
    bool backtrack() {
        if (stack_.empty()) {
            return false;
        }
        while (true) {
            while (stack_.back().open == 0) {
                if (stack_.size() == 1) {
                    stack_.pop_back();
                    infeasible_ = false;
                    return false;
                }
                stack_.pop_back();
                domain_.popCheckpoint();
                infeasible_ = false;
            }
            Node& node = stack_.back();
            node.open = 0;
            const Decision flipped = flip(node.decision);
            domain_.pushCheckpoint();
            apply(flipped);
            if (infeasible_ || !propagate()) {
                domain_.popCheckpoint();
                infeasible_ = false;
                continue;
            }
            stack_.push_back({});
            return true;
        }
    }

    /// HighsSearch::backtrackUntilDepth: close every node at or below the
    /// target depth, then flip the deepest decision above it still open.
    bool backtrackUntilDepth(Int target) {
        if (stack_.empty()) {
            return false;
        }
        if (depth() >= target) {
            stack_.back().open = 0;
        }
        while (stack_.back().open == 0) {
            stack_.pop_back();
            if (stack_.empty()) {
                infeasible_ = false;
                return false;
            }
            domain_.popCheckpoint();
            infeasible_ = false;
            if (depth() >= target) {
                stack_.back().open = 0;
            }
        }
        Node& node = stack_.back();
        node.open = 0;
        const Decision flipped = flip(node.decision);
        domain_.pushCheckpoint();
        apply(flipped);
        stack_.push_back({});
        return true;
    }

    /// HeuristicNeighbourhood::getFixingRate: the share of the integer
    /// columns unfixed at the start that the dive has fixed.
    Real fixingRate() {
        while (checked_ < domain_.numChanges()) {
            const Index col = domain_.changedColumn(checked_++);
            if (isIntegerColumn(type(col)) && domain_.getLower(col) == domain_.getUpper(col)) {
                fixed_.insert(col);
            }
        }
        return num_total_ > 0 ? static_cast<Real>(fixed_.size()) / static_cast<Real>(num_total_)
                              : 0.0;
    }

    /// HeuristicNeighbourhood::backtracked: count again from the start.
    void neighbourhoodBacktracked() {
        checked_ = start_;
        fixed_.clear();
    }

    void setColumnTypes(std::span<const VarType> types) { types_ = types; }

private:
    struct Decision {
        Index col = -1;
        bool upper = false;  // The child's new bound is an upper bound.
        Real value = 0.0;
    };
    struct Node {
        Decision decision;
        Int open = 2;
    };

    [[nodiscard]] VarType type(Index col) const { return types_[col]; }

    static Decision flip(const Decision& d) {
        // HighsSearch::flipBranchingDecision.
        return d.upper ? Decision{d.col, false, std::ceil(d.value + 0.5)}
                       : Decision{d.col, true, std::floor(d.value - 0.5)};
    }

    void apply(const Decision& d) {
        if (d.upper) {
            domain_.setBound(d.col, domain_.getLower(d.col), d.value);
        } else {
            domain_.setBound(d.col, d.value, domain_.getUpper(d.col));
        }
        if (domain_.getLower(d.col) > domain_.getUpper(d.col) + DomainPropagator::kTol) {
            infeasible_ = true;
        }
    }

    void openChild(const Decision& d) {
        Node& node = stack_.back();
        node.open = 1;
        node.decision = d;
        domain_.pushCheckpoint();
        apply(d);
        stack_.push_back({});
    }

    DomainPropagator& domain_;
    std::span<const VarType> types_;
    std::vector<Node> stack_;
    bool infeasible_ = false;
    std::size_t start_;
    std::size_t checked_ = 0;
    Index num_total_;
    std::unordered_set<Index> fixed_;
};

}  // namespace

void MipSolver::runRootSubMipRens(DualSimplexSolver& lp, std::span<const Real> root_primals,
                                  Int root_lp_iterations, SolutionPool& solutions, Real& incumbent,
                                  std::vector<Real>& best_solution) {
    auto& stats = submip_rens_stats_;
    stats = {};
    const Index n = problem_.num_cols;
    if (problem_.hasNativeSos() || std::cmp_less(root_primals.size(), n)) {
        return;
    }
    for (Index j = 0; j < n; ++j) {
        const VarType t = problem_.col_type[j];
        if (t == VarType::SemiContinuous || t == VarType::SemiInteger) {
            return;
        }
    }

    // The dive starts from the root LP's bounds, its global domain.
    std::vector<Real> global_lower(n);
    std::vector<Real> global_upper(n);
    for (Index j = 0; j < n; ++j) {
        lp.getColBounds(j, global_lower[j], global_upper[j]);
    }
    DomainPropagator domain;
    domain.load(problem_);
    if (cliquePropagationActive()) {
        domain.setCliqueTable(&clique_table_);
    }
    for (Index j = 0; j < n; ++j) {
        domain.setBound(j, global_lower[j], global_upper[j]);
    }
    if (!domain.propagate()) {
        return;
    }

    std::vector<Index> intcols =
        orderedIntegerColumns(problem_, cliquePropagationActive() ? &clique_table_ : nullptr);
    // With every integer column fixed, the dive's first LP settles it.
    std::erase_if(intcols, [&](Index j) { return domain.getLower(j) == domain.getUpper(j); });
    stats.ran = true;

    const auto saved_basis = lp.getBasis();
    std::vector<Real> lp_lower = global_lower;
    std::vector<Real> lp_upper = global_upper;
    // HighsLpRelaxation::flushDomain: the dive LP takes the domain's bounds.
    const auto flushDomain = [&]() {
        for (Index j = 0; j < n; ++j) {
            const Real lo = domain.getLower(j);
            const Real up = domain.getUpper(j);
            if (lo != lp_lower[j] || up != lp_upper[j]) {
                lp.setColBounds(j, lo, up);
                lp_lower[j] = lo;
                lp_upper[j] = up;
            }
        }
    };

    const auto accept = [&](std::vector<Real> point, const char* source) {
        if (!heuristic_detail::isFeasiblePoint(problem_, point)) {
            return;
        }
        const Real objective = heuristic_detail::computeObjective(problem_, point);
        if (!betterObjective(Sense::Minimize, objective, incumbent)) {
            return;
        }
        incumbent = objective;
        best_solution = std::move(point);
        ++stats.incumbents;
        solutions.submit({best_solution, incumbent}, source, 0);
    };

    RensDive heur(domain, static_cast<Index>(intcols.size()));
    heur.setColumnTypes(problem_.col_type);

    // HighsSearch::evaluateNode, for a heuristic search: propagate, solve the
    // LP, prune an infeasible node, one past the cutoff, or an integral one
    // after trying its point. Stops the dive (false) on an LP that neither
    // solves nor proves infeasible.
    std::vector<Real> relaxation;
    std::vector<std::pair<Index, Real>> fractional;
    bool lp_failed = false;
    const auto evaluateNode = [&]() -> bool {
        ++stats.dive_nodes;
        if (!heur.propagate()) {
            heur.cutoffNode();
            return true;
        }
        flushDomain();
        const LpResult result = lp.solve();
        stats.lp_iterations += result.iterations;
        stats.work_units += result.work_units;
        if (result.status == Status::Infeasible) {
            heur.cutoffNode();
            return true;
        }
        if (result.status != Status::Optimal) {
            lp_failed = true;
            return false;
        }
        if (incumbent < kInf && result.objective >= incumbent - heuristic_detail::kObjectiveTol) {
            heur.cutoffNode();
            return true;
        }
        relaxation = lp.getPrimalValues();
        fractional.clear();
        for (const Index j : intcols) {
            if (heuristic_detail::fractionality(relaxation[j]) > kFeasTol) {
                fractional.emplace_back(j, relaxation[j]);
            }
        }
        std::ranges::sort(fractional, {}, &std::pair<Index, Real>::first);
        if (fractional.empty()) {
            std::vector<Real> point = relaxation;
            for (const Index j : intcols) {
                point[j] = std::round(point[j]);
            }
            accept(std::move(point), "submip_rens");
            heur.cutoffNode();
        }
        return true;
    };

    Real maxfixingrate = kTargetFixingRate;
    Real fixingrate = 0.0;
    Int targetdepth = 1;
    Int nbacktracks = -1;
    const Real root_total = static_cast<Real>(root_lp_iterations);

    const DualSimplexOptions sub_lp_options = lpOptions();
    Int num_continuous = 0;
    for (Index j = 0; j < n; ++j) {
        num_continuous += isIntegerColumn(problem_.col_type[j]) ? 0 : 1;
    }
    const auto num_integer = static_cast<Real>(intcols.size());
    // subMipShouldRetry's heuristic LP iterations: the dive's, plus each
    // sub-MIP's scaled by the share of the columns it left unfixed.
    Real retry_iterations = 0.0;

    // HiGHS's `goto retry` loop: each pass dives from the target depth, then
    // solves one sub-MIP.
    while (true) {
        ++nbacktracks;
        heur.neighbourhoodBacktracked();
        if (heur.depth() > targetdepth && !heur.backtrackUntilDepth(targetdepth)) {
            break;
        }

        const Int dive_iterations_before = stats.lp_iterations;
        while (true) {
            if (!evaluateNode()) {
                break;
            }
            if (heur.currentNodePruned()) {
                ++nbacktracks;
                ++stats.backtracks;
                if (!heur.backtrack()) {
                    break;
                }
                heur.neighbourhoodBacktracked();
                continue;
            }

            fixingrate = heur.fixingRate();
            if (fixingrate >= maxfixingrate || nbacktracks >= kMaxBacktracks) {
                break;
            }

            // Branch every integer column to the floor and ceiling of its LP
            // value, until the fixing rate has gone a tenth of the way to 1.
            Int num_branched = 0;
            const Real stop_fixing_rate =
                std::min(1.0 - (1.0 - heur.fixingRate()) * 0.9, maxfixingrate);
            for (const Index i : intcols) {
                if (domain.getLower(i) == domain.getUpper(i)) {
                    continue;
                }
                const Real downval =
                    std::min(std::floor(relaxation[i] + kFeasTol), domain.getUpper(i));
                const Real upval =
                    std::max(std::ceil(relaxation[i] - kFeasTol), domain.getLower(i));
                if (domain.getLower(i) < downval) {
                    ++num_branched;
                    heur.branchUpwards(i, downval);
                    if (!heur.propagate()) {
                        break;
                    }
                }
                if (domain.getUpper(i) > upval) {
                    ++num_branched;
                    heur.branchDownwards(i, upval);
                    if (!heur.propagate()) {
                        break;
                    }
                }
                if (heur.fixingRate() >= stop_fixing_rate) {
                    break;
                }
            }

            // Every column already sits within its floor and ceiling: fix
            // fractional ones, the cheapest roundings first, until they have
            // moved 0.5 in all.
            if (num_branched == 0) {
                const auto fix_value = [&](Index col, Real fracval) {
                    const Real fixval =
                        calcFixVal(fracval - root_primals[col], fracval, problem_.obj[col]);
                    return std::max(domain.getLower(col), std::min(domain.getUpper(col), fixval));
                };
                const auto nfrac = static_cast<std::uint64_t>(fractional.size());
                struct FixCandidate {
                    Real distance;
                    std::uint64_t hash;
                    Index col;
                    Real value;
                };
                std::vector<FixCandidate> candidates;
                candidates.reserve(fractional.size());
                for (const auto& [col, value] : fractional) {
                    candidates.push_back({std::abs(fix_value(col, value) - value),
                                          mixHash((static_cast<std::uint64_t>(col) << 32) + nfrac),
                                          col, value});
                }
                std::ranges::sort(candidates, [](const FixCandidate& a, const FixCandidate& b) {
                    return std::tie(a.distance, a.hash, a.col) <
                           std::tie(b.distance, b.hash, b.col);
                });
                Real change = 0.0;
                for (const auto& c : candidates) {
                    const Real fixval = fix_value(c.col, c.value);
                    if (domain.getLower(c.col) < fixval) {
                        ++num_branched;
                        heur.branchUpwards(c.col, fixval);
                        if (!heur.propagate()) {
                            break;
                        }
                        fixingrate = heur.fixingRate();
                    }
                    if (domain.getUpper(c.col) > fixval) {
                        ++num_branched;
                        heur.branchDownwards(c.col, fixval);
                        if (!heur.propagate()) {
                            break;
                        }
                        fixingrate = heur.fixingRate();
                    }
                    if (fixingrate >= maxfixingrate) {
                        break;
                    }
                    change += std::abs(fixval - c.value);
                    if (change >= 0.5) {
                        break;
                    }
                }
            }
            if (num_branched == 0) {
                break;
            }
        }
        retry_iterations += static_cast<Real>(stats.lp_iterations - dive_iterations_before);

        // An LP the dive could not solve, or no node left (the dive closed
        // the whole neighbourhood), ends the heuristic.
        if (lp_failed || !heur.hasNode()) {
            break;
        }
        fixingrate = heur.fixingRate();
        stats.fixing_rate = fixingrate;
        // Deviation: below this fixing rate HiGHS goes on with a depth-first
        // search of the dive (solveDepthFirst); we stop.
        if (fixingrate < kMinSubMipFixingRate || timeLeft() <= 0.0) {
            break;
        }

        // HighsPrimalHeuristics::solveSubMip on the dive's domain. Deviation:
        // the sub-MIP takes the model's rows, not the root LP's cuts.
        LpProblem sub = problem_;
        for (Index j = 0; j < n; ++j) {
            sub.col_lower[j] = domain.getLower(j);
            sub.col_upper[j] = domain.getUpper(j);
        }
        const MipResult sub_result = solveSubMip(
            sub,
            {.lp_options = sub_lp_options,
             .row_price_actual_work = dual_row_price_actual_work_,
             .retain_dse = dual_retain_dse_weights_,
             .seed = heuristic_seed_ ^ mixHash(static_cast<std::uint64_t>(stats.sub_mips + 1)),
             .node_limit = kSubMipNodeLimit,
             .presolve = true,
             .cuts = true},
            Deadline::after(timeLeft()));
        ++stats.sub_mips;
        stats.sub_mip_nodes += sub_result.nodes;
        stats.lp_iterations += sub_result.lp_iterations;
        stats.work_units += std::max(0.0, sub_result.work_units);
        const Real adjustment = ((1.0 - fixingrate) * num_integer + num_continuous) /
                                std::max(1.0, num_integer + num_continuous);
        retry_iterations += adjustment * static_cast<Real>(sub_result.lp_iterations);

        // The sub-MIP stopped by the deadline ends the heuristic (deviation:
        // HiGHS drops its point, we keep it); one proved infeasible at its
        // root retries with half the fixings; any other result is final.
        if (sub_result.status == Status::TimeLimit) {
            if (!sub_result.solution.empty()) {
                accept(sub_result.solution, "submip_rens");
            }
            break;
        }
        const bool failed = sub_result.status == Status::Infeasible && sub_result.nodes <= 1;
        if (!failed) {
            if (sub_result.status != Status::Infeasible && !sub_result.solution.empty()) {
                accept(sub_result.solution, "submip_rens");
            }
            break;
        }
        // subMipShouldRetry.
        if (retry_iterations > static_cast<Real>(kRetryLpIterationBase) + root_total / 2.0) {
            break;
        }
        targetdepth = heur.depth() / 2;
        if (targetdepth <= 1 || timeLeft() <= 0.0) {
            break;
        }
        maxfixingrate = fixingrate * 0.5;
    }

    for (Index j = 0; j < n; ++j) {
        if (lp_lower[j] != global_lower[j] || lp_upper[j] != global_upper[j]) {
            lp.setColBounds(j, global_lower[j], global_upper[j]);
        }
    }
    lp.setBasis(saved_basis);
}

}  // namespace mipx
