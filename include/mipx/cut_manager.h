#pragma once

#include "mipx/core.h"
#include "mipx/cut_pool.h"
#include "mipx/lp_problem.h"
#include "mipx/separators.h"

#include <array>
#include <span>
#include <string>
#include <vector>

namespace mipx {

enum class CutEffortMode {
    Off,
    Conservative,
    Aggressive,
    Auto,
};

struct CutFamilyKpi {
    Int attempted = 0;
    Int generated = 0;
    Int accepted = 0;
    Int rejected = 0;
    Real efficacy_ema = 0.0;
    Real orthogonality_ema = 1.0;
    Real roi_ema = 0.0;
    Real last_round_lp_delta = 0.0;
    double separation_seconds = 0.0;
    double reopt_work = 0.0;
    Int demotions = 0;
    Int promotions = 0;
    bool enabled = true;
    Int empty_retries = 0;  // In a row (CutManager::setRootRetryBackoff).
    Int next_retry = 0;     // The first root round that may retry the family.
};

struct CutRoundPolicy {
    bool run = false;
    Int max_cuts_per_round = 0;
    std::array<bool, static_cast<std::size_t>(CutFamily::Count)> family_enabled{};
    std::array<Int, static_cast<std::size_t>(CutFamily::Count)> per_family_cap{};
};

/// Root cut limits that replace the effort mode's own, each on its own; zero
/// keeps the mode's. The family cap holds for the families the mode runs in
/// full: one the auto mode has demoted, or only probes, keeps its cap of one.
/// `time_share` limits the root cut loop to that share of the solve's time
/// limit, separation and re-solves included: a round after the first starts
/// only while the loop has used less. A root restart's loop takes the same
/// share of the time left when the restart begins. The share leaves time for
/// the root heuristics, which run after the loop (#771); zero sets no share,
/// and an infinite time limit gives it none to take. In the opportunistic
/// mode the clock measures both; in the deterministic one, work at
/// kWorkUnitsPerSecond does, so that the loop ends at the same round every
/// run (#808).
struct RootCutLimits {
    Int rounds = 0;
    Int cuts_per_round = 0;
    Int cuts_per_family = 0;
    double time_share = 0.0;
};

/// The root limits MipSolver takes in the Auto effort mode unless told others:
/// the larger budget, with a fifth of the time limit for the loop (#778).
/// RootCutLimits{} keeps the effort mode's own. With the orthogonal selection,
/// on by default (#874), only the time share holds: treeSizeRootRounds gives
/// the rounds, and nothing limits the cuts per round or family.
inline constexpr RootCutLimits kDefaultRootCutLimits{
    .rounds = 50, .cuts_per_round = 200, .cuts_per_family = 100, .time_share = 0.2};

/// Choose cuts for a root round. Rechecking uses current violation in place of
/// insertion efficacy and age, and applies the quota after family caps. When
/// given a cutoff guide, recheck against both points.
[[nodiscard]] std::vector<Index> selectRootCuts(const CutPool& pool, const CutRoundPolicy& policy,
                                                std::span<const Real> primals,
                                                bool recheck_violation,
                                                std::span<const Real> guide = {});

/// Apply the existing family and age policy to fresh LP rows without rechecking
/// their violation against the current point.
[[nodiscard]] std::vector<Index> selectUninstalledRootCuts(const CutPool& pool,
                                                           const CutRoundPolicy& policy);

/// HiGHS's limit on the rounds of a solve's first root cut loop: twice the
/// square root of the tree size's log2, to which an integer column adds at
/// most 10 (HighsMipSolverData::evaluateRootNode). At least one here.
[[nodiscard]] Int treeSizeRootRounds(const LpProblem& problem);

/// HiGHS's rule for when the root cut loop has stalled
/// (HighsMipSolverData::evaluateRootNode): after three rounds in a row in which
/// the LP point's smoothed movement away from the first root LP's grows by less
/// than 1 %, and the objective's total gain by no more than 0.1 %. Unlike
/// HiGHS's, the sums are in plain double precision, the smallest gain that
/// counts does not follow the feasibility tolerance, and a zero norm is not
/// divided by.
class RootCutStall {
public:
    RootCutStall(std::span<const Real> first_primals, Real first_objective);

    /// Record a round's LP optimum, of a minimization. True once stalled.
    bool record(std::span<const Real> primals, Real objective);

private:
    static constexpr Int kStalledRounds = 3;

    std::vector<Real> first_primals_;
    std::vector<Real> average_direction_;
    Real first_objective_;
    Real last_objective_;
    Real smooth_progress_ = 0.0;
    Int rounds_ = 0;
    Int stalled_ = 0;
};

class CutManager {
public:
    void setMode(CutEffortMode mode) { mode_ = mode; }
    [[nodiscard]] CutEffortMode mode() const { return mode_; }

    void setBaseLimits(Int max_rounds, Int max_cuts_per_round);
    void setRootLimits(const RootCutLimits& limits) { root_limits_ = limits; }
    /// The Auto mode retries a demoted family every fifth root round. With the
    /// backoff, each retry in a row that installs none of the family's cuts
    /// doubles the wait for the next, and an installed cut resets it (#874).
    void setRootRetryBackoff(bool enabled) { root_retry_backoff_ = enabled; }
    void setBudgets(double per_node_budget, double per_round_budget, double global_budget);

    void resetNodeState(bool is_root, Index depth);
    [[nodiscard]] CutRoundPolicy beginRound(Int round, bool is_root, Index depth,
                                            double node_cut_work_used, double global_cut_work_used);

    /// A family's return on investment, which the Auto mode demotes and
    /// promotes it by, is its LP gain per unit of work: its part of
    /// `reopt_work` and the separation work in `separation_stats`. No clock
    /// time enters it, so the policy repeats (#808).
    void recordRound(
        const CutSeparationStats& separation_stats,
        const std::array<Int, static_cast<std::size_t>(CutFamily::Count)>& selected_by_family,
        Real lp_delta, Real orthogonality, double reopt_work, bool is_root, Index depth,
        bool allow_carried_cuts = false);

    [[nodiscard]] bool familyEnabled(CutFamily family) const;
    void setFamilyEnabled(CutFamily family, bool enabled);
    [[nodiscard]] const std::array<CutFamilyKpi, static_cast<std::size_t>(CutFamily::Count)>& kpis()
        const {
        return family_kpis_;
    }
    [[nodiscard]] std::string summarizeState() const;

private:
    [[nodiscard]] static std::size_t familyIndex(CutFamily family) {
        return static_cast<std::size_t>(family);
    }
    void recordRetries(
        const CutSeparationStats& separation_stats,
        const std::array<Int, static_cast<std::size_t>(CutFamily::Count)>& selected_by_family);
    void applyAutoAdjustments(bool is_root, Index depth, bool allow_carried_cuts);
    [[nodiscard]] bool conservativeFamilyEnabled(CutFamily family, bool is_root, Index depth) const;

    CutEffortMode mode_ = CutEffortMode::Auto;
    Int base_max_rounds_ = 20;
    Int base_max_cuts_per_round_ = 50;
    RootCutLimits root_limits_{};
    bool root_retry_backoff_ = false;
    double per_node_work_budget_ = 2.5e5;
    double per_round_work_budget_ = 5.0e4;
    double global_work_budget_ = 1.0e6;
    Int current_round_ = 0;  // The last beginRound's.
    bool node_is_root_ = true;
    Index node_depth_ = 0;

    std::array<CutFamilyKpi, static_cast<std::size_t>(CutFamily::Count)> family_kpis_{};
    static constexpr Int kRetryInterval = 5;
    static constexpr Real kEmaAlpha = 0.35;
    static constexpr Real kDemoteRoi = 1e-7;
    static constexpr Real kPromoteRoi = 2e-6;
};

}  // namespace mipx
