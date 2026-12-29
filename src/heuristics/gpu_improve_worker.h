#pragma once

#include "gpu_improve.h"
#include "mipx/deadline.h"
#include "mipx/heuristics.h"

#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <mutex>
#include <optional>
#include <span>
#include <string>
#include <thread>
#include <vector>

namespace mipx::heuristic_detail {

/// runGpuImprovementSearch in a thread of its own, beside a solve of the same model. It
/// starts at the first point the solve offers and ends at the deadline, at stop() or when
/// it goes out of scope.
///
/// With `calls_per_turn` above 0 the two take turns, so that the clock does not decide which
/// point is there when: the search stops after that many calls until the solve comes to
/// nextTurn(). Points go both ways there alone.
class GpuImproveWorker : private PointExchange {
public:
    /// `problem`: a minimization, and the worker's own copy, as a solve changes its bounds.
    GpuImproveWorker(LpProblem problem, const GpuImproveOptions& options, Deadline deadline,
                     std::int64_t calls_per_turn = 0);
    ~GpuImproveWorker() override;
    GpuImproveWorker(const GpuImproveWorker&) = delete;
    GpuImproveWorker& operator=(const GpuImproveWorker&) = delete;

    /// A point of the solve. Any thread may call it, but not two at once for the first one.
    void offer(const HeuristicSolution& point);
    /// An LP point of the solve, for the search to draw from. Any thread may call it. Kept
    /// when the search has fetched the last one, else only with `replace`: one read of an
    /// atomic otherwise, so a node can call it.
    void offerLpPoint(std::span<const Real> point, bool replace);
    /// The search's best point, if it is better than `objective` and was not taken before.
    /// Any thread may call it: one read of an atomic when there is none.
    [[nodiscard]] std::optional<HeuristicSolution> take(Real objective);
    /// In place of take() with turns: waits until the search has made its calls, gives it what
    /// was offered since the last turn, and lets it go on. Nothing before the search starts.
    [[nodiscard]] std::optional<HeuristicSolution> nextTurn(Real objective);

    /// Waits for the end of the search's next call of the kernel, or of the search. Returns at
    /// once when it never started. Not with turns.
    void waitForCall();
    /// Whether the search has ended, by itself or not.
    [[nodiscard]] bool finished();

    /// Ends the search and waits for its thread, at most for one call of the kernel or for
    /// the kernel's compilation. take() still gives a point left.
    void stop();
    [[nodiscard]] bool started() const { return started_; }
    /// After stop() only.
    [[nodiscard]] const GpuImproveResult& result() const { return result_; }
    /// Why the search failed, empty if it did not. After stop() only.
    [[nodiscard]] const std::string& error() const { return error_; }

private:
    std::optional<HeuristicSolution> fromSolve(Real objective) override;
    void fromSearch(const HeuristicSolution& point) override;
    std::optional<std::vector<Real>> lpPoint() override;
    void run(const HeuristicSolution& start);
    void finish();

    const LpProblem problem_;
    const GpuImproveOptions options_;
    const std::int64_t calls_per_turn_;
    std::atomic<bool> stop_ = false;
    const Deadline deadline_;
    bool started_ = false;

    std::mutex mutex_;
    std::condition_variable called_;
    std::optional<HeuristicSolution> offered_;  // Guarded, as all down to finished_.
    std::optional<std::vector<Real>> lp_point_;
    std::optional<HeuristicSolution> turn_offered_;  // Of the solve's last turn.
    std::optional<std::vector<Real>> turn_lp_point_;
    bool turn_over_ = false;  // The search waits for the solve.
    std::optional<HeuristicSolution> found_;
    std::int64_t calls_ = 0;
    bool finished_ = false;
    std::atomic<Real> found_objective_ = kInf;  // Of found_, kInf without one.
    std::atomic<bool> has_lp_point_ = false;

    GpuImproveResult result_;
    std::string error_;
    std::thread thread_;
};

}  // namespace mipx::heuristic_detail
