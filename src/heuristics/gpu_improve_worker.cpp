#include "gpu_improve_worker.h"

#include "common.h"

#include <exception>
#include <system_error>
#include <utility>

namespace mipx::heuristic_detail {

GpuImproveWorker::GpuImproveWorker(LpProblem problem, const GpuImproveOptions& options,
                                   Deadline deadline, std::int64_t calls_per_turn)
    : problem_(std::move(problem)),
      options_(options),
      calls_per_turn_(calls_per_turn),
      deadline_(deadline.orStop(&stop_)) {}

GpuImproveWorker::~GpuImproveWorker() {
    stop();
}

void GpuImproveWorker::offer(const HeuristicSolution& point) {
    if (!started_) {
        // The search needs a point of the model by its own check.
        if (stop_.load() || !isFeasiblePoint(problem_, point.values)) {
            return;
        }
        started_ = true;
        try {
            thread_ = std::thread([this, point] { run(point); });
        } catch (const std::system_error& e) {
            error_ = e.what();  // As for an exception in the thread.
            finish();
        }
        return;
    }
    const std::lock_guard lock(mutex_);
    if (!offered_ || point.objective < offered_->objective) {
        offered_ = point;
    }
}

void GpuImproveWorker::offerLpPoint(std::span<const Real> point, bool replace) {
    if (has_lp_point_.load() && !replace) {
        return;
    }
    const std::lock_guard lock(mutex_);
    lp_point_.emplace(point.begin(), point.end());
    has_lp_point_ = true;
}

std::optional<std::vector<Real>> GpuImproveWorker::lpPoint() {
    if (calls_per_turn_ > 0) {
        const std::lock_guard lock(mutex_);
        return std::exchange(turn_lp_point_, std::nullopt);
    }
    if (!has_lp_point_.load()) {
        return std::nullopt;
    }
    const std::lock_guard lock(mutex_);
    has_lp_point_ = false;
    return std::exchange(lp_point_, std::nullopt);
}

std::optional<HeuristicSolution> GpuImproveWorker::take(Real objective) {
    if (!(found_objective_.load() < objective)) {
        return std::nullopt;
    }
    const std::lock_guard lock(mutex_);
    found_objective_ = kInf;
    return std::exchange(found_, std::nullopt);
}

std::optional<HeuristicSolution> GpuImproveWorker::nextTurn(Real objective) {
    if (!started_) {
        return std::nullopt;
    }
    std::optional<HeuristicSolution> point;
    {
        std::unique_lock lock(mutex_);
        called_.wait(lock, [this] { return finished_ || turn_over_; });
        if (found_objective_.load() < objective) {
            found_objective_ = kInf;
            point = std::exchange(found_, std::nullopt);
        }
        turn_offered_ = std::exchange(offered_, std::nullopt);
        turn_lp_point_ = std::exchange(lp_point_, std::nullopt);
        has_lp_point_ = false;
        turn_over_ = false;
    }
    called_.notify_all();
    return point;
}

void GpuImproveWorker::waitForCall() {
    if (!started_) {
        return;
    }
    std::unique_lock lock(mutex_);
    called_.wait(lock, [this, seen = calls_] { return finished_ || calls_ > seen; });
}

bool GpuImproveWorker::finished() {
    const std::lock_guard lock(mutex_);
    return finished_;
}

void GpuImproveWorker::finish() {
    {
        const std::lock_guard lock(mutex_);
        finished_ = true;
    }
    called_.notify_all();
}

void GpuImproveWorker::stop() {
    {
        const std::lock_guard lock(mutex_);  // Or a search about to wait would miss it.
        stop_ = true;
    }
    called_.notify_all();
    if (thread_.joinable()) {
        thread_.join();
    }
}

std::optional<HeuristicSolution> GpuImproveWorker::fromSolve(Real objective) {
    // The search asks once a call, after it has handed out the call's points.
    std::optional<HeuristicSolution> point;
    {
        std::unique_lock lock(mutex_);
        ++calls_;
        if (calls_per_turn_ > 0) {
            if (calls_ % calls_per_turn_ == 0) {
                turn_over_ = true;
                called_.notify_all();
                called_.wait(lock, [this] { return !turn_over_ || stop_.load(); });
                // Often the search's own point of the turn before, which it has since beaten.
                if (turn_offered_ && turn_offered_->objective < objective) {
                    point = std::move(turn_offered_);
                }
                turn_offered_.reset();
            }
        } else if (offered_ && offered_->objective < objective) {
            point = std::exchange(offered_, std::nullopt);
        }
    }
    called_.notify_all();
    return point;
}

void GpuImproveWorker::fromSearch(const HeuristicSolution& point) {
    const std::lock_guard lock(mutex_);
    found_ = point;  // Better than the one before.
    found_objective_ = point.objective;
}

void GpuImproveWorker::run(const HeuristicSolution& start) {
    try {
        result_ = runGpuImprovementSearch(problem_, start.values, options_, deadline_, this);
    } catch (const std::exception& e) {
        error_ = e.what();  // The solve goes on without the search.
    }
    finish();
}

}  // namespace mipx::heuristic_detail
