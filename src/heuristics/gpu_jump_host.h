#pragma once

#include "../gpu/kernel_runner.h"
#include "gpu_jump.h"
#include "gpu_jump_kernel.h"
#include "mipx/lp_problem.h"

#include <array>
#include <cstddef>
#include <memory>
#include <span>
#include <vector>

namespace mipx::heuristic_detail {

/// Runs the kernel of gpu_jump_kernel.h on `device`. Null when there is no such device.
std::unique_ptr<gpu::KernelRunner> makeJumpRunner(JumpDevice device);

/// A model and searches on it, in memory that the CPU and the kernel share. The CPU keeps
/// off it during run(). `problem` and `runner` must outlive this.
class JumpHost {
public:
    /// A column the searches move.
    struct Column {
        Index index;  ///< In the model.
        gpu::FloatPair lower;
        gpu::FloatPair upper;
        bool integral;
    };

    JumpHost(const LpProblem& problem, gpu::KernelRunner& runner)
        : problem_(problem), runner_(runner) {}

    /// Copies the model and makes room for `searches`, or as many as `max_bytes` hold.
    /// False: the kernel cannot hold the model, or a column has no value within its bounds.
    [[nodiscard]] bool setUp(Index searches, std::size_t max_bytes);

    [[nodiscard]] Index searches() const { return searches_; }
    [[nodiscard]] std::span<const Column> columns() const { return columns_; }
    /// Per column of the model: its place in columns(), or -1 for a constant.
    [[nodiscard]] std::span<const Index> places() const { return place_; }
    /// Per column of the model: its value when it is a constant, else 0.
    [[nodiscard]] std::span<const Real> constants() const { return fixed_; }

    /// Puts column c of columns() of search s at the value nearest to x within its bounds.
    void setValue(Index s, std::size_t c, double x);
    /// Begins search s from the values it has, as start number `number`, with weights of 1.
    void begin(Index s, gpu::uint number, gpu::FloatPair cutoff = {.hi = 0.0F, .lo = 0.0F},
               float objective_weight = 0.0F);
    /// The point search s is at, one value per column of the model.
    [[nodiscard]] std::vector<Real> point(Index s) const;
    [[nodiscard]] gpu::JumpStatus& status(Index s) { return status_[s]; }

    /// One call of the kernel for every search.
    void run(const gpu::JumpParams& params);

private:
    template <typename T>
    T* allocate(std::size_t slot, std::size_t count) {
        void* memory = runner_.allocate(count * sizeof(T));
        buffers_[slot] = memory;
        return static_cast<T*>(memory);
    }
    bool chooseColumns();
    void copyMatrix();
    void copySides();

    const LpProblem& problem_;
    gpu::KernelRunner& runner_;
    std::vector<Column> columns_;
    std::vector<Real> fixed_;
    std::vector<Index> place_;
    std::array<void*, 17> buffers_{};
    gpu::FloatPair* value_ = nullptr;
    float* weight_ = nullptr;
    gpu::JumpStatus* status_ = nullptr;
    Index searches_ = 0;
};

/// The pair nearest to `value`; infinite when it is beyond a float's range.
[[nodiscard]] gpu::FloatPair toPair(double value);
[[nodiscard]] double toReal(gpu::FloatPair p);

}  // namespace mipx::heuristic_detail
