#include "gpu_jump_host.h"

#include "common.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <string>

namespace mipx::heuristic_detail {

#if defined(MIPX_HAS_METAL)
/// layer.h and gpu_jump_kernel.h as one text, written by CMake.
extern const char* const kGpuJumpSource;
#endif

using gpu::FloatPair;
using gpu::JumpStatus;
using gpu::uint;

double toReal(FloatPair p) {
    return static_cast<double>(p.hi) + static_cast<double>(p.lo);
}

FloatPair toPair(double value) {
    if (!(std::abs(value) <= 3.4e38)) {
        return {.hi = std::copysign(std::numeric_limits<float>::infinity(),
                                    static_cast<float>(value > 0.0 ? 1.0 : -1.0)),
                .lo = 0.0F};
    }
    const auto high = static_cast<float>(value);
    return {.hi = high, .lo = static_cast<float>(value - high)};
}

namespace {

/// The least pair not below `value`, or the largest not above it: a column's bound moves
/// inward, so that a value at the pair is within the bound.
FloatPair toPairInward(double value, bool is_lower) {
    FloatPair p = toPair(value);
    if (!gpu::isFinite(p)) {
        return p;
    }
    const float toward =
        is_lower ? std::numeric_limits<float>::infinity() : -std::numeric_limits<float>::infinity();
    while (is_lower ? toReal(p) < value : toReal(p) > value) {
        p = gpu::quickTwoSum(p.hi, std::nextafter(p.lo, toward));
    }
    return p;
}

/// The kernel on the CPU, one group after the other.
class CpuRunner final : public gpu::KernelRunner {
public:
    [[nodiscard]] std::string deviceName() const override { return "CPU lanes"; }

    [[nodiscard]] void* allocate(std::size_t bytes) override {
        memory_.push_back(std::make_unique<std::uint64_t[]>(bytes / sizeof(std::uint64_t) + 1));
        return memory_.back().get();
    }

    void run(std::span<const std::byte> params, std::span<void* const> buffers,
             unsigned groups) override {
        gpu::JumpParams p;
        std::memcpy(&p, params.data(), sizeof(p));
        const auto uints = [&](std::size_t k) { return static_cast<uint*>(buffers[k]); };
        const auto pairs = [&](std::size_t k) { return static_cast<FloatPair*>(buffers[k]); };
        const gpu::JumpModel model{.row_start = uints(0),
                                   .row_index = uints(1),
                                   .row_value = pairs(2),
                                   .col_start = uints(3),
                                   .col_index = uints(4),
                                   .col_value = pairs(5),
                                   .row_lower = pairs(6),
                                   .row_upper = pairs(7),
                                   .col_lower = pairs(8),
                                   .col_upper = pairs(9),
                                   .col_integral = uints(10)};
        auto* status = static_cast<JumpStatus*>(buffers[16]);
        auto memory = std::make_unique<gpu::JumpGroup>();
        for (unsigned g = 0; g < groups; ++g) {
            const std::size_t rows = static_cast<std::size_t>(g) * p.num_rows;
            const gpu::JumpState state{
                .value = pairs(11) + static_cast<std::size_t>(g) * p.num_cols,
                .activity = pairs(12) + rows,
                .weight = static_cast<float*>(buffers[13]) + 2 * rows,
                .violated = uints(14) + rows,
                .position = uints(15) + rows,
                .cutoff_row = p.cutoff_row,
                .cutoff = status[g].cutoff,
                .objective_weight = status[g].objective_weight};
            gpu::feasibilityJump({.group = g, .lane = 0}, p, model, state, status + g,
                                 memory.get());
        }
    }

private:
    std::vector<std::unique_ptr<std::uint64_t[]>> memory_;
};

}  // namespace

std::unique_ptr<gpu::KernelRunner> makeJumpRunner(JumpDevice device) {
    if (device == JumpDevice::CpuLanes) {
        return std::make_unique<CpuRunner>();
    }
#if defined(MIPX_HAS_METAL)
    return gpu::makeMetalRunner(kGpuJumpSource, "feasibilityJumpMain");
#else
    return nullptr;
#endif
}

bool JumpHost::setUp(Index searches, std::size_t max_bytes) {
    if (hasAdvancedModelFeatures(problem_) || !chooseColumns()) {
        return false;
    }
    copyMatrix();
    copySides();
    const std::size_t rows = problem_.num_rows;
    const std::size_t cols = columns_.size();
    const std::size_t bytes = cols * sizeof(FloatPair) +
                              rows * (sizeof(FloatPair) + 2 * sizeof(float) + 2 * sizeof(uint)) +
                              sizeof(JumpStatus);
    const std::size_t fit = std::max<std::size_t>(1, max_bytes / bytes);
    searches_ = static_cast<Index>(
        std::min<std::size_t>(fit, static_cast<std::size_t>(std::max(1, searches))));
    const std::size_t n = searches_;
    value_ = allocate<FloatPair>(11, n * cols);
    allocate<FloatPair>(12, n * rows);
    weight_ = allocate<float>(13, 2 * n * rows);
    allocate<uint>(14, n * rows);
    allocate<uint>(15, n * rows);
    status_ = allocate<JumpStatus>(16, n);
    return true;
}

bool JumpHost::chooseColumns() {
    fixed_.assign(problem_.num_cols, 0.0);
    place_.assign(problem_.num_cols, -1);
    for (Index j = 0; j < problem_.num_cols; ++j) {
        double lower = problem_.col_lower[j];
        double upper = problem_.col_upper[j];
        const bool integral = problem_.col_type[j] != VarType::Continuous;
        if (integral) {
            lower = std::ceil(lower - kFeasTol);
            upper = std::floor(upper + kFeasTol);
        }
        if (!(lower <= upper)) {
            return false;
        }
        const FloatPair low = toPairInward(lower, true);
        const FloatPair high = toPairInward(upper, false);
        if (!gpu::less(low, high)) {
            fixed_[j] = lower;
            continue;
        }
        place_[j] = static_cast<Index>(columns_.size());
        columns_.push_back({.index = j, .lower = low, .upper = high, .integral = integral});
    }
    return true;
}

void JumpHost::copyMatrix() {
    const auto& matrix = problem_.matrix;
    std::vector<uint> col_count(columns_.size() + 1, 0);
    std::size_t entries = 0;
    const auto forEachEntry = [&](auto&& visit) {
        for (Index i = 0; i < problem_.num_rows; ++i) {
            const auto row = matrix.row(i);
            for (Index k = 0; k < row.size(); ++k) {
                if (place_[row.indices[k]] >= 0 && row.values[k] != 0.0) {
                    visit(i, place_[row.indices[k]], row.values[k]);
                }
            }
        }
    };
    forEachEntry([&](Index, Index c, Real) {
        ++col_count[c + 1];
        ++entries;
    });
    auto* row_start = allocate<uint>(0, static_cast<std::size_t>(problem_.num_rows) + 1);
    auto* row_index = allocate<uint>(1, entries);
    auto* row_value = allocate<FloatPair>(2, entries);
    auto* col_start = allocate<uint>(3, columns_.size() + 1);
    auto* col_index = allocate<uint>(4, entries);
    auto* col_value = allocate<FloatPair>(5, entries);
    for (std::size_t c = 0; c < columns_.size(); ++c) {
        col_count[c + 1] += col_count[c];
    }
    std::ranges::copy(col_count, col_start);
    uint next = 0;
    forEachEntry([&](Index i, Index c, Real value) {
        const FloatPair pair = toPair(value);
        row_index[next] = static_cast<uint>(c);
        row_value[next] = pair;
        row_start[i + 1] = ++next;
        const uint at = col_count[c]++;
        col_index[at] = static_cast<uint>(i);
        col_value[at] = pair;
    });
    for (Index i = 0; i < problem_.num_rows; ++i) {
        row_start[i + 1] = std::max(row_start[i + 1], row_start[i]);
    }
}

void JumpHost::copySides() {
    auto* row_lower = allocate<FloatPair>(6, problem_.num_rows);
    auto* row_upper = allocate<FloatPair>(7, problem_.num_rows);
    for (Index i = 0; i < problem_.num_rows; ++i) {
        const auto row = problem_.matrix.row(i);
        double constant = 0.0;
        for (Index k = 0; k < row.size(); ++k) {
            if (place_[row.indices[k]] < 0) {
                constant += row.values[k] * fixed_[row.indices[k]];
            }
        }
        row_lower[i] = toPair(problem_.row_lower[i] - constant);
        row_upper[i] = toPair(problem_.row_upper[i] - constant);
    }
    auto* col_lower = allocate<FloatPair>(8, columns_.size());
    auto* col_upper = allocate<FloatPair>(9, columns_.size());
    auto* col_integral = allocate<uint>(10, columns_.size());
    for (std::size_t c = 0; c < columns_.size(); ++c) {
        col_lower[c] = columns_[c].lower;
        col_upper[c] = columns_[c].upper;
        col_integral[c] = columns_[c].integral ? 1 : 0;
    }
}

void JumpHost::setValue(Index s, std::size_t c, double x) {
    const Column& column = columns_[c];
    FloatPair pair = toPair(x);
    if (gpu::less(pair, column.lower)) {
        pair = column.lower;
    } else if (gpu::less(column.upper, pair)) {
        pair = column.upper;
    }
    value_[static_cast<std::size_t>(s) * columns_.size() + c] = pair;
}

void JumpHost::begin(Index s, uint number, FloatPair cutoff, float objective_weight) {
    const std::size_t rows = problem_.num_rows;
    std::fill_n(weight_ + 2 * rows * static_cast<std::size_t>(s), 2 * rows, 1.0F);
    status_[s] = {.step = 0,
                  .start = number,
                  .active = 1,
                  .num_violated = 0,
                  .minima = 0,
                  .work = 0,
                  .cutoff = cutoff,
                  .objective_weight = objective_weight,
                  .cost = 0.0F};
}

std::vector<Real> JumpHost::point(Index s) const {
    std::vector<Real> x = fixed_;
    const FloatPair* values = value_ + static_cast<std::size_t>(s) * columns_.size();
    for (std::size_t c = 0; c < columns_.size(); ++c) {
        x[columns_[c].index] = toReal(values[c]);
    }
    return x;
}

void JumpHost::run(const gpu::JumpParams& params) {
    runner_.run(std::as_bytes(std::span(&params, 1)), buffers_, static_cast<unsigned>(searches_));
}

}  // namespace mipx::heuristic_detail
