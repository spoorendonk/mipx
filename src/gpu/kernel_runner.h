#pragma once

#include <cstddef>
#include <memory>
#include <span>
#include <string>

namespace mipx::gpu {

/// Runs one kernel written on layer.h, on one device. Its first argument is a small
/// block of parameters, the others are buffers, in the kernel's order.
class KernelRunner {
public:
    KernelRunner() = default;
    KernelRunner(const KernelRunner&) = delete;
    KernelRunner& operator=(const KernelRunner&) = delete;
    KernelRunner(KernelRunner&&) = delete;
    KernelRunner& operator=(KernelRunner&&) = delete;
    virtual ~KernelRunner() = default;

    [[nodiscard]] virtual std::string deviceName() const = 0;

    /// Zeroed memory that both the CPU and the kernel see, and that lives as long as
    /// this runner. The CPU keeps off it during run(). Throws std::runtime_error when
    /// the device has none left.
    [[nodiscard]] virtual void* allocate(std::size_t bytes) = 0;

    /// Runs `groups` groups of kLanes lanes and waits for them. `buffers` are pointers
    /// allocate() returned. Throws std::runtime_error when the device reports an error.
    virtual void run(std::span<const std::byte> params, std::span<void* const> buffers,
                     unsigned groups) = 0;
};

/// Compiles `source` and runs its kernel function `entry` on the default Metal device.
/// Null when there is no such device; throws std::runtime_error when it does not compile.
/// Defined only in a build with MIPX_USE_METAL.
[[nodiscard]] std::unique_ptr<KernelRunner> makeMetalRunner(const std::string& source,
                                                            const std::string& entry);

}  // namespace mipx::gpu
