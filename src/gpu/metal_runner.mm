#include "kernel_runner.h"
#include "layer.h"

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <cstring>
#include <stdexcept>
#include <unordered_map>

namespace mipx::gpu {
namespace {

[[noreturn]] void fail(const std::string& what, NSError* error) {
    const char* why = error == nil ? "no reason given" : error.localizedDescription.UTF8String;
    throw std::runtime_error("Metal: " + what + ": " + why);
}

class MetalRunner final : public KernelRunner {
public:
    MetalRunner(id<MTLDevice> device, const std::string& source, const std::string& entry)
        : device_(device), queue_([device newCommandQueue]) {
        @autoreleasepool {
            // layer.h's pairs of floats need every operation rounded as written.
            MTLCompileOptions* options = [MTLCompileOptions new];
            options.languageVersion = MTLLanguageVersion3_2;
            options.mathMode = MTLMathModeSafe;
            options.mathFloatingPointFunctions = MTLMathFloatingPointFunctionsPrecise;
            NSError* error = nil;
            id<MTLLibrary> library = [device_ newLibraryWithSource:@(source.c_str())
                                                           options:options
                                                             error:&error];
            if (library == nil) {
                fail("the kernel does not compile", error);
            }
            id<MTLFunction> function = [library newFunctionWithName:@(entry.c_str())];
            if (function == nil) {
                fail("no kernel function " + entry, nil);
            }
            pipeline_ = [device_ newComputePipelineStateWithFunction:function error:&error];
            if (pipeline_ == nil) {
                fail("no pipeline for " + entry, error);
            }
            if (pipeline_.maxTotalThreadsPerThreadgroup < kLanes) {
                fail("the device runs too few lanes in a group", nil);
            }
        }
    }

    [[nodiscard]] std::string deviceName() const override { return device_.name.UTF8String; }

    [[nodiscard]] void* allocate(std::size_t bytes) override {
        // A buffer cannot be empty, and an unused one still needs an address.
        const std::size_t size = bytes == 0 ? 4 : bytes;
        id<MTLBuffer> buffer = [device_ newBufferWithLength:size
                                                    options:MTLResourceStorageModeShared];
        if (buffer == nil) {
            fail("no buffer of " + std::to_string(size) + " bytes", nil);
        }
        std::memset(buffer.contents, 0, size);
        buffers_[buffer.contents] = buffer;
        return buffer.contents;
    }

    void run(std::span<const std::byte> params, std::span<void* const> buffers,
             unsigned groups) override {
        @autoreleasepool {
            id<MTLCommandBuffer> commands = [queue_ commandBuffer];
            id<MTLComputeCommandEncoder> encoder = [commands computeCommandEncoder];
            [encoder setComputePipelineState:pipeline_];
            [encoder setBytes:params.data() length:params.size() atIndex:0];
            for (std::size_t k = 0; k < buffers.size(); ++k) {
                [encoder setBuffer:buffers_.at(buffers[k]) offset:0 atIndex:k + 1];
            }
            [encoder dispatchThreadgroups:MTLSizeMake(groups, 1, 1)
                    threadsPerThreadgroup:MTLSizeMake(kLanes, 1, 1)];
            [encoder endEncoding];
            [commands commit];
            [commands waitUntilCompleted];
            if (commands.status != MTLCommandBufferStatusCompleted) {
                fail("the kernel stopped", commands.error);
            }
        }
    }

private:
    id<MTLDevice> device_;
    id<MTLCommandQueue> queue_;
    id<MTLComputePipelineState> pipeline_;
    std::unordered_map<void*, id<MTLBuffer>> buffers_;
};

}  // namespace

std::unique_ptr<KernelRunner> makeMetalRunner(const std::string& source, const std::string& entry) {
    id<MTLDevice> device = MTLCreateSystemDefaultDevice();
    if (device == nil) {
        return nullptr;
    }
    return std::make_unique<MetalRunner>(device, source, entry);
}

}  // namespace mipx::gpu
