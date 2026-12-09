#include <sgl_kernel/tensor.h>

#define QSA_MARLIN_ROW_DECL __device__ __forceinline__ void marlin_verify_row
#include "marlin_moe/marlin_template.h"

namespace sglang {
namespace {

constexpr int kExpertsPerRow = 8;
constexpr int kAlignedTokens = 64;
constexpr int kLocksPerRow = 512;
constexpr int kScratchFloatsPerRow = 2 * 2048 * kAlignedTokens;
constexpr int kBlocksPerSM = 3;
constexpr int kSMs = 128;
constexpr int kThreads = 128;
constexpr int kSharedBytes = 32768;

template <bool Down>
__global__ void marlin_verify_rows(
    const int4* input, const int4* weight, const int4* scales, int4* output, int4* scratch,
    int* locks, const int* sorted, const int* experts, const int* counts, const float* route_weights, int rows) {
  constexpr int m = Down ? kExpertsPerRow : 1;
  constexpr int n = Down ? 2048 : 1024;
  constexpr int k = Down ? 512 : 2048;
  constexpr int top_k = Down ? 1 : kExpertsPerRow;
  using device::marlin_moe::marlin_verify_row;
  // Keep the B1 grid X and give each row its own locks and FP32 partials.
  // Every CTA is resident even when rows finish at different times.
#pragma unroll 1
  for (int row = 0; row < rows; ++row) {
    marlin_verify_row<nv_bfloat16, host::kU4B8.id(), host::kBFloat16.id(),
                      kThreads, 1, 8, 4, true, 4, 8, false, false, false>(
        input + row * (m * k / 8), weight, output + row * (kExpertsPerRow * n / 8),
        scratch + row * (kScratchFloatsPerRow / 4), nullptr, scales, nullptr,
        nullptr, nullptr, sorted + row * kAlignedTokens, experts + row * kExpertsPerRow,
        counts + row, route_weights + row * kExpertsPerRow, top_k, Down, false,
        k / 128, m, n, k, locks + row * kLocksPerRow, false, false, true, kSharedBytes);
    __syncthreads();
  }
}

}  // namespace

struct QsaMarlinVerify {
  template <bool Down>
  static void run(
      tvm::ffi::TensorView input, tvm::ffi::TensorView weight, tvm::ffi::TensorView scales,
      tvm::ffi::TensorView output, tvm::ffi::TensorView scratch, tvm::ffi::TensorView locks,
      tvm::ffi::TensorView sorted, tvm::ffi::TensorView experts, tvm::ffi::TensorView counts,
      tvm::ffi::TensorView route_weights) {
    using namespace host;
    const int rows = static_cast<int>(sorted.size(0));
    RuntimeCheck(rows >= 3 && rows <= 5, "Marlin verify requires three to five rows");
    const int m = Down ? rows * kExpertsPerRow : rows;
    constexpr int n = Down ? 2048 : 1024;
    constexpr int k = Down ? 512 : 2048;
    auto device = SymbolicDevice{};
    device.set_options<kDLCUDA>();
    TensorMatcher({m, k}).with_dtype<bf16_t>().with_device(device).verify(input);
    TensorMatcher({256, k / 16, 2 * n}).with_dtype<int32_t>().with_device(device).verify(weight);
    TensorMatcher({256, k / 128, n}).with_dtype<bf16_t>().with_device(device).verify(scales);
    TensorMatcher({rows * kExpertsPerRow, n}).with_dtype<bf16_t>().with_device(device).verify(output);
    TensorMatcher({rows, kScratchFloatsPerRow}).with_dtype<fp32_t>().with_device(device).verify(scratch);
    TensorMatcher({rows, kLocksPerRow}).with_dtype<int32_t>().with_device(device).verify(locks);
    TensorMatcher({rows, kAlignedTokens}).with_dtype<int32_t>().with_device(device).verify(sorted);
    TensorMatcher({rows, kExpertsPerRow}).with_dtype<int32_t>().with_device(device).verify(experts);
    TensorMatcher({rows}).with_dtype<int32_t>().with_device(device).verify(counts);
    TensorMatcher({rows, kExpertsPerRow}).with_dtype<fp32_t>().with_device(device).verify(route_weights);

    auto kernel = marlin_verify_rows<Down>;
    RuntimeDeviceCheck(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, kSharedBytes));
    int resident_blocks;
    RuntimeDeviceCheck(
        cudaOccupancyMaxActiveBlocksPerMultiprocessor(&resident_blocks, kernel, kThreads, kSharedBytes));
    RuntimeCheck(resident_blocks >= kBlocksPerSM, "Marlin verify split-K grid must be resident");
    LaunchKernel(kSMs * kBlocksPerSM, kThreads, device.unwrap(), kSharedBytes)(
        kernel, static_cast<const int4*>(input.data_ptr()), static_cast<const int4*>(weight.data_ptr()),
        static_cast<const int4*>(scales.data_ptr()), static_cast<int4*>(output.data_ptr()),
        static_cast<int4*>(scratch.data_ptr()), static_cast<int*>(locks.data_ptr()),
        static_cast<const int*>(sorted.data_ptr()), static_cast<const int*>(experts.data_ptr()),
        static_cast<const int*>(counts.data_ptr()), static_cast<const float*>(route_weights.data_ptr()), rows);
  }
};

}  // namespace sglang
