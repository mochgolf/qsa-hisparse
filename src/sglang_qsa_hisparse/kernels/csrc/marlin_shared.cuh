#include "marlin_verify.cuh"

namespace sglang {
namespace {

// Full warp, one lane per (row, top-k slot). Each bucket contains at most
// one token from each row. Pad the other positions with the invalid id 32.
template <bool Down>
__device__ __forceinline__ void pack_experts(int expert, int rank, int* sorted, int* experts, int* counts) {
  constexpr unsigned full = 0xffffffffu;
  const int lane = threadIdx.x;
  const unsigned earlier = (1u << lane) - 1;
  // Gate/up has 256 K-tiles per expert and stripes of six. The start
  // within a stripe repeats every three experts. Down uses 128 and four.
  const int phase = Down ? 0 : rank % 3;
  const unsigned peers = __match_any_sync(full, expert * 3 + phase);
  const unsigned match = __popc(peers) <= 8 ? peers : (1u << lane);
  const int offset = __popc(match & earlier);
  const unsigned leaders = __ballot_sync(full, offset == 0);
  const unsigned same_phase = __match_any_sync(full, phase);
  const int first = __ffs(match) - 1;
  const unsigned prior = (1u << first) - 1;
  const int group = phase + (Down ? 1 : 3) * __popc(leaders & same_phase & prior);
  for (int i = lane; i < 36 * 8; i += 32) sorted[i] = 32;
  for (int i = lane; i < 36; i += 32) experts[i] = 0;
  __syncwarp();
  sorted[group * 8 + offset] = lane;
  if (offset == 0) experts[group] = expert;
  const int total = __reduce_max_sync(full, group + 1);
  // The original 8-expert split-K partition holds for 7..9 gate groups
  // and 7..12 down groups. A short final wave needs padding to seven.
  constexpr int width = Down ? 12 : 9;
  if (lane < 4) {
    const int live = total - lane * width;
    counts[lane] = live <= 0 ? 0 : 8 * min(width, max(7, live));
  }
}

__global__ void align_shared_routes(const int* ids, int* sorted, int* experts, int* counts) {
  const int lane = threadIdx.x;
  const int id = ids[lane];
  int rank = 0;
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    const int other = __shfl_sync(0xffffffffu, id, i, 8);
    rank += other < id || (other == id && i < lane % 8);
  }
  pack_experts<false>(id, rank, sorted, experts, counts);
  pack_experts<true>(id, rank, sorted + 288, experts + 36, counts + 4);
}

constexpr int kSharedScratch = 16 * 128 * 192;

template <bool Down>
__global__ void shared_marlin_verify(
    const int4* input, const int4* weight, const int4* scales, int4* output, int4* scratch,
    int* locks, const int* sorted, const int* experts, const int* counts, const float* route_weights) {
  constexpr int width = Down ? 12 : 9;
  constexpr int n = Down ? 2048 : 1024;
  constexpr int k = Down ? 512 : 2048;
  using device::marlin_moe::marlin_verify_row;
#pragma unroll 1
  for (int i = 0; i < 36 / width; ++i) {
    if (counts[i] == 0) break;
    marlin_verify_row<nv_bfloat16, host::kU4B8.id(), host::kBFloat16.id(),
                      kThreads, 1, 8, 4, true, 4, 8, false, false, false>(
        input, weight, output, scratch + i * (kSharedScratch / 4),
        nullptr, scales, nullptr, nullptr, nullptr, sorted + i * width * 8, experts + i * width,
        counts + i, route_weights, Down ? 1 : 8, Down, false,
        k / 128, Down ? 32 : 4, n, k, locks + i * kLocksPerRow, false, false, true, kSharedBytes);
    __syncthreads();
  }
}

}  // namespace

struct QsaSharedMarlin {
  static void align(tvm::ffi::TensorView ids, tvm::ffi::TensorView sorted,
                    tvm::ffi::TensorView experts, tvm::ffi::TensorView counts) {
    using namespace host;
    auto device = SymbolicDevice{};
    device.set_options<kDLCUDA>();
    TensorMatcher({4, 8}).with_dtype<int32_t>().with_device(device).verify(ids);
    TensorMatcher({2, 288}).with_dtype<int32_t>().with_device(device).verify(sorted);
    TensorMatcher({2, 36}).with_dtype<int32_t>().with_device(device).verify(experts);
    TensorMatcher({2, 4}).with_dtype<int32_t>().with_device(device).verify(counts);
    LaunchKernel(1, 32, device.unwrap(), 0)(align_shared_routes, static_cast<const int*>(ids.data_ptr()),
        static_cast<int*>(sorted.data_ptr()), static_cast<int*>(experts.data_ptr()), static_cast<int*>(counts.data_ptr()));
  }

  template <bool Down>
  static void run(
      tvm::ffi::TensorView input, tvm::ffi::TensorView weight, tvm::ffi::TensorView scales,
      tvm::ffi::TensorView output, tvm::ffi::TensorView scratch, tvm::ffi::TensorView locks,
      tvm::ffi::TensorView sorted, tvm::ffi::TensorView experts, tvm::ffi::TensorView counts,
      tvm::ffi::TensorView route_weights) {
    using namespace host;
    constexpr int n = Down ? 2048 : 1024;
    constexpr int k = Down ? 512 : 2048;
    auto device = SymbolicDevice{};
    device.set_options<kDLCUDA>();
    TensorMatcher({Down ? 32 : 4, k}).with_dtype<bf16_t>().with_device(device).verify(input);
    TensorMatcher({256, k / 16, 2 * n}).with_dtype<int32_t>().with_device(device).verify(weight);
    TensorMatcher({256, k / 128, n}).with_dtype<bf16_t>().with_device(device).verify(scales);
    TensorMatcher({32, n}).with_dtype<bf16_t>().with_device(device).verify(output);
    TensorMatcher({4, kSharedScratch}).with_dtype<fp32_t>().with_device(device).verify(scratch);
    TensorMatcher({4, kLocksPerRow}).with_dtype<int32_t>().with_device(device).verify(locks);
    TensorMatcher({2, 288}).with_dtype<int32_t>().with_device(device).verify(sorted);
    TensorMatcher({2, 36}).with_dtype<int32_t>().with_device(device).verify(experts);
    TensorMatcher({2, 4}).with_dtype<int32_t>().with_device(device).verify(counts);
    TensorMatcher({4, 8}).with_dtype<fp32_t>().with_device(device).verify(route_weights);
    auto kernel = shared_marlin_verify<Down>;
    RuntimeDeviceCheck(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, kSharedBytes));
    int resident;
    RuntimeDeviceCheck(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&resident, kernel, kThreads, kSharedBytes));
    RuntimeCheck(resident >= kBlocksPerSM, "Shared Marlin grid must be resident");
    LaunchKernel(kSMs * kBlocksPerSM, kThreads, device.unwrap(), kSharedBytes)(
        kernel, static_cast<const int4*>(input.data_ptr()), static_cast<const int4*>(weight.data_ptr()),
        static_cast<const int4*>(scales.data_ptr()), static_cast<int4*>(output.data_ptr()),
        static_cast<int4*>(scratch.data_ptr()), static_cast<int*>(locks.data_ptr()),
        static_cast<const int*>(sorted.data_ptr()) + (Down ? 288 : 0),
        static_cast<const int*>(experts.data_ptr()) + (Down ? 36 : 0),
        static_cast<const int*>(counts.data_ptr()) + (Down ? 4 : 0),
        static_cast<const float*>(route_weights.data_ptr()));
  }
};
}  // namespace sglang
