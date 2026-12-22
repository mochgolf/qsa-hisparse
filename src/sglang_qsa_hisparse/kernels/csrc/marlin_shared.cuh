#include "marlin_verify.cuh"

namespace sglang {
namespace {

// Gate/up keeps the original sorted per-row split-K. Down has four
// K-tiles per stripe for any wave of 7..12 groups. Pack identical experts
// across rows only here, using the original route numbers as destinations.
__global__ void align_shared_routes(const int* ids, int* sorted, int* experts, int* counts) {
  constexpr unsigned full = 0xffffffffu;
  const int lane = threadIdx.x;
  const int id = ids[lane];
  int rank = 0;
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    const int other = __shfl_sync(full, id, i, 8);
    rank += other < id || (other == id && i < lane % 8);
  }
  const int slot = (lane / 8) * 8 + rank;
  for (int i = 0; i < 8; ++i) sorted[slot * 8 + i] = i == 0 ? lane % 8 : 8;
  experts[slot] = id;
  if (lane < 4) counts[lane] = 64;

  sorted += 288;
  experts += 36;
  counts += 4;
  const unsigned peers = __match_any_sync(full, id);
  const unsigned mask = __popc(peers) <= 8 ? peers : (1u << lane);
  const int offset = __popc(mask & ((1u << lane) - 1));
  const unsigned leaders = __ballot_sync(full, offset == 0);
  const int group = __popc(leaders & ((1u << (__ffs(mask) - 1)) - 1));
  const int total = __popc(leaders);
  const int waves = (total + 11) / 12;
  const int width = (total + waves - 1) / waves;
  const int pos = (group / width) * 12 + group % width;
  for (int i = lane; i < 36 * 8; i += 32) sorted[i] = 32;
  for (int i = lane; i < 36; i += 32) experts[i] = 0;
  __syncwarp();
  sorted[pos * 8 + offset] = lane;
  if (offset == 0) experts[pos] = id;
  if (lane < 4) {
    const int live = min(width, total - lane * width);
    counts[lane] = live <= 0 ? 0 : 8 * max(7, live);
  }
}

constexpr int kSharedScratch = 16 * 128 * 192;

__global__ void shared_marlin_verify(
    const int4* input, const int4* weight, const int4* scales, int4* output, int4* scratch,
    int* locks, const int* sorted, const int* experts, const int* counts, const float* route_weights) {
  constexpr int width = 12;
  constexpr int n = 2048;
  constexpr int k = 512;
  using device::marlin_moe::marlin_verify_row;
#pragma unroll 1
  for (int i = 0; i < 36 / width; ++i) {
    if (counts[i] == 0) break;
    marlin_verify_row<nv_bfloat16, host::kU4B8.id(), host::kBFloat16.id(),
                      kThreads, 1, 8, 4, true, 4, 8, false, false, false>(
        input, weight, output, scratch + i * (kSharedScratch / 4),
        nullptr, scales, nullptr, nullptr, nullptr, sorted + i * width * 8, experts + i * width,
        counts + i, route_weights, 1, true, false,
        k / 128, 32, n, k, locks + i * kLocksPerRow, false, false, true, kSharedBytes);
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

  static void run(
      tvm::ffi::TensorView input, tvm::ffi::TensorView weight, tvm::ffi::TensorView scales,
      tvm::ffi::TensorView output, tvm::ffi::TensorView scratch, tvm::ffi::TensorView locks,
      tvm::ffi::TensorView sorted, tvm::ffi::TensorView experts, tvm::ffi::TensorView counts,
      tvm::ffi::TensorView route_weights) {
    using namespace host;
    constexpr int n = 2048;
    constexpr int k = 512;
    auto device = SymbolicDevice{};
    device.set_options<kDLCUDA>();
    TensorMatcher({32, k}).with_dtype<bf16_t>().with_device(device).verify(input);
    TensorMatcher({256, k / 16, 2 * n}).with_dtype<int32_t>().with_device(device).verify(weight);
    TensorMatcher({256, k / 128, n}).with_dtype<bf16_t>().with_device(device).verify(scales);
    TensorMatcher({32, n}).with_dtype<bf16_t>().with_device(device).verify(output);
    TensorMatcher({4, kSharedScratch}).with_dtype<fp32_t>().with_device(device).verify(scratch);
    TensorMatcher({4, kLocksPerRow}).with_dtype<int32_t>().with_device(device).verify(locks);
    TensorMatcher({2, 288}).with_dtype<int32_t>().with_device(device).verify(sorted);
    TensorMatcher({2, 36}).with_dtype<int32_t>().with_device(device).verify(experts);
    TensorMatcher({2, 4}).with_dtype<int32_t>().with_device(device).verify(counts);
    TensorMatcher({4, 8}).with_dtype<fp32_t>().with_device(device).verify(route_weights);
    auto kernel = shared_marlin_verify;
    RuntimeDeviceCheck(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, kSharedBytes));
    int resident;
    RuntimeDeviceCheck(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&resident, kernel, kThreads, kSharedBytes));
    RuntimeCheck(resident >= kBlocksPerSM, "Shared Marlin grid must be resident");
    LaunchKernel(kSMs * kBlocksPerSM, kThreads, device.unwrap(), kSharedBytes)(
        kernel, static_cast<const int4*>(input.data_ptr()), static_cast<const int4*>(weight.data_ptr()),
        static_cast<const int4*>(scales.data_ptr()), static_cast<int4*>(output.data_ptr()),
        static_cast<int4*>(scratch.data_ptr()), static_cast<int*>(locks.data_ptr()),
        static_cast<const int*>(sorted.data_ptr()) + 288,
        static_cast<const int*>(experts.data_ptr()) + 36,
        static_cast<const int*>(counts.data_ptr()) + 4,
        static_cast<const float*>(route_weights.data_ptr()));
  }
};
}  // namespace sglang
