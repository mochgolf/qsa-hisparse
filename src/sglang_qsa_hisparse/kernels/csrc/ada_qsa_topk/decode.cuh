#pragma once

#include "../fast_topk/fast_topk.cuh"

#include <cub/block/block_reduce.cuh>
#include <cub/block/block_scan.cuh>

namespace sglang {
namespace fast_topk_detail {

constexpr int kDecodeTopK = 512;
using DecodeTopKScan = cub::BlockScan<uint32_t, kThreadsPerBlock, cub::BLOCK_SCAN_WARP_SCANS>;

SGL_DEVICE uint32_t decode_score_key(float score) {
  // Opposite signed zeros are numerically tied.
  return convert_to_uint32(score == 0.0f ? 0.0f : score);
}

struct MinScoreWithCount {
  SGL_DEVICE uint64_t operator()(uint64_t a, uint64_t b) const {
    return (a >> 32) == (b >> 32) ? a + static_cast<uint32_t>(b) : (a < b ? a : b);
  }
};

__global__ __launch_bounds__(kThreadsPerBlock) void stable_decode_radix_topk(
    const FastTopKParams __grid_constant__ params) {
  constexpr int kCandidates = kDecodeTopK + 1;
  const int thread = threadIdx.x;
  const auto row = static_cast<int64_t>(blockIdx.x);
  const int length = params.lengths[row];
  auto* output = params.indices + row * kDecodeTopK;
  if (length <= kDecodeTopK) {
    // The decode MQA leaves these scores uninitialized.
    naive_topk<kDecodeTopK>(output, length);
    return;
  }

  const float* scores = params.input + row * params.input_stride;
  __shared__ int shortlist[kCandidates];
  if (length == kCandidates) {
    naive_topk<kCandidates>(shortlist, length);
  } else {
    radix_select_topk<kCandidates>(scores, shortlist, 0, length);
  }
  __syncthreads();

  const int index = thread < kCandidates ? shortlist[thread] : -1;
  const uint32_t key = index >= 0 ? decode_score_key(scores[index]) : UINT32_MAX;
  const uint64_t packed = (static_cast<uint64_t>(key) << 32) | static_cast<uint64_t>(index >= 0);
  using Reduce = cub::BlockReduce<uint64_t, kThreadsPerBlock>;
  __shared__ typename Reduce::TempStorage reduce;
  __shared__ uint64_t boundary;
  const uint64_t combined = Reduce(reduce).Reduce(packed, MinScoreWithCount{});
  if (thread == 0) boundary = combined;
  __syncthreads();

  const uint32_t cutoff = boundary >> 32;
  uint32_t remaining_ties = static_cast<uint32_t>(boundary) - 1;
  __shared__ typename DecodeTopKScan::TempStorage scan;
  uint32_t written = 0;
  if (remaining_ties == 0) {
    // The extra candidate scores strictly lower than the selected 512.
    // Pack their indices into a bitmap and emit in logical order.
    constexpr int kWindow = kThreadsPerBlock * 32;
    // Reuse the radix pass's dynamic shared memory after it has finished.
    extern __shared__ uint32_t bitmap[];
    for (int begin = 0; begin < length && written < kDecodeTopK; begin += kWindow) {
      bitmap[thread] = 0;
      __syncthreads();
      if (index >= begin && index - begin < kWindow && key > cutoff) {
        const auto offset = index - begin;
        ::atomicOr(bitmap + offset / 32, 1u << (offset % 32));
      }
      __syncthreads();
      uint32_t bits = bitmap[thread];
      const uint32_t count = __popc(bits);
      uint32_t prefix, total;
      DecodeTopKScan(scan).InclusiveSum(count, prefix, total);
      uint32_t slot = written + prefix - count;
      for (; bits; bits &= bits - 1) {
        output[slot++] = begin + thread * 32 + __ffs(static_cast<int>(bits)) - 1;
      }
      written += total;
      __syncthreads();
    }
  } else {
    // If the extra candidate ties the boundary, select equal scores by
    // increasing index, including candidates outside the radix shortlist.
    for (int begin = 0; begin < length && written < kDecodeTopK; begin += kThreadsPerBlock) {
      const int column = begin + thread;
      const uint32_t candidate = column < length ? decode_score_key(scores[column]) : 0;
      const bool greater = column < length && candidate > cutoff;
      const bool equal = column < length && candidate == cutoff;
      uint32_t prefix, total;
      // Two 16-bit counts fit without carry for a tile of 1024 scores.
      DecodeTopKScan(scan).InclusiveSum(static_cast<uint32_t>(greater) |
                                           (static_cast<uint32_t>(equal) << 16),
                                       prefix, total);
      const uint32_t ties = prefix >> 16;
      if (greater || (equal && ties <= remaining_ties)) {
        const auto rank = (prefix & 0xffffu) + min(ties, remaining_ties);
        output[written + rank - 1] = column;
      }
      const auto used_ties = min(total >> 16, remaining_ties);
      written += (total & 0xffffu) + used_ties;
      remaining_ties -= used_ties;
      __syncthreads();
    }
  }
}

}  // namespace fast_topk_detail

struct QsaStableDecodeTopK {
  static void run(const tvm::ffi::TensorView scores,
                  const tvm::ffi::TensorView lengths,
                  const tvm::ffi::TensorView output) {
    using namespace host;
    using namespace fast_topk_detail;
    auto rows = SymbolicSize{"rows"};
    auto width = SymbolicSize{"score width"};
    auto stride = SymbolicSize{"score row stride"};
    auto device = SymbolicDevice{};
    device.set_options<kDLCUDA>();
    TensorMatcher({rows, width}).with_strides({stride, 1})
        .with_dtype<fp32_t>().with_device(device).verify(scores);
    TensorMatcher({rows}).with_dtype<int32_t>().with_device(device).verify(lengths);
    TensorMatcher({rows, kDecodeTopK}).with_dtype<int32_t>().with_device(device).verify(output);

    const auto params = FastTopKParams{
        .input = static_cast<const float*>(scores.data_ptr()),
        .row_starts = nullptr,
        .indices = static_cast<int32_t*>(output.data_ptr()),
        .lengths = static_cast<const int32_t*>(lengths.data_ptr()),
        .input_stride = stride.unwrap(),
    };
    LaunchKernel(static_cast<uint32_t>(rows.unwrap()), kThreadsPerBlock, device.unwrap(), kSmemBytes)(
        stable_decode_radix_topk, params);
  }
};

}  // namespace sglang
