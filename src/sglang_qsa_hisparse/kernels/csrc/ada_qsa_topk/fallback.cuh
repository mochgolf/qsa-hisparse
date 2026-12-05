#pragma once

#include "../fast_topk/fast_topk.cuh"

namespace sglang {
namespace fast_topk_detail {

__global__ __launch_bounds__(kThreadsPerBlock) void conditional_topk_512(
    const FastTopKParams __grid_constant__ params, const int* retry) {
  if (retry[0]) {
    radix_select_topk<512>(params.input, params.indices, params.row_starts[0], params.lengths[0]);
  }
}

}  // namespace fast_topk_detail

struct QsaAdaRadixFallback {
  static void run(const tvm::ffi::TensorView score,
                  const tvm::ffi::TensorView row_starts,
                  const tvm::ffi::TensorView indices,
                  const tvm::ffi::TensorView lengths,
                  const tvm::ffi::TensorView retry) {
    using namespace host;
    auto length = SymbolicSize{"length"};
    auto stride = SymbolicSize{"row stride"};
    auto device = SymbolicDevice{};
    device.set_options<kDLCUDA>();
    TensorMatcher({1, length}).with_strides({stride, 1})
        .with_dtype<fp32_t>().with_device(device).verify(score);
    TensorMatcher({1}).with_dtype<int32_t>().with_device(device).verify(row_starts);
    TensorMatcher({1, 512}).with_dtype<int32_t>().with_device(device).verify(indices);
    TensorMatcher({1}).with_dtype<int32_t>().with_device(device).verify(lengths);
    TensorMatcher({1}).with_dtype<int32_t>().with_device(device).verify(retry);

    const auto params = fast_topk_detail::FastTopKParams{
        .input = static_cast<const float*>(score.data_ptr()),
        .row_starts = static_cast<const int32_t*>(row_starts.data_ptr()),
        .indices = static_cast<int32_t*>(indices.data_ptr()),
        .lengths = static_cast<const int32_t*>(lengths.data_ptr()),
        .input_stride = stride.unwrap(),
    };
    LaunchKernel(1, fast_topk_detail::kThreadsPerBlock, device.unwrap(),
                 fast_topk_detail::kSmemBytes)(
        fast_topk_detail::conditional_topk_512, params, static_cast<const int32_t*>(retry.data_ptr()));
  }
};
}  // namespace sglang
