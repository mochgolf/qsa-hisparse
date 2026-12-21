"""Reuse W4 expert weights across the four target rows, preserving split-K."""

from pathlib import Path

import torch
from sglang.kernels.jit.utils import KERNEL_PATH, cache_once, load_jit


@cache_once
def shared_module():
    return load_jit(
        "qsa_ada_marlin_shared_routes",
        cuda_files=[str(Path(__file__).parent / "csrc" / "marlin_shared.cuh")],
        cuda_wrappers=[
            ("align", "QsaSharedMarlin::align"),
            ("gate_up", "QsaSharedMarlin::run<false>"),
            ("down", "QsaSharedMarlin::run<true>"),
        ],
        extra_include_paths=[str(KERNEL_PATH / "csrc" / "gemm" / "marlin")],
    )


def shared_route_plan(ids):
    # The gate and down projections use different stripe boundaries. Both
    # layouts fit in 36 expert slots with 8 routes per slot.
    sorted_ids = ids.new_empty((2, 288))
    experts = ids.new_empty((2, 36))
    counts = ids.new_empty((2, 4))
    shared_module().align(ids, sorted_ids, experts, counts)
    return sorted_ids, experts, counts


def shared_marlin_rows(hidden, w13, w2, scales13, scales2, ids, weights, output):
    from sgl_kernel import moe_sum_reduce
    from sglang.kernels.ops.activation.activation import silu_and_mul

    plan = shared_route_plan(ids)
    locks = ids.new_zeros((4, 512))
    scratch = hidden.new_empty((4, 16 * 128 * 192), dtype=torch.float32)
    state = scratch, locks, *plan, weights
    fused = hidden.new_empty((32, 1024))
    activation = hidden.new_empty((32, 512))
    routed = hidden.new_empty((32, 2048))
    module = shared_module()
    module.gate_up(hidden, w13, scales13, fused, *state)
    silu_and_mul(fused, activation)
    module.down(activation, w2, scales2, routed, *state)
    if output is None:
        output = torch.empty_like(hidden)
    moe_sum_reduce(routed.view(4, 8, 2048), output, 1.0)
    return output
