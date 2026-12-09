"""Small-batch Ada verification using the native single-row Marlin split-K."""

import logging
from pathlib import Path

import torch
import triton
import triton.language as tl
from sglang.kernels.jit.utils import KERNEL_PATH, cache_once, load_jit

logger = logging.getLogger(__name__)


@cache_once
def _module():
    path = Path(__file__).parent / "csrc" / "marlin_verify.cuh"
    module = load_jit(
        "qsa_ada_marlin_verify_rows",
        cuda_files=[str(path)],
        cuda_wrappers=[
            ("gate_up", "QsaMarlinVerify::run<false>"),
            ("down", "QsaMarlinVerify::run<true>"),
        ],
        extra_include_paths=[str(KERNEL_PATH / "csrc" / "gemm" / "marlin")],
    )
    logger.info("Loaded grouped Ada Marlin target verify kernels")
    return module


@triton.jit
def _align_verify_routes(ids, sorted_ids, experts, counts):
    row = tl.program_id(0)
    lane = tl.arange(0, 8)
    ordered = tl.sort(tl.load(ids + row * 8 + lane) * 8 + lane, descending=False)
    padded = tl.where(lane[None, :] == 0, (ordered % 8)[:, None], 8)
    tl.store(sorted_ids + row * 64 + lane[:, None] * 8 + lane[None, :], padded)
    tl.store(experts + row * 8 + lane, ordered // 8)
    tl.store(counts + row, 64)


def marlin_verify_rows(hidden_states, w13, w2, scales13, scales2, ids, weights, output):
    from sgl_kernel import moe_sum_reduce
    from sglang.kernels.ops.activation.activation import silu_and_mul

    device = hidden_states.device
    rows = hidden_states.shape[0]
    sorted_ids = torch.empty((rows, 64), dtype=torch.int32, device=device)
    experts = torch.empty_like(ids)
    counts = torch.empty((rows,), dtype=torch.int32, device=device)
    _align_verify_routes[(rows,)](ids, sorted_ids, experts, counts, num_warps=1)

    locks = torch.zeros((rows, 512), dtype=torch.int32, device=device)
    scratch = torch.empty((rows, 2 * 2048 * 64), dtype=torch.float32, device=device)
    fused = hidden_states.new_empty((rows * 8, 1024))
    activation = hidden_states.new_empty((rows * 8, 512))
    routed = hidden_states.new_empty((rows * 8, 2048))
    state = scratch, locks, sorted_ids, experts, counts, weights
    module = _module()
    module.gate_up(hidden_states, w13, scales13, fused, *state)
    silu_and_mul(fused, activation)
    module.down(activation, w2, scales2, routed, *state)
    if output is None:
        output = torch.empty_like(hidden_states)
    moe_sum_reduce(routed.view(rows, 8, 2048), output, 1.0)
    return output
