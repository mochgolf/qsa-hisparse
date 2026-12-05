"""Rowwise symmetric group-128 W4 expert projections for Qwen4 B1."""

import torch
import triton
import triton.language as tl


@triton.jit
def _dot_int4(x, qweight, scale, rows, K: tl.constexpr, BN: tl.constexpr):
    packed_offsets = tl.arange(0, K // 8)
    words = tl.load(qweight + rows[:, None] * (K // 8) + packed_offsets[None, :])
    shifts = 4 * tl.arange(0, 8)
    nibbles = ((words[:, :, None] >> shifts[None, None, :]) & 15) - 8
    values = tl.reshape(nibbles, (BN, K)).to(tl.float32)
    groups = tl.arange(0, K // 128)
    scales = tl.load(scale + rows[:, None] * (K // 128) + groups[None, :]).to(tl.float32)
    weights = tl.reshape(values, (BN, K // 128, 128)) * scales[:, :, None]
    weights = tl.reshape(weights, (BN, K)).to(tl.bfloat16).to(tl.float32)
    activation = tl.load(x + tl.arange(0, K)).to(tl.float32)
    return tl.sum(weights * activation[None, :], axis=1).to(tl.bfloat16)


@triton.jit
def _ada_w4_gate_up(x, qweight, scales, ids, out, BN: tl.constexpr):
    rank = tl.program_id(0)
    expert = tl.load(ids + rank)
    rows = tl.program_id(1) * BN + tl.arange(0, BN)
    value = tl.full((BN,), 0.0, tl.float32)
    if 0 <= expert and expert < 256:
        offset = expert * 1024
        gate = _dot_int4(x, qweight, scales, offset + rows, 2048, BN).to(tl.float32)
        up = _dot_int4(x, qweight, scales, offset + 512 + rows, 2048, BN).to(tl.float32)
        value = gate * tl.sigmoid(gate) * up
    tl.store(out + rank * 512 + rows, value)


@triton.jit
def _ada_w4_down(intermediate, qweight, scales, ids, topk_weights, out, BN: tl.constexpr):
    rank = tl.program_id(0)
    expert = tl.load(ids + rank)
    rows = tl.program_id(1) * BN + tl.arange(0, BN)
    value = tl.full((BN,), 0.0, tl.float32)
    if 0 <= expert and expert < 256:
        value = _dot_int4(
            intermediate + rank * 512, qweight, scales, expert * 2048 + rows, 512, BN
        ).to(tl.float32)
        weight = tl.load(topk_weights + rank).to(tl.bfloat16)
        value = value * weight.to(tl.float32)
    tl.store(out + rank * 2048 + rows, value)


def fused_w4_moe_b1(x, weights, topk_ids, topk_weights, output):
    """Run each active expert with Marlin's BF16 rounding points."""
    from sglang.kernels.ops.moe.moe_topk_sum import moe_topk_sum

    q13, q2, s13, s2 = weights
    intermediate = x.new_empty((8, 512))
    routed = x.new_empty((1, 8, 2048))
    _ada_w4_gate_up[(8, 512)](x, q13, s13, topk_ids, intermediate, 1, num_warps=2)
    _ada_w4_down[(8, 512)](
        intermediate, q2, s2, topk_ids, topk_weights, routed, 4, num_warps=2
    )
    return moe_topk_sum(routed, output if output is not None else torch.empty_like(x))
