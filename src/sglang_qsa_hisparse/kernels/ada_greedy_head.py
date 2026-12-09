"""Bounds for exact greedy selection with the original target vocabulary."""

import torch
import triton
import triton.language as tl

from sglang_qsa_hisparse.kernels.ada_draft_head import quantize_draft_head
from sglang_qsa_hisparse.kernels.ada_small_bf16 import (
    _decode_order_wide_projection,
    _sum_decode_lanes,
)


@torch.no_grad()
def prepare_greedy_head(weight):
    q, scale = quantize_draft_head(weight)
    bounds = torch.empty((2, weight.shape[0]), device=weight.device, dtype=torch.float32)
    for start in range(0, weight.shape[0], 2048):
        rows = slice(start, start + 2048)
        original = weight[rows].double()
        approximate = q[rows].double() * scale[rows, None].double()
        distortion = torch.linalg.vector_norm(original - approximate, dim=1)
        magnitudes = (
            torch.linalg.vector_norm(original, dim=1)
            + torch.linalg.vector_norm(approximate, dim=1)
        )
        bounds[0, rows].copy_(distortion)
        bounds[1, rows].copy_(magnitudes)
    return (q, scale, bounds) if torch.isfinite(bounds).all().item() else None


@triton.jit
def _exact_candidates(
    X, Weight, LowerMax, Upper, Y, N: tl.constexpr, K: tl.constexpr,
    M: tl.constexpr, BM: tl.constexpr, COLS: tl.constexpr, FLOOR: tl.constexpr,
):
    ids = tl.program_id(0) * COLS + tl.arange(0, COLS)
    rows = tl.arange(0, BM)
    lower = tl.load(LowerMax + rows, rows < M, 0)
    upper = tl.load(Upper + rows[:, None] * N + ids[None, :], rows[:, None] < M, 0)
    candidates = (upper >= lower[:, None]) & (rows[:, None] < M)
    if tl.sum(tl.sum(candidates.to(tl.int32), axis=1), axis=0) > 0:
        needed = tl.sum(candidates.to(tl.int32), axis=0) != 0
        lane = tl.arange(0, 16)
        acc = tl.zeros((BM, COLS, 16), tl.float32)
        for i in tl.range(K // 16, loop_unroll_factor=4):
            k = i * 16 + lane
            weight = tl.load(Weight + ids[:, None] * K + k[None, :], needed[:, None], 0)
            x = tl.load(X + rows[:, None] * K + k[None, :], rows[:, None] < M, 0)
            acc = tl.fma(weight[None, :, :].to(tl.float32), x[:, None, :].to(tl.float32), acc)
        sums = _sum_decode_lanes(tl.reshape(acc, (BM * COLS, 16)), BM * COLS, 16)
        result = tl.where(candidates, tl.reshape(sums, (BM, COLS)), FLOOR)
    else:
        result = tl.full((BM, COLS), FLOOR, tl.float32)
    tl.store(Y + rows[:, None] * N + ids[None, :], result, rows[:, None] < M)


def _approximate_scores(x, q):
    n, k = q.shape
    m = x.shape[0]
    out = x.new_empty((m, n), dtype=torch.float32)
    _decode_order_wide_projection[(n // 2,)](
        x, q, out, n, k, m, 2, 16, 4, False, num_warps=1,
    )
    return out


def _intervals(x, quantized, scales, bounds):
    estimated = _approximate_scores(x, quantized) * scales[None, :]
    x_norm = torch.linalg.vector_norm(x.float(), dim=-1)
    # Cauchy-Schwarz bounds the quantization difference. Both dot products
    # use 128 FP32 FMAs per lane and four FP32 reduction levels, so their
    # rounding errors are bounded by gamma(132) times the magnitude bound.
    # The extra margin accounts for FP32 norm and interval arithmetic.
    radius = x_norm[:, None] * (1.001 * bounds[0][None, :] + 2e-5 * bounds[1][None, :])
    slack = 2e-6 * (radius + estimated.abs()) + 1e-7
    lower = (estimated - radius - slack).bfloat16().float()
    upper = (estimated + radius + slack).bfloat16().float()
    finite = torch.isfinite(lower).all(dim=1) & torch.isfinite(upper).all(dim=1)
    # Rounding to BF16 is monotone. Keep any interval that could equal
    # the best lower endpoint, including ties at a BF16 rounding boundary.
    threshold = torch.where(finite, lower.amax(dim=1), -float("inf"))
    upper = torch.where(finite[:, None], upper, float("inf"))
    return threshold, upper


def project_greedy_head(x, weight, quantized, scales, bounds):
    """Retain exact BF16 scores for every possible winner across the full vocabulary."""
    lower, upper = _intervals(x, quantized, scales, bounds)
    cols = 16
    out = x.new_empty((x.shape[0], weight.shape[0]))
    n, k = weight.shape
    m = x.shape[0]
    # If the best lower endpoint is the dtype minimum, every finite upper
    # endpoint already qualifies. Otherwise this floor cannot win or tie.
    floor = torch.finfo(out.dtype).min
    _exact_candidates[(n // cols,)](
        x, weight, lower, upper, out, n, k, m,
        triton.next_power_of_2(m), cols, floor, num_warps=4,
    )
    return out
