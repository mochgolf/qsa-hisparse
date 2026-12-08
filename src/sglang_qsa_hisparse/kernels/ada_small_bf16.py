"""BF16 Tensor Core projection for few decode rows on SM89."""

import torch
import triton
import triton.language as tl


@triton.jit
def _projection(
    x, weight, partials, out,
    M: tl.constexpr, N: tl.constexpr, K: tl.constexpr, X_STRIDE: tl.constexpr,
    BN: tl.constexpr, BK: tl.constexpr, SPLITS: tl.constexpr,
):
    col = tl.program_id(0) * BN + tl.arange(0, BN)
    split = tl.program_id(1)
    row = tl.arange(0, 16)
    depth = split * (K // SPLITS) + tl.arange(0, BK)
    acc = tl.zeros((16, BN), tl.float32)
    for _ in range(K // (SPLITS * BK)):
        a = tl.load(x + row[:, None] * X_STRIDE + depth[None, :], row[:, None] < M, 0)
        b = tl.load(weight + col[None, :] * K + depth[:, None], col[None, :] < N, 0)
        acc = tl.dot(a, b, acc)
        depth += BK
    offset = row[:, None] * N + col[None, :]
    valid = (row[:, None] < M) & (col[None, :] < N)
    if SPLITS == 1:
        tl.store(out + offset, acc, valid)
    else:
        tl.store(partials + split * M * N + offset, acc, valid)


@triton.jit
def _reduce(partials, out, SIZE: tl.constexpr, SPLITS: tl.constexpr, BLOCK: tl.constexpr):
    offset = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    acc = tl.zeros((BLOCK,), tl.float32)
    for split in tl.static_range(SPLITS):
        acc += tl.load(partials + split * SIZE + offset, offset < SIZE, 0)
    tl.store(out + offset, acc, offset < SIZE)


def small_bf16_projection(x, weight, plan):
    """Use FP32 partials and a fixed summation order for every active row count."""
    n, k = weight.shape
    m = x.shape[0]
    cols, depth, splits, warps, stages = plan
    output = torch.empty((m, n), device=x.device, dtype=torch.bfloat16)
    partials = torch.empty((splits, m, n), device=x.device, dtype=torch.float32) if splits > 1 else output
    _projection[(triton.cdiv(n, cols), splits)](
        x, weight, partials, output, m, n, k, x.stride(0), cols, depth, splits,
        num_warps=warps, num_stages=stages,
    )
    if splits > 1:
        _reduce[(triton.cdiv(m * n, 512),)](partials, output, m * n, splits, 512, num_warps=4)
    return output
