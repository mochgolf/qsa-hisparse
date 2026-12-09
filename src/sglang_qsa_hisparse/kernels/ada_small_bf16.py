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


@triton.jit
def _sum_halves(values, ROWS: tl.constexpr, HALF: tl.constexpr):
    lower, upper = tl.split(tl.permute(tl.reshape(values, (ROWS, 2, HALF)), (0, 2, 1)))
    return lower + upper


@triton.jit
def _sum_decode_lanes(values, ROWS: tl.constexpr, WIDTH: tl.constexpr):
    # Match the native single-row GEMV's halving order.
    if WIDTH == 32:
        values = _sum_halves(values, ROWS, 16)
    values = _sum_halves(values, ROWS, 8)
    values = _sum_halves(values, ROWS, 4)
    values = _sum_halves(values, ROWS, 2)
    return tl.reshape(_sum_halves(values, ROWS, 1), (ROWS,))


@triton.jit
def _store_gdn_projection(out, cols, acc0, acc1, acc2, ROWS: tl.constexpr, WIDTH: tl.constexpr):
    # All outputs for a field are contiguous. Adjacent columns in one CTA
    # belong to the same field.
    first_col = tl.program_id(0) * ROWS
    if first_col < 8192:
        start = cols
        stride = 8192
    elif first_col < 12288:
        start = 3 * 8192 + cols - 8192
        stride = 4096
    elif first_col < 12320:
        start = 3 * 12288 + cols - 12288
        stride = 32
    else:
        start = 3 * 12320 + cols - 12320
        stride = 32
    tl.store(out + start, _sum_decode_lanes(acc0, ROWS, WIDTH))
    tl.store(out + start + stride, _sum_decode_lanes(acc1, ROWS, WIDTH))
    tl.store(out + start + 2 * stride, _sum_decode_lanes(acc2, ROWS, WIDTH))


@triton.jit
def _decode_order_projection(
    x, weight, out, N: tl.constexpr, K: tl.constexpr, ROWS: tl.constexpr,
    WIDTH: tl.constexpr, UNROLL: tl.constexpr, GDN_LAYOUT: tl.constexpr = False,
):
    # GDN streams a 48.25 MiB weight per layer and repeatedly reads 12 KiB of activations.
    W_EVICTION: tl.constexpr = "evict_first" if GDN_LAYOUT else ""
    X_EVICTION: tl.constexpr = "evict_last" if GDN_LAYOUT else ""
    cols = tl.program_id(0) * ROWS + tl.arange(0, ROWS)
    lane = tl.arange(0, WIDTH)
    acc0 = tl.zeros((ROWS, WIDTH), tl.float32)
    acc1 = tl.zeros((ROWS, WIDTH), tl.float32)
    acc2 = tl.zeros((ROWS, WIDTH), tl.float32)
    for stripe in tl.range(K // WIDTH, loop_unroll_factor=UNROLL):
        depth = stripe * WIDTH + lane
        w = tl.load(weight + cols[:, None] * K + depth[None, :], eviction_policy=W_EVICTION).to(tl.float32)
        x0 = tl.load(x + depth, eviction_policy=X_EVICTION).to(tl.float32)
        x1 = tl.load(x + K + depth, eviction_policy=X_EVICTION).to(tl.float32)
        x2 = tl.load(x + 2 * K + depth, eviction_policy=X_EVICTION).to(tl.float32)
        acc0 = tl.fma(w, x0[None, :], acc0)
        acc1 = tl.fma(w, x1[None, :], acc1)
        acc2 = tl.fma(w, x2[None, :], acc2)
    if GDN_LAYOUT:
        _store_gdn_projection(out, cols, acc0, acc1, acc2, ROWS, WIDTH)
    else:
        tl.store(out + cols, _sum_decode_lanes(acc0, ROWS, WIDTH))
        tl.store(out + N + cols, _sum_decode_lanes(acc1, ROWS, WIDTH))
        tl.store(out + 2 * N + cols, _sum_decode_lanes(acc2, ROWS, WIDTH))



@triton.jit
def _decode_order_wide_projection(
    X, W, Out, N: tl.constexpr, K: tl.constexpr, M: tl.constexpr,
    ROWS: tl.constexpr, WIDTH: tl.constexpr, UNROLL: tl.constexpr, GDN: tl.constexpr,
):
    cols = tl.program_id(0) * ROWS + tl.arange(0, ROWS)
    lane = tl.arange(0, WIDTH)
    accum0 = tl.zeros((ROWS, WIDTH), tl.float32)
    accum1 = tl.zeros((ROWS, WIDTH), tl.float32)
    accum2 = tl.zeros((ROWS, WIDTH), tl.float32)
    accum3 = tl.zeros((ROWS, WIDTH), tl.float32)
    accum4 = tl.zeros((ROWS, WIDTH), tl.float32)
    for stripe in tl.range(K // WIDTH, loop_unroll_factor=UNROLL):
        depth = stripe * WIDTH + lane
        weight = tl.load(W + cols[:, None] * K + depth[None, :],
                         eviction_policy="evict_first").to(tl.float32)
        x0 = tl.load(X + depth, eviction_policy="evict_last").to(tl.float32)
        x1 = tl.load(X + K + depth, eviction_policy="evict_last").to(tl.float32)
        x2 = tl.load(X + 2 * K + depth, eviction_policy="evict_last").to(tl.float32)
        x3 = tl.load(X + 3 * K + depth, eviction_policy="evict_last").to(tl.float32)
        accum0 = tl.fma(weight, x0[None, :], accum0)
        accum1 = tl.fma(weight, x1[None, :], accum1)
        accum2 = tl.fma(weight, x2[None, :], accum2)
        accum3 = tl.fma(weight, x3[None, :], accum3)
        if M == 5:
            x4 = tl.load(X + 4 * K + depth, eviction_policy="evict_last").to(tl.float32)
            accum4 = tl.fma(weight, x4[None, :], accum4)

    if GDN:
        first_col = tl.program_id(0) * ROWS
        if first_col < 8192:
            offsets, stride = cols, 8192
        elif first_col < 12288:
            offsets, stride = cols + (M - 1) * 8192, 4096
        elif first_col < 12320:
            offsets, stride = cols + (M - 1) * 12288, 32
        else:
            offsets, stride = cols + (M - 1) * 12320, 32
    else:
        offsets, stride = cols, N
    tl.store(Out + offsets, _sum_decode_lanes(accum0, ROWS, WIDTH))
    tl.store(Out + offsets + stride, _sum_decode_lanes(accum1, ROWS, WIDTH))
    tl.store(Out + offsets + 2 * stride, _sum_decode_lanes(accum2, ROWS, WIDTH))
    tl.store(Out + offsets + 3 * stride, _sum_decode_lanes(accum3, ROWS, WIDTH))
    if M == 5:
        tl.store(Out + offsets + 4 * stride, _sum_decode_lanes(accum4, ROWS, WIDTH))


def _wide_projection(x, weight, output, *, width, unroll, gdn_layout=False):
    n, k = weight.shape
    m = x.shape[0]
    rows = 32 // width
    unroll = 4 if n == 248320 else min(unroll, 8)
    _decode_order_wide_projection[(n // rows,)](
        x, weight, output, n, k, m,
        rows, width, unroll, gdn_layout, num_warps=1,
    )


def decode_order_bf16_projection(x, weight, *, width=16, unroll=8):
    """Share each BF16 weight across the active verify vectors on SM89."""
    n, k = weight.shape
    m = x.shape[0]
    out = x.new_empty((m, n))
    if m != 3:
        _wide_projection(x, weight, out, width=width, unroll=unroll)
        return out
    rows_per_warp = 32 // width
    _decode_order_projection[(n // rows_per_warp,)](
        x, weight, out, n, k, rows_per_warp, width, unroll, num_warps=1,
    )
    return out


def decode_order_gdn_inputs(x, weight):
    """Write QKV, Z, B and A for TP1 GDN in consumer layout."""
    n, k = weight.shape
    m = x.shape[0]
    out = x.new_empty(m * n)
    if m == 3:
        _decode_order_projection[(n // 2,)](
            x, weight, out, n, k, 2, 16, 8, GDN_LAYOUT=True, num_warps=1,
        )
    else:
        _wide_projection(x, weight, out, width=16, unroll=8, gdn_layout=True)
    qkv, z, b, a = out.split((m * 8192, m * 4096, m * 32, m * 32))
    return qkv.view(m, 8192), z.view(m, 32, 128), b.view(m, 32), a.view(m, 32)
