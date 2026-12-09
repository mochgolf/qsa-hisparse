"""Parallelize QK and value columns while retaining SM89's ordered softmax.

The published SM89 FlashAttention implementation traverses keys in descending
64-key tiles. Keep its four FP32 lane sums, BF16 probability rounding, and
FP32 PV accumulation across tiles. Each MMA still traverses its K in order.
"""

import math

import torch
import triton
import triton.language as tl


@triton.jit
def _score_tiles(Q, K, Offsets, Scores, TILES: tl.constexpr):
    group = tl.program_id(0)
    tile = tl.program_id(1)
    row, kv_head = group // 2, group % 2
    start = tl.load(Offsets + row)
    length = tl.load(Offsets + row + 1) - start
    if tile * 64 < length:
        m = tl.arange(0, 16)
        k = tl.arange(0, 256)
        n = tl.arange(0, 64)
        query = tl.load(Q + (group * 8 + m[:, None]) * 256 + k[None, :],
                        m[:, None] < 8, 0)
        key = tl.load(K + (start + tile * 64 + n[None, :]) * 512 +
                      kv_head * 256 + k[:, None], tile * 64 + n[None, :] < length, 0)
        score = tl.dot(query, key)
        score = tl.where(tile * 64 + n[None, :] < length, score, -float("inf"))
        tile_offset = ((group * 8 + m[:, None]) * TILES + tile) * 64
        tl.store(Scores + tile_offset + n[None, :], score, m[:, None] < 8)


@triton.jit
def _ordered_probabilities(
    Scores, Offsets, Prob, Scales, Norm, TILES: tl.constexpr, LOG2_SCALE: tl.constexpr,
):
    head = tl.program_id(0)
    row = head // 16
    length = tl.load(Offsets + row + 1) - tl.load(Offsets + row)
    tiles = tl.cdiv(length, 64)
    n = tl.arange(0, 64)
    maximum = -float("inf")
    running_sum = tl.full((4,), 0, tl.float32)
    for iteration in range(tiles):
        tile = tiles - iteration - 1
        offset = head * TILES + tile
        scores = tl.load(Scores + offset * 64 + n)
        new_maximum = tl.maximum(maximum, tl.max(scores))
        alpha = tl.where(iteration == 0, 1.0,
                         tl.math.exp2((maximum - new_maximum) * LOG2_SCALE))
        prob = tl.math.exp2(tl.fma(scores, LOG2_SCALE, -new_maximum * LOG2_SCALE))
        tl.store(Scales + offset, alpha)
        tl.store(Prob + offset * 64 + n, prob)
        # SM80 m16n8 accumulators place each query row's values on one
        # four-lane group. The registers on each lane contain two columns
        # per eight-key MMA in the order the native thread loop visits.
        lane_prob = tl.reshape(tl.permute(tl.reshape(prob, (8, 4, 2)), (1, 0, 2)), (4, 16))
        first = tl.reshape(tl.gather(lane_prob, tl.full((4, 1), 0, tl.int32), axis=1), (4,))
        running_sum = tl.fma(running_sum, alpha, first)
        for i in tl.static_range(1, 16):
            value = tl.reshape(tl.gather(lane_prob, tl.full((4, 1), i, tl.int32), axis=1), (4,))
            running_sum = running_sum + value
        maximum = new_maximum

    paired = tl.permute(tl.reshape(running_sum, (2, 2)), (1, 0))
    first, second = tl.split(paired)
    first, second = tl.split(first + second)
    total = first + second
    inverse = tl.inline_asm_elementwise(
        "rcp.approx.ftz.f32 $0, $1;", constraints="=f,f", args=[total],
        dtype=tl.float32, is_pure=True, pack=1,
    )
    tl.store(Norm + head, tl.where(total > 0, inverse, 0.0))


@triton.jit
def _ordered_value_tiles(
    Prob, Scales, Norm, V, Offsets, Out, TILES: tl.constexpr, BLOCK_D: tl.constexpr,
):
    group = tl.program_id(0)
    row, kv_head = group // 2, group % 2
    start = tl.load(Offsets + row)
    length = tl.load(Offsets + row + 1) - start
    tiles = tl.cdiv(length, 64)
    m = tl.arange(0, 16)
    n = tl.arange(0, 64)
    d = tl.program_id(1) * BLOCK_D + tl.arange(0, BLOCK_D)
    head = group * 8 + m
    acc = tl.zeros((16, BLOCK_D), tl.float32)
    for iteration in range(tiles):
        tile = tiles - iteration - 1
        offset = head * TILES + tile
        alpha = tl.load(Scales + offset, m < 8, 1.)
        prob = tl.load(Prob + offset[:, None] * 64 + n[None, :], m[:, None] < 8, 0)
        values = tl.load(V + (start + tile * 64 + n[:, None]) * 512 +
                         kv_head * 256 + d[None, :], tile * 64 + n[:, None] < length, 0)
        acc = tl.dot(prob, values, acc * alpha[:, None])
    norm = tl.load(Norm + head, m < 8, 0.)
    tl.store(Out + head[:, None] * 256 + d[None, :], acc * norm[:, None], m[:, None] < 8)


def ordered_packed_attention(q, k, v, cu_seqlens_k, topk, softmax_scale):
    """Evaluate one query per ragged sequence with SM89 FlashAttention's BF16 output."""
    rows, heads, _ = q.shape
    tiles = triton.cdiv(topk, 64)
    score_shape = (rows * heads, tiles, 64)
    scores = q.new_empty(score_shape, dtype=torch.float32)
    probabilities = q.new_empty(score_shape)
    scales = q.new_empty((rows * heads, tiles), dtype=torch.float32)
    normalization = q.new_empty((rows * heads,), dtype=torch.float32)
    output = torch.empty_like(q)
    _score_tiles[(rows * 2, tiles)](q, k, cu_seqlens_k, scores, tiles, num_warps=4)
    _ordered_probabilities[(rows * heads,)](
        scores, cu_seqlens_k, probabilities, scales, normalization, tiles,
        softmax_scale * math.log2(math.e), num_warps=1, enable_fp_fusion=False,
    )
    block_d = 32
    _ordered_value_tiles[(rows * 2, 256 // block_d)](
        probabilities, scales, normalization, v, cu_seqlens_k, output,
        tiles, block_d, num_warps=4,
    )
    return output
