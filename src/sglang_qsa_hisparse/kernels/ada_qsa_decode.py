"""Decode selected Qwen4 KV rows directly from the SM89 FP8 cache."""

import torch
import triton
import triton.language as tl


@triton.jit
def _direct_split_stage1(
    q_ptr,
    k_ptr,
    v_ptr,
    req_to_token_ptr,
    req_indices_ptr,
    indices_ptr,
    seq_lens_ptr,
    partial_o_ptr,
    partial_m_ptr,
    partial_l_ptr,
    q_stride_row: tl.constexpr,
    req_stride: tl.constexpr,
    idx_stride: tl.constexpr,
    CACHE_CAPACITY: tl.constexpr,
    TOPK: tl.constexpr,
    QUERY_HEADS: tl.constexpr,
    KV_HEADS: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    GROUP_SIZE: tl.constexpr,
    SPLITS: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    k_scale: tl.constexpr,
    v_scale: tl.constexpr,
    softmax_scale: tl.constexpr,
):
    row = tl.program_id(0)
    kv_head = tl.program_id(1)
    split = tl.program_id(2)

    q_heads = kv_head * GROUP_SIZE + tl.arange(0, BLOCK_M)
    dims = tl.arange(0, HEAD_DIM)
    cols = split * BLOCK_N + tl.arange(0, BLOCK_N)

    q = tl.load(
        q_ptr + row * q_stride_row + q_heads[:, None] * HEAD_DIM + dims[None, :],
        mask=(tl.arange(0, BLOCK_M) < GROUP_SIZE)[:, None],
        other=0.0,
    )
    positions = tl.load(
        indices_ptr + row * idx_stride + cols,
        mask=cols < TOPK,
        other=-1,
    )
    length = tl.load(seq_lens_ptr + row)
    req = tl.load(req_indices_ptr + row)
    valid = (cols < TOPK) & (positions >= 0) & (positions < length)
    logical = tl.where(valid, positions, 0)
    slots = tl.load(
        req_to_token_ptr + req * req_stride + logical,
        mask=valid,
        other=0,
    )
    valid = valid & (slots >= 0) & (slots < CACHE_CAPACITY)

    key_offsets = (
        slots.to(tl.int64)[None, :] * KV_HEADS * HEAD_DIM
        + kv_head * HEAD_DIM
        + dims[:, None]
    )
    keys = tl.load(k_ptr + key_offsets, mask=valid[None, :], other=0.0)
    keys = (keys.to(tl.float32) * k_scale).to(tl.bfloat16)
    scores = tl.dot(q, keys) * (softmax_scale * 1.4426950408889634)
    scores = tl.where(valid[None, :], scores, -float("inf"))
    local_m = tl.max(scores, axis=1)
    safe_m = tl.where(local_m == -float("inf"), 0.0, local_m)
    probabilities = tl.math.exp2(scores - safe_m[:, None])
    probabilities = tl.where(valid[None, :], probabilities, 0.0)
    local_l = tl.sum(probabilities, axis=1)

    value_offsets = (
        slots.to(tl.int64)[:, None] * KV_HEADS * HEAD_DIM
        + kv_head * HEAD_DIM
        + dims[None, :]
    )
    values = tl.load(v_ptr + value_offsets, mask=valid[:, None], other=0.0)
    values = (values.to(tl.float32) * v_scale).to(tl.bfloat16)
    local_o = tl.dot(probabilities.to(tl.bfloat16), values)

    out_offsets = (
        row * QUERY_HEADS * SPLITS * HEAD_DIM
        + q_heads[:, None] * SPLITS * HEAD_DIM
        + split * HEAD_DIM
        + dims[None, :]
    )
    head_mask = tl.arange(0, BLOCK_M) < GROUP_SIZE
    tl.store(partial_o_ptr + out_offsets, local_o, mask=head_mask[:, None])
    stat_offsets = row * QUERY_HEADS * SPLITS + q_heads * SPLITS + split
    tl.store(partial_m_ptr + stat_offsets, local_m, mask=head_mask)
    tl.store(partial_l_ptr + stat_offsets, local_l, mask=head_mask)


@triton.jit
def _direct_split_merge(
    partial_o_ptr,
    partial_m_ptr,
    partial_l_ptr,
    output_ptr,
    QUERY_HEADS: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    SPLITS: tl.constexpr,
    BLOCK_SPLITS: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    pid = tl.program_id(0)
    d_tiles = tl.cdiv(HEAD_DIM, BLOCK_D)
    row_head = pid // d_tiles
    d_tile = pid % d_tiles
    row = row_head // QUERY_HEADS
    head = row_head % QUERY_HEADS

    split_ids = tl.arange(0, BLOCK_SPLITS)
    m = tl.load(
        partial_m_ptr + row * QUERY_HEADS * SPLITS + head * SPLITS + split_ids,
        mask=split_ids < SPLITS,
        other=-float("inf"),
    )
    l = tl.load(
        partial_l_ptr + row * QUERY_HEADS * SPLITS + head * SPLITS + split_ids,
        mask=split_ids < SPLITS,
        other=0.0,
    )
    max_m = tl.max(m, axis=0)
    safe_max_m = tl.where(max_m == -float("inf"), 0.0, max_m)
    weights = tl.where(
        (split_ids < SPLITS) & (l > 0.0),
        tl.math.exp2(m - safe_max_m),
        0.0,
    )
    normalizer = tl.sum(weights * l, axis=0)

    dims = d_tile * BLOCK_D + tl.arange(0, BLOCK_D)
    partial_offsets = (
        row * QUERY_HEADS * SPLITS * HEAD_DIM
        + head * SPLITS * HEAD_DIM
        + split_ids[:, None] * HEAD_DIM
        + dims[None, :]
    )
    partials = tl.load(
        partial_o_ptr + partial_offsets,
        mask=(split_ids < SPLITS)[:, None] & (dims < HEAD_DIM)[None, :],
        other=0.0,
    )
    merged = tl.sum(partials * weights[:, None], axis=0)
    merged = merged / tl.where(normalizer > 0.0, normalizer, 1.0)
    tl.store(
        output_ptr + row * QUERY_HEADS * HEAD_DIM + head * HEAD_DIM + dims,
        merged,
        mask=dims < HEAD_DIM,
    )


def direct_split_decode(backend, q, k, v, req_table, row_req_indices, topk_indices,
                        sequence_lens, k_scale, v_scale, softmax_scale):
    rows, query_heads, head_dim = q.shape
    capacity, kv_heads, _ = k.shape
    _, topk = topk_indices.shape
    chunk = 64
    splits = triton.cdiv(topk, chunk)
    key = (q.shape, splits)
    scratch = backend._qsa_direct_decode_scratch.get(key)
    if scratch is None:
        head_splits = (rows, query_heads, splits)
        scratch = (
            torch.empty((*head_splits, head_dim), dtype=torch.float32, device=q.device),
            torch.empty(head_splits, dtype=torch.float32, device=q.device),
            torch.empty(head_splits, dtype=torch.float32, device=q.device),
        )
        backend._qsa_direct_decode_scratch[key] = scratch
    partial, maximum, normalizer = scratch
    out = torch.empty_like(q)
    _direct_split_stage1[(rows, kv_heads, splits)](
        q, k, v, req_table, row_req_indices, topk_indices, sequence_lens,
        partial, maximum, normalizer, q.stride(0), req_table.stride(0),
        topk_indices.stride(0), capacity, topk, query_heads, kv_heads, head_dim,
        query_heads // kv_heads, splits, 16, chunk, k_scale, v_scale, softmax_scale,
        num_warps=4, num_stages=2,
    )
    _direct_split_merge[(rows * query_heads * triton.cdiv(head_dim, 64),)](
        partial, maximum, normalizer, out, query_heads, head_dim, splits,
        triton.next_power_of_2(splits), 64, num_warps=4,
    )
    return out
