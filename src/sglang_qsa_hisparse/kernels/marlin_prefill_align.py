"""Place Marlin prefill routes in token order within each expert bucket."""

from typing import Tuple

import torch
import triton
import triton.language as tl


@triton.jit
def _clear_skipped_routes(ids, out, width: tl.constexpr):
    route = tl.program_id(0)
    expert = tl.load(ids + route)
    if (expert < 0) | (expert >= 256):
        tl.store(out + route * width + tl.arange(0, width), 0.0)


def clear_skipped_routes(ids, out):
    """The unsharded G128 GEMMs overwrite every element of each live row."""
    _clear_skipped_routes[(ids.numel(),)](ids, out, out.shape[1], num_warps=1)


@triton.jit
def _expert_spans(
    labels,
    bounds,
    total,
    entries: tl.constexpr,
    buckets: tl.constexpr,
    block_size: tl.constexpr,
    search_steps: tl.constexpr,
    padded_buckets: tl.constexpr,
):
    bucket = tl.arange(0, padded_buckets)
    lo = tl.full((padded_buckets,), 0, tl.int32)
    hi = tl.full((padded_buckets,), entries, tl.int32)
    # Bucket zero covers the original -1 expert. Build the final bound too.
    for _ in range(search_steps):
        pivot = (lo + hi) // 2
        found = tl.load(labels + pivot, pivot < entries, other=buckets).to(tl.int32)
        later = (lo < hi) & (found < (bucket - 1))
        hi = tl.where(later, hi, pivot)
        lo = tl.where(later, pivot + 1, lo)
    right = tl.gather(lo, tl.minimum(bucket + 1, padded_buckets - 1), 0)
    count = tl.where(bucket < buckets, right - lo, 0)
    pad = tl.cdiv(count, block_size) * block_size
    end = tl.cumsum(pad)
    tl.store(bounds + bucket, lo, bucket <= buckets)
    tl.store(bounds + buckets + 1 + bucket, end - pad, bucket <= buckets)
    tl.store(total, tl.sum(pad, 0))


@triton.jit
def _emit_groups(
    indices,
    bounds,
    total,
    rows_out,
    experts_out,
    entries: tl.constexpr,
    buckets: tl.constexpr,
    block_size: tl.constexpr,
    capacity: tl.constexpr,
    block_capacity: tl.constexpr,
    items: tl.constexpr,
):
    slot = tl.program_id(0)
    lane = tl.arange(0, items)
    if slot < buckets:
        begin = tl.load(bounds + slot)
        end = tl.load(bounds + slot + 1)
        pad_begin = tl.load(bounds + (buckets + 1) + slot)
        pad_end = tl.load(bounds + (buckets + 1) + slot + 1)
        for step in range(tl.cdiv(pad_end - pad_begin, items)):
            off = step * items + lane
            item = tl.load(indices + begin + off, begin + off < end, other=entries)
            tl.store(
                rows_out + pad_begin + off, item.to(tl.int32), pad_begin + off < pad_end
            )
        nblocks = (pad_end - pad_begin) // block_size
        for step in range(tl.cdiv(nblocks, items)):
            off = step * items + lane
            tl.store(
                experts_out + pad_begin // block_size + off, slot - 1, off < nblocks
            )
    else:
        # Every live route contributes a padded slot. At most capacity -
        # entries unused slots can follow the last expert.
        tail = tl.load(total)
        off = (slot - buckets) * items + lane
        tl.store(rows_out + tail + off, entries, tail + off < capacity)
        blocks = tail // block_size
        tl.store(experts_out + blocks + off, -1, blocks + off < block_capacity)


def moe_align_prefill_routes(
    ids: torch.Tensor, block_size: int, num_experts: int
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Match the stable expert layout and parallelize padding and scattering.

    The flattened route order is the input order to a stable integer sort.
    The GPU derives expert spans, then emits disjoint aligned expert blocks.
    Route IDs range from -1 through num_experts - 1. The Marlin caller
    dispatches nonempty, CUDA-resident prefill batches here.
    """
    flat = ids.reshape(-1)
    entries = flat.numel()
    buckets = num_experts + 1
    capacity = (
        entries + buckets * (block_size - 1)
        if entries >= buckets
        else entries * block_size
    )
    num_blocks = triton.cdiv(capacity, block_size)
    labels, order = torch.sort(flat, stable=True)
    bounds = ids.new_empty(2 * (buckets + 1), dtype=torch.int32)
    result = ids.new_empty(capacity, dtype=torch.int32)
    experts = ids.new_empty(num_blocks, dtype=torch.int32)
    total = ids.new_empty(1, dtype=torch.int32)
    _expert_spans[(1,)](
        labels,
        bounds,
        total,
        entries,
        buckets,
        block_size,
        entries.bit_length(),
        triton.next_power_of_2(buckets + 1),
        num_warps=4,
    )
    items = 256
    _emit_groups[(buckets + triton.cdiv(capacity - entries, items),)](
        order,
        bounds,
        total,
        result,
        experts,
        entries,
        buckets,
        block_size,
        capacity,
        num_blocks,
        items,
        num_warps=4,
    )
    return result, experts, total
