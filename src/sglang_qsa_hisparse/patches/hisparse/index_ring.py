"""Keep both C4 groups touched by a Qwen4 speculative verify window."""

import os

import torch
import triton
import triton.language as tl

from sglang.srt.runtime_context import get_context, get_spec

from sglang_qsa_hisparse import scope
from sglang_qsa_hisparse.features import HISPARSE
from sglang_qsa_hisparse.patching import patch


_META = "sglang.srt.layers.attention.qsa.metadata"
_GRAPH = "sglang.srt.layers.attention.qsa.graph_metadata"


def pending_group_count() -> int:
    if (
        os.environ.get("SGLANG_QSA_HISPARSE_V3") == "p2-offload"
        and get_context().is_config_namespace_published("spec")
        and get_spec().speculative_algorithm == "EAGLE"
        and scope.target_model_active()
    ):
        return 2
    return 1


@patch(
    f"{_META}.build_pending_ring_slots",
    "around",
    feature=HISPARSE,
    row="Q14",
    reason="Use separate pending slots for both C4 groups in P2 speculative windows.",
)
def _pending_slots(
    original, *, token_to_batch_idx, req_pool_indices, sequence_lengths,
    logical_positions, compress_ratio, is_extend,
):
    groups = pending_group_count()
    if groups == 1:
        return original(
            token_to_batch_idx=token_to_batch_idx,
            req_pool_indices=req_pool_indices,
            sequence_lengths=sequence_lengths,
            logical_positions=logical_positions,
            compress_ratio=compress_ratio,
            is_extend=is_extend,
        )
    stride = groups * compress_ratio
    rows = token_to_batch_idx.long()[:logical_positions.numel()]
    requests = req_pool_indices.long()[rows]
    offsets = logical_positions.long() % stride
    slots = requests * stride + offsets
    if is_extend:
        # Request slot zero absorbs keys already compressed within this chunk.
        lengths = sequence_lengths.long()[rows]
        pending = logical_positions >= lengths // compress_ratio * compress_ratio
        slots = torch.where(pending, slots, offsets)
    return slots


@patch(
    f"{_META}.build_group_ring_slots",
    "around",
    feature=HISPARSE,
    row="Q15",
    reason="Read the original C4 members from the widened pending index ring.",
)
def _group_slots(
    original, *, req_pool_indices, group_end_positions, sequence_ids, compress_ratio,
):
    groups = pending_group_count()
    if groups == 1:
        return original(
            req_pool_indices=req_pool_indices,
            group_end_positions=group_end_positions,
            sequence_ids=sequence_ids,
            compress_ratio=compress_ratio,
        )
    stride = groups * compress_ratio
    requests = req_pool_indices.long()[sequence_ids]
    offsets = torch.arange(
        compress_ratio - 1, -1, -1, device=group_end_positions.device, dtype=torch.long,
    )
    positions = (group_end_positions[:, None] - offsets).clamp_min(0)
    return requests[:, None] * stride + positions % stride


@triton.jit
def _remap_graph_ring(positions, slots, members, rows, RATIO: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    valid = row < rows
    pos = tl.load(positions + row, valid, 0).to(tl.int32)
    request = tl.load(slots + row, valid, 0).to(tl.int32) // RATIO
    stride: tl.constexpr = 2 * RATIO
    base = request * stride
    tl.store(slots + row, base + pos % stride, valid)
    member = tl.arange(0, RATIO)
    member_pos = tl.maximum(pos[:, None] - (RATIO - 1 - member[None, :]), 0)
    tl.store(
        members + row[:, None] * RATIO + member[None, :],
        base[:, None] + member_pos % stride,
        valid[:, None],
    )


def _remap(positions, slots, members, rows, ratio):
    if rows:
        _remap_graph_ring[(triton.cdiv(rows, 128),)](
            positions, slots, members, rows, ratio, 128, num_warps=4
        )


@patch(
    f"{_GRAPH}.launch_graph_metadata",
    "after",
    feature=HISPARSE,
    row="Q16",
    reason="Refresh widened pending-ring addresses for graph verify and draft extend.",
)
def _remap_replay_ring(_result, *, metadata, num_rows, **_kwargs):
    if pending_group_count() == 2:
        indexer = metadata.indexer_metadata
        _remap(
            indexer.decode_logical_positions, indexer.pending_ring_slots,
            indexer.graph_ring_group_locs, num_rows, indexer.compress_ratio,
        )


@patch(
    f"{_GRAPH}.launch_draft_graph_metadata",
    "after",
    feature=HISPARSE,
    row="Q17",
    reason="Refresh the same widened pending-ring addresses for each captured draft step.",
)
def _remap_draft_ring(_result, args, seq_lens, req_pool_indices, bs, num_padding):
    if pending_group_count() == 2:
        buffers, _, _, _, ratio, _ = args
        for step in buffers:
            _remap(step[5], step[6], step[7], bs, ratio)
