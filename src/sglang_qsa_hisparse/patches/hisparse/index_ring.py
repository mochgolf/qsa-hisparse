"""Keep both C4 groups touched by a Qwen4 speculative verify window."""

import os

import torch
import triton
import triton.language as tl

from sglang.srt.layers.attention.qsa.graph_metadata import _qsa_graph_row_metadata_kernel
from sglang.srt.runtime_context import get_context, get_parallel, get_spec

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
    "sglang.srt.layers.attention.qwen_sparse_attn_backend.QwenSparseAttnBackend._require_chain_speculation",
    "around",
    feature=HISPARSE,
    row="Q18",
    reason="Allow five verify rows when the two physical C4 index groups are present.",
)
def _validate_wide_chain(original, self, forward_mode, spec_info):
    if (
        forward_mode is not None
        and forward_mode.is_target_verify()
        and getattr(spec_info, "topk", 1) == 1
        and getattr(spec_info, "draft_token_num", 0) == 5
        and self.compress_ratio == 4
        and pending_group_count() == 2
        and get_parallel().tp_size == 1
    ):
        pool = self.token_to_kv_pool
        # A pending group can have three committed keys before a five-row
        # verify. The preceding tail and all proposals fit in eight slots.
        rows = pool.qsa_num_request_slots * 2 * self.compress_ratio
        if (
            pool.qsa_rope_position_buffer.shape[0] >= rows
            and all(key.shape[0] >= rows for key in pool.qsa_key_state_buffer_pool)
        ):
            return None
    return original(self, forward_mode, spec_info)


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
    "around",
    feature=HISPARSE,
    row="Q17",
    depends=(f"{_GRAPH}._qsa_graph_row_metadata_kernel",),
    reason="Refresh the same widened pending-ring addresses for each captured draft step.",
)
def _remap_draft_ring(original, args, seq_lens, req_pool_indices, bs, num_padding):
    groups = pending_group_count()
    buffers, _, _, _, ratio, _ = args
    if (
        groups == 2
        and bs == 1
        and not num_padding
        and 1 <= len(buffers) <= 3
        and ratio == 4
        and os.environ.get("SGLANG_QSA_TP1_FUSED_DRAFT_METADATA") == "1"
        and get_parallel().tp_size == 1
    ):
        _launch_widened_draft_metadata(args, seq_lens, req_pool_indices)
        return None

    result = original(args, seq_lens, req_pool_indices, bs, num_padding)
    if groups == 2:
        for step in buffers:
            _remap(step[5], step[6], step[7], bs, ratio)
    return result


@triton.jit
def _widened_draft_metadata_step(
    row_seq_lens,
    row_req_pool,
    compressed_lens,
    write_locs,
    page_table,
    positions,
    slots,
    members,
    prefix_lens,
    seq_lens,
    req_pool,
    req_to_token,
    row_stride,
    MAX_PAGES: tl.constexpr,
    RATIO: tl.constexpr,
    FULL_PAGE: tl.constexpr,
    STEP: tl.constexpr,
):
    _qsa_graph_row_metadata_kernel(
        row_seq_lens, row_req_pool, compressed_lens, write_locs, page_table,
        positions, slots, members, req_to_token, row_stride, MAX_PAGES,
        RATIO, FULL_PAGE, 128, seq_lens, req_pool, prefix_lens,
        bs=1, num_padding=0, extend_len=0, seq_offset=STEP + 1, MODE=0,
    )

    # The native row helper writes the ring only in page tile zero. Replace
    # those scalar stores in the same CTA before the draft graph reads them.
    if tl.program_id(1) == 0:
        pos = tl.maximum(tl.load(seq_lens).to(tl.int32) + STEP, 0)
        stride: tl.constexpr = 2 * RATIO
        base = tl.load(req_pool).to(tl.int32) * stride
        tl.store(slots, base + pos % stride)
        for k in tl.static_range(RATIO):
            member = tl.maximum(pos - (RATIO - 1 - k), 0)
            tl.store(members + k, base + member % stride)


@triton.jit
def _widened_draft_metadata_kernel(
    buffers, seq_lens, req_pool, req_to_token, row_stride,
    MAX_PAGES: tl.constexpr, RATIO: tl.constexpr, FULL_PAGE: tl.constexpr,
):
    for step in tl.static_range(len(buffers)):
        if tl.program_id(2) == step:
            fields = buffers[step]
            _widened_draft_metadata_step(
                fields[0], fields[1], fields[2], fields[3], fields[4],
                fields[5], fields[6], fields[7], fields[8],
                seq_lens, req_pool, req_to_token, row_stride, MAX_PAGES, RATIO, FULL_PAGE, step,
            )


def _launch_widened_draft_metadata(args, seq_lens, req_pool_indices):
    buffers, req_to_token, row_stride, max_pages, ratio, full_page = args
    _widened_draft_metadata_kernel[(1, triton.cdiv(max_pages, 128), len(buffers))](
        buffers, seq_lens, req_pool_indices, req_to_token, row_stride,
        max_pages, ratio, full_page, num_warps=1,
    )
