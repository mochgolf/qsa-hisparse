"""A proposal crossing a C4 boundary must preserve its earlier members."""

import pytest
import torch
from sglang.srt.layers.attention.qsa.graph_metadata import launch_draft_graph_metadata
from sglang.srt.layers.attention.qsa.metadata import (
    build_group_ring_slots,
    build_pending_ring_slots,
)

from sglang_qsa_hisparse.patches.hisparse import index_ring


@pytest.mark.parametrize("start", [128357, 128358, 128359])
@pytest.mark.parametrize("width", [2, 3, 4, 5])
def test_group_members_survive_the_whole_verify_write(monkeypatch, start, width):
    monkeypatch.setattr(index_ring, "pending_group_count", lambda: 2)
    request = torch.tensor([1])
    ratio = 4
    start_group = start // ratio * ratio
    ring = torch.full((16,), -1, dtype=torch.long)

    def store(positions):
        slots = index_ring._pending_slots(
            build_pending_ring_slots,
            token_to_batch_idx=torch.zeros_like(positions),
            req_pool_indices=request,
            sequence_lengths=torch.tensor([int(positions[-1]) + 1]),
            logical_positions=positions,
            compress_ratio=ratio,
            is_extend=False,
        )
        ring[slots] = positions

    def members(end):
        slots = index_ring._group_slots(
            build_group_ring_slots,
            req_pool_indices=request,
            group_end_positions=torch.tensor([end]),
            sequence_ids=torch.tensor([0]),
            compress_ratio=ratio,
        )
        return ring[slots].flatten().tolist()

    store(torch.arange(start_group, start))
    store(torch.arange(start, start + width))
    group_end = start_group + ratio - 1
    for end in range(group_end, start + width, ratio):
        assert members(end) == list(range(end - ratio + 1, end + 1))

    # Accept the first row and overwrite the rejected suffix in the next window.
    next_start = start + 1
    store(torch.arange(next_start, next_start + width))
    if next_start <= group_end < next_start + width:
        assert members(group_end) == list(range(start_group, group_end + 1))


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_graph_replay_ring_addresses_for_two_leases():
    ratio, stride = 4, 8
    positions = torch.tensor([128358, 128359, 128360, 7, 8, 9, 0], device="cuda")
    requests = torch.tensor([1, 1, 1, 3, 3, 3, 0], device="cuda")
    slots = requests * ratio + positions % ratio
    members = torch.empty((positions.numel(), ratio), device="cuda", dtype=torch.int32)
    native_slots = slots.clone()
    index_ring._remap(positions, slots, members, positions.numel(), ratio)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        slots.copy_(native_slots)
        index_ring._remap(positions, slots, members, positions.numel(), ratio)
    graph.replay()
    expected_slots, expected_groups = [], []
    for pos, req in zip(positions.tolist(), requests.tolist()):
        expected_slots.append(req * stride + pos % stride)
        expected_groups.append([
            req * stride + max(0, p) % stride for p in range(pos - ratio + 1, pos + 1)
        ])
    assert slots.tolist() == expected_slots
    assert members.tolist() == expected_groups


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("draft_passes", [1, 2, 3])
def test_fused_draft_metadata_matches_native_and_ring_remap(draft_passes):
    full_page, ratio, pages = 64, 4, 2001
    table = torch.arange(
        4 * pages * full_page, device="cuda", dtype=torch.int32
    ).view(4, -1)

    def arguments():
        def field(shape=(1,), dtype=torch.int32):
            return torch.full(shape, -1, device="cuda", dtype=dtype)

        buffers = tuple(
            (field(), field(), field(), field(), field((1, pages)), field(),
             field(dtype=torch.int64), field((1, ratio)), field())
            for _ in range(draft_passes)
        )
        return (buffers, table, table.stride(0), pages, ratio, full_page)

    expected, actual = arguments(), arguments()
    seq_lens = torch.empty((1,), device="cuda", dtype=torch.int64)
    req_pool = torch.empty((1,), device="cuda", dtype=torch.int32)
    for length, req in ((0, 0), (3, 3), (4, 1), (7, 2), (8, 3), (127747, 2), (127748, 1)):
        seq_lens.fill_(length)
        req_pool.fill_(req)
        launch_draft_graph_metadata(expected, seq_lens, req_pool, 1, 0)
        for ref in expected[0]:
            index_ring._remap(ref[5], ref[6], ref[7], 1, ratio)
        index_ring._launch_widened_draft_metadata(actual, seq_lens, req_pool)
        for out, ref in zip(actual[0], expected[0], strict=True):
            for result, reference in zip(out, ref, strict=True):
                torch.testing.assert_close(result, reference, atol=0, rtol=0)
