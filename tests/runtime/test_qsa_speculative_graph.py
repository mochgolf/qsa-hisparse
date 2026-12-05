"""Byte oracles for P2 target verification's CUDA gather and commit."""

from types import SimpleNamespace

import pytest
import torch

from sglang_qsa_hisparse.hisparse.speculative import gather_verify_kv
from sglang_qsa_hisparse.hisparse.speculative_graph import PackedVerifyCache
from sglang_qsa_hisparse.hisparse.verify_graph_commit import PackedVerifyCommit


pytestmark = [
    pytest.mark.gpu,
    pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA UVA"),
]


def test_verify_graph_reads_both_leases_and_reuses_completed_blocks():
    device = torch.device("cuda", torch.cuda.current_device())
    head_dim, record_bytes = 256, 2048
    host = torch.empty((2, 1, 1024, record_bytes), dtype=torch.uint8, pin_memory=True)
    host.random_(256)
    keys = torch.randint(256, (32, 1, head_dim), dtype=torch.uint8, device=device)
    values = torch.randint(256, keys.shape, dtype=torch.uint8, device=device)
    ring_start, proposal_start = 2, 12
    slots = torch.tensor([1, 0], dtype=torch.int32, device=device)
    lengths = torch.tensor([7, 3075], dtype=torch.int32, device=device)
    real = torch.zeros(1, dtype=torch.int32, device=device)
    raw = torch.full((4, 2051), -1, dtype=torch.int32, device=device)
    raw[0, :8] = torch.arange(8, dtype=torch.int32, device=device)
    raw[1, :8] = torch.tensor([0, 1, 2, 3, 8, -1, -1, -1], dtype=torch.int32, device=device)
    # The second lease's union outgrows one pass of the bounded UVA copy grid.
    raw[2, :2048] = torch.arange(2048, dtype=torch.int32, device=device)
    raw[3, :2048] = torch.arange(1024, 3072, dtype=torch.int32, device=device)
    raw[2, -3:] = torch.tensor([3072, 3074, 3075], dtype=torch.int32, device=device)
    raw[3, -1] = 3076
    compact = torch.zeros((2, 4 * 2052, 1, head_dim), device=device, dtype=torch.uint8)
    table = torch.zeros((4, 4096), device=device, dtype=torch.int32)
    cache = PackedVerifyCache(host, "cuda", heads=1, head_dim=head_dim, refetch_stats=True)

    def gather():
        cache.gather(0, raw, slots, lengths, real, keys, values, ring_start,
                     proposal_start, compact, table)

    gather()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        gather()
    real.fill_(2)
    graph.replay()
    assert cache.miss_bytes.tolist() == [[768 * record_bytes, record_bytes]]

    for i, (slot, length) in enumerate(zip([1, 0], [7, 3075])):
        ring = slice(ring_start + 5 * slot, ring_start + 5 * slot + 5)
        proposal = slice(proposal_start + 2 * slot, proposal_start + 2 * slot + 2)
        for j in range(2):
            row = 2 * i + j
            pos, expected_k, expected_v, _ = gather_verify_kv(
                raw[row], length + j + 1, length, host[slot, 0], keys[ring],
                values[ring], keys[proposal], values[proposal],
            )
            physical = table[row, pos].long()
            torch.testing.assert_close(compact[0, physical], expected_k)
            torch.testing.assert_close(compact[1, physical], expected_v)

    graph.replay()
    assert cache.miss_bytes.tolist() == [[0, 0]]
    cache.reset(1)
    graph.replay()
    assert cache.miss_bytes.tolist() == [[0, record_bytes]]
    assert not cache.errors.any().item()


def test_verify_graph_commit_preserves_the_old_tail_before_ring_wrap():
    device = torch.device("cuda", torch.cuda.current_device())
    head_dim, record_bytes = 256, 2048
    host = torch.zeros((2, 2, 8, record_bytes), dtype=torch.uint8, pin_memory=True)
    ring_start, proposal_start = 2, 12
    keys = [torch.randint(256, (32, 1, head_dim), device=device, dtype=torch.uint8)
            for _ in range(2)]
    values = [torch.randint(256, k.shape, device=device, dtype=torch.uint8) for k in keys]
    initial = [(k.cpu(), v.cpu()) for k, v in zip(keys, values)]
    full = SimpleNamespace(k_buffer=keys, v_buffer=values)
    commit = PackedVerifyCommit(full, host, ring_start, proposal_start, device)
    event = commit.commit(
        torch.tensor([1, 0], dtype=torch.int32, device=device),
        torch.tensor([7, 6], dtype=torch.int32, device=device),
        torch.tensor([[0, 1], [2, -1]], dtype=torch.int32, device=device),
    )
    event.synchronize()

    for layer, (key, value) in enumerate(initial):
        expected_k = torch.cat((key[8:11].flatten(), key[14].flatten()))
        expected_v = torch.cat((value[8:11].flatten(), value[14].flatten()))
        torch.testing.assert_close(host[1, layer, 1], torch.cat((expected_k, expected_v)))
        assert not host[0, layer].any()
        for got, before in ((keys[layer].cpu(), key), (values[layer].cpu(), value)):
            expected = before.clone()
            expected[8], expected[11], expected[5] = before[15], before[14], before[12]
            torch.testing.assert_close(got, expected)
