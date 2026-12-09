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


@pytest.mark.parametrize(
    ("width", "hot_blocks", "fifo"),
    [(2, None, False), (3, None, False), (3, 8192, False), (3, 2048, True)],
)
def test_verify_graph_reads_both_leases_and_reuses_completed_blocks(width, hot_blocks, fifo):
    device = torch.device("cuda", torch.cuda.current_device())
    head_dim, record_bytes = 256, 2048
    host = torch.empty((2, 1, 2048, record_bytes), dtype=torch.uint8, pin_memory=True)
    host.random_(256)
    keys = torch.randint(256, (32, 1, head_dim), dtype=torch.uint8, device=device)
    values = torch.randint(256, keys.shape, dtype=torch.uint8, device=device)
    ring_start, proposal_start = 2, 12
    slots = torch.tensor([1, 0], dtype=torch.int32, device=device)
    long_prefix = 3075 if width == 2 else 6147
    lengths = torch.tensor([7, long_prefix], dtype=torch.int32, device=device)
    real = torch.zeros(1, dtype=torch.int32, device=device)
    raw = torch.full((2 * width, 2051), -1, dtype=torch.int32, device=device)
    raw[0, :8] = torch.arange(8, dtype=torch.int32, device=device)
    raw[1, :8] = torch.tensor([0, 1, 2, 3, 8, -1, -1, -1], dtype=torch.int32, device=device)
    # The second lease's union outgrows one pass of the bounded UVA copy grid.
    raw[width, :2048] = torch.arange(2048, dtype=torch.int32, device=device)
    second_start = 1024 if width == 2 else 2048
    raw[width + 1, :2048] = torch.arange(second_start, second_start + 2048, device=device)
    raw[width, -3:] = torch.tensor([long_prefix - 3, long_prefix - 1, long_prefix], device=device)
    raw[width + 1, -1] = long_prefix + 1
    if width == 3:
        raw[2, -3:] = torch.arange(7, 10, device=device)
        raw[width + 2, :2048] = torch.arange(4096, 6144, device=device)
        raw[width + 2, -3:] = torch.arange(long_prefix, long_prefix + 3, device=device)
    compact = torch.zeros((2, 2 * width * 2052, 1, head_dim), device=device, dtype=torch.uint8)
    table = torch.zeros((2 * width, 8192), device=device, dtype=torch.int32)
    cache = PackedVerifyCache(
        host, "cuda", heads=1, head_dim=head_dim, verify_width=width, refetch_stats=True,
        hot_blocks=hot_blocks, fifo=fifo,
    )

    def gather():
        cache.gather(0, raw, slots, lengths, real, keys, values, ring_start,
                     proposal_start, compact, table)

    gather()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        gather()
    real.fill_(2)
    graph.replay()
    assert cache.miss_bytes.tolist() == [[long_prefix // 4 * record_bytes, record_bytes]]

    for i, (slot, length) in enumerate(zip([1, 0], [7, long_prefix])):
        ring = slice(ring_start + 5 * slot, ring_start + 5 * slot + 5)
        proposal = slice(proposal_start + width * slot, proposal_start + width * (slot + 1))
        for j in range(width):
            row = width * i + j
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


def test_fifo_wrap_preserves_hits_and_gathers_the_correct_kv():
    device = torch.device("cuda", torch.cuda.current_device())
    block_count, head_dim = 2600, 8
    record_bytes = 8 * head_dim
    host = torch.empty((1, 1, block_count, record_bytes), dtype=torch.uint8, pin_memory=True)
    host.random_(256)
    cache = PackedVerifyCache(
        host, device, heads=1, head_dim=head_dim, verify_width=3, refetch_stats=True,
        hot_blocks=1545, fifo=True,
    )
    raw = torch.full((3, 2051), -1, dtype=torch.int32, device=device)
    compact = torch.zeros((2, 3 * 2052, 1, head_dim), dtype=torch.uint8, device=device)
    table = torch.zeros((3, cache.capacity), dtype=torch.int32, device=device)
    raw_pool = torch.zeros((8, 1, head_dim), dtype=torch.uint8, device=device)
    slot = torch.zeros(1, dtype=torch.int32, device=device)
    length = torch.full_like(slot, block_count * 4 - 4)
    real = torch.zeros_like(slot)

    def gather():
        cache.gather(0, raw, slot, length, real, raw_pool, raw_pool, 0, 5, compact, table)

    gather()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        gather()
    real.fill_(1)

    def replay(starts, misses):
        blocks = torch.tensor(starts).unsqueeze(1) + torch.arange(512)
        positions = (blocks.unsqueeze(-1) * 4 + torch.arange(4)).reshape(3, 2048)
        raw[:, :2048].copy_(positions)
        graph.replay()
        assert cache.miss_bytes.item() == misses * record_bytes
        for row in range(3):
            physical = table[row, positions[row].to(device)].long()
            expected = host[0, 0, blocks[row]].view(512, 2, 4, head_dim)
            expected = expected.permute(1, 0, 2, 3).reshape(2, 2048, 1, head_dim)
            torch.testing.assert_close(compact[:, physical].cpu(), expected)

    replay((0, 512, 1024), 1536)
    replay((0, 1536, 2048), 1024)
    replay((0, 1536, 2048), 0)
    assert not cache.errors.any().item()


@pytest.mark.parametrize(
    "width,lengths,counts",
    [
        (2, [7, 6], [2, 1]), (3, [7, 6], [3, 1]), (3, [7, 5], [2, 3]),
        (4, [7, 5], [4, 4]), (5, [7, 5], [5, 4]),
    ],
)
def test_verify_graph_commit_preserves_the_old_tail_before_ring_wrap(width, lengths, counts):
    device = torch.device("cuda", torch.cuda.current_device())
    head_dim, record_bytes = 256, 2048
    host = torch.zeros((2, 2, 8, record_bytes), dtype=torch.uint8, pin_memory=True)
    ring_start, proposal_start = 2, 12
    keys = [torch.randint(256, (32, 1, head_dim), device=device, dtype=torch.uint8)
            for _ in range(2)]
    values = [torch.randint(256, k.shape, device=device, dtype=torch.uint8) for k in keys]
    initial = [(k.cpu(), v.cpu()) for k, v in zip(keys, values)]
    full = SimpleNamespace(k_buffer=keys, v_buffer=values)
    commit = PackedVerifyCommit(full, host, ring_start, proposal_start, device, verify_width=width)

    # The deferred host-readback path must never write a malformed prefix to KV.
    indices = [[1] + [-1] * (width - 1), [width] + [-1] * (width - 2) + [2 * width]]
    rejected = commit.commit(
        torch.tensor([1, 0], dtype=torch.int32, device=device),
        torch.tensor(lengths, dtype=torch.int32, device=device),
        torch.tensor(indices, dtype=torch.int32, device=device),
    )
    rejected.synchronize()
    for layer, (key, value) in enumerate(initial):
        assert torch.equal(keys[layer].cpu(), key)
        assert torch.equal(values[layer].cpu(), value)
    assert not host.any()

    accepted = [
        list(range(row * width, row * width + count)) + [-1] * (width - count)
        for row, count in enumerate(counts)
    ]
    event = commit.commit(
        torch.tensor([1, 0], dtype=torch.int32, device=device),
        torch.tensor(lengths, dtype=torch.int32, device=device),
        torch.tensor(accepted, dtype=torch.int32, device=device),
    )
    event.synchronize()

    for layer, (key, value) in enumerate(initial):
        expected_k, expected_v = key.clone(), value.clone()
        expected_host = torch.zeros_like(host[:, layer])
        for slot, length, count in zip([1, 0], lengths, counts):
            start = ring_start + slot * 5 + 1
            for j in range(count):
                proposal = proposal_start + slot * width + j
                position = length + j
                destination = start + position % 4
                expected_k[destination] = key[proposal]
                expected_v[destination] = value[proposal]
                if position % 4 == 3:
                    expected_host[slot, position // 4] = torch.cat((
                        expected_k[start:start + 4].flatten(),
                        expected_v[start:start + 4].flatten(),
                    ))
        torch.testing.assert_close(keys[layer].cpu(), expected_k)
        torch.testing.assert_close(values[layer].cpu(), expected_v)
        torch.testing.assert_close(host[:, layer], expected_host)
