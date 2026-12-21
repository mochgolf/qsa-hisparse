"""The same captured graph must survive growth, drain and physical lease reuse."""
import pytest
import torch

from sglang_qsa_hisparse.hisparse.speculative_graph import PackedVerifyCache

pytestmark = [
    pytest.mark.gpu,
    pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA VMM"),
]


def test_direct_graph_reuse_and_growth(monkeypatch):
    host = torch.empty((2, 2, 4096, 4096), dtype=torch.uint8, pin_memory=True)
    host.random_(256)
    cache = PackedVerifyCache(
        host, "cuda", heads=1, head_dim=512, verify_width=4,
        hot_blocks=4096, fifo=True, demand_map=True, refetch_stats=True,
    )
    pages = cache.pages
    anchor = pages.mapped_bytes
    ptr = cache.hot.data_ptr()
    device = cache.device
    raw = torch.full((8, 2051), -1, device=device, dtype=torch.int32)
    lengths = torch.zeros(2, device=device, dtype=torch.int32)
    slots = torch.tensor([1, 0], device=device, dtype=torch.int32)
    real = torch.zeros(1, device=device, dtype=torch.int32)
    pool = torch.zeros((18, 1, 512), device=device, dtype=torch.uint8)
    table = torch.zeros((8, cache.capacity), device=device, dtype=torch.int32)
    outputs = [torch.empty((2, 8 * 2052, 1, 512), device=device, dtype=torch.uint8)
               for _ in range(2)]

    def gather():
        for layer, out in enumerate(outputs):
            cache.gather(layer, raw, slots, lengths, real, pool, pool, 0, 10, out, table)

    def check(block, misses):
        raw[:, 0:4] = torch.arange(4, device=device) + block * 4
        lengths.fill_((block + 1) * 4)
        graph.replay()
        assert cache.miss_bytes.tolist() == [[n * 4096 for n in misses]] * 2
        assert not cache.errors.any().item()
        assert cache.hot.data_ptr() == ptr
        for row, slot in [(0, 1), (4, 0)]:
            p = table[row, block * 4:block * 4 + 4].long()
            for layer, out in enumerate(outputs):
                expected = host[slot, layer, block].view(2, 4, 1, 512)
                assert torch.equal(out[:, p].cpu(), expected)

    try:
        gather()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            gather()
        assert pages.mapped_bytes == anchor
        real.fill_(2)
        for slot in (0, 1):
            pages.ensure(slot, 8195)
        assert pages.mapped_bytes == 32 << 20
        check(2047, [1, 1])
        check(2047, [0, 0])

        original = pages._map
        def reject_second_layer(addr, size, extents):
            if addr >= ptr + pages._stride:
                raise RuntimeError("injected OOM")
            original(addr, size, extents)
        with monkeypatch.context() as m:
            m.setattr(pages, "_map", reject_second_layer)
            with pytest.raises(RuntimeError, match="injected OOM"):
                pages.ensure(1, 8196)
        assert pages.mapped_bytes == 32 << 20
        check(2047, [0, 0])
        for slot in (1, 0):
            pages.ensure(slot, 8196)
        assert pages.mapped_bytes == cache.hot.nbytes
        check(2048, [1, 1])
        check(2047, [0, 0])
        torch.cuda.synchronize()
        pages.release(1)
        assert pages.mapped_bytes == 32 << 20
        host[1].bitwise_not_()
        cache.reset(1)
        pages.ensure(1, 8192)
        check(2047, [0, 1])
        torch.cuda.synchronize()
        pages.release(0)
        pages.release(1)
        assert pages.mapped_bytes == anchor

        # Only the primary lease may retain physical pages. Reusing them
        # must miss on new host data even when the C4 indices are identical.
        pages.set_keep_limit(8192)
        for slot in (0, 1):
            cache.reset(slot)
            pages.prepare(slot, 8192)
        check(2047, [1, 1])
        torch.cuda.synchronize()
        for slot in (0, 1):
            pages.retire(slot)
        assert pages.mapped_bytes == 16 << 20
        host[0].bitwise_not_()
        cache.reset(0)
        with monkeypatch.context() as m:
            def reject_map(*args):
                pytest.fail("same-size primary lease remapped")
            m.setattr(pages, "_map", reject_map)
            pages.prepare(0, 8192)
        cache.reset(1)
        pages.prepare(1, 8192)
        check(2047, [1, 1])
        torch.cuda.synchronize()
        for slot in (0, 1):
            pages.retire(slot)
        cache.reset(0)
        pages.prepare(0, 4)
        assert pages.mapped_bytes == anchor
        pages.ensure(0, 8196)
        pages.retire(0)
        assert pages.mapped_bytes == anchor
        with pytest.raises(ValueError, match="retained prefix"):
            pages.set_keep_limit(16385)

        # A retiring secondary may stay mapped across a short batch tail.
        # Later exits cannot extend the deadline. The final request, an
        # explicit flush before reuse, or expiry returns its physical pages.
        for trigger in ("expiry", "last", "admission"):
            pages.prepare(0, 8192)
            pages.prepare(1, 8192)
            pages.retire(1, grace=2)
            pages.advance()
            assert pages.mapped_bytes == 32 << 20
            if trigger == "last":
                pages.retire(0)
            elif trigger == "admission":
                pages.flush_retired()
            else:
                pages.advance()
                assert pages.mapped_bytes == 32 << 20
                pages.advance()
            assert pages.mapped_bytes == 16 << 20
        pages.release(0)
        assert pages.mapped_bytes == anchor
    finally:
        torch.cuda.synchronize()
        pages.close()


def test_no_vmm_for_evicting_cache():
    host = torch.empty((1, 1, 4096, 64), dtype=torch.uint8, pin_memory=True)
    with pytest.raises(ValueError, match="DIRECT"):
        PackedVerifyCache(host, "cuda", heads=1, head_dim=8, fifo=True,
                          hot_blocks=2048, demand_map=True)
