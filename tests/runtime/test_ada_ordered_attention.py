import pytest
import torch


@pytest.mark.gpu
@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != (8, 9),
    reason="requires SM89",
)
@pytest.mark.parametrize("initial,replayed", [((2051,), (1,)), ((1, 64, 65), (0, 2048, 2051))])
def test_ordered_attention_matches_native_after_graph_replay(initial, replayed):
    from sglang.kernels.ops.attention.flash_attention import flash_attn_varlen_func

    from sglang_qsa_hisparse.kernels.ada_ordered_attention import ordered_packed_attention

    device = torch.device("cuda")
    generator = torch.Generator(device=device).manual_seed(861)
    rows = len(initial)
    topk = 2051
    q = torch.randn((rows, 16, 256), generator=generator, device=device, dtype=torch.bfloat16)
    k = torch.randn((rows * topk, 2, 256), generator=generator, device=device, dtype=q.dtype)
    v = torch.randn(k.shape, generator=generator, device=device, dtype=q.dtype)
    cu_q = torch.arange(rows + 1, device=device, dtype=torch.int32)
    cu_k = torch.empty_like(cu_q)

    def set_lengths(lengths):
        cu_k[0] = 0
        cu_k[1:] = torch.tensor(lengths, device=device).cumsum(0)

    def native():
        return flash_attn_varlen_func(
            q, k, v, cu_q, cu_k, max_seqlen_q=1, max_seqlen_k=topk,
            softmax_scale=0.0625, causal=True,
        )

    set_lengths(initial)
    ordered_packed_attention(q, k, v, cu_k, topk, 0.0625)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        actual = ordered_packed_attention(q, k, v, cu_k, topk, 0.0625)

    for lengths in (initial, replayed):
        set_lengths(lengths)
        graph.replay()
        assert torch.equal(actual.view(torch.int16), native().view(torch.int16))
