"""MTP draft extend and sparse selection reuse with changing graph inputs."""

from types import SimpleNamespace

import pytest
import torch

from sglang.srt.layers.moe.topk import StandardTopKOutput
from sglang.srt.model_executor.forward_batch_info import ForwardMode
from sglang_qsa_hisparse.patches.model_compat import ada_small_bf16 as ada
from sglang_qsa_hisparse.patches.model_compat import qsa_attention as qsa


@pytest.fixture
def extension(monkeypatch):
    monkeypatch.delenv("SGLANG_QSA_SM89_SKINNY_BF16", raising=False)
    model = SimpleNamespace(
        _qsa_extend_last=True, start_layer=0, end_layer=1, has_ple=False,
        layers=[SimpleNamespace(is_qsa=True)],
    )
    ids = SimpleNamespace(shape=(4,), is_cuda=True, device=torch.device("cpu"))
    batch = SimpleNamespace(
        batch_size=1, forward_mode=ForwardMode.DRAFT_EXTEND_V2,
        spec_info=SimpleNamespace(
            select_index=torch.tensor([3]), num_tokens_per_req=4,
            num_front_tokens=0, num_tokens_for_logprob_per_req=1,
        ),
    )
    return SimpleNamespace(model=model), ids, batch


def _run(extension, forward):
    mtp, ids, batch = extension
    return ada._small_projection_scope(forward, mtp, ids, None, batch)


@pytest.mark.parametrize("case", [
    "opt_out", "target", "prefill", "multi", "width", "missing", "dtype", "layers",
    "ple", "front", "logprobs", "cpu", "non_qsa",
])
def test_unsupported_extension_keeps_native_path(extension, case):
    mtp, ids, batch = extension
    if case == "opt_out":
        del mtp.model._qsa_extend_last
    elif case == "target":
        batch.forward_mode = ForwardMode.TARGET_VERIFY
    elif case == "prefill":
        batch.forward_mode = ForwardMode.EXTEND
    elif case == "multi":
        batch.batch_size = 2
    elif case == "width":
        ids.shape = (3,)
    elif case == "missing":
        batch.spec_info.select_index = None
    elif case == "dtype":
        batch.spec_info.select_index = torch.tensor([1.0])
    elif case == "layers":
        mtp.model.end_layer = 2
    elif case == "ple":
        mtp.model.has_ple = True
    elif case == "front":
        batch.spec_info.num_front_tokens = 1
    elif case == "logprobs":
        batch.spec_info.num_tokens_for_logprob_per_req = 4
    elif case == "cpu":
        ids.is_cuda = False
    elif case == "non_qsa":
        mtp.model.layers[0].is_qsa = False
    assert _run(extension, lambda *a: ada._extend_row.get()) is None


def test_exception_does_not_leak_selection(extension):
    def fail(*args):
        assert ada._extend_row.get() is extension[2].spec_info.select_index
        raise RuntimeError("failed forward")

    with pytest.raises(RuntimeError, match="failed forward"):
        _run(extension, fail)
    assert ada._extend_row.get() is None


def test_router_keeps_four_rows_but_experts_consume_only_one(extension):
    values = torch.arange(4, dtype=torch.bfloat16)[:, None].expand(4, 2048).contiguous()

    def gate(x):
        assert x.shape == (4, 2048)
        return x[:, :8], None

    def topk(x, logits):
        return StandardTopKOutput(logits.float(), logits.int(), logits)

    def experts(x, routes):
        assert x.shape == (1, 2048)
        for field in routes:
            assert torch.equal(field, x[:, :8].to(field.dtype))
        return x + 1

    block = SimpleNamespace(gate=gate, topk=topk, experts=experts, enable_shared_expert_fusion=False)
    index = extension[2].spec_info.select_index
    for row in (0, 3, 2, 1):
        index.fill_(row)
        result = _run(extension, lambda *a: ada._target_routed_experts(None, block, values))
        assert torch.equal(result[index], values[index] + 1)
        assert result.is_contiguous()
        assert ada._extend_row.get() is None


def test_select_decode_scores_the_matching_logical_row(extension, monkeypatch):
    rows = torch.arange(4, dtype=torch.int32)
    index = extension[2].spec_info.select_index
    monkeypatch.setattr(qsa, "get_context", lambda: SimpleNamespace(is_config_namespace_published=lambda _: False))

    def score(q, cache, pages, lengths, limit, **kw):
        assert q.shape[0] == 1
        assert torch.equal(q[:, 0], rows[index])
        assert torch.equal(pages[:, 0], rows[index] + 10)
        assert torch.equal(lengths, rows[index] + 20)
        return q

    def expand(blocks, positions, lengths, **kw):
        assert torch.equal(positions, rows[index] + 30)
        assert torch.equal(lengths, rows[index] + 31)
        return blocks

    monkeypatch.setattr(qsa, "qsa_mqa_decode", score)
    monkeypatch.setattr(qsa, "qsa_fast_topk", lambda logits, *a, **kw: logits)
    monkeypatch.setattr(qsa, "expand_qsa_block_indices", expand)
    layer = SimpleNamespace(block_topk=512, compress_ratio=4, token_topk=2048)

    def forward(*args):
        return qsa.select_decode_tokens(
            layer, rows[:, None], None, rows[:, None] + 10, rows + 20,
            256, rows + 30, rows + 31,
        )

    for row in (2, 0, 3, 1):
        index.fill_(row)
        topk = _run(extension, forward)
        assert topk.shape == (4, 1)
        assert torch.equal(topk.index_select(0, index)[:, 0], rows[index])


@pytest.mark.gpu
def test_draft_tail_survives_holes_and_scratch_reuse():
    # A fixed-width seed is followed by the positions added by the draft.
    # Vary the row lengths, including an empty (padded) request on replay.
    n, width = 4, 2054
    with torch.device("cuda"):
        indices = torch.full((n, width), -1, dtype=torch.int32)
        indices[:, :4] = torch.tensor([3, 1, -1, 5], dtype=torch.int32)
        indices[:, -3:] = torch.tensor([6, 7, 8], dtype=torch.int32)
        lengths = torch.tensor([7, 8, 9, 4], dtype=torch.int32)
        counts = torch.empty_like(lengths)
        cu = torch.empty(n + 1, dtype=torch.int32)
        table = torch.arange(n * 10, dtype=torch.int32).view(n, -1)
        req = torch.tensor([1, 3, 2, 0], dtype=torch.int32)
        k = torch.arange(n * 10, dtype=torch.bfloat16)[:, None, None].expand(-1, 2, 64).contiguous()
        v = -k
        out = torch.empty((2, n * width, 2, 64), dtype=k.dtype)

    def gather():
        packed = qsa.pack_mtp_indices(indices, lengths)
        qsa.qwen_sparse_fa2_cu_seqlens_triton(lengths, packed, counts, cu, n, width)
        qsa.qwen_sparse_kv_extraction_compact_triton(
            k, v, table, req, packed, lengths, cu, out[0], out[1], n, width,
        )

    gather()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        gather()
    for lens in ([7, 8, 9, 4], [0, 9, 7, 8]):
        lengths.copy_(torch.tensor(lens, dtype=lengths.dtype))
        before = indices.clone()
        out.fill_(float("nan"))
        graph.replay()
        valid = (before >= 0) & (before < lengths[:, None])
        slots = table[req[:, None].expand_as(before)[valid].long(), before[valid].long()]
        assert torch.equal(indices, before)
        assert torch.equal(counts, valid.sum(1))
        assert torch.equal(cu[1:], counts.cumsum(0))
        assert torch.equal(out[0, : slots.numel()], k[slots])
        assert torch.equal(out[1, : slots.numel()], v[slots])
        indices[:, -3:] = indices[:, -3:].roll(1, 1)


@pytest.mark.gpu
def test_one_capture_selects_the_correct_paged_query_for_all_four_rows(extension, monkeypatch):
    if torch.cuda.get_device_capability() != (8, 9):
        pytest.skip("SM89 ordered attention")
    monkeypatch.setenv("SGLANG_QSA_TP1_ORDERED_ATTENTION", "1")
    monkeypatch.setenv("SGLANG_QSA_HISPARSE_V3", "p2-offload")
    monkeypatch.setattr(qsa, "get_parallel", lambda: SimpleNamespace(tp_size=1))
    monkeypatch.setattr(qsa, "_sm89_split_decode_enabled", lambda device: False)
    monkeypatch.setattr(qsa, "_resolve_trtllm_sparse_decode", lambda: None)

    def unused(**kwargs):
        raise AssertionError("expected ordered packed attention")

    unused.__module__ = "sglang.kernels.ops.attention.flash_attention"
    monkeypatch.setattr(qsa, "_resolve_flash_attn_varlen_func", lambda: unused)
    _, ids, batch = extension
    index = batch.spec_info.select_index = torch.tensor([3], device="cuda")
    ids.device = index.device
    with torch.device("cuda"):
        q = torch.randn((4, 16, 256), dtype=torch.bfloat16)
        k, v = torch.randn((2, 128, 2, 256)).to(torch.float8_e4m3fn)
        lengths = torch.arange(62, 66, dtype=torch.int32)
        table = torch.arange(128, dtype=torch.int32)[None, :]
        indices = torch.arange(2051, dtype=torch.int32)[None, :].expand(4, -1)
        indices = torch.where(indices < lengths[:, None], indices, -1)
        metadata = SimpleNamespace(
            is_cuda_graph=True, sequence_lengths=lengths,
            row_req_pool_indices=torch.zeros(4, dtype=torch.int32),
            fa2_valid_counts=torch.empty(4, dtype=torch.int32),
            fa2_cu_seqlens_k=torch.empty(5, dtype=torch.int32),
            fa2_cu_seqlens_q=torch.arange(5, dtype=torch.int32),
        )
        packed = torch.empty((2, 4 * 2051, 2, 256), dtype=torch.bfloat16).unbind(0)

    kv = SimpleNamespace(key=lambda: k, value=lambda: v)
    layer = SimpleNamespace(layer_id=0, scaling=1 / 16)
    backend = SimpleNamespace(
        token_to_kv_pool=SimpleNamespace(layer_router=SimpleNamespace(read=lambda _: kv)),
        req_to_token_pool=SimpleNamespace(req_to_token=table), qsa_hisparse=None,
        _resolve_metadata=lambda _: metadata, _expand_block_indices=lambda x, _: x,
        _cuda_graph_max_tokens=4, _get_fa2_scratch=lambda *a: packed,
        _kv_descales=lambda *a: (1., 1.), _can_run_fa2_graph=lambda *a: False,
    )

    def attend(*args):
        return qsa._forward_paged_attention(backend, q, layer, batch, indices)

    expected = attend()
    _run(extension, attend)
    graph = torch.cuda.CUDAGraph()
    torch.cuda.synchronize()
    with torch.cuda.graph(graph):
        output = _run(extension, attend)
    for accepted in (3, 0, 2, 1):
        index.fill_(accepted)
        graph.replay()
        assert torch.equal(output[index], expected[index])
        assert torch.count_nonzero(output[:accepted]) == torch.count_nonzero(output[accepted + 1:]) == 0
        assert metadata.fa2_cu_seqlens_k[1] == lengths[accepted]
