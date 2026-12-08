"""CPU regression for Qwen4 QSA HiSparse C4 geometry."""

from types import SimpleNamespace

import torch
import pytest

from sglang_qsa_hisparse.hisparse.config import validate_configuration
from sglang_qsa_hisparse.hisparse.layout import pack_c4, unpack_index
from sglang_qsa_hisparse.hisparse.runtime import QSAHiSparseRuntime
from sglang_qsa_hisparse.hisparse.slots import QSAHiSparseSlots


def _qwen4_config():
    return SimpleNamespace(
        hf_config=SimpleNamespace(
            text_config=SimpleNamespace(source_model_type="qwen4_moe")
        )
    )


def _pool(layers, heads):
    full = SimpleNamespace(
        use_hnd=False,
        kv_cache_layout="NHD",
        post_capture_active=False,
        is_quantized_kv_cache=False,
    )
    return SimpleNamespace(
        full_kv_pool=full,
        size=2 * 262144,
        page_size=64,
        qsa_compress_ratio=4,
        qsa_token_topk=2048,
        full_layer_nums=layers,
        head_num=heads,
        head_dim=256,
        dtype=torch.float8_e4m3fn,
    )


def _args(tp_size):
    return SimpleNamespace(
        max_running_requests=2,
        tp_size=tp_size,
        pp_size=1,
        disable_radix_cache=True,
        disable_overlap_schedule=True,
        cuda_graph_backend_decode="disabled",
        cuda_graph_backend_prefill="disabled",
        context_length=262144,
        max_total_tokens=2 * 262144,
        chunked_prefill_size=2048,
        skip_server_warmup=True,
        enable_deterministic_inference=True,
        random_seed=147342228,
        speculative_algorithm=None,
        disaggregation_mode="null",
    )


def test_qwen4_tp1_tp2_layout_packs_all_local_heads(monkeypatch):
    monkeypatch.setenv("SGLANG_QSA_HISPARSE_PREFIX_CACHE_MB", "0")
    for tp_size, heads in ((1, 2), (2, 1)):
        args = _args(tp_size)
        geometry = validate_configuration(
            args,
            _pool(10, heads),
            p2=True,
            model_config=_qwen4_config(),
        )
        expected_item_bytes = 2 * 4 * heads * 256
        assert geometry.layer_count == 10
        assert geometry.head_num == heads
        assert geometry.item_bytes == expected_item_bytes

        tokens = geometry.TOKEN_TOPK
        values = torch.arange(tokens * heads * 256, dtype=torch.int64)
        k = (values % 251).to(torch.uint8).reshape(tokens, heads, 256)
        v = ((values * 7 + 13) % 251).to(torch.uint8).reshape(tokens, heads, 256)
        packed = pack_c4(k, v)
        assert packed.shape == (tokens // 4, expected_item_bytes)

        for block in (0, 15, 16, tokens // 4 - 1):
            start = block * 4
            expected_record = torch.cat(
                (
                    k[start : start + 4].flatten(),
                    v[start : start + 4].flatten(),
                )
            )
            assert torch.equal(packed[block], expected_record)

        gathered_rows = packed.reshape(-1, geometry.head_dim)
        indices = unpack_index(
            "cpu", head_num=heads, head_dim=geometry.head_dim
        )
        unpacked = gathered_rows.index_select(0, indices).reshape(
            2, tokens, heads, geometry.head_dim
        )
        assert torch.equal(unpacked[0], k)
        assert torch.equal(unpacked[1], v)

        runtime = QSAHiSparseRuntime.__new__(QSAHiSparseRuntime)
        runtime.geometry = geometry
        runtime.device = "cpu"
        runtime.capacity = 256
        runtime.max_requests = 2
        runtime.layer_ids = [0]
        runtime._allocate_decode_workspace()
        assert runtime.gathered.shape == (1024, expected_item_bytes)
        assert runtime.layer_states[0]["hot"].shape == (2 * 2112, expected_item_bytes)
        assert runtime.unpacked.shape == (2, 2, 2048, heads, 256)
        assert runtime.compact.shape == (2, 2 * 2052, heads, 256)
        request_indices = runtime.indices.reshape(2, geometry.index_width)
        assert int(request_indices[1, 0]) == geometry.index_stride

    with pytest.raises(ValueError, match="legacy decode or Qwen4 EAGLE verify"):
        validate_configuration(
            _args(1), _pool(10, 2), p2=True, graph=True, model_config=_qwen4_config()
        )


@pytest.mark.parametrize("steps", [1, 2])
def test_qwen4_p2_eagle_verify_graph_accepts_exact_decode_buckets(monkeypatch, steps):
    monkeypatch.setenv("SGLANG_QSA_HISPARSE_PREFIX_CACHE_MB", "0")
    args = _args(2)
    args.speculative_algorithm = "EAGLE"
    args.speculative_eagle_topk = 1
    args.speculative_num_steps = steps
    args.speculative_num_draft_tokens = steps + 1
    args.cuda_graph_backend_decode = "full"
    args.cuda_graph_bs_decode = [1, 2]
    args.cuda_graph_max_bs_decode = 2
    args.disable_cuda_graph_padding = True
    args.enable_torch_compile = False
    geometry = validate_configuration(
        args, _pool(10, 1), p2=True, graph=True, model_config=_qwen4_config()
    )
    assert (geometry.profile, geometry.tp_size) == ("qwen4_moe", 2)

    args.cuda_graph_backend_prefill = "full"
    with pytest.raises(ValueError, match="cuda_graph_backend_prefill"):
        validate_configuration(
            args, _pool(10, 1), p2=True, graph=True, model_config=_qwen4_config()
        )


def test_qwen4_p2_staging_prefix_exposes_the_same_contiguous_raw_rows():
    slots = QSAHiSparseSlots(128, 64, 2)
    lease = slots.acquire(1, 1, "prefill")
    state = SimpleNamespace(lease=lease, seq_len=67)
    runtime = QSAHiSparseRuntime.__new__(QSAHiSparseRuntime)
    runtime.mode = "p2-offload"
    runtime.device = "cpu"
    runtime.slots = slots
    runtime.batch_requests = [state]
    runtime.requests = {lease.req_pool_idx: state}

    raw = (
        torch.arange((slots.raw_pool_size + slots.page_size) * 8)
        .remainder(251).to(torch.uint8).reshape(-1, 2, 4)
    )
    raw_ids = runtime.prefill_slots(lease.req_pool_idx, state.seq_len)
    view = raw[runtime.prefill_staging_prefix(state.seq_len)]
    assert view.is_contiguous() and view.untyped_storage().data_ptr() == raw.data_ptr()
    assert torch.equal(view, raw.index_select(0, raw_ids))

    with pytest.raises(RuntimeError, match="does not match the prefill batch"):
        runtime.prefill_staging_prefix(state.seq_len + 1)
    runtime.mode = "p2-resident"
    assert runtime.prefill_staging_prefix(state.seq_len) is None
