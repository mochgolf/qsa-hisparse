from types import SimpleNamespace

import pytest
import torch
from sglang.srt.model_executor.forward_batch_info import ForwardMode

from sglang_qsa_hisparse.patches.model_compat import ada_small_bf16 as ada


@pytest.mark.parametrize(
    ("mode", "active"),
    [
        (ForwardMode.EXTEND, False),
        (ForwardMode.MIXED, False),
        (ForwardMode.TARGET_VERIFY, False),
        (ForwardMode.DRAFT_EXTEND_V2, True),
        (ForwardMode.DECODE, True),
    ],
)
def test_skinny_projection_runs_only_in_draft_decode_modes(monkeypatch, mode, active):
    monkeypatch.setenv("SGLANG_QSA_SM89_SKINNY_BF16", "1")
    monkeypatch.setattr(ada, "get_parallel", lambda: SimpleNamespace(tp_size=2))
    monkeypatch.setattr(ada, "get_lora", lambda: SimpleNamespace(enable_lora=False))
    batch = SimpleNamespace(forward_mode=mode)
    value = ada._small_projection_scope(lambda *_args: ada._decode.get(), None, None, None, batch)
    assert value is active
    assert not ada._decode.get()


@pytest.mark.parametrize(
    ("mode", "tp_size", "active"),
    [
        (ForwardMode.EXTEND, 1, False),
        (ForwardMode.DECODE, 1, False),
        (ForwardMode.DRAFT_EXTEND_V2, 1, False),
        (ForwardMode.TARGET_VERIFY, 2, False),
        (ForwardMode.TARGET_VERIFY, 1, True),
    ],
)
def test_verify_projection_is_scoped_to_the_tp1_target(monkeypatch, mode, tp_size, active):
    monkeypatch.setenv("SGLANG_QSA_SM89_VERIFY_BF16", "1")
    monkeypatch.setattr(ada, "get_parallel", lambda: SimpleNamespace(tp_size=tp_size))
    monkeypatch.setattr(ada, "get_lora", lambda: SimpleNamespace(enable_lora=False))
    batch = SimpleNamespace(forward_mode=mode)
    value = ada._target_projection_scope(lambda *_args: ada._verify.get(), None, None, None, batch)
    assert value is active
    assert not ada._verify.get()


@pytest.mark.parametrize("mode", [ForwardMode.EXTEND, ForwardMode.DECODE])
def test_gdn_verify_forward_uses_original_for_other_modes(monkeypatch, mode):
    monkeypatch.setenv("SGLANG_QSA_TP1_GDN_INPUT_EPILOGUE", "1")
    batch = SimpleNamespace(forward_mode=mode)
    scope = ada._verify_parity.set(True)
    try:
        result = ada._gdn_verify_forward(lambda *_a: "original", None, None, batch)
    finally:
        ada._verify_parity.reset(scope)
    assert result == "original"


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("rows", [3, 4, 5])
def test_gdn_input_epilogue_matches_native_single_row_gemvs_and_unpack(rows):
    from sglang.kernels.ops.attention.triton_gdn_fused_proj import (
        fused_qkvzba_split_reshape_cat_contiguous,
    )
    from sglang.srt.layers.quantization.unquant import bf16_gemm_dispatch

    if torch.cuda.get_device_capability() != (8, 9):
        pytest.skip("requires Ada")
    rng = torch.Generator(device="cuda").manual_seed(913)
    weight = torch.randn((12352, 2048), device="cuda", generator=rng).bfloat16()
    inputs = torch.randn((rows, 2048), device="cuda", generator=rng).bfloat16()
    expected = torch.cat([bf16_gemm_dispatch(row, weight, None) for row in inputs.split(1)])
    expected = fused_qkvzba_split_reshape_cat_contiguous(
        expected[:, :12288], expected[:, 12288:], 16, 32, 128, 128,
    )
    for actual, reference in zip(ada.decode_order_gdn_inputs(inputs, weight), expected, strict=True):
        assert actual.shape == reference.shape
        assert actual.is_contiguous()
        assert torch.equal(actual.view(torch.int16), reference.view(torch.int16))


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("shape", sorted(ada._PLANS))
def test_skinny_bf16_matches_float64_and_keeps_row_across_verify_widths(shape):
    if torch.cuda.get_device_capability() != (8, 9):
        pytest.skip("requires Ada")
    n, k = shape
    generator = torch.Generator(device="cuda").manual_seed(127)
    # Powers-of-two scaled integers make every product and sum exact in FP32.
    x = torch.randint(-31, 32, (6, k), generator=generator, device="cuda").bfloat16() / 32
    w = torch.randint(-31, 32, (n, k), generator=generator, device="cuda").bfloat16() / 32
    expected = (x.double() @ w.double().T).bfloat16()
    for width in (1, 2, 3, 6):
        actual = ada.small_bf16_projection(x[:width], w, ada._PLANS[shape])
        torch.testing.assert_close(actual, expected[:width], rtol=0, atol=0)


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("shape", sorted(ada._VERIFY_PLANS))
def test_target_verify_plan_preserves_the_bf16_dot_on_three_rows(shape):
    if torch.cuda.get_device_capability() != (8, 9):
        pytest.skip("requires Ada")
    n, k = shape
    generator = torch.Generator(device="cuda").manual_seed(127)
    # Fixed-point inputs give exact products and sums in FP32.
    x = torch.randint(-31, 32, (3, k), generator=generator, device="cuda").bfloat16() / 32
    w = torch.randint(-31, 32, (n, k), generator=generator, device="cuda").bfloat16() / 32
    expected = (x.double() @ w.double().T).bfloat16()
    actual = ada.small_bf16_projection(x, w, ada._VERIFY_PLANS[shape])
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("width", [3, 4, 5])
def test_linear_gdn_verify_matches_packed_decode_and_keeps_each_snapshot(width):
    from sglang.kernels.ops.attention.fla.fused_recurrent import (
        fused_recurrent_gated_delta_rule_packed_decode,
    )
    from sglang.srt.layers.attention.linear.kernels.gdn_triton import TritonGDNKernel

    if torch.cuda.get_device_capability() != (8, 9):
        pytest.skip("requires Ada")
    rng = torch.Generator(device="cuda").manual_seed(127)

    def bf16(shape):
        return torch.randn(shape, device="cuda", generator=rng).to(torch.bfloat16)

    mixed_qkv = bf16((width, 8192))
    a, b = bf16((width, 32)), bf16((width, 32))
    A_log, bias = bf16((32,)).float(), bf16((32,))
    state = bf16((2, 32, 128, 128)).float() * 0.125
    initial = state.clone()
    snapshots = state.new_zeros((2, width, 32, 128, 128))
    expected = mixed_qkv.new_empty((1, width, 32, 128))
    slot = torch.tensor([1], dtype=torch.int32, device="cuda")
    for step in range(width):
        out = mixed_qkv.new_empty((1, 1, 32, 128))
        rows = slice(step, step + 1)
        fused_recurrent_gated_delta_rule_packed_decode(
            mixed_qkv[rows], a[rows], b[rows], A_log, bias, 128 ** -0.5,
            state, out, slot, True,
        )
        snapshots[1, step].copy_(state[1])
        expected[:, step:step + 1].copy_(out)

    q, k, v = (part.reshape(1, width, -1, 128) for part in mixed_qkv.split((2048, 2048, 4096), dim=1))
    states = torch.zeros_like(snapshots)
    live = initial.clone()
    options = dict(
        ssm_states=live, cache_indices=slot, intermediate_states_buffer=states,
        intermediate_state_indices=slot, cache_steps=width, retrieve_parent_token=None,
        query_start_loc=torch.tensor([0, width], dtype=torch.int32, device="cuda"),
    )
    native_verify = TritonGDNKernel.target_verify
    native = native_verify(TritonGDNKernel(), A_log, bias, q, k, v, a, b, **options)
    assert not torch.equal(native, expected)
    states.zero_()
    scope = ada._verify_parity.set(True)
    try:
        candidate = ada._gdn_recurrence(
            native_verify, TritonGDNKernel(), A_log, bias, q, k, v, a, b, **options
        )
    finally:
        ada._verify_parity.reset(scope)
    torch.testing.assert_close(candidate, expected, atol=0, rtol=0)
    torch.testing.assert_close(states, snapshots, atol=0, rtol=0)
    torch.testing.assert_close(live, initial, atol=0, rtol=0)


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("shape", [(9216, 2048), (2048, 4096), (640, 2048), (1024, 2048)])
@pytest.mark.parametrize("rows", [3, 4, 5])
def test_verify_shared_projections_match_independent_native_gemvs(shape, rows):
    if torch.cuda.get_device_capability() != (8, 9):
        pytest.skip("requires Ada")
    rng = torch.Generator(device="cuda").manual_seed(143)
    weight = torch.randn(shape, device="cuda", generator=rng).bfloat16()
    inputs = torch.randn((rows, shape[1]), device="cuda", generator=rng).bfloat16()

    def original(_method, layer, x, bias):
        return torch.nn.functional.linear(x, layer.weight, bias)

    scope = ada._verify_parity.set(True)
    try:
        value = ada._skinny_linear(original, None, SimpleNamespace(weight=weight), inputs)
    finally:
        ada._verify_parity.reset(scope)
    reference = torch.cat([torch.nn.functional.linear(row, weight) for row in inputs.split(1)])
    torch.testing.assert_close(value, reference, atol=0, rtol=0)


@pytest.mark.parametrize("method", [ada.UnquantizedEmbeddingMethod, ada.UnquantizedLinearMethod])
def test_full_target_head_uses_grouped_gemv_with_graph_logits_buffer(monkeypatch, method):
    weight = SimpleNamespace(
        shape=(248320, 2048), dtype=torch.bfloat16, is_contiguous=lambda: True,
    )
    head = SimpleNamespace(weight=weight, quant_method=method())
    processor = SimpleNamespace(
        use_fp32_lm_head=False, use_fp32_lm_head_output=False, rl_on_policy_target=None,
    )
    inputs = torch.empty((3, 2048), dtype=torch.bfloat16)
    graph_buffer = torch.empty((3, 248320), dtype=torch.float32)
    grouped = object()
    monkeypatch.setattr(ada, "decode_order_bf16_projection", lambda x, w: grouped)
    scope = ada._verify_parity.set(True)
    try:
        result = ada._target_lm_head(lambda *_a, **_kw: None, processor, inputs, head, out=graph_buffer)
    finally:
        ada._verify_parity.reset(scope)
    assert result is grouped
