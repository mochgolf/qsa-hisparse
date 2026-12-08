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
