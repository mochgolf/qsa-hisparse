"""Exactness checks for the opt-in TP1 prefill and target kernels."""

import pytest
import torch

from sglang_qsa_hisparse.kernels.qsa_verify import supports_shared_key_scores


def test_shared_keys_reject_unrelated_shapes_and_devices():
    q = torch.empty((4, 8, 128), dtype=torch.bfloat16)
    k = torch.empty((64, 16, 1, 128), dtype=q.dtype)
    p = torch.zeros((4, 4096), dtype=torch.int32)
    l = torch.zeros((4,), dtype=torch.int32)
    assert not supports_shared_key_scores(q, k, p, l, 65536)


def _require_ada():
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (8, 9):
        pytest.skip("requires SM89")


@pytest.mark.gpu
@pytest.mark.parametrize("width", [1024, 2048])
def test_prefill_clear_skips_live_rows(width):
    _require_ada()
    from sglang_qsa_hisparse.kernels.marlin_prefill_align import clear_skipped_routes

    ids = torch.tensor([[-1, 17, 255, 0, 256, -7, 12, 8]], device="cuda", dtype=torch.int32)
    out = torch.full((8, width), -31, device="cuda", dtype=torch.bfloat16)
    expected = out.clone()
    expected[[0, 4, 5]] = 0
    clear_skipped_routes(ids, out)
    assert torch.equal(out.view(torch.int16), expected.view(torch.int16))


@pytest.mark.gpu
def test_four_query_scores_match_ordered_topk_on_page_boundaries():
    _require_ada()
    from sglang.srt.layers.attention.qsa.mqa import qsa_mqa_decode
    from sglang_qsa_hisparse.kernels.qsa_decode_topk import stable_decode_topk_512
    from sglang_qsa_hisparse.kernels.qsa_verify import shared_key_scores

    rng = torch.Generator(device="cuda").manual_seed(431)
    q = torch.randn((4, 8, 128), device="cuda", generator=rng).bfloat16()
    q[:, 4:] = 0
    k = torch.randn((128, 16, 1, 128), device="cuda", generator=rng).bfloat16()
    p = torch.randint(128, (1, 4096), device="cuda", generator=rng, dtype=torch.int32)
    for end in (512, 513, 528, 529, 2048, 65536):
        lens = torch.tensor([end - 1, end - 1, end, end], device="cuda", dtype=torch.int32)
        pages = p.repeat(4, 1)
        pages[torch.arange(4096, device="cuda")[None, :] * 16 >= lens[:, None]] = -1
        args = q, k, pages, lens, 65536
        assert supports_shared_key_scores(*args)
        assert not supports_shared_key_scores(q[:3], *args[1:])
        assert not supports_shared_key_scores(q, k, pages, lens, 32768)
        assert not supports_shared_key_scores(q, k, pages.long(), lens, 65536)
        expected = qsa_mqa_decode(*args, min_scored_len=512)
        actual = shared_key_scores(*args)
        valid = (torch.arange(65536, device="cuda")[None, :] < lens[:, None]) & (lens[:, None] > 512)
        assert torch.equal(expected[valid].view(torch.int32), actual[valid].view(torch.int32))
        assert torch.equal(stable_decode_topk_512(expected, lens), stable_decode_topk_512(actual, lens))


@pytest.mark.gpu
def test_shared_down_matches_rowwise_marlin_across_waves():
    _require_ada()
    if torch.cuda.get_device_properties(0).multi_processor_count != 128:
        pytest.skip("the grouped Marlin split requires 128 SMs")
    from sglang_qsa_hisparse.kernels.marlin_shared import shared_marlin_rows
    from sglang_qsa_hisparse.kernels.marlin_verify import marlin_verify_rows

    rng = torch.Generator(device="cuda").manual_seed(790)

    def packed(*shape):
        return torch.randint(
            -(2**31), 2**31, shape, device="cuda", dtype=torch.int32, generator=rng
        )

    def bf16(*shape):
        return torch.randn(shape, device="cuda", generator=rng).bfloat16()

    hidden = bf16(4, 2048)
    weights = torch.softmax(bf16(4, 8).float(), -1)
    params = (
        hidden, packed(256, 128, 2048), packed(256, 32, 4096),
        bf16(256, 16, 1024) / 256, bf16(256, 4, 2048) / 128,
    )
    out = torch.empty_like(hidden)
    for n in (8, 9, 12, 13, 14, 19, 23, 24, 25, 31, 32):
        pool = torch.randperm(256, device="cuda", dtype=torch.int32, generator=rng)
        ids = pool[torch.arange(32, device="cuda") % n].view(4, 8)
        ref = marlin_verify_rows(*params, ids, weights, None)
        actual = shared_marlin_rows(*params, ids, weights, out)
        assert actual is out
        assert torch.equal(actual.view(torch.int16), ref.view(torch.int16))
