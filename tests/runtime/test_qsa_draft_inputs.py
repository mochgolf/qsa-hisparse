import pytest
import torch

from sglang_qsa_hisparse.kernels.qsa_draft_inputs import copy_tp1_draft_inputs


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("mrope", [False, True])
def test_draft_input_copy_preserves_casts_bits_and_padded_rows(mrope):
    options = {"device": "cuda"}
    srcs = [
        torch.tensor([127748], **options),
        torch.tensor([2**31 + 37, 5199], **options),
        torch.tensor([127748], **options),
        torch.tensor([[-0.0]], dtype=torch.float32, **options),
        torch.tensor([[140112]], **options),
        torch.tensor([1], dtype=torch.int32, **options),
    ]
    buffers = [
        torch.full((2,), -1, dtype=torch.int64, **options),
        torch.full((4,), -1, dtype=torch.int32, **options),
        torch.full((2,), -1, dtype=torch.int64, **options),
        torch.full((2, 1), -1, dtype=torch.float32, **options),
        torch.full((2, 1), -1, dtype=torch.int64, **options),
        torch.full((2,), -1, dtype=torch.int64, **options),
    ]
    dsts = [buf[:src.shape[0]] for buf, src in zip(buffers, srcs, strict=True)]
    if mrope:
        srcs.append(torch.arange(6, **options).reshape(3, 2)[:, :1])
        buffers.append(torch.full((3, 2), -1, dtype=torch.int64, **options))
        dsts.append(buffers[-1][:, :1])

    expected = [src.to(dst.dtype) for src, dst in zip(srcs, dsts, strict=True)]
    assert copy_tp1_draft_inputs(dsts, srcs)
    for dst, ref in zip(dsts, expected, strict=True):
        assert torch.equal(dst, ref)
    for buf, src in zip(buffers[:6], srcs[:6], strict=True):
        assert torch.all(buf[src.shape[0]:] == -1)
    if mrope:
        assert torch.all(buffers[-1][:, 1] == -1)
    assert torch.signbit(dsts[3]).item()

    aliased = list(srcs)
    aliased[2] = dsts[0]
    assert not copy_tp1_draft_inputs(dsts, aliased)
