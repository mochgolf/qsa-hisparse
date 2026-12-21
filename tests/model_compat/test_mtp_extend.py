"""Only the selected MTP row may enter the FFN after all attention writes."""

from types import SimpleNamespace

import pytest
import torch

from sglang.srt.model_executor.forward_batch_info import ForwardMode
from sglang_qsa_hisparse.patches.model_compat import hyperconnection as hc


@pytest.fixture
def extension(monkeypatch, target):
    monkeypatch.setenv("SGLANG_QSA_HISPARSE_V3", "p2-offload")
    monkeypatch.delenv("SGLANG_QSA_SM89_B1_HC_COMBINE", raising=False)
    monkeypatch.setattr(hc, "get_parallel", lambda: SimpleNamespace(tp_size=1))
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device: (8, 9))
    model = SimpleNamespace(
        _qsa_extend_last=True, start_layer=0, end_layer=1, has_ple=False,
        layers=[SimpleNamespace(attn_hyper_connection=object())],
    )
    ids = SimpleNamespace(shape=(4,), is_cuda=True, device=torch.device("cpu"))
    batch = SimpleNamespace(
        batch_size=1, forward_mode=ForwardMode.DRAFT_EXTEND_V2,
        spec_info=SimpleNamespace(select_index=torch.tensor([3])),
    )
    return model, ids, batch


def _combine(layer, block, residuals, next_norm):
    residual, normed, _ = residuals
    return block + normed[:, :2048], residual


def _run(extension, block, residual, normed):
    model, ids, batch = extension

    def forward(*args):
        return hc._gated_residual_combine_and_normalize(
            _combine, model.layers[0].attn_hyper_connection,
            block, (residual, normed, None), None,
        )

    return hc._decode_hc_mix_scope(forward, model, ids, None, batch)


def _rows(device):
    return tuple(
        torch.arange(4 * cols, device=device).reshape(4, cols) + offset
        for cols, offset in ((2048, 0), (8192, 3), (8192, 7))
    )


def test_extension_outputs_follow_the_same_dynamic_index(extension):
    inputs = _rows("cpu")
    index = extension[2].spec_info.select_index
    for accepted in (0, 3, 1, 2):
        index.fill_(accepted)
        hidden, streams = _run(extension, *inputs)
        assert hidden.stride(0) == streams.stride(0) == 0
        assert torch.equal(hidden[index], inputs[0][index] + inputs[2][index, :2048])
        assert torch.equal(streams[index], inputs[1][index])
        assert extension[2].spec_info.select_index is index
        assert hc._extend_selection.get() is None


@pytest.mark.parametrize("case", [
    "opt_out", "target", "prefill", "multi", "width", "missing", "dtype", "layers", "ple",
])
def test_unsupported_extension_retains_every_row(extension, case):
    model, ids, batch = extension
    if case == "opt_out":
        del model._qsa_extend_last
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
        model.end_layer = 2
    elif case == "ple":
        model.has_ple = True
    block, residual, normed = _rows("cpu")
    hidden, streams = _run(extension, block, residual, normed)
    assert torch.equal(hidden, block + normed[:, :2048])
    assert torch.equal(streams, residual)


def test_exception_does_not_leak_selection(extension):
    model, ids, batch = extension

    def fail(*args):
        assert hc._extend_selection.get()[0] is model.layers[0].attn_hyper_connection
        raise RuntimeError("failed forward")

    with pytest.raises(RuntimeError, match="failed forward"):
        hc._decode_hc_mix_scope(fail, model, ids, None, batch)
    assert hc._extend_selection.get() is None
    assert hc._ordered_decode_mix.get() is None


@pytest.mark.gpu
def test_one_capture_serves_all_acceptance_lengths(extension):
    _, ids, batch = extension
    index = batch.spec_info.select_index = torch.tensor([3], device="cuda")
    ids.device = index.device
    inputs = _rows("cuda")
    graph = torch.cuda.CUDAGraph()
    _run(extension, *inputs)
    torch.cuda.synchronize()
    with torch.cuda.graph(graph):
        hidden, streams = _run(extension, *inputs)
        logits_input = hidden[index]
        next_hidden = streams[index]
    for accepted in (3, 0, 2, 1):
        index.fill_(accepted)
        graph.replay()
        assert torch.equal(logits_input, inputs[0][index] + inputs[2][index, :2048])
        assert torch.equal(next_hidden, inputs[1][index])
