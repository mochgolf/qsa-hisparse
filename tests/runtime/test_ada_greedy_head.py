from types import SimpleNamespace

import pytest
import torch

from sglang_qsa_hisparse.patches.model_compat import ada_small_bf16


@pytest.mark.gpu
@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != (8, 9),
    reason="requires SM89",
)
def test_certified_head_keeps_exact_tied_winners():
    from sglang_qsa_hisparse.kernels.ada_greedy_head import prepare_greedy_head, project_greedy_head

    rng = torch.Generator(device="cuda").manual_seed(7023)
    x = torch.randn((4, 2048), dtype=torch.bfloat16, device="cuda", generator=rng)
    weight = torch.randn((64, 2048), dtype=x.dtype, device=x.device, generator=rng)
    weight[1] = x[0]
    weight[2] = weight[1]
    reference = ada_small_bf16.decode_order_bf16_projection(x, weight)
    candidate = project_greedy_head(x, weight, *prepare_greedy_head(weight))
    assert reference[0].argmax() == 1
    assert torch.equal(candidate.argmax(dim=1), reference.argmax(dim=1))
    retained = candidate.isfinite()
    assert torch.equal(candidate[retained].view(torch.int16), reference[retained].view(torch.int16))
    assert candidate[0, 1] == candidate[0, 2]


def test_only_unconstrained_greedy_batches_use_the_certified_graph(monkeypatch):
    monkeypatch.setattr(ada_small_bf16, "_uses_certified_head_graph", lambda _: True)
    mode = SimpleNamespace(is_target_verify=lambda: True)
    sampling = SimpleNamespace(
        is_all_greedy=True, grammars=None, grammar_mask=None, logit_bias=None,
        has_custom_logit_processor=False, acc_additive_penalties=None,
        acc_scaling_penalties=None, penalizer_orchestrator=None, return_sampling_masks=None,
        return_sampling_support_logprobs=None,
    )
    batch = SimpleNamespace(
        batch_size=1, forward_mode=mode, return_logprob=False, sampling_info=sampling,
    )
    native = lambda *_: True
    assert ada_small_bf16._certified_head_replay_scope(native, None, batch)
    sampling.grammars = [object()]
    assert not ada_small_bf16._certified_head_replay_scope(native, None, batch)
    sampling.grammars = None
    batch.return_logprob = True
    assert not ada_small_bf16._certified_head_replay_scope(native, None, batch)
