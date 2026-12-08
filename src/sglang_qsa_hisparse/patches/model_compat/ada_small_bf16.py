"""Use measured SM89 BF16 plans inside Qwen4 speculative forwards."""

import os
from contextvars import ContextVar

import torch
from sglang.srt.runtime_context import get_lora, get_parallel

from sglang_qsa_hisparse.features import MODEL_COMPAT
from sglang_qsa_hisparse.kernels.ada_small_bf16 import small_bf16_projection
from sglang_qsa_hisparse.patching import patch


_decode = ContextVar("qsa_sm89_bf16_small_decode", default=False)
_verify = ContextVar("qsa_sm89_bf16_small_verify", default=False)
# One plan per weight shape keeps the FP32 reduction order independent of M.
# The larger GDN and QSA input projections already reach the DRAM limit.
_PLANS = {
    (32, 2048): (16, 64, 8, 1, 3),
    (64, 2048): (16, 64, 8, 1, 3),
    (256, 2048): (16, 64, 8, 1, 3),
    (320, 2048): (16, 64, 8, 1, 3),
    (512, 2048): (64, 128, 4, 4, 3),
    (2048, 256): (16, 64, 1, 1, 2),
    (2048, 2048): (16, 64, 4, 1, 2),
}

# Measured for a single request with a three-row target verification graph.
# Leave the full vocabulary projection and other verify widths on native GEMM.
_VERIFY_PLANS = {
    (32, 2048): (16, 64, 4, 1, 3),
    (64, 2048): (16, 64, 4, 1, 3),
    (256, 2048): (32, 128, 4, 2, 3),
    (512, 2048): (32, 128, 4, 2, 3),
    (2048, 512): (16, 64, 1, 1, 3),
    (2048, 2048): (16, 128, 1, 1, 3),
    (2048, 4096): (16, 128, 1, 1, 3),
    (12352, 2048): (128, 128, 1, 4, 3),
}


@patch(
    "sglang.srt.models.qwen4_exp_mtp.Qwen4ExpForCausalLMMTP.forward",
    "around",
    feature=MODEL_COMPAT,
    row="D04",
    reason="Keep the target verifier arithmetic and Qwen4 prefill outside the SM89 draft projection path.",
)
def _small_projection_scope(original, self, input_ids, positions, forward_batch, *args, **kwargs):
    mode = forward_batch.forward_mode
    if (
        os.environ.get("SGLANG_QSA_SM89_SKINNY_BF16") != "1"
        or not (mode.is_decode() or mode.is_draft_extend_v2())
        or get_parallel().tp_size != 2
        or get_lora().enable_lora
        or torch.compiler.is_compiling()
    ):
        return original(self, input_ids, positions, forward_batch, *args, **kwargs)

    token = _decode.set(True)
    try:
        return original(self, input_ids, positions, forward_batch, *args, **kwargs)
    finally:
        _decode.reset(token)


@patch(
    "sglang.srt.models.qwen4_exp.Qwen4ExpForConditionalGeneration.forward",
    "around",
    feature=MODEL_COMPAT,
    row="D08",
    reason="Select the TP1 Ada projection plans only while capturing or running target verify.",
)
def _target_projection_scope(original, self, input_ids, positions, forward_batch, *args, **kwargs):
    if (
        os.environ.get("SGLANG_QSA_SM89_VERIFY_BF16") != "1"
        or not forward_batch.forward_mode.is_target_verify()
        or get_parallel().tp_size != 1
        or get_lora().enable_lora
        or torch.compiler.is_compiling()
    ):
        return original(self, input_ids, positions, forward_batch, *args, **kwargs)
    token = _verify.set(True)
    try:
        return original(self, input_ids, positions, forward_batch, *args, **kwargs)
    finally:
        _verify.reset(token)


def _planned_projection(x, weight, bias, plans, *, verify=False):
    if (
        bias is not None
        or not isinstance(x, torch.Tensor)
        or x.ndim != 2
        or (x.shape[0] != 3 if verify else not 1 <= x.shape[0] <= 8)
        or not x.is_cuda
        or x.dtype != torch.bfloat16
        or x.stride(1) != 1
        or torch.compiler.is_compiling()
    ):
        return None
    plan = plans.get(tuple(weight.shape))
    if (
        plan is not None
        and x.shape[1] == weight.shape[1]
        and weight.dtype == torch.bfloat16
        and weight.device == x.device
        and weight.is_contiguous()
        and torch.cuda.get_device_capability(x.device) == (8, 9)
    ):
        return small_bf16_projection(x, weight, plan)
    return None


@patch(
    "sglang.srt.layers.quantization.unquant.UnquantizedLinearMethod.apply",
    "around",
    feature=MODEL_COMPAT,
    row="D05",
    reason="Use measured skinny BF16 Tensor Core plans on SM89 decode projections.",
)
def _skinny_linear(original, self, layer, x, bias=None):
    if _verify.get():
        out = _planned_projection(x, layer.weight, bias, _VERIFY_PLANS, verify=True)
        if out is not None:
            return out
    elif _decode.get():
        out = _planned_projection(x, layer.weight, bias, _PLANS)
        if out is not None:
            return out
    return original(self, layer, x, bias)


@patch(
    "sglang.srt.models.qwen3_5.Qwen3_5GatedDeltaNet._forward_input_proj",
    "around",
    feature=MODEL_COMPAT,
    row="D09",
    reason="Apply the verify plan to the fused GDN input projection, which bypasses LinearMethod.",
)
def _gdn_input_projection(original, self, hidden_states):
    if _verify.get() and self._fused_in_proj_weight is not None:
        out = _planned_projection(
            hidden_states, self._fused_in_proj_weight, None, _VERIFY_PLANS, verify=True
        )
        if out is not None:
            width = self._fused_in_proj_qkvz_width
            return out[:, :width], out[:, width:]
    return original(self, hidden_states)
