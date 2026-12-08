"""Use tuned SM89 projections only inside Qwen4 MTP draft decode forwards."""

import os
from contextvars import ContextVar

import torch
from sglang.srt.runtime_context import get_lora, get_parallel

from sglang_qsa_hisparse.features import MODEL_COMPAT
from sglang_qsa_hisparse.kernels.ada_small_bf16 import small_bf16_projection
from sglang_qsa_hisparse.patching import patch


_decode = ContextVar("qsa_sm89_bf16_small_decode", default=False)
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
    "sglang.srt.layers.quantization.unquant.UnquantizedLinearMethod.apply",
    "around",
    feature=MODEL_COMPAT,
    row="D05",
    reason="Use measured skinny BF16 Tensor Core plans on SM89 decode projections.",
)
def _skinny_linear(original, self, layer, x, bias=None):
    if (
        _decode.get()
        and bias is None
        and isinstance(x, torch.Tensor)
        and x.ndim == 2
        and 1 <= x.shape[0] <= 8
        and x.is_cuda
        and x.dtype == torch.bfloat16
        and x.stride(1) == 1
        and not torch.compiler.is_compiling()
    ):
        weight = layer.weight
        plan = _PLANS.get(tuple(weight.shape))
        if (
            plan is not None
            and x.shape[1] == weight.shape[1]
            and weight.dtype == torch.bfloat16
            and weight.device == x.device
            and weight.is_contiguous()
            and torch.cuda.get_device_capability(x.device) == (8, 9)
        ):
            return small_bf16_projection(x, weight, plan)
    return original(self, layer, x, bias)
