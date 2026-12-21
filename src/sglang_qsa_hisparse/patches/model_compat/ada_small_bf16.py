"""Use measured SM89 BF16 plans inside Qwen4 speculative forwards."""

import os
from contextvars import ContextVar

import torch
from sglang.srt.environ import envs
from sglang.srt.layers.dp_attention import is_dp_attention_enabled
from sglang.srt.layers.quantization.unquant import UnquantizedEmbeddingMethod, UnquantizedLinearMethod
from sglang.srt.model_executor.forward_context import get_attn_backend
from sglang.srt.runtime_context import get_exec, get_lora, get_parallel, get_spec

from sglang_qsa_hisparse.features import MODEL_COMPAT
from sglang_qsa_hisparse.kernels.ada_gdn_verify import packed_gdn_verify
from sglang_qsa_hisparse.kernels.ada_small_bf16 import (
    decode_order_bf16_projection,
    decode_order_gdn_inputs,
    small_bf16_projection,
)
from sglang_qsa_hisparse.patching import patch


_decode = ContextVar("qsa_sm89_bf16_small_decode", default=False)
_verify = ContextVar("qsa_sm89_bf16_small_verify", default=False)
_verify_parity = ContextVar("qsa_sm89_tp1_verify_parity", default=False)
_extend_row = ContextVar("qsa_mtp_extend_row", default=None)
_certified_head_capture = ContextVar("qsa_certified_greedy_head_capture", default=False)
_DECODE_GRAPH_RUNNER = "sglang.srt.model_executor.runner.decode_cuda_graph_runner.DecodeCudaGraphRunner"
_CERTIFIED_HEAD_VARIANT = "qsa-certified-greedy"


def target_verify_uses_decode_math():
    return _verify_parity.get()


def draft_extend_row():
    """The live CUDA graph index, shared by QSA and the single-layer draft MoE."""
    return _extend_row.get()


def _uses_certified_head_graph(runner):
    return (
        os.environ.get("SGLANG_QSA_TP1_CERTIFIED_GREEDY_HEAD") == "1"
        and runner.capture_forward_mode.is_target_verify()
        and runner.captured_req_width == 4
        and not runner.ragged_verify_mode
        and not runner.record_nolora_graph
        and getattr(
            getattr(runner.model_runner.model, "lm_head", None), "_qsa_certified_head", None
        ) is not None
    )


@patch(
    f"{_DECODE_GRAPH_RUNNER}.capture_one_shape",
    "around",
    feature=MODEL_COMPAT,
    row="D17",
    reason="Record the certified single-request target graph alongside the full-logits graph.",
)
def _capture_certified_head(original, self, size, forward, variant_label=None, attention_variant=None):
    result = original(self, size, forward, variant_label, attention_variant)
    if size == 1 and variant_label is None and _uses_certified_head_graph(self):
        cursor_token = None
        if os.environ.get("SGLANG_QSA_TP1_GDN_HANDOFF") == "1":
            from sglang_qsa_hisparse.hisparse.gdn_handoff import GDNHandoff, capturing

            qsa = getattr(self.model_runner.hisparse_coordinator, "adapter", None)
            if (
                getattr(qsa, "finish_verify_at_scheduler", False)
                and qsa.verify_width == 4 and qsa.prefix_cache is None
                and self.model_runner.server_args.disable_radix_cache
                and not self.model_runner.server_args.enable_linear_replayssm
                and attention_variant is None
            ):
                qsa.gdn_handoff = GDNHandoff(qsa.device)
                cursor_token = capturing.set(qsa.gdn_handoff)
        token = _certified_head_capture.set(True)
        try:
            original(self, size, forward, _CERTIFIED_HEAD_VARIANT, attention_variant)
        finally:
            _certified_head_capture.reset(token)
            if cursor_token is not None:
                capturing.reset(cursor_token)
    return result


@patch(
    f"{_DECODE_GRAPH_RUNNER}._resolve_lora_variant",
    "around",
    feature=MODEL_COMPAT,
    row="D17",
    reason="Use the native shape key to dispatch unconstrained greedy verification to the certified graph.",
)
def _select_certified_head_variant(original, self, forward_batch):
    # LoRA and the certified head use mutually exclusive graph configurations.
    variant = original(self, forward_batch)
    if (
        variant is None
        and forward_batch.batch_size == 1
        and forward_batch.forward_mode.is_target_verify()
        and _uses_certified_head_graph(self)
    ):
        sampling = forward_batch.sampling_info
        if (
            sampling is not None
            and sampling.is_all_greedy
            and not forward_batch.return_logprob
            and not sampling.has_custom_logit_processor
            and not sampling.has_watermark_candidates
            and self.model_runner.canary_manager is None
            and not any(grammar is not None for grammar in (sampling.grammars or ()))
            and sampling.grammar_mask is None
            and sampling.logit_bias is None
            and sampling.acc_additive_penalties is None
            and sampling.acc_scaling_penalties is None
            and not any(sampling.return_sampling_masks or ())
            and not any(sampling.return_sampling_support_logprobs or ())
            and (
                sampling.penalizer_orchestrator is None
                or not sampling.penalizer_orchestrator.is_required
            )
        ):
            return _CERTIFIED_HEAD_VARIANT
    return variant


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

# Native split width and measured unroll for the BF16 verify weight shapes.
_PARITY_PROJECTION_PLANS = {
    (256, 2048): (32, 8),    # Expert router
    (640, 2048): (32, 16),    # QSA indexer
    (1024, 2048): (16, 16),  # Shared expert gate and up
    (2048, 2048): (16, 16),  # PLE value
    (8192, 2048): (16, 8),   # PLE key
    (9216, 2048): (16, 8),   # QSA QKV
    (2048, 4096): (16, 16),  # QSA/GDN output
}


def _draft_extend_index(model, input_ids, batch):
    if (
        not getattr(model, "_qsa_extend_last", False)
        or batch.batch_size != 1
        or input_ids is None
        or input_ids.shape != (4,)
        or not input_ids.is_cuda
        or model.start_layer != 0
        or model.end_layer != 1
        or model.has_ple
        or not model.layers[0].is_qsa
        or torch.compiler.is_compiling()
    ):
        return None
    info = batch.spec_info
    index = getattr(info, "select_index", None)
    if (
        not isinstance(index, torch.Tensor)
        or index.shape != (1,)
        or index.dtype != torch.int64
        or index.device != input_ids.device
        or getattr(info, "num_tokens_per_req", None) != 4
        or getattr(info, "num_front_tokens", None) != 0
        or getattr(info, "num_tokens_for_logprob_per_req", None) != 1
    ):
        return None
    return index


@patch(
    "sglang.srt.models.qwen4_exp_mtp.Qwen4ExpForCausalLMMTP.forward",
    "around",
    feature=MODEL_COMPAT,
    row="D04",
    reason="Scope SM89 draft projections and TP1 row selection to Qwen4 MTP.",
)
def _small_projection_scope(original, self, input_ids, positions, forward_batch, *args, **kwargs):
    mode = forward_batch.forward_mode
    if mode.is_draft_extend_v2():
        index = _draft_extend_index(getattr(self, "model", None), input_ids, forward_batch)
        if index is not None:
            token = _extend_row.set(index)
            try:
                return original(self, input_ids, positions, forward_batch, *args, **kwargs)
            finally:
                _extend_row.reset(token)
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
    fast_projection = os.environ.get("SGLANG_QSA_SM89_VERIFY_BF16") == "1"
    decode_math = os.environ.get("SGLANG_QSA_TP1_VERIFY_PARITY") == "1"
    if (
        not (fast_projection or decode_math)
        or not forward_batch.forward_mode.is_target_verify()
        or get_parallel().tp_size != 1
        or get_lora().enable_lora
        or torch.compiler.is_compiling()
    ):
        return original(self, input_ids, positions, forward_batch, *args, **kwargs)
    decode_math = decode_math and _supports_decode_math(input_ids, forward_batch)
    token = _verify.set(fast_projection)
    parity_token = _verify_parity.set(decode_math)
    try:
        return original(self, input_ids, positions, forward_batch, *args, **kwargs)
    finally:
        _verify_parity.reset(parity_token)
        _verify.reset(token)


def _supports_decode_math(input_ids, forward_batch):
    if (
        os.environ.get("SGLANG_QSA_HISPARSE_V3") != "p2-offload"
        or get_parallel().pp_size != 1
        or forward_batch.batch_size != 1
        or input_ids is None
        or input_ids.ndim != 1
        or input_ids.numel() not in (3, 4, 5)
        or not input_ids.is_cuda
        or torch.cuda.get_device_capability(input_ids.device) != (8, 9)
    ):
        return False
    config = get_spec()
    return (
        config.speculative_algorithm == "EAGLE"
        and config.speculative_num_steps + 1 == input_ids.numel()
        and config.speculative_eagle_topk == 1
    )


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
    if (
        target_verify_uses_decode_math()
        and x.ndim == 2
        and x.shape[0] in (3, 4, 5)
        and x.dtype == layer.weight.dtype == torch.bfloat16
    ):
        plan = _PARITY_PROJECTION_PLANS.get(tuple(layer.weight.shape))
        if (
            bias is None
            and plan is not None
            and x.is_contiguous()
            and layer.weight.is_contiguous()
        ):
            width, unroll = plan
            return decode_order_bf16_projection(x, layer.weight, width=width, unroll=unroll)
        return torch.cat([original(self, layer, row, bias) for row in x.split(1)], dim=0)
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
    if (
        target_verify_uses_decode_math()
        and self._fused_in_proj_weight is not None
        and hidden_states.ndim == 2
        and hidden_states.shape[1] == 2048
        and hidden_states.shape[0] in (3, 4, 5)
        and self._fused_in_proj_weight.shape == (12352, 2048)
        and hidden_states.dtype == self._fused_in_proj_weight.dtype == torch.bfloat16
    ):
        weight = self._fused_in_proj_weight
        if hidden_states.is_contiguous() and weight.is_contiguous():
            out = decode_order_bf16_projection(hidden_states, weight)
        else:
            out = torch.bmm(hidden_states.unsqueeze(1), weight.T.expand(hidden_states.shape[0], -1, -1)).squeeze(1)
        width = self._fused_in_proj_qkvz_width
        return out[:, :width], out[:, width:]
    if _verify.get() and self._fused_in_proj_weight is not None:
        out = _planned_projection(
            hidden_states, self._fused_in_proj_weight, None, _VERIFY_PLANS, verify=True
        )
        if out is not None:
            width = self._fused_in_proj_qkvz_width
            return out[:, :width], out[:, width:]
    return original(self, hidden_states)


@patch(
    "sglang.srt.models.qwen3_5.Qwen3_5GatedDeltaNet.forward",
    "around",
    feature=MODEL_COMPAT,
    row="D13",
    depends=(
        "sglang.kernels.ops.attention.triton_gdn_fused_proj.fused_qkvzba_split_reshape_cat_contiguous",
        "sglang.srt.layers.dp_attention.is_dp_attention_enabled",
        "sglang.srt.model_executor.forward_context.get_attn_backend",
    ),
    reason="Emit the GDN verify projection in consumer layout with cache hints for streaming BF16 weights.",
)
def _gdn_verify_forward(original, self, hidden_states, forward_batch):
    if (
        not target_verify_uses_decode_math()
        or not forward_batch.forward_mode.is_target_verify()
        or os.environ.get("SGLANG_QSA_TP1_GDN_INPUT_EPILOGUE") != "1"
        or is_dp_attention_enabled()
    ):
        return original(self, hidden_states, forward_batch)
    if envs.SGLANG_ENABLE_GDN_DECODE_FUSED_PROJ_CONV.get():
        backend = get_attn_backend()
        linear_backend = getattr(backend, "linear_attn_backend", backend)
        if getattr(linear_backend, "supports_packed_verify", False):
            return original(self, hidden_states, forward_batch)

    weight = self._fused_in_proj_weight
    if (
        self.attn_tp_size != 1
        or (self.num_k_heads, self.num_v_heads, self.head_k_dim, self.head_v_dim) != (16, 32, 128, 128)
        or self._fused_in_proj_qkvz_width != 12288
        or weight is None
        or weight.shape != (12352, 2048)
        or hidden_states.ndim != 2
        or hidden_states.shape[1] != 2048
        or hidden_states.shape[0] not in (3, 4, 5)
        or hidden_states.dtype != torch.bfloat16
        or weight.dtype != hidden_states.dtype
        or weight.device != hidden_states.device
        or not hidden_states.is_contiguous()
        or not weight.is_contiguous()
        or type(self.out_proj.quant_method) is not UnquantizedLinearMethod
    ):
        return original(self, hidden_states, forward_batch)

    mixed_qkv, z, b, a = decode_order_gdn_inputs(hidden_states, weight)
    core = self.attn(forward_batch, mixed_qkv=mixed_qkv, a=a, b=b)
    gated = self.norm(core.reshape(-1, 128), z.reshape(-1, 128))
    output, _ = self.out_proj(gated.reshape(hidden_states.shape[0], 4096))
    return output


@patch(
    "sglang.srt.layers.attention.linear.kernels.gdn_triton.TritonGDNKernel.target_verify",
    "around",
    feature=MODEL_COMPAT,
    row="D10",
    depends=(
        "sglang.kernels.ops.attention.fla.fused_recurrent.fused_recurrent_gated_delta_rule_packed_decode_kernel",
    ),
    reason="Use the packed decode recurrence and retain each target verification snapshot.",
)
def _gdn_recurrence(
    original, self, A_log, dt_bias, q, k, v, a, b, *,
    ssm_states, cache_indices, query_start_loc, intermediate_states_buffer,
    intermediate_state_indices, cache_steps, retrieve_parent_token, **kwargs,
):
    states = {
        "ssm_states": ssm_states,
        "cache_indices": cache_indices,
        "intermediate_states_buffer": intermediate_states_buffer,
        "intermediate_state_indices": intermediate_state_indices,
    }
    if target_verify_uses_decode_math() and cache_steps in (3, 4, 5) and retrieve_parent_token is None:
        out = packed_gdn_verify(A_log, dt_bias, q, k, v, a, b, **states)
        if out is not None:
            return out
    return original(
        self, A_log, dt_bias, q, k, v, a, b,
        query_start_loc=query_start_loc, cache_steps=cache_steps,
        retrieve_parent_token=retrieve_parent_token, **states, **kwargs,
    )


@patch(
    "sglang.srt.layers.logits_processor.LogitsProcessor._compute_lm_head",
    "around",
    feature=MODEL_COMPAT,
    row="D11",
    reason="Use the native one-row logit arithmetic for the full target vocabulary.",
)
def _target_lm_head(original, self, hidden_states, lm_head, embedding_bias=None, *, out=None):
    draft_head = getattr(lm_head, "_qsa_int8_draft_head", None)
    if (
        draft_head is not None
        and embedding_bias is None
        and hidden_states.ndim == 2
        and 1 <= hidden_states.shape[0] <= 5
        and hidden_states.shape[1] == 2048
        and hidden_states.is_contiguous()
        and hidden_states.dtype == torch.bfloat16
        and hidden_states.device == draft_head[0].device
        and not (self.use_fp32_lm_head or self.use_fp32_lm_head_output)
        and self.rl_on_policy_target is None
    ):
        from sglang_qsa_hisparse.kernels.ada_draft_head import project_draft_head

        return project_draft_head(hidden_states, *draft_head)

    if (
        target_verify_uses_decode_math()
        and hidden_states.ndim == 2
        and hidden_states.shape[0] in (3, 4, 5)
        and hidden_states.dtype == torch.bfloat16
    ):
        weight = getattr(lm_head, "weight", None)
        if (
            weight is not None
            and weight.shape == (248320, 2048)
            and weight.dtype == torch.bfloat16
            and embedding_bias is None
            and type(getattr(lm_head, "quant_method", None)) in (
                UnquantizedEmbeddingMethod, UnquantizedLinearMethod,
            )
            and not (self.use_fp32_lm_head or self.use_fp32_lm_head_output)
            and self.rl_on_policy_target is None
            and hidden_states.is_contiguous()
            and weight.is_contiguous()
        ):
            # The native BF16 matmul also lets the logits processor copy its
            # result to the graph's FP32 buffer after scaling and softcap.
            certified = getattr(lm_head, "_qsa_certified_head", None)
            if (
                certified is not None
                and _certified_head_capture.get()
                and hidden_states.shape[0] == 4
                and self.vocab_size == weight.shape[0]
                and not self.final_logit_softcapping
                and self.logit_scale in (None, 1.0)
            ):
                from sglang_qsa_hisparse.kernels.ada_greedy_head import project_greedy_head

                return project_greedy_head(hidden_states, weight, *certified)
            return decode_order_bf16_projection(hidden_states, weight)
        if out is None:
            return torch.cat([
                original(self, row, lm_head, embedding_bias) for row in hidden_states.split(1)
            ], dim=0)
    return original(self, hidden_states, lm_head, embedding_bias, out=out)


@patch(
    "sglang.srt.models.qwen2_moe.Qwen2MoeSparseMoeBlock._forward_router_experts",
    "around",
    feature=MODEL_COMPAT,
    row="D12",
    depends=(
        "sglang.srt.models.qwen2_moe.Qwen2MoeSparseMoeBlock.forward",
        "sglang.srt.models.qwen2_moe.Qwen2MoeSparseMoeBlock.forward_normal_dual_stream",
        "sglang.srt.hardware_backend.gpu.quantization.gptq_kernels.GPTQMarlinMoEKernel.apply",
        "sglang.srt.layers.moe.moe_runner.marlin.fused_experts_none_to_marlin",
        "sglang.srt.layers.moe.token_dispatcher.standard.StandardDispatcher.dispatch",
    ),
    reason="Preserve target Marlin partitions and route only the selected MTP extension row.",
)
def _target_routed_experts(original, self, hidden_states, *, defer_finalize=False):
    index = _extend_row.get()
    if (
        index is not None
        and not defer_finalize
        and not self.enable_shared_expert_fusion
        and hidden_states.shape == (4, 2048)
        and hidden_states.dtype == torch.bfloat16
    ):
        from sglang.srt.layers.moe.topk import StandardTopKOutput

        # Keep the original four-row BF16 GEMMs, including the router. A GEMV
        # can round differently and change the next draft even with greedy MTP.
        logits, _ = self.gate(hidden_states)
        topk = self.topk(hidden_states, logits)
        if isinstance(topk, StandardTopKOutput):
            selected = StandardTopKOutput(
                topk.topk_weights.index_select(0, index),
                topk.topk_ids.index_select(0, index),
                None if topk.router_logits is None else topk.router_logits.index_select(0, index),
            )
            routed = self.experts(hidden_states.index_select(0, index), selected)
            # The shared expert gate adds in-place and requires distinct rows.
            return torch.zeros_like(hidden_states).index_copy_(0, index, routed)
        return self.experts(hidden_states, topk)
    if (
        target_verify_uses_decode_math()
        and hidden_states.ndim == 2
        and hidden_states.shape[1] == 2048
        and hidden_states.shape[0] in (3, 4, 5)
        and hidden_states.dtype == torch.bfloat16
        and not defer_finalize
    ):
        if _supports_grouped_verify_marlin(self, hidden_states):
            from sglang.srt.layers.moe.topk import StandardTopKOutput

            from sglang_qsa_hisparse.patches.model_compat.marlin import grouped_verify_marlin

            router_logits, _ = self.gate(hidden_states)
            topk = self.topk(hidden_states, router_logits)
            if (
                isinstance(topk, StandardTopKOutput)
                and topk.topk_ids.shape == topk.topk_weights.shape == (hidden_states.shape[0], 8)
                and topk.topk_ids.dtype == torch.int32
                and topk.topk_weights.dtype == torch.float32
                and topk.topk_ids.is_contiguous()
                and topk.topk_weights.is_contiguous()
            ):
                with grouped_verify_marlin():
                    return self.experts(hidden_states, topk)
        return torch.cat([original(self, row) for row in hidden_states.split(1)], dim=0)
    return original(self, hidden_states, defer_finalize=defer_finalize)


def _supports_grouped_verify_marlin(block, hidden_states):
    if (
        os.environ.get("SGLANG_QSA_TP1_VERIFY_GROUPED_MARLIN") != "1"
        or block.enable_shared_expert_fusion
        or not hidden_states.is_contiguous()
        or get_exec().deterministic.enable_deterministic_inference
        or torch.cuda.get_device_properties(hidden_states.device).multi_processor_count != 128
    ):
        return False

    from sglang.srt.hardware_backend.gpu.quantization.gptq_kernels import GPTQMarlinMoEKernel
    from sglang.srt.layers.moe.utils import get_moe_a2a_backend

    experts = block.experts
    kernel = getattr(getattr(experts, "scheme", None), "kernel", None)
    if (
        type(kernel) is not GPTQMarlinMoEKernel
        or experts.moe_tp_size != 1
        or experts.moe_ep_size != 1
        or not experts.runner_backend.is_marlin()
        or not get_moe_a2a_backend().is_none()
    ):
        return False
    qconfig = kernel.quant_config
    runner = kernel.moe_runner_config
    return (
        qconfig.weight_bits == 4
        and qconfig.group_size == 128
        and qconfig.is_sym
        and not qconfig.desc_act
        and kernel.is_k_full
        and runner.is_gated
        and runner.activation == "silu"
        and runner.swiglu_limit is None
        and runner.gemm1_alpha is None
        and runner.routed_scaling_factor in (None, 1.0)
        and not runner.no_combine
        and experts.w13_qweight.shape == (256, 128, 2048)
        and experts.w2_qweight.shape == (256, 32, 4096)
        and experts.w13_scales.dtype == experts.w2_scales.dtype == torch.bfloat16
    )
