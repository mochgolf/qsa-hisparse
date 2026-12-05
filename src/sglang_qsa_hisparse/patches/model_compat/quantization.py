"""GPTQ / AutoRound Marlin MoE loading (inventory Z01-Z04), scoped to the target model.

Z02 is superseded by upstream #35955 (BF16 scales and TP act-order sizes).
The three remaining rows change behavior while HiSparse is unset, so they belong to
``model_compat`` (PLAN.md rule 1). They sit on generic quantized-MoE loading
paths, so every hook delegates to the pinned code unless
``scope.target_model_active()`` (rule 9).

The ``Fork*`` classes are namespaces holding verbatim copies of the fork's
method bodies at their original indentation; they are never instantiated.
"""

import gc
import os

import torch

# Initialize the quantization package first: at the pin, importing
# gptq_kernels before it is circular (gptq_kernels -> quantization -> gptq_kernels).
import sglang.srt.layers.quantization  # noqa: F401
from sglang.srt.hardware_backend.gpu.quantization.gptq_kernels import (
    GPTQMarlinMoEKernel,
    gptq_marlin_moe_repack,
)
from sglang.srt.layers.linear import set_weight_attrs
from sglang.srt.layers.quantization.auto_round import (
    AutoRoundConfig,
    _is_cpu,
    _is_npu,
    logger,
    scalar_types,
)
from sglang.srt.layers.quantization.gptq import GPTQMarlinMoEMethod
from sglang.srt.layers.quantization.marlin_utils import marlin_moe_permute_scales
from sglang.srt.layers.quantization.unquant import UnquantizedLinearMethod
from sglang.srt.layers.quantization.utils import replace_parameter
from sglang_qsa_hisparse import scope
from sglang_qsa_hisparse.features import MODEL_COMPAT
from sglang_qsa_hisparse.patching import patch

_GPTQ_KERNELS = "sglang.srt.hardware_backend.gpu.quantization.gptq_kernels"
_AUTO_ROUND = "sglang.srt.layers.quantization.auto_round"
_MARLIN_UTILS = "sglang.srt.layers.quantization.marlin_utils"
_FUSED_MOE = "sglang.srt.layers.moe.fused_moe_triton.layer.FusedMoE"
ADA_DERIVED_WEIGHTS = (
    "Ada B1 packed projections are built when the model loads. "
    "Reload the model to change weights while the packed path is enabled."
)


def scoped(original, copy):
    """REPLACE body for a generic path: the fork copy only for the target model.

    ``original`` is captured here, at plugin import, before any hook is
    applied; a closure is not rebound by HookRegistry's patch propagation.
    """

    def dispatch(*args, **kwargs):
        if scope.target_model_active():
            return copy(*args, **kwargs)
        return original(*args, **kwargs)

    return dispatch


class ForkGPTQMarlinMoEKernel:
    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:

        # Process act_order
        if self.quant_config.desc_act:
            # Get sorting based on g_idx
            num_experts = layer.w13_g_idx.shape[0]
            w13_g_idx_sort_indices = torch.empty_like(layer.w13_g_idx)
            w2_g_idx_sort_indices = torch.empty_like(layer.w2_g_idx)
            w13_sorted_g_idx = torch.empty_like(layer.w13_g_idx)
            w2_sorted_g_idx = torch.empty_like(layer.w2_g_idx)
            for e in range(num_experts):
                w13_g_idx_sort_indices[e] = torch.argsort(layer.w13_g_idx[e]).to(
                    torch.int32
                )
                w2_g_idx_sort_indices[e] = torch.argsort(layer.w2_g_idx[e]).to(
                    torch.int32
                )
                w13_sorted_g_idx[e] = layer.w13_g_idx[e][w13_g_idx_sort_indices[e]]
                w2_sorted_g_idx[e] = layer.w2_g_idx[e][w2_g_idx_sort_indices[e]]
            replace_parameter(layer, "w13_g_idx", w13_sorted_g_idx)
            replace_parameter(layer, "w2_g_idx", w2_sorted_g_idx)
            replace_parameter(layer, "w13_g_idx_sort_indices", w13_g_idx_sort_indices)
            replace_parameter(layer, "w2_g_idx_sort_indices", w2_g_idx_sort_indices)
        else:
            # Reset g_idx related tensors
            num_experts = layer.w13_g_idx.shape[0]
            device = layer.w13_g_idx.device
            layer.w13_g_idx = torch.nn.Parameter(
                torch.empty((num_experts, 0), dtype=torch.int32, device=device),
                requires_grad=False,
            )
            layer.w2_g_idx = torch.nn.Parameter(
                torch.empty((num_experts, 0), dtype=torch.int32, device=device),
                requires_grad=False,
            )
            layer.w13_g_idx_sort_indices = torch.nn.Parameter(
                torch.empty((num_experts, 0), dtype=torch.int32, device=device),
                requires_grad=False,
            )
            layer.w2_g_idx_sort_indices = torch.nn.Parameter(
                torch.empty((num_experts, 0), dtype=torch.int32, device=device),
                requires_grad=False,
            )
        # Repack weights
        marlin_w13_qweight = gptq_marlin_moe_repack(
            layer.w13_qweight,
            layer.w13_g_idx_sort_indices,
            layer.w13_qweight.shape[1] * self.quant_config.pack_factor,
            layer.w13_qweight.shape[2],
            self.quant_config.weight_bits,
        )
        replace_parameter(layer, "w13_qweight", marlin_w13_qweight)
        gc.collect()
        torch.cuda.empty_cache()
        marlin_w2_qweight = gptq_marlin_moe_repack(
            layer.w2_qweight,
            layer.w2_g_idx_sort_indices,
            layer.w2_qweight.shape[1] * self.quant_config.pack_factor,
            layer.w2_qweight.shape[2],
            self.quant_config.weight_bits,
        )
        replace_parameter(layer, "w2_qweight", marlin_w2_qweight)
        gc.collect()
        torch.cuda.empty_cache()
        # Repack scales
        marlin_w13_scales = marlin_moe_permute_scales(
            s=layer.w13_scales,
            size_k=layer.w13_scales.shape[1]
            * (
                self.quant_config.group_size
                if self.quant_config.group_size != -1
                else self.quant_config.pack_factor
            ),
            size_n=layer.w13_scales.shape[2],
            group_size=self.quant_config.group_size,
        )
        replace_parameter(layer, "w13_scales", marlin_w13_scales)
        marlin_w2_scales = marlin_moe_permute_scales(
            s=layer.w2_scales,
            size_k=layer.w2_scales.shape[1]
            * (
                self.quant_config.group_size
                if self.quant_config.group_size != -1
                else self.quant_config.pack_factor
            ),
            size_n=layer.w2_scales.shape[2],
            group_size=self.quant_config.group_size,
        )
        replace_parameter(layer, "w2_scales", marlin_w2_scales)
        gc.collect()
        torch.cuda.empty_cache()


class Qwen4AdaPackedLinearMethod(UnquantizedLinearMethod):
    """Use a lossless runtime layout for single-row Ada BF16 projections."""

    _HEAD = {(248320, 2048): "8x8"}
    _DENSE = {
        (9216, 2048): "2x4",
        (2048, 4096): "2x4",
    }

    def __init__(self, *, is_head):
        self.is_head = is_head
        self.packed_weight = None
        self.configuration = None

    def process_weights_after_loading(self, layer):
        super().process_weights_after_loading(layer)
        self.packed_weight = None
        weight = layer.weight
        shapes = self._HEAD if self.is_head else self._DENSE
        self.configuration = shapes.get(tuple(weight.shape))
        if (
            self.configuration is not None
            and weight.dtype == torch.bfloat16
            and weight.is_cuda
            and weight.is_contiguous()
            and torch.cuda.get_device_capability(weight.device) == (8, 9)
        ):
            from sglang_qsa_hisparse.kernels.ada_packed_bf16 import pack_bf16_weight

            self.packed_weight = pack_bf16_weight(weight)
            layer._derived_weight_cache_error = ADA_DERIVED_WEIGHTS

    def apply(self, layer, x, bias=None):
        if (
            self.packed_weight is not None
            and bias is None
            and x.shape == (1, layer.weight.shape[1])
            and x.dtype == torch.bfloat16
            and x.device == layer.weight.device
            and x.is_contiguous()
            and not torch.compiler.is_compiling()
        ):
            return self.packed_weight.linear(
                x, configuration=self.configuration, block_k=None if self.is_head else 512
            )
        return super().apply(layer, x, bias)


def _use_ada_packed_linear(layer, head_type):
    mode = os.environ.get("SGLANG_QSA_SM89_B1_PACKED_BF16")
    is_head = isinstance(layer, head_type)
    if mode != "all" and not (mode == "head" and is_head):
        return False

    from sglang.srt.runtime_context import get_exec, get_lora, get_parallel, process_model_config

    execution = get_exec()
    if is_head and (
        execution.features.enable_fp32_lm_head
        or getattr(process_model_config().hf_text_config, "enable_lm_head_fp32", False)
    ):
        return False
    return (
        torch.cuda.is_available()
        and torch.cuda.get_device_capability() == (8, 9)
        and get_parallel().tp_size == 1
        and not get_lora().enable_lora
        and not execution.deterministic.enable_deterministic_inference
    )


class Qwen4AdaW4MoEMethod(GPTQMarlinMoEMethod):
    """Retain a rowwise view of the checkpoint's packed experts for Ada B1."""

    def __init__(self, quant_config):
        super().__init__(quant_config)
        self.b1_weights = None

    def process_weights_after_loading(self, layer):
        self.b1_weights = None
        raw = (layer.w13_qweight, layer.w2_qweight, layer.w13_scales, layer.w2_scales)
        if (
            layer.moe_tp_size == layer.moe_ep_size == 1
            and self.quant_config.weight_bits == 4
            and self.quant_config.group_size == 128
            and self.quant_config.is_sym
            and not self.quant_config.desc_act
            and tuple(x.shape for x in raw)
            == ((256, 256, 1024), (256, 64, 2048), (256, 16, 1024), (256, 4, 2048))
            and raw[0].is_cuda
            and raw[0].dtype == raw[1].dtype == torch.int32
            and raw[2].dtype == raw[3].dtype == torch.bfloat16
            and torch.cuda.get_device_capability(raw[0].device) == (8, 9)
        ):
            self.b1_weights = tuple(x.detach().transpose(1, 2).contiguous() for x in raw)
            layer._derived_weight_cache_error = ADA_DERIVED_WEIGHTS
        super().process_weights_after_loading(layer)

    def apply(self, layer, dispatch_output):
        from sglang.srt.layers import zero_copy_context
        from sglang.srt.layers.moe.token_dispatcher.standard import (
            StandardCombineInput,
            StandardDispatchOutput,
        )
        from sglang.srt.layers.moe.utils import get_moe_a2a_backend
        from sglang.srt.runtime_context import get_exec, get_lora
        from sglang_qsa_hisparse.kernels.ada_w4_moe import fused_w4_moe_b1

        if self.b1_weights is not None and isinstance(dispatch_output, StandardDispatchOutput):
            x, topk = dispatch_output.hidden_states, dispatch_output.topk_output
            ids = getattr(topk, "topk_ids", None)
            weights = getattr(topk, "topk_weights", None)
            config = layer.scheme.kernel.moe_runner_config
            if (
                x.shape == (1, 2048)
                and x.dtype == torch.bfloat16
                and x.device == self.b1_weights[0].device
                and x.is_contiguous()
                and ids is not None
                and ids.shape == (1, 8)
                and ids.dtype in (torch.int32, torch.int64)
                and ids.device == x.device
                and ids.is_contiguous()
                and weights is not None
                and weights.shape == (1, 8)
                and weights.device == x.device
                and weights.is_contiguous()
                and config.activation == "silu"
                and config.is_gated
                and config.swiglu_limit is None
                and config.gemm1_alpha is None
                and config.routed_scaling_factor in (None, 1.0)
                and get_moe_a2a_backend().is_none()
                and not get_exec().deterministic.enable_deterministic_inference
                and not get_lora().enable_lora
                and not torch.compiler.is_compiling()
            ):
                output = fused_w4_moe_b1(
                    x, self.b1_weights, ids, weights, zero_copy_context.get_moe_output(x)
                )
                return StandardCombineInput(hidden_states=output)
        return super().apply(layer, dispatch_output)



class ForkAutoRoundConfig:
    def apply_gptq_quant_layer(
        self,
        layer,
        prefix: str,
        backend: str = "auto",
        additional_linear_types: tuple[type[torch.nn.Module], ...] = (),
    ):
        from sglang.srt.layers.linear import LinearBase
        from sglang.srt.layers.moe.fused_moe_triton import FusedMoE
        from sglang.srt.layers.quantization.gptq import (
            GPTQAscendConfig,
            GPTQLinearMethod,
            GPTQMoEMethod,
        )
        from sglang.srt.layers.quantization.marlin_utils import (
            check_marlin_supported,
            check_moe_marlin_supports_layer,
        )
        from sglang.srt.layers.quantization.unquant import UnquantizedLinearMethod
        from sglang.srt.layers.vocab_parallel_embedding import ParallelLMHead

        linear_types = (LinearBase, ParallelLMHead, *additional_linear_types)
        is_linear = isinstance(layer, linear_types)

        weight_bits, group_size, sym = self.get_layer_config(layer, prefix)
        if not self.check_quantized(weight_bits):
            if is_linear:
                if _use_ada_packed_linear(layer, ParallelLMHead):
                    return Qwen4AdaPackedLinearMethod(
                        is_head=isinstance(layer, ParallelLMHead)
                    )
                return UnquantizedLinearMethod()
            else:
                return None

        logger.debug(
            "[%s] Type: %s, Bits: %s, Group Size: %s, Sym: %s",
            prefix,
            layer.__class__.__name__,
            weight_bits,
            group_size,
            sym,
        )
        self.log_gptq_default_assumptions_once()
        if _is_npu:
            quant_args = GPTQAscendConfig(
                **self.get_gptq_config_kwargs(weight_bits, group_size),
            )
            quant_args.sym = sym

            if isinstance(layer, FusedMoE):
                layer.scheme = quant_args.get_moe_scheme(layer)
                return GPTQMoEMethod(quant_args)

            if is_linear:
                layer.scheme = quant_args.get_linear_scheme(layer)
                return GPTQLinearMethod(quant_args)

            return None

        if _is_cpu:
            self.check_cpu_support(weight_bits)
            from sglang.srt.layers.quantization.gptq import CPUGPTQConfig

            quant_args = CPUGPTQConfig(
                **self.get_gptq_config_kwargs(weight_bits, group_size),
            )
            quant_args.sym = sym

            if isinstance(layer, FusedMoE):
                layer.scheme = quant_args.get_moe_scheme(layer)
                return GPTQMoEMethod(quant_args)

            if is_linear:
                layer.scheme = quant_args.get_linear_scheme(layer)
                return GPTQLinearMethod(quant_args)

            return None

        if backend == "auto" or "marlin" in backend:
            GPTQ_TYPE_MAP = {
                (4, True): scalar_types.uint4b8,
                (8, True): scalar_types.uint8b128,
            }
            use_marlin = (weight_bits, sym) in GPTQ_TYPE_MAP and check_marlin_supported(
                GPTQ_TYPE_MAP[(weight_bits, sym)], group_size, has_zp=not sym
            )
            if isinstance(layer, FusedMoE):
                use_marlin = use_marlin and check_moe_marlin_supports_layer(
                    layer, group_size
                )
                # Qwen3.8 experts use g128, but TP2 splits their K=640 down
                # projection at 320, which cannot preserve whole g128 groups.
                # Reading the same symmetric groups as two identical g64
                # groups keeps dequantization exact and unlocks Marlin.
                if not use_marlin and group_size == 128:
                    if check_moe_marlin_supports_layer(layer, 64):
                        use_marlin = True
                        group_size = 64
                        layer._marlin_g64_expand_scales = True
        else:
            use_marlin = False
        if use_marlin:
            from sglang.srt.layers.quantization.gptq import (
                GPTQMarlinConfig,
                GPTQMarlinLinearMethod,
                GPTQMarlinMoEMethod,
            )

            quant_args_marlin = GPTQMarlinConfig(
                weight_bits=weight_bits,
                group_size=group_size,
                is_sym=sym,
                lm_head_quantized=self.lm_head_quantized,
                desc_act=self.desc_act,
                dynamic=self.dynamic,
                full_config={},
            )
        else:
            from sglang.srt.layers.quantization.gptq import GPTQConfig, GPTQLinearMethod

            quant_args = GPTQConfig(
                **self.get_gptq_config_kwargs(weight_bits, group_size),
            )

        if isinstance(layer, FusedMoE):
            if use_marlin:
                if os.environ.get("SGLANG_QSA_SM89_B1_W4_MOE") == "1":
                    return Qwen4AdaW4MoEMethod(quant_args_marlin)
                return GPTQMarlinMoEMethod(quant_args_marlin)
            from sglang.srt.layers.quantization.moe_wna16 import MoeWNA16Config

            config = {
                "quant_method": "gptq",
                "bits": weight_bits,
                "group_size": group_size,
                "sym": sym,
                "lm_head": False,
            }
            return MoeWNA16Config.from_config(config).get_quant_method(layer, prefix)

        if is_linear:
            if use_marlin:
                return GPTQMarlinLinearMethod(quant_args_marlin)
            else:
                return GPTQLinearMethod(quant_args)

        return None


patch(
    f"{_GPTQ_KERNELS}.GPTQMarlinMoEKernel.process_weights_after_loading",
    "replace",
    feature=MODEL_COMPAT,
    row="Z01",
    depends=(
        f"{_GPTQ_KERNELS}.gptq_marlin_moe_repack",
        f"{_MARLIN_UTILS}.marlin_moe_permute_scales",
        "sglang.srt.layers.quantization.utils.replace_parameter",
    ),
    reason=(
        "Fork: gc.collect() and torch.cuda.empty_cache() after each repack, and "
        "the w13 scale permute takes size_k from the scale tensor "
        "(w13_scales.shape[1] * group) instead of intermediate_size_per_partition. "
        "Mid-function, so replace. model_compat: changes every GPTQ Marlin MoE "
        "load with HiSparse unset. Scope (rule 9): generic GPTQ Marlin MoE "
        "loading; the copy runs only when target_model_active(), otherwise the "
        "pinned method. Copy ForkGPTQMarlinMoEKernel.process_weights_after_loading "
        "is verbatim; mechanical edits: none (globals imported from the modules "
        "the fork module imports them from)."
    ),
)(
    scoped(
        GPTQMarlinMoEKernel.process_weights_after_loading,
        ForkGPTQMarlinMoEKernel.process_weights_after_loading,
    )
)


patch(
    f"{_AUTO_ROUND}.AutoRoundConfig.apply_gptq_quant_layer",
    "replace",
    feature=MODEL_COMPAT,
    row="Z03",
    depends=(
        f"{_AUTO_ROUND}.AutoRoundConfig.get_layer_config",
        f"{_AUTO_ROUND}.AutoRoundConfig.check_quantized",
        f"{_AUTO_ROUND}.AutoRoundConfig.check_cpu_support",
        f"{_AUTO_ROUND}.AutoRoundConfig.get_gptq_config_kwargs",
        f"{_AUTO_ROUND}.AutoRoundConfig.log_gptq_default_assumptions_once",
        f"{_MARLIN_UTILS}.check_marlin_supported",
        f"{_MARLIN_UTILS}.check_moe_marlin_supports_layer",
        "sglang.srt.layers.quantization.unquant.UnquantizedLinearMethod",
    ),
    reason=(
        "Fork: when Marlin rejects a g128 MoE layer but accepts g64 (Qwen3.8 TP2 "
        "K=320 down projection), use Marlin g64 and set "
        "layer._marlin_g64_expand_scales for Z04. Mutates mid-function locals "
        "(use_marlin, group_size), so replace. model_compat: upstream would take "
        "the non-Marlin MoE path. An opt-in selects rowwise Ada B1 for the "
        "supported Qwen4 expert geometry. Scope (rule 9): generic AutoRound dispatch; the "
        "copy runs only when target_model_active(), otherwise the pinned method. "
        "Copy ForkAutoRoundConfig.apply_gptq_quant_layer is verbatim; mechanical "
        "edits: none (logger, _is_npu, _is_cpu and scalar_types are the pinned "
        "auto_round module's own objects)."
    ),
)(
    scoped(
        AutoRoundConfig.apply_gptq_quant_layer,
        ForkAutoRoundConfig.apply_gptq_quant_layer,
    )
)

_WEIGHT_LOADER_PARAMS = (
    "self",
    "param",
    "loaded_weight",
    "weight_name",
    "shard_id",
    "expert_id",
)


@patch(
    f"{_FUSED_MOE}.weight_loader",
    "before",
    feature=MODEL_COMPAT,
    row="Z04",
    reason=(
        "Fork: on layers flagged by Z03, *_scales and *_qzeros rows are expanded "
        "with repeat_interleave(2, dim=0) (two identical g64 groups per g128 "
        "group). The fork inserts this after the static-mxfp4 early return, "
        "which requires quant_config.get_name() == 'mxfp4' and so is never taken "
        "for AutoRound-flagged layers; expanding before the call is therefore "
        "equivalent on every pinned path. Accepts loaded_weight positionally or "
        "by keyword. model_compat (part of Z03). Scope (rule 9): acts only on "
        "Z03-flagged layers and only when target_model_active(); otherwise the "
        "arguments pass through unchanged. The bound weight_loader is captured "
        "at layer construction, after activation."
    ),
)
def _expand_g64_marlin_scales(*args, **kwargs):
    call = dict(zip(_WEIGHT_LOADER_PARAMS, args), **kwargs)
    self, weight_name = call["self"], call["weight_name"]
    # The fork's condition, verbatim.
    if not (
        getattr(self, "_marlin_g64_expand_scales", False)
        and (weight_name.endswith("_scales") or weight_name.endswith("_qzeros"))
    ):
        return None
    if not scope.target_model_active():
        return None
    loaded_weight = call["loaded_weight"].repeat_interleave(2, dim=0)
    if len(args) > 2:
        args = (*args[:2], loaded_weight, *args[3:])
    else:
        kwargs = {**kwargs, "loaded_weight": loaded_weight}
    return args, kwargs
