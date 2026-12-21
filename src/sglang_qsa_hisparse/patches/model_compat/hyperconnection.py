"""Stable HC mixing under deterministic inference and TP1 P2 decode.

The hooks belong to model_compat and delegate to the pinned code for
out-of-scope models.
H07 (the base-class ``mix`` signature) is dropped: ``GatedResidual``, the only
subclass, overrides ``mix`` and nothing passes ``stable`` to the base.

``ForkGatedResidual`` is a namespace holding the fork's ``GatedResidual.mix``
verbatim at its original indentation; it is never instantiated. Its global
``fused_hc_mix`` is the pinned name, which HookRegistry rebinds to the H06 hook
when it applies it (inventory 6, G3). Its global ``fused_hc_mix_supported`` is
the plugin copy of the fork's predicate (H05, ``kernels/hc_mix.py``; an
import-level mechanical edit): only this copy passes ``stable=True``, and
without it the fork's predicate equals the pinned one, so the pinned predicate
needs no hook.
"""

import os
from contextvars import ContextVar

import torch

from sglang.kernels.ops.gemm.hc_mix import fused_hc_mix
from sglang.srt.runtime_context import get_parallel
from sglang_qsa_hisparse import scope
from sglang_qsa_hisparse.features import MODEL_COMPAT
from sglang_qsa_hisparse.kernels import hc_mix as fork_hc_mix
from sglang_qsa_hisparse.kernels.hc_mix import fused_hc_mix_supported
from sglang_qsa_hisparse.patches.model_compat.qwen4_exp import _stable_hc
from sglang_qsa_hisparse.patching import patch

_HC_MIX = "sglang.kernels.ops.gemm.hc_mix"
_GATED_RESIDUAL = "sglang.srt.layers.hyperconnection.GatedResidual"
_ordered_decode_mix = ContextVar("qsa_ordered_decode_mix", default=None)
_extend_selection = ContextVar("qsa_extend_selection", default=None)


class ForkGatedResidual:
    def mix(self, hyper_input: torch.Tensor, *, stable: bool = False):
        assert hyper_input.shape[-1] == self.hc_count * self.hidden_size
        if hyper_input.shape[0] == 0:
            mixed_input = hyper_input.new_empty(
                (*hyper_input.shape[:-1], self.hidden_size), dtype=self.params_dtype
            )
            return mixed_input, (hyper_input, hyper_input)

        if self.config.hc_per_branch_norm:
            hyper_input_normed = self.hc_norm(hyper_input)
        else:
            hyper_input_normed = self.hc_norm(
                hyper_input.unflatten(-1, (self.hc_count, self.hidden_size))
            ).flatten(-2)
        if stable and fused_hc_mix_supported(
            hyper_input_normed,
            self.input_mix_weight_down.weight,
            self.input_mix_weight_up.weight,
            stable=True,
        ):
            mixed_input = fused_hc_mix(
                hyper_input_normed,
                self.input_mix_weight_down.weight,
                self.input_mix_weight_up.weight,
                self.hc_count,
                self.hidden_size,
                stable=True,
            ).to(self.params_dtype)
        elif stable:
            mixed_input = self._mix_compute(
                hyper_input_normed,
                self.input_mix_weight_down.weight,
                self.input_mix_weight_up.weight,
                self.hc_count,
                self.hidden_size,
            ).to(self.params_dtype)
        elif (
            self._jit_mix_ok
            and hyper_input_normed.is_cuda
            and hyper_input_normed.dtype in (torch.bfloat16, torch.float16)
            and hyper_input_normed.shape[0] <= 24
        ):
            from sglang.kernels.ops.gemm.hc_mix_splitk import (
                hc_mix,
                permute_pad_up_weight,
            )

            if self._mix_up_weight_padded is None:
                self._mix_up_weight_padded = permute_pad_up_weight(
                    self.input_mix_weight_up.weight, self.hc_count
                )
            mixed_input = hc_mix(
                hyper_input_normed,
                self.input_mix_weight_down.weight.data,
                self._mix_up_weight_padded,
                self.hc_count,
                self.hidden_size,
            ).to(self.params_dtype)
        elif fused_hc_mix_supported(
            hyper_input_normed,
            self.input_mix_weight_down.weight,
            self.input_mix_weight_up.weight,
        ):
            mixed_input = fused_hc_mix(
                hyper_input_normed,
                self.input_mix_weight_down.weight,
                self.input_mix_weight_up.weight,
                self.hc_count,
                self.hidden_size,
            ).to(self.params_dtype)
        else:
            mixed_input = self._mix_compute(
                hyper_input_normed,
                self.input_mix_weight_down.weight,
                self.input_mix_weight_up.weight,
                self.hc_count,
                self.hidden_size,
            ).to(self.params_dtype)
        return mixed_input, (hyper_input, hyper_input_normed)


@patch(
    f"{_HC_MIX}.fused_hc_mix",
    "around",
    feature=MODEL_COMPAT,
    row="H06",
    depends=(
        f"{_HC_MIX}._get_counters",
        f"{_HC_MIX}._grid_barrier",
        f"{_HC_MIX}._hc_mix_persistent_kernel",
    ),
    reason=(
        "Fork adds keywords stable= and stable_splits=; stable=True launches the "
        "fixed-order split-K kernel (H03). Around: stable=True in target scope "
        "runs the plugin copy of the fork's fused_hc_mix "
        "(sglang_qsa_hisparse.kernels.hc_mix.fused_hc_mix, verbatim). The optional "
        "single-row Ada path uses FP32 reductions without a grid barrier. "
        "H09 selects fixed-order split-K with scratch reuse for TP1 P2 decode on Ada. "
        "model_compat: stable HC under deterministic "
        "inference. Scope (rule 9): stable=True is passed only by H08's copy, "
        "and is honored only when target_model_active(). Upstream moved the "
        "module unchanged from sglang.srt.layers.hc_mix_triton (#41243)."
    ),
)
def _fused_hc_mix(original, hyper_input_normed, w_down, w_up, hc, hs, **kwargs):
    if kwargs.get("stable"):
        if scope.target_model_active():
            return fork_hc_mix.fused_hc_mix(
                hyper_input_normed, w_down, w_up, hc, hs, **kwargs
            )
    elif (
        os.environ.get("SGLANG_QSA_SM89_B1_HC_MIX") == "1"
        and scope.target_model_active()
        and (hc, hs) == (4, 2048)
        and hyper_input_normed.shape == (1, 8192)
        and w_down.shape == (256, 8192)
        and w_up.shape == (8192, 256)
        and hyper_input_normed.dtype == w_down.dtype == w_up.dtype == torch.bfloat16
        and hyper_input_normed.is_cuda
        and hyper_input_normed.device == w_down.device == w_up.device
        and torch.cuda.get_device_capability(hyper_input_normed.device) == (8, 9)
        and fork_hc_mix.fused_hc_mix_supported(hyper_input_normed, w_down, w_up)
    ):
        packed_down = getattr(w_down, "_qsa_packed_bf16", None)
        packed_up = getattr(w_up, "_qsa_packed_bf16", None)
        if packed_down is not None and packed_up is not None:
            return fork_hc_mix.fused_packed_hc_mix_sm89_b1(
                hyper_input_normed, packed_down, packed_up
            )
        return fork_hc_mix.fused_hc_mix_sm89_b1(hyper_input_normed, w_down, w_up)
    elif (
        (ordered_mix := _ordered_decode_mix.get()) is not None
        and (hc, hs) == (4, 2048)
        and hyper_input_normed.shape[-1] == 8192
        and w_down.shape == (256, 8192)
        and w_up.shape == (8192, 256)
        and hyper_input_normed.dtype == torch.bfloat16
        and fork_hc_mix.fused_hc_mix_supported(hyper_input_normed, w_down, w_up, stable=True)
    ):
        block_j, use_packed_down = ordered_mix
        three_rows = hyper_input_normed.shape[0] == 3
        packed_down = (
            getattr(w_down, "_qsa_ordered_hc_packed_down", None)
            if use_packed_down and three_rows
            else None
        )
        # One partial per original 256-wide K tile, accumulated in tile order.
        return fork_hc_mix.fused_hc_mix_sm89_ordered(
            hyper_input_normed, w_down, w_up,
            block_j=block_j if 3 <= hyper_input_normed.shape[0] <= 5 else 32,
            packed_down=packed_down,
        )
    return original(hyper_input_normed, w_down, w_up, hc, hs, **kwargs)


def _draft_extend_selection(model, input_ids, batch):
    if (
        not getattr(model, "_qsa_extend_last", False)
        or batch.batch_size != 1
        or input_ids.shape != (4,)
        or model.start_layer != 0
        or model.end_layer != 1
        or model.has_ple
    ):
        return None
    index = getattr(batch.spec_info, "select_index", None)
    if (
        index is None
        or index.shape != (1,)
        or index.dtype != torch.int64
        or index.device != input_ids.device
    ):
        return None
    return model.layers[0].attn_hyper_connection, index


@patch(
    "sglang.srt.models.qwen4_exp.Qwen4ExpModel.forward",
    "around",
    feature=MODEL_COMPAT,
    row="H09",
    depends=("sglang.srt.runtime_context.get_parallel", f"{_HC_MIX}.fused_hc_mix"),
    reason="Select the fixed-order HC down projection in Ada TP1 P2 decode and speculative steps.",
)
def _decode_hc_mix_scope(original, self, input_ids, positions, forward_batch, *args, **kwargs):
    if os.environ.get("SGLANG_QSA_HISPARSE_V3") != "p2-offload":
        return original(self, input_ids, positions, forward_batch, *args, **kwargs)
    mode = forward_batch.forward_mode
    if (
        not (mode.is_decode() or mode.is_target_verify() or mode.is_draft_extend_v2())
        or not input_ids.is_cuda
        or get_parallel().tp_size != 1
        or torch.compiler.is_compiling()
        or torch.cuda.get_device_capability(input_ids.device) != (8, 9)
        or not scope.target_model_active()
    ):
        return original(self, input_ids, positions, forward_batch, *args, **kwargs)
    single_verify = mode.is_target_verify() and forward_batch.batch_size == 1
    tiled_up = (
        single_verify
        and os.environ.get("SGLANG_QSA_TP1_VERIFY_HC_J16") == "1"
    )
    packed_down = (
        single_verify
        and os.environ.get("SGLANG_QSA_TP1_VERIFY_HC_PACKED_DOWN") == "1"
    )
    token = _ordered_decode_mix.set((16 if tiled_up else 32, packed_down))
    try:
        selection = (
            _draft_extend_selection(self, input_ids, forward_batch)
            if mode.is_draft_extend_v2() else None
        )
        if selection is None:
            return original(self, input_ids, positions, forward_batch, *args, **kwargs)
        handle = _extend_selection.set(selection)
        try:
            hidden, streams = original(self, input_ids, positions, forward_batch, *args, **kwargs)
        finally:
            _extend_selection.reset(handle)
        # Both native MTP consumers gather the same row. Preserve their token
        # axis with read-only views, without changing the graph's select_index.
        rows = input_ids.shape[0]
        return hidden.expand(rows, -1), streams.expand(rows, -1)
    finally:
        _ordered_decode_mix.reset(token)


@patch(
    f"{_GATED_RESIDUAL}.mix",
    "around",
    feature=MODEL_COMPAT,
    row="H08",
    depends=(
        f"{_GATED_RESIDUAL}.__init__",
        f"{_GATED_RESIDUAL}.combine",
        f"{_GATED_RESIDUAL}.combine_and_normalize",
        "sglang.srt.layers.hyperconnection.GroupedGemmaRMSNorm.forward",
        "sglang.kernels.ops.gemm.hc_mix_splitk.hc_mix",
        "sglang.kernels.ops.gemm.hc_mix_splitk.permute_pad_up_weight",
        "sglang.srt.runtime_context.get_exec",
        # Read by the plugin copy of the fork's fused_hc_mix_supported (H05).
        f"{_HC_MIX}._deterministic_inference",
    ),
    reason=(
        "Fork adds keyword stable= to GatedResidual.mix: the stable fused kernel "
        "(H05/H06), falling back to the torch.compile chain. Around: stable "
        "defaults to E01's _stable_hc() when omitted, which reproduces E02 (the "
        "fork's three mix() calls in qwen4_exp pass stable=_stable_hc(); at "
        "v0.5.22 the three call sites are _MixStreams.__call__ and the layer "
        "mixin's _attn_mix/_ffn_mix). stable false goes to the pinned method "
        "with its arguments, identical to the fork's non-stable branches; "
        "stable true runs the verbatim copy ForkGatedResidual.mix (the "
        "reference's definition). Mechanical edit (import level): the copy's "
        "fused_hc_mix_supported is the plugin copy of the fork's predicate "
        "(H05), the only caller that passes stable=True. v0.5.22 (#42175) "
        "widened the residuals to (hyper_input, normed, partials) and added "
        "normalized_input: the stable path returns partials None, which "
        "combine and combine_and_normalize treat as the reference's combine "
        "(their gate-stream partials exist only on SM100 at batch 1), so no "
        "prepared norm follows a stable mix and the copy normalizes "
        "hyper_input itself as the reference does. "
        "model_compat: changes Qwen4Exp under deterministic inference. Scope "
        "(rule 9): outside target_model_active() the pinned method always runs."
    ),
)
def _gated_residual_mix(original, self, hyper_input, normalized_input=None, *, stable=None):
    if not scope.target_model_active():
        return original(self, hyper_input, normalized_input=normalized_input)
    if stable is None:
        stable = _stable_hc()
    if not stable:
        return original(self, hyper_input, normalized_input=normalized_input)
    mixed_input, residuals = ForkGatedResidual.mix(self, hyper_input, stable=True)
    return mixed_input, (*residuals, None)


@patch(
    f"{_GATED_RESIDUAL}.combine_and_normalize",
    "around",
    feature=MODEL_COMPAT,
    row="H08",
    reason="Fuse Ada B1 HC residual combination and the next grouped RMSNorm.",
)
def _gated_residual_combine_and_normalize(original, self, block_output, residuals, next_norm):
    selection = _extend_selection.get()
    if selection is not None and self is selection[0]:
        # Attention and the indexer have finished writing all four KV rows.
        # Gather the same row from the contribution and both HC streams before
        # the FFN read. The GPU index changes on every CUDA graph replay.
        residual, normed, partials = residuals
        if partials is None and block_output.shape == (4, 2048) and residual.shape == normed.shape == (4, 8192):
            index = selection[1]
            block_output = block_output.index_select(0, index)
            residuals = (residual.index_select(0, index), normed.index_select(0, index), None)
    if (
        os.environ.get("SGLANG_QSA_SM89_B1_HC_COMBINE") == "1"
        and scope.target_model_active()
        and (self.hc_count, self.hidden_size) == (4, 2048)
        and next_norm is not None
        and next_norm.group_size == 2048
        and next_norm.weight.shape == (8192,)
        and block_output.shape == (1, 2048)
        and block_output.is_cuda
        and torch.cuda.get_device_capability(block_output.device) == (8, 9)
        and not torch.compiler.is_compiling()
        and not _stable_hc()
    ):
        residual, normed, partials = residuals
        injection = self.block_inject_weight.weight
        weight = next_norm.weight
        if (
            partials is None
            and residual.shape == normed.shape == (1, 8192)
            and injection.shape == (4, 8192)
            and all(
                t.dtype == torch.bfloat16 and t.device == block_output.device and t.is_contiguous()
                for t in (block_output, residual, normed, injection, weight)
            )
        ):
            return fork_hc_mix.hc_combine_and_normalize_sm89_b1(
                block_output, residual, normed, injection, weight, next_norm.variance_epsilon
            )
    return original(self, block_output, residuals, next_norm)
