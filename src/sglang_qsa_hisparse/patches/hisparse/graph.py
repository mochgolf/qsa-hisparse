"""Model runner coordinator, ForwardBatch metadata and decode graph hooks.

Rows R01, R02 (``model_executor/model_runner.py``), F01
(``model_executor/forward_batch_info.py``, deviation D3) and G01-G03
(``model_executor/runner/decode_cuda_graph_runner.py``). All are hisparse: every
fork change is gated on a ``qsa_hisparse`` runtime on the KV pool or on the
coordinator's ``adapter``, which upstream ``HiSparseCoordinator`` lacks.
The G01/G02 REPLACE bodies carry production's QSA changes onto the pinned
upstream definitions (PLAN.md rules P1, Q1); they run with this
module's globals, which import the same objects the pinned modules use. R02
and G03 are narrowed to hooks (deviations D7 and D6).
"""

from __future__ import annotations

import contextlib
import inspect
from typing import Callable, Optional

from sglang.srt.layers.dp_attention import set_dp_buffer_len, set_is_extend_in_batch
from sglang.srt.model_executor.forward_batch_info import ForwardBatch, PPProxyTensors
from sglang.srt.model_executor.forward_context import ForwardContext, forward_context
from sglang.srt.model_executor.runner.early_verify_metadata import STAGED_SLOTS
from sglang.srt.model_executor.runner.flashinfer_autotune import (
    maybe_flashinfer_autotune_speculative_draft,
)
from sglang.srt.model_executor.runner_backend.breakable_cuda_graph_backend import (
    BreakableCudaGraphBackend,
)
from sglang.srt.model_executor.runner_backend.full_cuda_graph_backend import FullCudaGraphBackend
from sglang.srt.runtime_context import get_exec, get_parallel
from sglang.srt.model_executor.runner_utils.forked_metadata_prep import (
    join_in_graph_metadata_prep,
)
from sglang.srt.utils import empty_context
from sglang_qsa_hisparse.features import HISPARSE
from sglang_qsa_hisparse.patching import patch

_RUNNER = "sglang.srt.model_executor.model_runner.ModelRunner"
_GRAPH = "sglang.srt.model_executor.runner.decode_cuda_graph_runner.DecodeCudaGraphRunner"
_GRAPH_MODULE = "sglang.srt.model_executor.runner.decode_cuda_graph_runner"
_FULL_BACKEND = (
    "sglang.srt.model_executor.runner_backend.full_cuda_graph_backend.FullCudaGraphBackend"
)


# F01 ---------------------------------------------------------------------------


@patch(
    "sglang.srt.model_executor.forward_batch_info.ForwardBatch.init_new",
    "after",
    feature=HISPARSE,
    row="F01",
    depends=(
        "sglang.srt.managers.schedule_batch.ScheduleBatch",
        "sglang.srt.model_executor.cuda_graph_buffer_registry.CudaGraphBufferRegistry.extract_buffer",
        "sglang.srt.model_executor.cuda_graph_buffer_registry.build_decode_registry",
        "sglang.srt.model_executor.cuda_graph_buffer_registry.build_eager_registry",
        "sglang.srt.model_executor.forward_batch_info.ForwardBatch",
        "sglang.srt.model_executor.forward_batch_info.ForwardMode.is_decode",
        "sglang.srt.model_executor.forward_batch_info.ForwardMode.is_extend_without_speculative",
        "sglang.srt.model_executor.runner.eager_runner.EagerRunner.load_batch",
    ),
    reason=(
        "Deviation D3 (kv_allocated_lens_cpu only): upstream declares "
        "ForwardBatch.req_pool_indices_cpu (read by the runtime's begin_batch) and "
        "fills it in init_new for extend without speculative decoding; production "
        "also fills it, with the same expression, for decode when the "
        "ScheduleBatch's hisparse_coordinator uses QSA leases. The Qwen4 P2 "
        "target verify graph also needs the CPU request IDs at replay. Production's "
        "kv_allocated_lens_cpu field (filled from req.kv when seq_lens_cpu is None) "
        "has no reader and would make two-batch overlap's filter_batch raise; it "
        "is dropped. The after hook covers every return of init_new, and nothing "
        "in init_new reads the field after constructing the batch. "
        "EagerRunner.load_batch's copy (dataclasses.replace directly or in "
        "extract_buffer, whose eager registry from "
        "build_eager_registry/build_decode_registry has no req_pool_indices_cpu "
        "slot) carries the field, so the eager paths hand it to "
        "init_forward_metadata without a second hook. hisparse: upstream "
        "HiSparseCoordinator has no uses_qsa_hisparse_leases."
    ),
)
def _carry_req_pool_indices_cpu(ret, cls, batch, model_runner, *args, **kwargs):
    coordinator = getattr(batch, "hisparse_coordinator", None)
    if getattr(coordinator, "uses_qsa_hisparse_leases", False) and (
        batch.forward_mode.is_decode()
        or (
            getattr(getattr(coordinator, "adapter", None), "verify_graph_enabled", False)
            and batch.forward_mode.is_target_verify()
        )
    ):
        ret.req_pool_indices_cpu = getattr(batch, "req_pool_indices_cpu", None)


# R01 ---------------------------------------------------------------------------


@patch(
    f"{_RUNNER}.init_attention_backends",
    "after",
    feature=HISPARSE,
    row="R01",
    depends=(
        f"{_RUNNER}._prepare_replicated_q_proj",
        "sglang.srt.runtime_context.get_parallel",
    ),
    reason=(
        "Production creates QSAHiSparseCoordinator in init_attention_backends when "
        "the KV pool's runtime uses QSA leases, before the DCP q_proj tail; that "
        "tail (_prepare_replicated_q_proj) does not touch the coordinator, so an "
        "after hook is equivalent. Lines copied from production, which passes the "
        "live TP CPU group get_parallel().tp_group.cpu_group (ModelRunner has no "
        "tp_group at the pin); mechanical edit: the coordinator import is "
        "rewritten to the plugin package. hisparse: no upstream pool carries "
        "qsa_hisparse."
    ),
)
def _attach_qsa_coordinator(result, self):
    qsa = getattr(self.token_to_kv_pool, "qsa_hisparse", None)
    if getattr(qsa, "uses_qsa_hisparse_leases", False):
        from sglang_qsa_hisparse.hisparse.coordinator import QSAHiSparseCoordinator

        self.hisparse_coordinator = QSAHiSparseCoordinator(
            qsa, get_parallel().tp_group.cpu_group
        )


# R02 ---------------------------------------------------------------------------


@patch(
    f"{_RUNNER}._prepare_eager_forward_batch",
    "before",
    feature=HISPARSE,
    row="R02",
    depends=(f"{_RUNNER}._forward_raw",),
    reason=(
        "Deviation D7: the fork raises in _forward_raw when QSA full-graph decode "
        "cannot run the graph, and skips num_real_reqs.fill_ there while the QSA "
        "graph is enabled. _prepare_eager_forward_batch's only caller is "
        "_forward_raw's eager branch, reached exactly when the decode graph cannot "
        "run, so this hook raises the fork's error for decode under the QSA graph, "
        "after _forward_raw's coordinator block (wait_for_pending_backup is a no-op "
        "for QSA). The fill is upstream's: under the QSA graph num_real_reqs is the "
        "runtime's real-row count, and prepare_graph_replay (G02) writes the same "
        "batch size into it before every replay. hisparse: gated on "
        "hisparse_coordinator.adapter, which upstream HiSparseCoordinator lacks."
    ),
)
def _reject_eager_qsa_graph_decode(self, forward_batch, *args, **kwargs):
    qsa = getattr(self.hisparse_coordinator, "adapter", None)
    if forward_batch.forward_mode.is_decode() and getattr(qsa, "graph_enabled", False):
        raise RuntimeError("QSA full graph decode cannot fall back to eager")
    if (
        getattr(qsa, "verify_graph_enabled", False)
        and forward_batch.forward_mode.is_target_verify()
    ):
        raise RuntimeError("QSA full target verify graph cannot fall back to eager")


# G01-G03 -----------------------------------------------------------------------


@patch(
    f"{_GRAPH}.capture_one_shape",
    "replace",
    feature=HISPARSE,
    row="G01",
    depends=(
        f"{_GRAPH}._capture_graph_size",
        f"{_GRAPH}._make_graph_key",
        f"{_GRAPH}._ragged_capture_slots",
        f"{_GRAPH}._record_in_graph_metadata_prep_done",
        f"{_GRAPH}._run_in_graph_metadata_prep",
        f"{_GRAPH}._forks_draft_metadata_prep",
        "sglang.srt.model_executor.runner_utils.forked_metadata_prep.join_in_graph_metadata_prep",
        f"{_GRAPH}.capture_prepare",
        _FULL_BACKEND,
        "sglang.srt.layers.dp_attention.set_dp_buffer_len",
        "sglang.srt.layers.dp_attention.set_is_extend_in_batch",
        "sglang.srt.model_executor.forward_batch_info.PPProxyTensors",
        "sglang.srt.model_executor.forward_context.ForwardContext",
        "sglang.srt.model_executor.forward_context.forward_context",
        "sglang.srt.model_executor.runner.flashinfer_autotune.maybe_flashinfer_autotune_speculative_draft",
        "sglang.srt.runtime_context.get_exec",
        "sglang.srt.utils.common.empty_context",
    ),
    reason=(
        "Pinned definition with production's QSA changes: require "
        "FullCudaGraphBackend under the QSA graph, compute shape_key before "
        "forward_context (moved out of canary_ctx; pure, inventory section 4 "
        "item 3), enter qsa.graph_capture after capture_prepare (which fills "
        "num_real_reqs, the runtime's real-row count that graph_capture zeroes, "
        "so an around on this method would not reproduce it), and chain "
        "qsa.after_graph_warmup after the attention warmup hook (a closure). "
        "Keep main's live forward-batch contexts, capture head/tail hooks, "
        "UOCR prologue and forked metadata-prep join; use its stream-free key "
        "API (#43898). FullCudaGraphBackend is imported here as the fork "
        "imports it into the runner module. hisparse: gated on "
        "hisparse_coordinator.adapter."
    ),
)
def capture_one_shape(
    self,
    size: int,
    forward: Callable,
    variant_label: Optional[str] = None,
    attention_variant: Optional[str] = None,
):
    num_tokens = size * self.captured_req_width
    bs = self._ragged_capture_slots(num_tokens) if self.ragged_verify_mode else size

    # Sanity-check: --debug-cuda-graph requires breakable backend.
    if get_exec().graph.debug_cuda_graph:
        assert isinstance(self.backend, BreakableCudaGraphBackend), (
            "Breakable CUDA graph is required for --debug-cuda-graph"
        )

    forward_batch, attn_backend, pp_proxy_tensors = self.capture_prepare(
        bs, num_tokens=num_tokens
    )

    # All setup hooks below read get_attn_backend() (TboForwardBatchPreparer,
    # DeepEP adapter, …) so they must run inside the same ForwardContext
    # that wraps the warmup/capture forward.
    qsa = getattr(self.model_runner.hisparse_coordinator, "adapter", None)
    if getattr(qsa, "graph_enabled", False) and not isinstance(self.backend, FullCudaGraphBackend):
        raise RuntimeError("QSA bounded capture requires the native full graph backend")
    shape_key = self._make_graph_key(
        self._capture_graph_size(bs=bs, num_tokens=num_tokens),
        variant_label,
        attention_variant,
    )
    qsa_capture = (
        qsa.graph_capture(bs, native_key=shape_key, native_backend=self.backend)
        if getattr(qsa, "graph_enabled", False)
        else empty_context()
    )
    with forward_context(
        ForwardContext(attn_backend=attn_backend), forward_batch=forward_batch
    ), qsa_capture:
        self.tbo_plugin.capture_one_batch_size(forward_batch, num_tokens=num_tokens)

        if forward_batch.lora_ids is not None:
            self.model_runner.lora_manager.prepare_lora_batch(forward_batch)

        attn_backend.init_forward_metadata_out_graph(forward_batch, in_capture=True)

        def run_once():
            if self.uocr_graph_io is not None:
                self.uocr_graph_io.record_prologue(forward_batch)
            # Debug replay retains this callback beyond the capture scope.
            with forward_context(
                ForwardContext(attn_backend=attn_backend),
                forward_batch=forward_batch,
            ):
                if forward_batch.lora_ids is not None:
                    self.model_runner.lora_manager.reset_routing_cache()
                for capture_hook in self.model_runner.capture_head_hooks:
                    capture_hook(self, forward_batch)
                # Backends may gather live pool mappings into their static
                # metadata here; these nodes run before any model KV reads.
                self._run_in_graph_metadata_prep(attn_backend, forward_batch)

                forward_batch.dp_local_start_pos = (
                    forward_batch.dp_local_num_tokens
                ) = None
                set_dp_buffer_len(
                    forward_batch.global_dp_buffer_len,
                    num_tokens,
                    forward_batch.dp_padding_mode.is_max_len(),
                    forward_batch.global_num_tokens_cpu,
                )
                set_is_extend_in_batch(False)

                kwargs = {}
                if (
                    self.pp_size > 1
                    and "pp_proxy_tensors" in inspect.signature(forward).parameters
                ):
                    kwargs["pp_proxy_tensors"] = PPProxyTensors(
                        {k: v.clone() for k, v in pp_proxy_tensors.tensors.items()}
                    )
                if (
                    (
                        self.dllm_uses_input_embeds
                        or (
                            self.model_runner.spec_algorithm.is_dflash_family()
                            and self.model_runner.is_draft_worker
                        )
                    )
                    and "input_embeds" in inspect.signature(forward).parameters
                    and not hasattr(self.model_runner.model, "forward_embed")
                ):
                    if self.dllm_input_preparation is None:
                        kwargs["input_embeds"] = self.buffers.input_embeds[
                            :num_tokens
                        ]
                    else:
                        state = self.buffer_registry.get_slot(
                            "dllm_input_preparation_state"
                        ).buffer[:num_tokens]
                        kwargs["input_embeds"] = self.dllm_input_preparation(
                            self.model_runner.model, forward_batch.input_ids, state
                        )

                out = forward(
                    forward_batch.input_ids,
                    forward_batch.positions,
                    forward_batch,
                    **kwargs,
                )
                if join_in_graph_metadata_prep():
                    raise RuntimeError(
                        "The draft forward never joined its forked metadata prep; "
                        "unset SGLANG_OPT_DSV41_DSPARK_DRAFT_PREP_FORK."
                    )
                for capture_hook in self.model_runner.capture_tail_hooks:
                    capture_hook(self, out, forward_batch, num_tokens)
                return out

        self.deepep_adapter.capture(is_extend_in_batch=False)
        canary_ctx = (
            c.with_active_single_forward_manager(0)
            if (c := self.model_runner.canary_manager) is not None
            else contextlib.nullcontext()
        )

        with canary_ctx:
            # Adaptive runners may own a different backend than model_runner.
            post_warmup_hook = getattr(
                attn_backend,
                "on_after_cuda_graph_warmup",
                None,
            )
            if getattr(qsa, "graph_enabled", False):
                attn_warmup_hook = post_warmup_hook

                def post_warmup_hook():
                    if attn_warmup_hook is not None:
                        attn_warmup_hook()
                    qsa.after_graph_warmup()
            maybe_flashinfer_autotune_speculative_draft(
                self,
                run_once,
                post_warmup_hook=post_warmup_hook,
                run_lm_head=True,
            )
            self.backend.capture_one(
                shape_key,
                run_once,
                capture_inputs=None,
                post_warmup_hook=post_warmup_hook,
            )



@patch(
    f"{_GRAPH}.load_batch",
    "replace",
    feature=HISPARSE,
    row="G02",
    depends=(
        f"{_GRAPH}._capture_graph_size",
        f"{_GRAPH}._global_num_tokens_for_graph",
        f"{_GRAPH}._copy_replay_inputs",
        f"{_GRAPH}._glue_key",
        f"{_GRAPH}._take_early_verify_metadata",
        f"{_GRAPH}._init_replay_attn_metadata",
        f"{_GRAPH}._init_replay_attn_metadata_from_view",
        f"{_GRAPH}._staged_signature",
        "sglang.srt.model_executor.runner.early_verify_metadata.EarlyVerifyMetadata",
        f"{_GRAPH}._make_graph_key",
        f"{_GRAPH}._max_dp_batch_size",
        f"{_GRAPH}._ragged_capture_slots",
        f"{_GRAPH}._resolve_attention_variant",
        f"{_GRAPH}._resolve_lora_variant",
        f"{_GRAPH}._set_dp_real_num_tokens",
        f"{_GRAPH}._stage_ragged_verify_layout",
        f"{_GRAPH}._validate_capture_hidden_mode",
        f"{_GRAPH_MODULE}.build_replay_fb_view",
        "sglang.srt.model_executor.cuda_graph_buffer_registry.CudaGraphBufferRegistry.fill_from",
    ),
    reason=(
        "Pinned definition with production's QSA changes. Reject external "
        "preplanning for plain QSA decode and prepare its QSA leases here. "
        "EAGLE binds its verify leases in G03. Call "
        "qsa.prepare_graph_replay(batch, bs) for plain decode "
        "after bs is computed and before buffer_registry.fill_from, and skip "
        "num_real_reqs.fill_ (three mid-function insertions; no runner seam lies "
        "between the bucket choice and fill_from). Keep main's direct ragged "
        "layout, early metadata staging, input-restaging and factored replay "
        "metadata; prepare QSA after early-stage resolution and before the "
        "fill. hisparse: gated on "
        "hisparse_coordinator.adapter."
    ),
)
def load_batch(
    self,
    forward_batch: ForwardBatch,
    pp_proxy_tensors: Optional[PPProxyTensors] = None,
):
    if (
        self.dllm_uses_input_embeds
        and self.dllm_input_preparation is None
        and forward_batch.input_embeds is None
    ):
        raise ValueError(
            "Diffusion graph replay requires prepared input embeddings"
        )
    ragged_layout = (
        forward_batch.ragged_verify_layout if self.ragged_verify_mode else None
    )
    is_ragged = ragged_layout is not None

    self.deepep_adapter.replay()

    qsa = getattr(self.model_runner.hisparse_coordinator, "adapter", None)
    plain_qsa_graph = getattr(qsa, "graph_enabled", False) and not getattr(
        qsa, "verify_graph_enabled", False
    )
    if plain_qsa_graph and not forward_batch.needs_forward_metadata_init():
        raise RuntimeError("QSA graph replay does not support external preplanning")

    if not forward_batch.needs_forward_metadata_init():
        if self.dllm_input_preparation is not None:
            slot = self.buffer_registry.get_slot("dllm_input_preparation_state")
            source = forward_batch.dllm_input_preparation_state
            padded_tokens = self.bs * self.captured_req_width
            slot.buffer[: self.raw_num_token].copy_(source)
            slot.reset_padding(self.raw_num_token, padded_tokens)
            self.buffers.input_ids[self.raw_num_token : padded_tokens].zero_()
        # Pre-planned (plan-stream load_batch already ran).
        # In speculative decoding, these two fields are still needed.
        graph_size_key = (
            self._ragged_graph_size
            if is_ragged
            else self._capture_graph_size(
                bs=self.bs, num_tokens=self.bs * self.captured_req_width
            )
        )
        if is_ragged:
            assert self.raw_num_token == ragged_layout.graph_num_tokens, (
                f"stale ragged raw_num_token {self.raw_num_token} != "
                f"{ragged_layout.graph_num_tokens}"
            )
            self._stage_ragged_verify_layout(ragged_layout, graph_size_key)
        self._set_dp_real_num_tokens(self.raw_num_token)
        self._copy_replay_inputs(forward_batch)
        if (
            pp_proxy_tensors is not None
            and self.buffers.pp_proxy_tensors is not None
        ):
            # PP + spec verify: the pre-planned load ran without the proxy
            # (eagle_prepare_for_verify has no access to it), so the
            # graph's proxy input buffers must be refreshed here -- the
            # captured graph reads these rows (mirrors fill_from's
            # side-slot copy).
            for k, v in pp_proxy_tensors.tensors.items():
                buf = self.buffers.pp_proxy_tensors.get(k)
                if buf is not None:  # skip markers like __msg_type__
                    buf[: v.shape[0]].copy_(v)
        if (
            not is_ragged
            and (
                self.dllm_uses_input_embeds
                or (
                    self.model_runner.spec_algorithm.is_dflash_family()
                    and self.model_runner.is_draft_worker
                )
            )
            and forward_batch.input_embeds is not None
        ):
            self.buffers.input_embeds[: self.raw_num_token].copy_(
                forward_batch.input_embeds
            )
        variant_label = self._resolve_lora_variant(forward_batch)
        attention_variant = self._resolve_attention_variant(forward_batch, self.bs)
        self._replay_graph_key = self._make_graph_key(
            graph_size_key, variant_label, attention_variant
        )
        return

    buffers = self.buffers
    self._validate_capture_hidden_mode(forward_batch)

    raw_bs = forward_batch.batch_size

    if is_ragged:
        # The layout tier is always on this runner's capture grid, so no
        # re-round or assert here: the planner rounds on
        # ragged_capture_num_tokens, which returns this runner's
        # capture_num_tokens (same source), and verify_layout_grid's
        # [total] escape branches only fire with ragged_verify_mode off,
        # where this branch is unreachable.
        raw_num_token = graph_size_key = ragged_layout.graph_num_tokens
        bs = self._ragged_capture_slots(graph_size_key)
        assert bs >= raw_bs, (
            f"ragged capture slots {bs} (tier {graph_size_key}) < raw_bs "
            f"{raw_bs}; the planner must reject this batch before replay"
        )
        padded_num_tokens = graph_size_key
        self._stage_ragged_verify_layout(ragged_layout, graph_size_key)
    else:
        raw_num_token = raw_bs * self.captured_req_width
        if self.require_mlp_tp_gather:
            max_batch_size = self._max_dp_batch_size(forward_batch)
            bs = self._pad_to_bucket(max_batch_size, self.capture_bs)
        else:
            bs = self._pad_to_bucket(raw_bs, self.capture_bs)
        padded_num_tokens = bs * self.captured_req_width
        graph_size_key = self._capture_graph_size(
            bs=bs, num_tokens=padded_num_tokens
        )

    attention_variant = self._resolve_attention_variant(forward_batch, bs)
    glue_key = self._glue_key(
        bs, str(forward_batch.forward_mode), attention_variant
    )
    early_staged = self._take_early_verify_metadata(
        forward_batch, raw_bs=raw_bs, bs=bs, is_ragged=is_ragged, key=glue_key
    )
    if plain_qsa_graph:
        qsa.prepare_graph_replay(forward_batch, bs)

    self.buffer_registry.fill_from(
        forward_batch,
        raw_bs=raw_bs,
        padded_bs=bs,
        raw_num_tokens=raw_num_token,
        padded_num_tokens=padded_num_tokens,
        pp_proxy_tensors=pp_proxy_tensors,
        skip_slots=STAGED_SLOTS if early_staged else frozenset(),
    )
    if self._restage_skip and not early_staged:
        self._staged_inputs = self._staged_signature(forward_batch)
    if self._skips_prefilled_inputs:
        self._prefilled_inputs = (forward_batch.input_ids, forward_batch.positions)

    if (
        not is_ragged
        and (
            self.dllm_uses_input_embeds
            or (
                self.model_runner.spec_algorithm.is_dflash_family()
                and self.model_runner.is_draft_worker
            )
        )
        and forward_batch.input_embeds is not None
    ):
        buffers.input_embeds[:raw_num_token].copy_(forward_batch.input_embeds)
    # Padded tokens aren't read, so skip zeroing. Ragged input_ids arrive
    # from the planner already padded to the tier, invalid slots zeroed.
    self._set_dp_real_num_tokens(raw_num_token)
    if self.enable_two_batch_overlap:
        self.tbo_plugin.replay_prepare(
            forward_mode=self.capture_forward_mode,
            bs=bs,
            num_token_non_padded=len(forward_batch.input_ids),
            spec_info=forward_batch.spec_info,
        )
    if (
        not is_ragged
        and forward_batch.forward_mode.is_idle()
        and forward_batch.spec_info is not None
    ):
        forward_batch.spec_info.custom_mask = buffers.custom_mask

    self._init_replay_attn_metadata(
        forward_batch,
        raw_bs=raw_bs,
        bs=bs,
        num_tokens=padded_num_tokens,
        glue_key=glue_key,
        early_staged=early_staged,
        attention_variant=attention_variant,
    )
    if self._draft_metadata_glue or self._target_metadata_glue:
        self._maybe_log_draft_glue()

    self.raw_bs = raw_bs
    self.raw_num_token = raw_num_token
    self.bs = bs
    if is_ragged:
        self._ragged_graph_size = graph_size_key

    if (
        self.model_runner.hisparse_coordinator is not None
        and not getattr(qsa, "graph_enabled", False)
    ):
        self.model_runner.hisparse_coordinator.num_real_reqs.fill_(raw_bs)

    variant_label = self._resolve_lora_variant(forward_batch)
    if self._early_verify_metadata is not None:
        self._early_verify_metadata.count_variant(
            attention_variant, taken=early_staged
        )
    self._replay_graph_key = self._make_graph_key(
        graph_size_key, variant_label, attention_variant
    )



@patch(
    f"{_GRAPH}.execute",
    "around",
    feature=HISPARSE,
    row="G03",
    depends=(
        f"{_FULL_BACKEND}.replay_session",
        "sglang.srt.model_executor.runner_backend.base_cuda_graph_backend.BaseCudaGraphBackend.prepare_replay",
        "sglang.srt.model_executor.runner_backend.base_cuda_graph_backend.BaseCudaGraphBackend.supports_shared_read_events",
        "sglang.srt.model_executor.runner.base_runner.BaseRunner.model_context",
        "sglang.srt.utils.device_timer.device_timer_ctx",
    ),
    reason=(
        "Deviation D6, first half: the fork enters qsa.graph_replay_scope inside "
        "timer_ctx and replay_session; this around enters it around the whole "
        "execute call. The scope only acts on an exception (fail_graph_replay, a "
        "no-op while no graph batch is prepared), the QSA graph requires "
        "FullCudaGraphBackend (G01), whose replay_session is a bare yield, so the "
        "device timer exits before fail_graph_replay drains the streams. A QSA "
        "target verify graph also binds its leases here, after native EAGLE "
        "metadata preplanning. hisparse: gated on "
        "hisparse_coordinator.adapter."
    ),
)
def _qsa_graph_replay_scope(original, self, forward_batch, *args, **kwargs):
    qsa = getattr(self.model_runner.hisparse_coordinator, "adapter", None)
    if not getattr(qsa, "graph_enabled", False):
        return original(self, forward_batch, *args, **kwargs)
    with qsa.graph_replay_scope():
        if getattr(qsa, "verify_graph_enabled", False):
            # EAGLE plans native attention metadata before execute. Bind the
            # P2 lease only at replay, on the real forward producer stream.
            count = (
                forward_batch.batch_size
                if forward_batch.needs_forward_metadata_init()
                else self.bs
            )
            qsa.prepare_graph_replay(forward_batch, count)
            cursor = getattr(qsa, "gdn_handoff", None)
            if cursor is not None:
                from .early_verify_output import prepare_gdn_replay

                prepare_gdn_replay(cursor, qsa, self, forward_batch)
        return original(self, forward_batch, *args, **kwargs)


@patch(
    f"{_GRAPH}._process_output_after_replay",
    "after",
    feature=HISPARSE,
    row="G03",
    depends=(
        f"{_GRAPH}._publish_read_done",
        f"{_GRAPH}._resolve_shared_read_ends",
        f"{_GRAPH}.execute",
        "sglang.srt.layers.attention.base_attn_backend.AttentionBackend.shared_read_ends",
        "sglang.srt.layers.attention.hybrid_linear_attn_backend.HybridLinearAttnBackend.shared_read_ends",
        "sglang.srt.layers.attention.linear.gdn_backend.GDNAttnBackend",
        "sglang.srt.layers.attention.qwen_sparse_attn_backend.QwenSparseAttnBackend",
    ),
    reason=(
        "Deviation D6, second half: production (as the fork) calls "
        "qsa.finish_graph_replay directly after backend.replay, before "
        "_publish_read_done. This hook calls it from the seam "
        "_process_output_after_replay (called only by execute, after "
        "_publish_read_done, inside the replay scope). For QSA decode the "
        "HybridLinearAttnBackend over QwenSparseAttnBackend and GDNAttnBackend "
        "declares IN_REPLAY, which stays IN_REPLAY on CUDA (the capture records "
        "the in-graph marker), so the publish that now precedes finish only "
        "assigns model_runner.shared_read_done_event, which finish does not read. "
        "Without the marker the pin resolves IN_REPLAY to POST_REPLAY (v0.5.21: "
        "PRE_REPLAY), recording the read-done event before finish, whose copies "
        "read only runtime-owned buffers. hisparse: gated on "
        "hisparse_coordinator.adapter."
    ),
)
def _finish_qsa_graph_replay(result, self, output, forward_batch):
    qsa = getattr(self.model_runner.hisparse_coordinator, "adapter", None)
    if getattr(qsa, "graph_enabled", False):
        qsa.finish_graph_replay(
            self.bs, native_key=self._replay_graph_key, native_backend=self.backend
        )
