"""Expose verified TP1 results while the same-stream draft extend is running."""

import os
from contextlib import contextmanager
from contextvars import ContextVar
from copy import copy
from dataclasses import dataclass

import torch

from sglang.srt.managers.utils import GenerationBatchResult
from sglang.srt.mem_cache.allocation_sizing import (
    get_alloc_reserve_per_decode,
    page_aligned_decode_alloc_lens,
)
from sglang.srt.utils.common import async_d2h

from sglang_qsa_hisparse.features import HISPARSE
from sglang_qsa_hisparse.patching import patch


_SCHEDULER = "sglang.srt.managers.scheduler.Scheduler"
_WORKER = "sglang.srt.speculative.eagle_worker_v2.EAGLEWorkerV2"
_RESULT = "sglang.srt.managers.utils.GenerationBatchResult"
_EAGLE_UTILS = "sglang.srt.speculative.eagle_utils"
_SCOPE = ContextVar("qsa_tp1_early_verify_output", default=None)


@dataclass(slots=True)
class _HostVerifyOutput:
    result: GenerationBatchResult
    seq_lens: torch.Tensor
    token_ids: torch.Tensor
    accept_lens: torch.Tensor
    ready: torch.cuda.Event


@dataclass(slots=True)
class _VerifyScope:
    batch: object
    host_output: _HostVerifyOutput | None = None
    reused_lease: object = None
    gdn: object = None
    lease: object = None


@dataclass(slots=True)
class _QueuedDraft:
    lease: object
    decode_idx: int
    draft_input: object
    verify_input: object


def _queue_next_draft(worker, batch, result, lease):
    """Use the fixed chain's reserved window, without advancing scheduler state."""
    req = batch.reqs[0]
    draft = getattr(worker, "_draft_worker", None)
    model = getattr(getattr(draft, "draft_runner", None), "model", None)
    if not getattr(getattr(model, "model", None), "_qsa_extend_last", False):
        return None
    if (
        worker.adaptive_controller is not None
        or worker.speculative_num_steps != 3
        or worker.speculative_num_draft_tokens != 4
        or worker.topk != 1
        or draft.cuda_graph_runner is None
        or draft.megakernel is not None
        or result.next_draft_input is None
        or not batch.sampling_info.is_all_greedy
        or batch.sampling_info.penalizer_orchestrator.is_required
        or batch.tree_cache.supports_swa()
        or any(mm is not None for mm in (batch.multimodal_inputs or ()))
        or req.to_finish is not None
        or req.finished()
        or req.sampling_params.max_new_tokens - len(req.output_ids) <= worker.speculative_num_draft_tokens
        or req.kv.kv_committed_len != batch.seq_lens_sum
        # Even a full acceptance must leave the entire next chain allocated.
        or req.kv.kv_allocated_len < batch.seq_lens_sum + 2 * worker.speculative_num_draft_tokens
    ):
        return None

    from sglang.srt.speculative.eagle_worker_v2 import (
        draft_tp_context,
        spec_stage_span,
        speculative_moe_a2a_backend_context,
        speculative_moe_backend_context,
    )

    # Like EAGLE's PP tail draft, except QSA's graph metadata can be
    # prepared from device lengths alone. The CPU mirror is still in flight.
    view = copy(batch)
    view.spec_info = copy(result.next_draft_input)
    view.sampling_info = batch.sampling_info.copy_for_forward()
    view.seq_lens = result.new_seq_lens
    view.seq_lens_cpu = view.seq_lens_sum = view.input_ids = None
    with (
        draft_tp_context(draft.parallel_layout),
        speculative_moe_backend_context(),
        speculative_moe_a2a_backend_context(),
        spec_stage_span("draft"),
    ):
        verify = draft.draft(view)
    return _QueuedDraft(lease, req.decode_batch_idx, result.next_draft_input, verify)


def _take_queued_draft(pending, batch, adapter):
    req = batch.reqs[0]
    plan = pending.verify_input.iteration_ids
    if (
        batch.spec_info is not pending.draft_input
        or req.decode_batch_idx != pending.decode_idx + 1
        or plan is None
        or plan.seq_lens is not batch.seq_lens
        or plan.req_pool_indices is not batch.req_pool_indices
        or req.kv.kv_committed_len != batch.seq_lens_sum
        or adapter._request(req.kv.req_pool_idx, req.rid).lease is not pending.lease
    ):
        return False
    plan.seq_lens_cpu = batch.seq_lens_cpu
    batch.spec_info = pending.verify_input
    return True


def prepare_gdn_replay(cursor, adapter, runner, forward_batch):
    """Select a prior snapshot only on the actual target producer stream."""
    from sglang_qsa_hisparse.patches.model_compat.ada_small_bf16 import (
        _CERTIFIED_HEAD_VARIANT,
    )

    scope = _SCOPE.get()
    if (
        scope is None
        or forward_batch.batch_size != 1
        or runner._resolve_lora_variant(forward_batch) != _CERTIFIED_HEAD_VARIANT
        or runner._resolve_attention_variant(forward_batch, 1) is not None
        or scope.batch.mamba_track_indices is not None
        or os.environ.get("SGLANG_QSA_TP1_EARLY_DRAFT") != "1"
    ):
        cursor.prepare(None)
        return
    scope.lease = adapter.batch_requests[0].lease
    scope.gdn = cursor
    cursor.prepare(scope.lease if scope.reused_lease is scope.lease else None)


@patch(
    "sglang.kernels.ops.mamba.mamba_state_scatter_triton.fused_mamba_state_scatter_with_mask",
    "around",
    feature=HISPARSE,
    row="D18",
    depends=(
        "sglang.kernels.ops.mamba.mamba_state_scatter_triton.scatter_mamba_states_after_mtp_verify",
        "sglang.srt.layers.attention.hybrid_linear_attn_backend.HybridLinearAttnBackend.update_mamba_state_after_mtp_verify",
    ),
    reason="Carry the accepted FP32 GDN snapshot to the next single-request verify.",
)
def _defer_gdn_scatter(original, dst, src, dst_indices_raw, step_indices_raw, src_indices_raw=None):
    scope = _SCOPE.get()
    if (
        scope is not None and scope.gdn is not None
        and src_indices_raw is None
        and dst_indices_raw.shape == step_indices_raw.shape == (1,)
        and scope.gdn.covers(dst, src)
    ):
        return scope.gdn.defer(
            scope.lease, original, dst, src, dst_indices_raw, step_indices_raw
        )
    return original(dst, src, dst_indices_raw, step_indices_raw, src_indices_raw)


@patch(
    f"{_SCHEDULER}._forward_isolation",
    "around",
    feature=HISPARSE,
    row="D14",
    depends=(f"{_SCHEDULER}.run_batch",),
    reason="Install already-copied sequence lengths after restoring the scheduler batch.",
)
@contextmanager
def _early_verify_scope(original, self, batch, *, overlap):
    coordinator = self.hisparse_coordinator
    # A prefill, batch change or any intervening forward invalidates the tree.
    pending = self.__dict__.pop("_qsa_queued_draft", None)
    cursor = getattr(getattr(coordinator, "adapter", None), "gdn_handoff", None)
    if (
        os.environ.get("SGLANG_QSA_TP1_EARLY_VERIFY_OUTPUT") != "1"
        or overlap
        or not batch.forward_mode.is_decode()
        or len(batch.reqs) != 1
        or batch.seq_lens_cpu is None
        or batch.return_logprob
        or batch.return_hidden_states
        or batch.reqs[0].grammar is not None
        or not getattr(coordinator, "uses_qsa_hisparse_leases", False)
        or not coordinator.adapter.finish_verify_at_scheduler
        or coordinator.adapter.verify_width not in (3, 4, 5)
    ):
        if cursor is not None:
            cursor.flush()
        with original(self, batch, overlap=overlap):
            yield
        return

    scope = _VerifyScope(batch)
    token = _SCOPE.set(scope)
    try:
        with original(self, batch, overlap=overlap):
            if pending is not None and _take_queued_draft(pending, batch, coordinator.adapter):
                scope.reused_lease = pending.lease
            elif cursor is not None:
                cursor.flush()
            yield
    finally:
        _SCOPE.reset(token)

    host = scope.host_output
    if host is None or host.result.new_seq_lens is batch.seq_lens:
        if cursor is not None:
            cursor.flush()
        return

    adapter = coordinator.adapter
    req = batch.reqs[0]
    state = adapter._request(req.kv.req_pool_idx, req.rid)
    # The draft is already queued. Same-stream work stays ordered, while
    # freeing or reusing its lease must also wait for its device reads.
    if state.draft_tail_done is None:
        state.draft_tail_done = torch.cuda.Event()
    try:
        if (
            adapter.verify_width == 4
            and os.environ.get("SGLANG_QSA_TP1_EARLY_DRAFT") == "1"
            and adapter.prefix_cache is None
        ):
            self._qsa_queued_draft = _queue_next_draft(
                self.model_worker, batch, host.result, state.lease
            )
        if cursor is not None and getattr(self, "_qsa_queued_draft", None) is None:
            cursor.flush()
    finally:
        state.draft_tail_done.record()

    host.ready.synchronize()
    batch.seq_lens = host.result.new_seq_lens
    batch.seq_lens_cpu = host.seq_lens
    batch.seq_lens_sum = int(host.seq_lens.item())
    host.result._qsa_early_verify_output = (host.token_ids, host.accept_lens, host.ready)


@patch(
    f"{_WORKER}.verify",
    "after",
    feature=HISPARSE,
    row="D14",
    depends=(
        f"{_WORKER}.forward_batch_generation",
        "sglang.srt.utils.common.async_d2h",
    ),
    reason="Enqueue the host views of accepted tokens and lengths before draft extend.",
)
def _stage_verify_output(result, self, batch, pp_proxy_tensors=None, grammar_barrier=None):
    scope = _SCOPE.get()
    if scope is None or scope.batch is not batch or not result.can_run_cuda_graph:
        return None

    seq_lens, token_ids, accept_lens = result.new_seq_lens, result.next_token_ids, result.accept_lens
    if (
        any(not isinstance(value, torch.Tensor) or not value.is_cuda
            for value in (seq_lens, token_ids, accept_lens))
        or seq_lens.numel() != 1
        or result.block_accept_lens is not None
        or result.cap_lens is not None
        or result.routed_experts_output is not None
        or result.indexer_topk_output is not None
        or result.kv_weight_version_record is not None
        or result.expert_distribution_metrics is not None
        or result.forward_auxiliary_output is not None
        or result.auxiliary_host_output is not None
        or result.logits_output is None
        or result.logits_output.sampling_mask_output is not None
        or result.logits_output.auxiliary_device_output is not None
    ):
        return None

    ready = torch.cuda.Event()
    scope.host_output = _HostVerifyOutput(
        result, async_d2h(seq_lens), async_d2h(token_ids), async_d2h(accept_lens), ready
    )
    ready.record()
    return None


@patch(
    f"{_RESULT}.copy_to_cpu",
    "around",
    feature=HISPARSE,
    row="D14",
    reason="Consume the pinned output staged before draft extend through the scheduler's existing copy hook.",
)
def _reuse_early_verify_output(original, self, return_logprob, return_hidden_states=True):
    prepared = getattr(self, "_qsa_early_verify_output", None)
    if prepared is None:
        return original(self, return_logprob, return_hidden_states)
    del self._qsa_early_verify_output
    self.next_token_ids, self.accept_lens, self.copy_done = prepared
    return None


@patch(
    f"{_EAGLE_UTILS}.eagle_prepare_for_decode",
    "around",
    feature=HISPARSE,
    row="D15",
    depends=(
        "sglang.srt.mem_cache.allocation_sizing.get_alloc_reserve_per_decode",
        "sglang.srt.mem_cache.allocation_sizing.page_aligned_decode_alloc_lens",
        "sglang.srt.mem_cache.allocation.alloc_for_spec_decode",
    ),
    reason="Keep already reserved decode pages on the host-only bookkeeping path.",
)
def _reuse_reserved_draft_pages(original, batch):
    coordinator = batch.hisparse_coordinator
    if (
        os.environ.get("SGLANG_QSA_TP1_EARLY_VERIFY_OUTPUT") != "1"
        or len(batch.reqs) != 1
        or batch.seq_lens_cpu is None
        or not getattr(coordinator, "uses_qsa_hisparse_leases", False)
        or not coordinator.adapter.finish_verify_at_scheduler
        or coordinator.adapter.verify_width not in (3, 4, 5)
        or batch.tree_cache.supports_swa()
        or batch.sampling_info.penalizer_orchestrator.is_required
    ):
        return original(batch)

    _, reserved, needed = page_aligned_decode_alloc_lens(
        batch.reqs,
        reserve=get_alloc_reserve_per_decode(),
        page_size=batch.token_to_kv_pool_allocator.page_size,
    )
    if needed:
        return original(batch)

    req = batch.reqs[0]
    req.decode_batch_idx += 1
    req.kv.allocate_spec_decode(reserved[0])
    return None
