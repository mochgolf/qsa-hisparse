"""Expose verified TP1 results while the same-stream draft extend is running."""

import os
from contextlib import contextmanager
from contextvars import ContextVar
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
        with original(self, batch, overlap=overlap):
            yield
        return

    scope = _VerifyScope(batch)
    token = _SCOPE.set(scope)
    try:
        with original(self, batch, overlap=overlap):
            yield
    finally:
        _SCOPE.reset(token)

    host = scope.host_output
    if host is None or host.result.new_seq_lens is batch.seq_lens:
        return

    adapter = coordinator.adapter
    req = batch.reqs[0]
    state = adapter._request(req.kv.req_pool_idx, req.rid)
    # The draft is already queued. Same-stream work stays ordered, while
    # freeing or reusing its lease must also wait for its device reads.
    if state.draft_tail_done is None:
        state.draft_tail_done = torch.cuda.Event()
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
