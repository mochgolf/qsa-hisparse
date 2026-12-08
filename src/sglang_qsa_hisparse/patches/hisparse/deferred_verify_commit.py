"""Finish P2 host bookkeeping after the dependent draft graph is queued."""

from sglang_qsa_hisparse.features import HISPARSE
from sglang_qsa_hisparse.patching import patch


@patch(
    "sglang.srt.speculative.eagle_worker_v2.EAGLEWorkerV2.forward_batch_generation",
    "around",
    feature=HISPARSE,
    row="D06",
    reason="Keep the target-to-draft graph handoff free of synchronous acceptance copies.",
)
def _finish_qsa_verify(original, worker, batch, *args, **kwargs):
    coordinator = getattr(batch, "hisparse_coordinator", None)
    if coordinator is not None and getattr(coordinator, "uses_qsa_hisparse_leases", False):
        adapter = coordinator.adapter
        if adapter.defer_verify_host_commit:
            with adapter.graph_replay_scope():
                before = None
                if (
                    getattr(adapter, "finish_verify_at_scheduler", False)
                    and batch.forward_mode.is_decode()
                    and batch.seq_lens_cpu is not None
                ):
                    before = batch.seq_lens
                result = original(worker, batch, *args, **kwargs)
                if (
                    before is None
                    or result.new_seq_lens is None
                    or result.new_seq_lens is before
                ):
                    adapter.finish_verify_host_commit()
                return result
    return original(worker, batch, *args, **kwargs)


@patch(
    "sglang.srt.managers.scheduler.Scheduler.update_cache_from_scheduler",
    "after",
    feature=HISPARSE,
    row="D07",
    reason="Finish TP1 verify bookkeeping after the scheduler's existing sequence-length copy.",
)
def _commit_accepted_after_scheduler_copy(result, scheduler, schedule_batch, batch_result):
    coordinator = scheduler.hisparse_coordinator
    if coordinator is not None and getattr(coordinator, "uses_qsa_hisparse_leases", False):
        adapter = coordinator.adapter
        if adapter.finish_verify_at_scheduler and adapter.pending_verify_host_commit is not None:
            # The synchronous scheduler has already copied new_seq_lens to CPU.
            # The earlier pinned acceptance copy and event stay on the forward
            # stream, including the existing check of the accepted prefix.
            with adapter.graph_replay_scope():
                adapter.finish_verify_host_commit()
