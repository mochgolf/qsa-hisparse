"""Finish the P2 host bookkeeping after the dependent draft graph is queued."""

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
                result = original(worker, batch, *args, **kwargs)
                adapter.finish_verify_host_commit()
                return result
    return original(worker, batch, *args, **kwargs)
