"""Check scheduling and storage for the committed C4 prefix."""

from contextlib import nullcontext
from types import SimpleNamespace

import pytest
import torch
from sglang.srt.model_executor.forward_batch_info import ForwardMode

from sglang_qsa_hisparse.hisparse.runtime import QSAHiSparseRuntime
from sglang_qsa_hisparse.hisparse.slots import QSAHiSparseSlots
from sglang_qsa_hisparse.patches.hisparse.deferred_verify_commit import (
    _commit_accepted_after_scheduler_copy,
    _finish_qsa_verify,
)


@pytest.mark.parametrize("new_lengths", [False, True])
def test_commit_wait_can_follow_the_non_overlap_scheduler_copy(new_lengths):
    steps = []
    adapter = SimpleNamespace(
        graph_replay_scope=nullcontext,
        defer_verify_host_commit=True,
        finish_verify_at_scheduler=True,
        pending_verify_host_commit=None,
    )
    coordinator = SimpleNamespace(adapter=adapter, uses_qsa_hisparse_leases=True)
    batch = SimpleNamespace(
        hisparse_coordinator=coordinator, forward_mode=ForwardMode.DECODE,
        seq_lens=torch.tensor([127748]), seq_lens_cpu=torch.tensor([127748]),
    )

    def finish():
        if adapter.pending_verify_host_commit:
            steps.append("finish")
            adapter.pending_verify_host_commit = None

    def forward(worker, batch):
        steps.append("forward")
        adapter.pending_verify_host_commit = (object(),)
        seq_lens = batch.seq_lens + 2 if new_lengths else batch.seq_lens
        return SimpleNamespace(new_seq_lens=seq_lens)

    adapter.finish_verify_host_commit = finish
    result = _finish_qsa_verify(forward, None, batch)
    assert bool(adapter.pending_verify_host_commit) is new_lengths
    steps.append("scheduler")
    _commit_accepted_after_scheduler_copy(None, SimpleNamespace(hisparse_coordinator=coordinator), batch, result)
    expected = ["forward", "scheduler", "finish"] if new_lengths else ["forward", "finish", "scheduler"]
    assert steps == expected
    assert adapter.pending_verify_host_commit is None


@pytest.mark.parametrize(
    ("prefix", "indices", "expected_ring", "closed_groups"),
    [
        (6, [0, -1], [4, 5, 6, 0], []),
        (6, [0, 1], [4, 5, 6, 7], [[4, 5, 6, 7]]),
        (7, [0, -1], [4, 5, 6, 7], [[4, 5, 6, 7]]),
        (7, [0, 1], [8, 5, 6, 7], [[4, 5, 6, 7]]),
    ],
)
def test_verify_commit_across_c4_boundary(prefix, indices, expected_ring, closed_groups):
    slots = QSAHiSparseSlots(64, 64, 2, verify_width=2)
    lease = slots.acquire(1, 1, "qwen4-verify")
    slots.begin_handoff(lease)
    slots.finish_handoff(lease, SimpleNamespace(query=lambda: True))
    slots.admit_decode(lease)
    keys = torch.zeros(slots.raw_pool_size + slots.page_size, dtype=torch.uint8)
    values = torch.zeros_like(keys)
    ring = slots.ring_slice(lease)
    proposal = slots.verify_slice(lease)
    assert ring.stop <= proposal.start < proposal.stop <= keys.numel()
    if prefix % 4:
        oldest = prefix - prefix % 4
        keys[ring.start + 1 : ring.start + 1 + prefix % 4] = torch.arange(oldest, prefix)
    keys[proposal] = torch.arange(prefix, prefix + 2)
    values.copy_(keys)
    snapshots = []
    state = SimpleNamespace(
        lease=lease,
        seq_len=prefix,
        offloaded=True,
        compressed_len=torch.zeros(1, dtype=torch.int32),
        decode_steps=0,
        _write_back_group=lambda li: snapshots.append(keys[ring][1:].tolist()),
    )
    runtime = QSAHiSparseRuntime.__new__(QSAHiSparseRuntime)
    runtime.verify_width = 2
    runtime.verify_active = False
    runtime.mode = "p2-offload"
    runtime.device = "cpu"
    runtime.strict = False
    runtime.max_requests = slots.max_requests
    runtime.capacity = slots.staging_tokens
    runtime.forward_id = 0
    runtime.requests = {lease.req_pool_idx: state}
    runtime.req_pool = SimpleNamespace(req_generation={lease.req_pool_idx: lease.generation})
    runtime.slots = slots
    runtime.full = SimpleNamespace(k_buffer=[keys], v_buffer=[values])
    events = []
    runtime.record = lambda event, owner=None, **data: events.append((event, owner, data))
    batch = SimpleNamespace(
        forward_mode=ForwardMode.TARGET_VERIFY,
        batch_size=1,
        req_pool_indices=torch.tensor([lease.req_pool_idx]),
        req_pool_indices_cpu=None,  # The pinned ForwardBatch omits these in target verify.
        seq_lens=torch.tensor([prefix]),
        seq_lens_cpu=torch.tensor([prefix]),
        rids=[lease.rid],
        out_cache_loc=torch.tensor([128 + prefix, 129 + prefix]),
        reqs=[SimpleNamespace(kv=SimpleNamespace(req_pool_idx=lease.req_pool_idx), rid=lease.rid)],
    )
    runtime.begin_batch(batch)
    assert runtime.write_locations(batch.out_cache_loc).tolist() == list(
        range(proposal.start, proposal.stop)
    )
    assert events.pop() == (
        "verify_batch",
        None,
        {"rows": [{"rid": lease.rid, "committed_length": prefix, "verify_tokens": 2}]},
    )

    with pytest.raises(RuntimeError, match="expected an accepted draft prefix"):
        runtime.commit_verify(batch, torch.tensor([[1, -1]]))
    assert state.seq_len == prefix and not snapshots

    runtime.commit_verify(batch, torch.tensor([indices]))
    retained = 1 + int(indices[1] >= 0)
    assert state.seq_len == prefix + retained
    assert state.compressed_len.item() == state.seq_len // 4
    assert keys[ring][1:].tolist() == values[ring][1:].tolist() == expected_ring
    assert snapshots == closed_groups
    assert not runtime.verify_active
    assert events == [
        ("verify_commit", lease, {"accepted_drafts": retained - 1, "committed_length": state.seq_len})
    ]
