"""A speculative draft can outlive the request only until the next forward."""

from contextlib import nullcontext
from types import SimpleNamespace as NS

import pytest

from sglang_qsa_hisparse.patches.hisparse import early_verify_output as patch


@pytest.fixture
def chain(monkeypatch):
    from sglang.srt.speculative import eagle_worker_v2

    for name in (
        "draft_tp_context", "speculative_moe_backend_context",
        "speculative_moe_a2a_backend_context", "spec_stage_span",
    ):
        monkeypatch.setattr(eagle_worker_v2, name, nullcontext)
    req = NS(
        rid="one", decode_batch_idx=5, output_ids=[7],
        kv=NS(req_pool_idx=1, kv_allocated_len=128, kv_committed_len=120),
        finished=lambda: False, to_finish=None, sampling_params=NS(max_new_tokens=128),
    )
    batch = NS(
        reqs=[req], input_ids=object(), multimodal_inputs=[None],
        req_pool_indices=object(), seq_lens=object(), seq_lens_cpu=object(),
        seq_lens_sum=120, spec_info=object(), tree_cache=NS(supports_swa=lambda: False),
        sampling_info=NS(
            is_all_greedy=True, penalizer_orchestrator=NS(is_required=False),
            copy_for_forward=object,
        ),
    )
    result = NS(new_seq_lens=object(), next_draft_input=NS(positions=None))
    state = NS(lease=object())
    adapter = NS(_request=lambda idx, rid: state)

    def draft(view):
        assert view is not batch and view.sampling_info is not batch.sampling_info
        assert view.seq_lens_cpu is view.seq_lens_sum is view.input_ids is None
        assert view.seq_lens is result.new_seq_lens
        view.spec_info.positions = "written"
        return NS(iteration_ids=NS(
            seq_lens_cpu=None, seq_lens=view.seq_lens, req_pool_indices=view.req_pool_indices,
        ))

    worker = NS(
        _draft_worker=NS(
            parallel_layout=None, cuda_graph_runner=object(), megakernel=None, draft=draft,
            draft_runner=NS(model=NS(model=NS(_qsa_extend_last=True))),
        ),
        speculative_num_steps=3, speculative_num_draft_tokens=4,
        topk=1, adaptive_controller=None,
    )
    return NS(req=req, batch=batch, worker=worker, result=result, state=state, adapter=adapter)


def queue(c):
    return patch._queue_next_draft(c.worker, c.batch, c.result, c.state.lease)


def advance(c):
    c.req.decode_batch_idx += 1
    c.req.kv.kv_committed_len = c.batch.seq_lens_sum = 124
    c.batch.seq_lens, c.batch.seq_lens_cpu = c.result.new_seq_lens, object()
    c.batch.spec_info = c.result.next_draft_input


def test_cpu_mirror_only_replaced_after_the_scheduler_has_advanced(chain):
    c = chain
    old = vars(c.batch).copy()
    pending = queue(c)
    assert vars(c.batch) == old and c.result.next_draft_input.positions is None
    assert pending.verify_input.iteration_ids.seq_lens_cpu is None
    advance(c)
    assert patch._take_queued_draft(pending, c.batch, c.adapter)
    assert c.batch.spec_info is pending.verify_input
    assert c.batch.spec_info.iteration_ids.seq_lens_cpu is c.batch.seq_lens_cpu


@pytest.mark.parametrize(("field", "value"), [
    ("req.kv.kv_allocated_len", 127), ("req.kv.kv_committed_len", 119),
    ("worker.speculative_num_steps", 2), ("worker.adaptive_controller", object()),
    ("worker._draft_worker.cuda_graph_runner", None),
    ("worker._draft_worker.megakernel", object()),
    ("worker._draft_worker.draft_runner.model.model._qsa_extend_last", False),
    ("batch.sampling_info.is_all_greedy", False),
    ("batch.sampling_info.penalizer_orchestrator.is_required", True),
    ("batch.multimodal_inputs", [object()]), ("batch.tree_cache.supports_swa", lambda: True),
    ("req.sampling_params.max_new_tokens", 5), ("req.to_finish", "abort"),
    ("req.finished", lambda: True), ("result.next_draft_input", None),
])
def test_no_extra_write_on_unsupported_or_ending_request(chain, field, value):
    parts = field.split(".")
    obj = chain
    for part in parts[:-1]:
        obj = getattr(obj, part)
    setattr(obj, parts[-1], value)
    assert queue(chain) is None


@pytest.mark.parametrize("field", [
    "state.lease", "req.decode_batch_idx", "batch.seq_lens", "batch.req_pool_indices",
    "batch.spec_info", "batch.seq_lens_sum",
])
def test_do_not_consume_stale_tree(chain, field):
    c = chain
    pending = queue(c)
    advance(c)
    owner, name = field.split(".")
    setattr(getattr(c, owner), name, object())
    before = c.batch.spec_info
    assert not patch._take_queued_draft(pending, c.batch, c.adapter)
    assert c.batch.spec_info is before
    assert pending.verify_input.iteration_ids.seq_lens_cpu is None
