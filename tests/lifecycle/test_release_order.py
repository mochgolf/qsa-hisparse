"""Release ordering and physical-slot ownership through W2's hooks.

Every path runs the patched SGLang entry point (B04, B05, M01, M03, M02)
against the real paged allocator, request-row pool, tree cache, QSA slots and
the runtime's release methods. Independent spies append to one ledger, and
each expected order is written out from production's lifecycle contract
(897286b12a): the tree's ``claim_kv_row`` (where ``QSAHostPrefixCache``
refuses a pending restore), capture in the tree's ``checkpoint`` (only when
inserting), runtime release (drain), logical free, row free, mark released,
after_release, free-group end, after_logical_flush, physical slot reuse. The
logical free is the tree cache's ``free_kv_row``, followed by ``on_release``,
where ``QSAHostPrefixCache`` drops a finished request's pending host-prefix
match.

v0.5.22 serves ``--disable-radix-cache`` with a disabled ``UnifiedRadixCache``
(``ChunkCache`` is gone, #43201): QSA leases without host prefixes run on it,
and M05's ``QSAHostPrefixCache`` is a subclass of it. On a hybrid pool that
cache owns the request's mamba slot: it frees it in ``checkpoint`` (finished
request) or in ``on_release`` (not checkpointed), exactly once, where
production's M03 freed it after ``on_release``.
"""

from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from lifecycle.pool_fixtures import allocate_rows, tree_slots

from sglang.srt.managers.schedule_batch import ReqKvInfo
from sglang.srt.managers.scheduler_components.batch_result_processor import (
    SchedulerBatchResultProcessor,
)
from sglang.srt.managers.utils import GenerationBatchResult
from sglang.srt.mem_cache import allocation, common
from sglang.srt.mem_cache.allocator.mamba import MambaSlotAllocator
from sglang.srt.mem_cache.allocator.paged import PagedTokenToKVPoolAllocator
from sglang.srt.mem_cache.base_prefix_cache import CacheRequestHandle, MatchPrefixParams
from sglang.srt.mem_cache.cache_init_params import CacheInitParams
from sglang.srt.mem_cache.kv.state_storage import StateStorage
from sglang.srt.mem_cache.memory_pool import HybridReqToTokenPool, ReqToTokenPool
from sglang.srt.mem_cache.radix_cache import RadixKey
from sglang.srt.mem_cache.unified_cache.components import ComponentType
from sglang.srt.mem_cache.unified_radix_cache import UnifiedRadixCache
from sglang_qsa_hisparse.hisparse.prefix_cache import QSAHostPrefixCache
from sglang_qsa_hisparse.hisparse.runtime import QSAHiSparseRuntime
from sglang_qsa_hisparse.hisparse.slots import QSAHiSparseSlots

pytestmark = pytest.mark.usefixtures("w2_patches", "published_context")

PAGE = 4
TOKENS = 8

# Every lease release continues so after the logical free (deferred in a group).
RELEASE_TAIL = [
    "req_to_token_pool.free",
    "mark_kv_released",
    "runtime.after_release",
]
DEFERRED_FLUSH = [
    "free_group_end",
    "logical_pages_freed",
    "runtime.after_logical_flush",
    "runtime.after_release",
    "physical_slot_released",
]


class Event:
    """CPU stand-in for torch.cuda.Event: recorded work is complete."""

    def record(self, stream=None):
        pass

    def synchronize(self):
        pass

    def query(self):
        return True


class LedgerKv(ReqKvInfo):
    __slots__ = ("ledger",)

    def mark_kv_released(self):
        self.ledger.append("mark_kv_released")
        ReqKvInfo.mark_kv_released(self)


def spy(ledger, label, fn):
    def recorded(*args, **kwargs):
        ledger.append(label)
        return fn(*args, **kwargs)

    return recorded


def hybrid_pool(rows):
    """A real HybridReqToTokenPool row/mamba-slot allocator without state tensors."""
    pool = HybridReqToTokenPool.__new__(HybridReqToTokenPool)
    ReqToTokenPool.__init__(pool, rows, 64, "cpu", False)
    pool.state = StateStorage.empty("mamba")
    pool.enable_mamba_extra_buffer = False
    pool.req_index_to_mamba_index_mapping = torch.zeros(rows + 1, dtype=torch.int32)
    pool.mamba_allocator = MambaSlotAllocator(rows, "cpu")
    pool.mamba_pool = SimpleNamespace(
        replayssm_write_pos=None, replayssm_spec_write_pos=None
    )
    return pool


class World:
    def __init__(self, cache_type=UnifiedRadixCache, rows=1, hybrid=False):
        self.ledger = ledger = []
        kvcache = SimpleNamespace()
        allocator = PagedTokenToKVPoolAllocator(64, PAGE, torch.uint8, "cpu", kvcache, False)
        pool = (
            hybrid_pool(rows)
            if hybrid
            else ReqToTokenPool(
                size=rows, max_context_len=64, device="cpu", enable_memory_saver=False
            )
        )
        allocator.state = pool.state if hybrid else None
        rt = QSAHiSparseRuntime.__new__(QSAHiSparseRuntime)
        rt.slots = QSAHiSparseSlots(staging_tokens=64, page_size=PAGE, max_requests=1)
        rt.req_pool, rt.device, rt.producer_stream = pool, "cpu", object()
        rt.runner = SimpleNamespace(token_to_kv_pool_allocator=allocator)
        rt.requests, rt.pending_releases, rt.batch_requests = {}, [], []
        rt.record = lambda event, lease=None, **extra: None
        rt.prefix_namespace = ("fixture",)
        rt.prefix_cache = SimpleNamespace(epoch=0, reused_tokens=0)
        kvcache.qsa_hisparse = rt
        components = (ComponentType.FULL,) + ((ComponentType.MAMBA,) if hybrid else ())
        params = CacheInitParams(
            disable=True,
            req_to_token_pool=pool,
            token_to_kv_pool_allocator=allocator,
            page_size=PAGE,
            tree_slots=tree_slots(*components),
        )
        cache = cache_type(params)
        cache.claim_kv_row = spy(ledger, "claim_kv_row", cache.claim_kv_row)
        cache.checkpoint = spy(ledger, "checkpoint", cache.checkpoint)
        cache.free_kv_row = spy(ledger, "free_kv_row", cache.free_kv_row)
        cache.on_release = spy(ledger, "on_release", cache.on_release)
        pool.alloc = spy(ledger, "req_to_token_pool.alloc", pool.alloc)
        pool.free = spy(ledger, "req_to_token_pool.free", pool.free)
        if hybrid:
            pool.state.release = spy(ledger, "state.release", pool.state.release)
        allocator._release_page_ids = spy(
            ledger, "logical_pages_freed", allocator._release_page_ids
        )
        allocator.free_group_end = spy(ledger, "free_group_end", allocator.free_group_end)
        rt.release = spy(ledger, "runtime.release", rt.release)
        rt.after_release = spy(ledger, "runtime.after_release", rt.after_release)
        rt.after_logical_flush = spy(
            ledger, "runtime.after_logical_flush", rt.after_logical_flush
        )
        rt.slots.commit_release = spy(
            ledger, "physical_slot_released", rt.slots.commit_release
        )
        self.allocator, self.pool, self.runtime, self.cache = allocator, pool, rt, cache

    def req(self, rid="req"):
        kv = LedgerKv()
        kv.ledger = self.ledger
        return SimpleNamespace(
            rid=rid,
            kv=kv,
            cache_request_handle=CacheRequestHandle(rid, 1),
            full_untruncated_fill_ids=list(range(TOKENS + PAGE)),
            prefix_len=0,
            owned_kv_len=lambda: kv.kv_committed_len,
            skip_radix_cache_insert=False,
            last_node=None,
            lock=None,
            session=None,
            multimodal_inputs=None,
            return_routed_experts=False,
            finished=lambda: True,
            refresh_fill_ids=lambda: None,
            finished_reason=None,
            time_stats=Mock(),
        )

    def leased_req(self, *, decoding=True):
        """A request holding a row, TOKENS logical tokens and a physical lease."""
        req = self.req()
        allocate_rows(self.pool, [req])
        row = req.kv.req_pool_idx
        self.pool.req_to_token[row, :TOKENS] = self.allocator.alloc(TOKENS).int()
        req.kv.kv_committed_len = req.kv.kv_allocated_len = TOKENS
        self.lease = self.acquire(row, req.rid)
        if decoding:
            self.runtime.slots.begin_handoff(self.lease)
            self.runtime.slots.finish_handoff(self.lease, Event())
            self.runtime.slots.admit_decode(self.lease)
        self.ledger.clear()
        return req

    def acquire(self, row, rid):
        rt = self.runtime
        lease = rt.slots.acquire(row, int(self.pool.req_generation[row]), rid)
        rt.requests[row] = SimpleNamespace(
            lease=lease, states=[], handoff_event=None, draft_tail_done=None, host=None,
        )
        return lease

    def processor(self):
        ledger = self.ledger
        return SchedulerBatchResultProcessor(
            is_generation=True,
            disaggregation_mode=None,
            enable_overlap=False,
            enable_overlap_mlx=False,
            model_config=SimpleNamespace(think_end_ids=None),
            token_to_kv_pool_allocator=self.allocator,
            tree_cache=self.cache,
            hisparse_coordinator=SimpleNamespace(
                request_finished=lambda req: ledger.append("request_finished")
            ),
            req_to_token_pool=self.pool,
            kv_weight_version_tracker=None,
            decode_offload_manager=None,
            metrics_collector=None,
            metrics_reporter=Mock(),
            draft_worker=None,
            model_worker=SimpleNamespace(
                prepare_for_kv_cache_release=lambda req: ledger.append(
                    "prepare_for_kv_cache_release"
                )
            ),
            logprob_result_processor=None,
            output_streamer=Mock(),
            beam_coordinator=Mock(),
            abort_request=lambda *args, **kwargs: None,
        )

    def slot_reusable(self):
        return self.lease.slot in self.runtime.slots.free_slots

    def events(self):
        # A logical free can release several page runs back to back.
        return [e for i, e in enumerate(self.ledger) if i == 0 or e != self.ledger[i - 1]]


@pytest.fixture(autouse=True)
def cpu_events(monkeypatch):
    monkeypatch.setattr(torch.cuda, "Event", Event)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda device=None: Event())


def test_finish_releases_the_lease_after_the_free_group_flush():
    world = World()
    req = world.leased_req()
    batch = SimpleNamespace(mamba_track_mask_cpu=None)
    tail = Event()
    tail.synchronize = lambda: world.ledger.append("draft_tail_done")
    world.runtime.requests[req.kv.req_pool_idx].draft_tail_done = tail

    world.allocator.free_group_begin()  # As process_batch_result_decode does.
    world.processor()._handle_finish_state_updated_req(
        req, batch, GenerationBatchResult(), 0, None
    )
    assert not world.slot_reusable()
    world.allocator.free_group_end()

    assert world.events() == [
        "request_finished",
        "prepare_for_kv_cache_release",
        "claim_kv_row",
        "checkpoint",
        "runtime.release",
        "draft_tail_done",
        "free_kv_row",
        "on_release",
        *RELEASE_TAIL,
        *DEFERRED_FLUSH,
    ]
    assert world.slot_reusable()


def test_sampling_mask_abort_skips_capture_and_defers_the_slot():
    world = World()
    req = world.leased_req()

    world.allocator.free_group_begin()
    world.processor()._handle_sampling_mask_abort(req)
    world.allocator.free_group_end()

    assert world.events() == [
        "request_finished",
        "prepare_for_kv_cache_release",
        "claim_kv_row",
        "runtime.release",
        "free_kv_row",
        "on_release",
        *RELEASE_TAIL,
        *DEFERRED_FLUSH,
    ]


def test_chunked_abort_outside_a_free_group_frees_pages_before_the_slot():
    # process_pending_chunked_abort releases a prefill-phase lease directly.
    world = World()
    req = world.leased_req(decoding=False)

    common.release_kv_cache(req, world.cache, checkpoint=False)

    assert world.events() == [
        "claim_kv_row",
        "runtime.release",
        "free_kv_row",
        "logical_pages_freed",
        "on_release",
        *RELEASE_TAIL,
        "physical_slot_released",
    ]


@pytest.mark.parametrize("checkpoint", [True, False])
def test_host_prefix_release_frees_the_mamba_slot_exactly_once(checkpoint):
    world = World(QSAHostPrefixCache, hybrid=True)
    captures = []
    world.cache._capture = lambda req: captures.append(
        (world.ledger[-1], req.kv.holds_mamba)
    )
    req = world.leased_req()
    mamba_free = world.pool.mamba_allocator.available_size()

    world.allocator.free_group_begin()
    common.release_kv_cache(req, world.cache, checkpoint=checkpoint)
    world.allocator.free_group_end()

    if checkpoint:
        # Capture observes the live lease and mamba slot; the disabled
        # checkpoint then hands the finished request's slot back.
        assert captures == [("checkpoint", True)]
        expected = ["claim_kv_row", "checkpoint", "state.release", "runtime.release"]
        expected += ["free_kv_row", "on_release"]
    else:
        assert captures == []
        expected = ["claim_kv_row", "runtime.release", "free_kv_row", "on_release"]
        expected += ["state.release"]
    assert world.events() == [*expected, *RELEASE_TAIL, *DEFERRED_FLUSH]
    assert world.ledger.count("state.release") == 1
    assert world.pool.mamba_allocator.available_size() == mamba_free + 1
    assert not req.kv.holds_mamba and world.slot_reusable()


def test_failed_restore_rolls_back_before_the_error_propagates():
    world = World(QSAHostPrefixCache)
    cache, rt, ledger = world.cache, world.runtime, world.ledger
    req = world.req("restore")
    snapshot = SimpleNamespace(
        length=TOKENS,
        signature=("restore", TOKENS),
        namespace=(rt.prefix_namespace, 0, None, None, None),
    )
    reader = SimpleNamespace(snapshot=snapshot, entry_id=1, close=Mock())
    rt.prefix_cache.acquire = lambda namespace, tokens, count, identity=None: reader
    for name in (
        "prepare_prefix_for_extend",
        "prefix_device_indices",
        "maybe_hand_to_session",
        "rollback_prefix_for_extend",
    ):
        setattr(cache, name, spy(ledger, name, getattr(cache, name)))

    def failing_restore(req, snapshot):
        ledger.append("runtime.restore_prefix")
        world.lease = world.acquire(req.kv.req_pool_idx, req.rid)
        raise RuntimeError("restore copy failed")

    rt.restore_prefix = failing_restore
    key = RadixKey(req.full_untruncated_fill_ids, limit=len(req.full_untruncated_fill_ids) - 1)
    result = cache.match_prefix(MatchPrefixParams(key, req=req))
    assert (result.device_prefix_len, result.host_hit_length) == (0, TOKENS)
    # Admission accepted the host hit: init_load_back's length became prefix_len.
    assert cache.init_load_back(SimpleNamespace(req=req))[0] == TOKENS
    req.prefix_len = TOKENS
    seq_len = len(req.full_untruncated_fill_ids)
    batch = SimpleNamespace(
        tree_cache=cache,
        req_to_token_pool=world.pool,
        token_to_kv_pool_allocator=world.allocator,
        hisparse_coordinator=None,
        reqs=[req],
        device="cpu",
        prefix_lens=[TOKENS],
        extend_lens=[seq_len - TOKENS],
        extend_num_tokens=seq_len - TOKENS,
        seq_lens=torch.tensor([seq_len]),
        seq_lens_cpu=torch.tensor([seq_len]),
        maybe_evict_swa=lambda: None,
        is_dllm=lambda: False,
    )
    free_tokens = world.allocator.available_size()

    with pytest.raises(RuntimeError, match="restore copy failed"):
        allocation.alloc_for_extend(batch)

    assert world.events() == [
        "prepare_prefix_for_extend",
        "prefix_device_indices",
        "req_to_token_pool.alloc",
        "maybe_hand_to_session",
        "runtime.restore_prefix",
        "rollback_prefix_for_extend",
        "runtime.release",
        "logical_pages_freed",
        *RELEASE_TAIL,
        "physical_slot_released",
    ]
    assert world.allocator.available_size() == free_tokens
    reader.close.assert_called_once_with()


def test_physical_slot_is_never_reusable_before_the_logical_flush():
    world = World(rows=2)
    req = world.leased_req()
    allocate_rows(world.pool, [fresh := world.req("fresh")])  # Another row, no lease yet.
    rt = world.runtime

    free_tokens = world.allocator.available_size()
    world.allocator.free_group_begin()
    common.release_kv_cache(req, world.cache, checkpoint=True)
    # Released and drained, but its logical pages are still held by the open group.
    assert world.allocator.available_size() == free_tokens
    assert not world.slot_reusable()
    with pytest.raises(RuntimeError, match="capacity exhausted"):
        world.acquire(fresh.kv.req_pool_idx, fresh.rid)
    assert rt.pending_releases == [world.lease]

    world.allocator.free_group_end()
    assert world.allocator.available_size() == free_tokens + TOKENS
    assert world.events()[-len(DEFERRED_FLUSH) :] == DEFERRED_FLUSH
    assert world.slot_reusable() and not rt.pending_releases
    world.acquire(fresh.kv.req_pool_idx, fresh.rid)


def test_single_request_runtime_releases_its_pending_lease_after_the_flush():
    world = World()
    ledger = world.ledger
    adapter = SimpleNamespace(
        pending_release="lease",
        after_release=lambda lease: ledger.append(("after_release", lease)),
    )
    world.allocator.get_kvcache().qsa_hisparse = adapter
    world.allocator.free_group_begin()
    world.allocator.free(world.allocator.alloc(TOKENS))
    world.allocator.free_group_end()

    assert world.events() == ["free_group_end", "logical_pages_freed", ("after_release", "lease")]


@pytest.mark.parametrize("target", [True, False])
def test_flush_keeps_row_generations_monotonic(target_model, target):
    # M04 is dropped at v0.5.22: upstream's clear keeps req_generation
    # (#43439) for every model, which is what M04 did for the target model.
    world = World()
    target_model(target)
    req = world.leased_req()
    common.release_kv_cache(req, world.cache, checkpoint=True)
    released = world.lease

    world.pool.clear()  # Scheduler.flush_cache, after the release committed.
    allocate_rows(world.pool, [fresh := world.req("fresh")])
    row = fresh.kv.req_pool_idx

    assert int(world.pool.req_generation[row]) == released.generation + 1
    world.acquire(row, fresh.rid)
    with pytest.raises(RuntimeError, match="stale QSA lease callback"):
        world.runtime.slots.require(released)
