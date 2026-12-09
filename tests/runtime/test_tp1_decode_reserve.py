from types import SimpleNamespace

import pytest

from sglang_qsa_hisparse.patches.hisparse import early_verify_output as patch


@pytest.mark.parametrize(("committed", "expected_fallback"), [(120, False), (123, True)])
def test_only_skips_device_reserve_when_the_page_is_already_allocated(
    monkeypatch, committed, expected_fallback,
):
    monkeypatch.setenv("SGLANG_QSA_TP1_EARLY_VERIFY_OUTPUT", "1")
    monkeypatch.setattr(patch, "get_alloc_reserve_per_decode", lambda: 6)
    allocations = []
    req = SimpleNamespace(
        decode_batch_idx=7,
        kv=SimpleNamespace(
            kv_allocated_len=128, kv_committed_len=committed,
            allocate_spec_decode=allocations.append,
        ),
    )
    batch = SimpleNamespace(
        reqs=[req], seq_lens_cpu=[committed],
        hisparse_coordinator=SimpleNamespace(
            uses_qsa_hisparse_leases=True,
            adapter=SimpleNamespace(finish_verify_at_scheduler=True, verify_width=3),
        ),
        tree_cache=SimpleNamespace(supports_swa=lambda: False),
        sampling_info=SimpleNamespace(penalizer_orchestrator=SimpleNamespace(is_required=False)),
        token_to_kv_pool_allocator=SimpleNamespace(page_size=64),
    )
    assert patch._reuse_reserved_draft_pages(lambda _batch: True, batch) is (
        True if expected_fallback else None
    )
    assert (req.decode_batch_idx, allocations) == (
        (7, []) if expected_fallback else (8, [128])
    )
