"""Check that a live snapshot cannot cross a lease or an unsupported forward."""

from unittest.mock import Mock

import pytest
import torch

from sglang_qsa_hisparse.hisparse.gdn_handoff import GDNHandoff


@pytest.fixture
def handoff():
    return GDNHandoff("cpu")


def test_only_the_same_request_can_skip_the_state_copy(handoff):
    scatter, lease = Mock(), object()
    dst, src = object(), object()
    for step in range(4):
        handoff.defer(lease, scatter, dst, src, torch.tensor([3]), torch.tensor([step]))
        assert handoff.prepare(lease)
        assert handoff.step.tolist() == [step]
        assert handoff.pending is None
    assert not handoff.prepare(lease)
    assert handoff.step.tolist() == [-1]
    scatter.assert_not_called()


@pytest.mark.parametrize("fallback", ["other", "unarmed", "flush"])
def test_fallback_writes_once_with_original_indices(handoff, fallback):
    scatter, lease = Mock(), object()
    dst, src = object(), object()
    indices, steps = torch.tensor([5]), torch.tensor([3])
    handoff.defer(lease, scatter, dst, src, indices, steps)
    indices.zero_()
    steps.zero_()
    if fallback == "flush":
        handoff.flush()
    else:
        assert not handoff.prepare(None if fallback == "unarmed" else object())
    handoff.flush()
    scatter.assert_called_once_with(dst, src, torch.tensor([5]), torch.tensor([3]), None)
    assert handoff.pending is None


def test_cannot_overwrite_a_deferred_commit(handoff):
    args = (object(), Mock(), object(), object(), torch.tensor([2]), torch.tensor([0]))
    handoff.defer(*args)
    with pytest.raises(RuntimeError, match="owns the scratch"):
        handoff.defer(*args)
    handoff.flush()
    args[1].assert_called_once()


def test_require_every_layer_and_the_actual_fp32_storage(handoff):
    dst = torch.empty(2, 2, 32, 128, 128)
    src = torch.empty(2, 1, 4, 32, 128, 128)
    for d, s in zip(dst, src):
        assert not handoff.covers(dst, src)
        handoff.layers.add((d.data_ptr(), s.data_ptr()))
    assert handoff.covers(dst, src)
    assert handoff.covers(dst, src)
    assert not handoff.covers(dst[:1], src[:1])
    assert not handoff.covers(torch.empty_like(dst), src)
    assert not handoff.covers(dst, torch.empty_like(src))
    assert not handoff.covers(dst, src[:, :, :3])
    assert not handoff.covers(dst[..., :1], src)
    assert not handoff.covers(dst, src.transpose(-2, -1))


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_snapshot_read_before_overwrite_matches_native_scatter():
    from sglang_qsa_hisparse.hisparse.gdn_handoff import capturing
    from sglang_qsa_hisparse.kernels.ada_gdn_verify import packed_gdn_verify

    if torch.cuda.get_device_capability() != (8, 9):
        pytest.skip("requires Ada")
    rng = torch.Generator(device="cuda").manual_seed(83)

    def rand(*shape, dtype=torch.bfloat16):
        return torch.randn(shape, device="cuda", dtype=dtype, generator=rng)

    args = (
        rand(32, dtype=torch.float32), rand(32),
        rand(1, 4, 16, 128), rand(1, 4, 16, 128), rand(1, 4, 32, 128),
        rand(4, 32), rand(4, 32),
    )
    idx = torch.tensor([1], device="cuda", dtype=torch.int32)
    scratch_idx = torch.zeros_like(idx)

    def run(state, snapshots):
        return packed_gdn_verify(
            *args, ssm_states=state, cache_indices=idx,
            intermediate_states_buffer=snapshots, intermediate_state_indices=scratch_idx,
        )

    cursor = GDNHandoff("cuda")
    for step in (-1, 0, 1, 2, 3):
        state = rand(2, 32, 128, 128, dtype=torch.float32)
        snapshots = rand(2, 4, 32, 128, 128, dtype=torch.float32)
        copied, expected = state.clone(), snapshots.clone()
        if step >= 0:
            copied[1].copy_(expected[0, step])
        reference = run(copied, expected)
        cursor.step.fill_(step)
        token = capturing.set(cursor)
        try:
            actual = run(state, snapshots)
        finally:
            capturing.reset(token)
        assert torch.equal(actual.view(torch.uint8), reference.view(torch.uint8))
        assert torch.equal(snapshots.view(torch.uint8), expected.view(torch.uint8))
