"""Ordered HC regression tests for the Qwen4 TP1 decode geometry."""

import pytest
import torch
from test_hc_mix_triton import _make_inputs

from sglang.kernels.ops.gemm.hc_mix import fused_hc_mix
from sglang_qsa_hisparse.kernels.ada_packed_bf16 import pack_bf16_weight
from sglang_qsa_hisparse.kernels.hc_mix import fused_hc_mix_sm89_ordered


@pytest.mark.gpu
def test_stable_hc_tp1_geometry_is_exact_across_batch_sizes(compat, target):
    x, w_down, w_up = _make_inputs(8, torch.bfloat16, 2048, 256)
    one = fused_hc_mix(x[:1], w_down, w_up, 4, 2048, stable=True, stable_splits=32)
    eight = fused_hc_mix(x, w_down, w_up, 4, 2048, stable=True, stable_splits=32)
    assert torch.equal(one, eight[:1])


@pytest.mark.gpu
def test_ada_ordered_hc_scratch_reuse_matches_disjoint_workspace(compat, target):
    if torch.cuda.get_device_capability() != (8, 9):
        pytest.skip("the ordered decode launcher targets Ada")
    x, w_down, w_up = _make_inputs(8, torch.bfloat16, 2048, 256)
    for rows in (1, 3, 8):
        inputs = x[:rows]
        expected = fused_hc_mix(inputs, w_down, w_up, 4, 2048, stable=True, stable_splits=32)
        actual = fused_hc_mix_sm89_ordered(inputs, w_down, w_up)
        assert torch.equal(actual.view(torch.int16), expected.view(torch.int16))
        if rows == 3:
            tiled_up = fused_hc_mix_sm89_ordered(inputs, w_down, w_up, block_j=16)
            assert torch.equal(tiled_up.view(torch.int16), expected.view(torch.int16))
            packed = fused_hc_mix_sm89_ordered(
                inputs, w_down, w_up, block_j=16, packed_down=pack_bf16_weight(w_down)
            )
            assert torch.equal(packed.view(torch.int16), expected.view(torch.int16))
