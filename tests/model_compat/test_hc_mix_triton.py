"""The reference's addition to test/registered/kernels/ops/gemm/test_hc_mix.py.

Ported from production 897286b12a (the fork's ee8fe158d6 addition, carried
to upstream's ``sglang.kernels.ops.gemm.hc_mix``, #41243) with its assertion
unchanged; the helpers are the file's own. ``fused_hc_mix(..., stable=True)``
reaches the plugin's stable kernel (H03/H06) through the patched pinned
function, so W5's rows are activated for the target model. Needs CUDA (the
persistent kernel's grid barrier cannot run under the Triton interpreter).
"""

import pytest
import torch

from sglang.kernels.ops.gemm.hc_mix import fused_hc_mix
from sglang_qsa_hisparse.kernels.ada_packed_bf16 import pack_bf16_weight
from sglang_qsa_hisparse.kernels.hc_mix import fused_hc_mix_sm89_ordered

HC_COUNT = 4
HIDDEN_SIZE = 2560
LOWRANK = 320


def _make_inputs(num_tokens: int, dtype: torch.dtype, hidden_size: int, lowrank: int):
    torch.manual_seed(0)
    x = torch.randn(num_tokens, HC_COUNT * hidden_size, dtype=dtype, device="cuda")
    w_down = (
        torch.randn(lowrank, HC_COUNT * hidden_size, dtype=dtype, device="cuda") * 0.02
    )
    w_up = (
        torch.randn(HC_COUNT * hidden_size, lowrank, dtype=dtype, device="cuda") * 0.02
    )
    return x, w_down, w_up


@pytest.mark.gpu
@pytest.mark.parametrize("hidden_size,lowrank,splits", [(HIDDEN_SIZE, LOWRANK, 4), (2048, 256, 32)])
def test_stable_fused_hc_mix_is_exact_across_batch_sizes(compat, target, hidden_size, lowrank, splits):
    x, w_down, w_up = _make_inputs(8, torch.bfloat16, hidden_size, lowrank)
    one = fused_hc_mix(x[:1], w_down, w_up, HC_COUNT, hidden_size, stable=True, stable_splits=splits)
    eight = fused_hc_mix(x, w_down, w_up, HC_COUNT, hidden_size, stable=True, stable_splits=splits)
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
