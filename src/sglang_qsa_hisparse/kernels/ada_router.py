"""Single-launch BF16 router for the Qwen4 Ada one-row decode graph."""

import torch
import triton
import triton.language as tl


@triton.jit
def _ada_router(x, weight, logits, counter, out_weight, out_id):
    rows = tl.program_id(0) * 2 + tl.arange(0, 2)
    cols = tl.arange(0, 2048)
    activation = tl.load(x + cols).to(tl.float32)
    values = tl.load(weight + rows[:, None] * 2048 + cols[None, :]).to(tl.float32)
    bf16_logits = tl.sum(values * activation[None, :], axis=1).to(tl.bfloat16)
    tl.store(logits + rows, bf16_logits)

    # Acquire the preceding logit stores through the RMW chain. The last
    # writer selects the experts without a second launch or a spin barrier.
    ticket = tl.atomic_add(counter, 1, sem="acq_rel", scope="gpu")
    if ticket == 127:
        experts = tl.arange(0, 256)
        all_logits = tl.load(logits + experts).to(tl.float32)
        # The pinned softmax router orders equal scores by increasing expert ID.
        logical = tl.where(all_logits == all_logits, all_logits + 0.0, -1.0e30)
        bits = logical.to(tl.bfloat16).to(tl.uint16, bitcast=True).to(tl.uint32)
        sortable = tl.where((bits & 0x8000) != 0, bits ^ 0xFFFF, bits ^ 0x8000)
        keys = (sortable << 8) | (255 - experts).to(tl.uint32)
        selected = (255 - (tl.topk(keys, 8) & 255)).to(tl.int32)
        scores = tl.load(logits + selected).to(tl.float32)
        probability = tl.exp(scores - tl.max(scores, 0))
        weights = probability / tl.sum(probability, 0)
        has_nan = tl.sum((all_logits != all_logits).to(tl.int32), 0) > 0
        weights = tl.where(has_nan, float("nan"), weights)
        lanes = tl.arange(0, 8)
        tl.store(out_weight + lanes, weights)
        tl.store(out_id + lanes, selected)
        tl.atomic_xchg(counter, 0, sem="release", scope="gpu")


def fused_router_b1(x, weight, counter):
    logits = x.new_empty((256,))
    probabilities = x.new_empty((1, 8), dtype=torch.float32)
    indices = x.new_empty((1, 8), dtype=torch.int32)
    _ada_router[(128,)](x, weight, logits, counter, probabilities, indices, num_warps=4)
    return probabilities, indices
