"""Stable output and cutoff ties for the Ada QSA prefill selector."""

from pathlib import Path

import torch
import triton
import triton.language as tl

from sglang.kernels.jit.utils import cache_once, is_arch_support_pdl, load_jit, make_cpp_args


@cache_once
def _boundary_module():
    args = make_cpp_args(513, is_arch_support_pdl())
    source = Path(__file__).parent / "csrc" / "fast_topk" / "fast_topk.cuh"
    return load_jit(
        "qsa_prefill_boundary_topk",
        *args,
        cuda_files=[str(source)],
        cuda_wrappers=[("select_boundary", f"FastTopKKernel<{args}>::run")],
    )


@triton.jit
def _score_key(value):
    # Same FP32 ordering as the radix pass.
    bits = value.to(tl.uint32, bitcast=True)
    return tl.where((bits & 0x80000000) != 0, ~bits, bits | 0x80000000)


@triton.jit
def _collect_tied_cutoff(score, output, length, cutoff, remaining_ties):
    offsets = tl.arange(0, 1024)
    written = 0
    begin = 0
    while (written < 512) & (begin < length):
        columns = begin + offsets
        valid = columns < length
        keys = _score_key(tl.load(score + columns, valid, other=0))
        greater = valid & (keys > cutoff)
        equal = valid & (keys == cutoff)
        # Pack the counts of greater and equal scores into one prefix scan.
        # A tile contains at most 1024 entries, so the fields never overlap.
        counts = tl.cumsum(greater.to(tl.int32) + (equal.to(tl.int32) << 16), 0)
        ties = counts >> 16
        rank = (counts & 0xFFFF) + tl.minimum(ties, remaining_ties)
        keep = greater | (equal & (ties <= remaining_ties))
        tl.store(output + written + rank - 1, columns, keep)
        totals = tl.max(counts, 0)
        used_ties = tl.minimum(totals >> 16, remaining_ties)
        written += (totals & 0xFFFF) + used_ties
        remaining_ties -= used_ties
        begin += 1024


@triton.jit
def _finish_selection(scores, lengths, starts, candidates, result, score_row_stride):
    row = tl.program_id(0)
    length = tl.load(lengths + row)
    output = result + row * 512
    if length <= 512:
        columns = tl.arange(0, 512)
        tl.store(output + columns, tl.where(columns < length, columns, -1))
    else:
        start = tl.load(starts + row)
        score = scores + row.to(tl.int64) * score_row_stride + start
        slots = tl.arange(0, 1024)
        selected = tl.load(candidates + row * 513 + slots, slots < 513, other=0)
        selected_keys = _score_key(tl.load(score + selected, slots < 513, other=0))
        cutoff = tl.min(tl.where(slots < 513, selected_keys, 0xFFFFFFFF), 0)
        remaining_ties = tl.sum(((slots < 513) & (selected_keys == cutoff)).to(tl.int32), 0) - 1
        if remaining_ties == 0:
            # The extra candidate scores strictly below the first 512. Their
            # membership is already fixed, so only the order needs changing.
            indices = tl.where((slots < 513) & (selected_keys > cutoff), selected, 0x7FFFFFFF)
            ordered = tl.sort(indices, descending=False)
            tl.store(output + slots, ordered, slots < 512)
        else:
            _collect_tied_cutoff(score, output, length, cutoff, remaining_ties)


def stable_prefill_topk_512(scores, lengths, starts):
    """Select exact relative indices, with smaller-index ties and ordered output."""
    rows = scores.shape[0]
    candidates = scores.new_empty((rows, 513), dtype=torch.int32)
    _boundary_module().select_boundary(scores, starts, candidates, lengths)
    indices = scores.new_empty((rows, 512), dtype=torch.int32)
    _finish_selection[(rows,)](
        scores, lengths, starts, candidates, indices, scores.stride(0), num_warps=4
    )
    return indices
