"""Parallel one-row QSA selection with a device-side radix fallback on Ada."""

from pathlib import Path

import torch
import triton
import triton.language as tl
from sglang.kernels.jit.utils import cache_once, load_jit


@triton.jit
def _sample_cutoff(scores, lengths, starts, cutoff, count):
    length = tl.load(lengths)
    start = tl.load(starts)
    positions = (tl.arange(0, 1024) * length) // 1024
    values = tl.load(scores + start + positions, length > 512, other=-float("inf"))
    ranked = tl.topk(values, 32)
    pivot = tl.sum(tl.gather(ranked, tl.full((1,), 23, tl.int32), 0), 0)
    tl.store(cutoff, pivot)
    tl.store(count, 0)


@triton.jit
def _compact_candidates(scores, lengths, starts, cutoff, count, keys, CAP: tl.constexpr):
    length = tl.load(lengths)
    start = tl.load(starts)
    offsets = tl.program_id(0) * 512 + tl.arange(0, 512)
    valid = (length > 512) & (offsets < length)
    values = tl.load(scores + start + offsets, valid, other=-float("inf"))
    keep = valid & (values >= tl.load(cutoff))
    local = tl.cumsum(keep.to(tl.int32), 0)
    size = tl.sum(keep.to(tl.int32), 0)
    if size > 0:
        begin = tl.atomic_add(count, size, sem="relaxed")
        slots = begin + local - 1
        bits = (values + 0.0).to(tl.uint32, bitcast=True)
        ordered = tl.where((bits & 0x80000000) != 0, ~bits, bits | 0x80000000)
        key = (ordered.to(tl.uint64) << 32) | (0xFFFFFFFF - offsets.to(tl.uint32)).to(tl.uint64)
        tl.store(keys + slots, key, keep & (slots < CAP))
    if tl.sum((valid & (values != values)).to(tl.int32), 0) > 0:
        tl.atomic_add(count, CAP + 1, sem="relaxed")


@triton.jit
def _select_candidates(lengths, count, keys, out, fallback, CAP: tl.constexpr):
    length = tl.load(lengths)
    ranks = tl.arange(0, 512)
    if length <= 512:
        tl.store(out + ranks, tl.where(ranks < length, ranks, -1))
        tl.store(fallback, 0)
    else:
        total = tl.load(count)
        # Every score at or above the cutoff was counted. If they fit and
        # number at least 512, all scores needed for selection are present.
        if (512 <= total) & (total <= CAP):
            positions = tl.arange(0, CAP)
            candidates = tl.load(keys + positions, positions < total, other=0)
            selected = tl.topk(candidates, 512)
            boundary = tl.min(selected, 0)
            runner_up = tl.max(
                tl.where((candidates < boundary) & (positions < total), candidates, 0), 0
            )
            tied = (total > 512) & ((boundary >> 32) == (runner_up >> 32))
            tl.store(fallback, tied.to(tl.int32))
            if not tied:
                ids = (0xFFFFFFFF - (selected & 0xFFFFFFFF).to(tl.uint32)).to(tl.int32)
                tl.store(out + ranks, ids)
        else:
            tl.store(fallback, 1)


@cache_once
def _fallback_module():
    path = Path(__file__).parent / "csrc" / "ada_qsa_topk" / "fallback.cuh"
    return load_jit(
        "qsa_ada_one_row_topk_fallback",
        cuda_files=[str(path)],
        cuda_wrappers=[("select_if_needed", "QsaAdaRadixFallback::run")],
    )


def parallel_topk_512(score, lengths, starts):
    """Return relative ids. Keep the native radix path for uncertain cutoffs."""
    if starts is None:
        starts = torch.zeros_like(lengths)
    cutoff = score.new_empty(())
    count = lengths.new_empty(())
    retry = lengths.new_empty((1,))
    keys = score.new_empty((1024,), dtype=torch.uint64)
    output = lengths.new_empty((1, 512))
    _sample_cutoff[(1,)](score, lengths, starts, cutoff, count, num_warps=8)
    _compact_candidates[(triton.cdiv(score.shape[1], 512),)](
        score, lengths, starts, cutoff, count, keys, 1024, num_warps=4
    )
    _select_candidates[(1,)](lengths, count, keys, output, retry, 1024, num_warps=8)
    _fallback_module().select_if_needed(score, starts, output, lengths, retry)
    return output
