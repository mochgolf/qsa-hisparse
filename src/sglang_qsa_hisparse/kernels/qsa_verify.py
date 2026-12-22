"""Score one linear four-token EAGLE verification window with a shared K tile."""

import math

import torch
import triton
import triton.language as tl


@triton.jit
def _shared_key_scores(Q, K, Pages, Lengths, Output, Scale, N: tl.constexpr):
    start = tl.program_id(0) * 64
    # In a single top-1 chain, earlier rows use prefixes of the last page
    # table. Only the last row necessarily owns a newly allocated C4 page.
    end = tl.load(Lengths + 3)
    if start >= end or end <= 512:
        return
    h = tl.arange(0, 32)
    d = tl.arange(0, 128)
    cols = start + tl.arange(0, 64)
    q = tl.load(Q + h[:, None] * 128 + d[None, :])
    page = tl.load(Pages + 3 * (N // 16) + cols // 16, mask=cols < end, other=0)
    key = tl.load(K + (page * 16 + cols % 16)[:, None] * 128 + d[None, :])
    scores = tl.maximum(tl.dot(key, tl.trans(q)), 0.0)
    # Keep the native head reduction and division order. The stable top-k
    # selector ignores the tail and never reads scores of rows that fit k.
    reduced = tl.sum(tl.reshape(scores, (64, 4, 8)), axis=2) / Scale
    rows = tl.arange(0, 4)
    lengths = tl.load(Lengths + rows)
    tl.store(
        Output + rows[None, :] * N + cols[:, None],
        reduced,
        cols[:, None] < lengths[None, :],
    )


def supports_shared_key_scores(q, cache, pages, lengths, max_len):
    return (
        max_len == 65536
        and q.shape == (4, 8, 128)
        and cache.ndim == 4
        and cache.shape[1:] == (16, 1, 128)
        and pages.shape == (4, max_len // 16)
        and lengths.shape == (4,)
        and q.dtype == cache.dtype == torch.bfloat16
        and pages.dtype == lengths.dtype == torch.int32
        and q.is_cuda
        and all(x.device == q.device and x.is_contiguous() for x in (q, cache, pages, lengths))
    )


def shared_key_scores(q, cache, pages, lengths, max_len):
    out = q.new_empty((4, max_len), dtype=torch.float32)
    _shared_key_scores[(max_len // 64,)](
        q, cache, pages, lengths, out, math.sqrt(128), max_len, num_warps=4
    )
    return out
