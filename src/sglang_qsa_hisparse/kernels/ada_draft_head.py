"""Row-wise INT8 GEMV for the compact MTP proposal head on Ada."""

import torch
import triton
import triton.language as tl


def quantize_draft_head(weights):
    rows = weights.shape[0]
    quantized = torch.empty_like(weights, dtype=torch.int8)
    scales = torch.empty(rows, device=weights.device, dtype=torch.float32)
    for start in range(0, rows, 2048):
        piece = weights[start:start + 2048].float()
        scale = piece.abs().amax(dim=-1)
        scale = torch.where(scale > 0, scale / 127, 1.)
        quantized[start:start + len(piece)].copy_(
            (piece / scale[:, None]).round().clamp(-127, 127).to(torch.int8)
        )
        scales[start:start + len(piece)].copy_(scale)
    return quantized, scales


@triton.jit
def _int8_draft_gemv(
    X, W, S, Y, K: tl.constexpr, N: tl.constexpr, WIDTH: tl.constexpr,
    CHANNELS: tl.constexpr, ROWS: tl.constexpr, BM: tl.constexpr, UNROLL: tl.constexpr,
):
    outputs = tl.program_id(0) * CHANNELS + tl.arange(0, CHANNELS)
    k = tl.arange(0, WIDTH)
    row = tl.arange(0, BM)
    acc = tl.zeros((BM, CHANNELS, WIDTH), tl.float32)
    for step in tl.range(K // WIDTH, loop_unroll_factor=UNROLL):
        depth = step * WIDTH + k
        weights = tl.load(W + outputs[:, None] * K + depth[None, :]).to(tl.float32)
        inputs = tl.load(X + row[:, None] * K + depth[None, :], row[:, None] < ROWS, 0)
        acc = tl.fma(weights[None, :, :], inputs[:, None, :].to(tl.float32), acc)
    scales = tl.load(S + outputs)
    result = tl.sum(acc, axis=2) * scales[None, :]
    tl.store(Y + row[:, None] * N + outputs[None, :], result, row[:, None] < ROWS)


def project_draft_head(x, weight, scales):
    n, k = weight.shape
    m = x.shape[0]
    width, channels = (32, 4) if m == 1 else (64, 8)
    output = x.new_empty((m, n))
    _int8_draft_gemv[(n // channels,)](
        x, weight, scales, output, k, n, width, channels, m,
        triton.next_power_of_2(m), 8, num_warps=4, num_stages=2,
    )
    return output
