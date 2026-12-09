"""Stable HC mix from the fork and a single-row Ada inference path.

Verbatim from fork ``python/sglang/srt/layers/hc_mix_triton.py`` at ee8fe158d6
(upstream moved the module unchanged to ``sglang.kernels.ops.gemm.hc_mix``,
#41243): ``_hc_mix_stable_persistent_kernel`` (H03), ``fused_hc_mix_supported``
(H05, called with ``stable=True`` by H08's copy) and ``fused_hc_mix`` (the body
H06 runs for ``stable=True``). The unchanged pinned helpers they use are
imported from the pinned module.
"""

from __future__ import annotations

from functools import cache

import torch
import triton
import triton.language as tl

from sglang.kernels.ops.gemm.hc_mix import (
    _FUSED_MIX_MAX_ROWS,
    _deterministic_inference,
    _get_counters,
    _grid_barrier,
    _hc_mix_persistent_kernel,
)


@triton.jit
def _packed_hc_up_mix(
    base_ptr,
    deltas_ptr,
    min_exp_ptr,
    fallback_index_ptr,
    fallback_values_ptr,
    t_ptr,
    x_ptr,
    out_ptr,
    HC_C: tl.constexpr,
    HS_C: tl.constexpr,
    K_C: tl.constexpr,
    TILE_K_C: tl.constexpr,
    INV_HC: tl.constexpr,
    FALLBACK_SENTINEL: tl.constexpr,
    BLOCK_J: tl.constexpr,
):
    """Decode four packed HC up rows and fuse sigmoid and four-way mix."""
    j = tl.program_id(0) * BLOCK_J + tl.arange(0, BLOCK_J)
    h = tl.arange(0, HC_C)
    lanes = tl.arange(0, TILE_K_C)
    row_valid = j < HS_C
    rows = h[:, None] * HS_C + j[None, :]
    accumulator = tl.zeros((HC_C, BLOCK_J), dtype=tl.float32)

    for k_tile in range(0, K_C // TILE_K_C):
        tile_ids = rows * (K_C // TILE_K_C) + k_tile
        base = tl.load(
            base_ptr + tile_ids[:, :, None] * TILE_K_C + lanes[None, None, :],
            mask=row_valid[None, :, None],
            other=0,
        ).to(tl.int32)
        packed_delta = tl.load(
            deltas_ptr
            + tile_ids[:, :, None] * (TILE_K_C // 2)
            + (lanes[None, None, :] // 2),
            mask=row_valid[None, :, None],
            other=0,
        ).to(tl.int32)
        exponent_delta = tl.where(
            (lanes % 2)[None, None, :] == 0,
            packed_delta & 15,
            packed_delta >> 4,
        )
        min_exp = tl.load(
            min_exp_ptr + tile_ids,
            mask=row_valid[None, :],
            other=0,
        ).to(tl.int32)
        exponent = min_exp[:, :, None] + exponent_delta
        bits = ((base & 128) << 8) | (exponent << 7) | (base & 127)
        decoded = bits.to(tl.uint16).to(tl.bfloat16, bitcast=True)

        fallback_index = tl.load(
            fallback_index_ptr + tile_ids,
            mask=row_valid[None, :],
            other=FALLBACK_SENTINEL,
        ).to(tl.int32)
        use_fallback = fallback_index != FALLBACK_SENTINEL
        safe_index = tl.where(use_fallback, fallback_index, 0)
        fallback = tl.load(
            fallback_values_ptr
            + safe_index[:, :, None] * TILE_K_C
            + lanes[None, None, :],
            mask=row_valid[None, :, None] & use_fallback[:, :, None],
            other=0,
        )
        values = tl.where(use_fallback[:, :, None], fallback, decoded)
        activation = tl.load(t_ptr + k_tile * TILE_K_C + lanes).to(tl.float32)
        accumulator += tl.sum(
            values.to(tl.float32) * activation[None, None, :], axis=2
        )

    gate = tl.sigmoid(accumulator)
    hyper_input = tl.load(x_ptr + rows, mask=row_valid[None, :], other=0).to(
        tl.float32
    )
    mixed = tl.sum(gate * hyper_input, axis=0) * INV_HC
    tl.store(out_ptr + j, mixed.to(tl.bfloat16), mask=row_valid)


def fused_packed_hc_mix_sm89_b1(x, w_down, w_up):
    intermediate = w_down.linear(x, configuration="1x4", block_k=8192, hc_silu=True)
    output = x.new_empty((1, 2048))
    _packed_hc_up_mix[(128,)](
        w_up.base, w_up.deltas, w_up.tile_min_exponent, w_up.fallback_lookup,
        w_up.fallback_values, intermediate, x, output, 4, 2048, 256, 128, 0.25,
        w_up.fallback_sentinel, 16, num_warps=4,
    )
    return output


@triton.jit
def _hc_mix_b1_down(x, w_down, t, K: tl.constexpr, BLOCK_K: tl.constexpr):
    rank = tl.program_id(0)
    offs_k = tl.arange(0, BLOCK_K)
    acc = tl.full((), 0.0, tl.float32)
    for start in range(0, K, BLOCK_K):
        k = start + offs_k
        x_values = tl.load(x + k).to(tl.float32)
        weight = tl.load(w_down + rank * K + k).to(tl.float32)
        acc += tl.sum(x_values * weight, axis=0)
    scaled = acc * 0.25
    tl.store(t + rank, scaled * tl.sigmoid(scaled))


@triton.jit
def _hc_mix_b1_up(
    x, w_up, t, out, HS: tl.constexpr, LOWRANK: tl.constexpr, BLOCK_J: tl.constexpr
):
    j = tl.program_id(0) * BLOCK_J + tl.arange(0, BLOCK_J)
    h = tl.arange(0, 4)
    r = tl.arange(0, LOWRANK)
    t_values = tl.load(t + r).to(tl.float32)
    x_offset = h[:, None] * HS + j[None, :]
    w_offset = x_offset[:, :, None] * LOWRANK + r[None, None, :]
    weight = tl.load(w_up + w_offset).to(tl.float32)
    gate = tl.sigmoid(tl.sum(weight * t_values[None, None, :], axis=2))
    x_values = tl.load(x + x_offset).to(tl.float32)
    tl.store(out + j, tl.sum(gate * x_values, axis=0) * 0.25)


def fused_hc_mix_sm89_b1(x, w_down, w_up):
    """Mix one Qwen4 row using FP32 reductions and BF16 intermediate rounding."""
    _, k = x.shape
    lowrank = w_down.shape[0]
    hidden_size = k // 4
    t = x.new_empty((lowrank,))
    out = x.new_empty((1, hidden_size))
    _hc_mix_b1_down[(lowrank,)](x, w_down, t, k, 1024, num_warps=4)
    _hc_mix_b1_up[(hidden_size // 16,)](
        x, w_up, t, out, hidden_size, lowrank, 16, num_warps=4
    )
    return out


@triton.jit
def _hc_combine_norm_b1(
    block, residual, normed, inject_weight, norm_weight, combined, normalized,
    EPS: tl.constexpr,
):
    branch = tl.program_id(0)
    features = tl.arange(0, 8192)
    normed_values = tl.load(normed + features).to(tl.float32)
    injection = tl.load(inject_weight + branch * 8192 + features).to(tl.float32)
    gate = 2.0 * tl.sigmoid(tl.sum(normed_values * injection, axis=0) * 0.25)

    hidden = tl.arange(0, 2048)
    offsets = branch * 2048 + hidden
    block_values = tl.load(block + hidden).to(tl.float32)
    residual_values = tl.load(residual + offsets).to(tl.float32)
    combined_values = tl.fma(gate, block_values, residual_values).to(tl.bfloat16)
    tl.store(combined + offsets, combined_values)

    # Match the separately stored BF16 residual seen by the native RMSNorm.
    values = combined_values.to(tl.float32)
    variance = tl.sum(values * values, axis=0) / 2048
    weight = tl.load(norm_weight + offsets).to(tl.float32)
    tl.store(normalized + offsets, values * tl.rsqrt(variance + EPS) * (1.0 + weight))


def hc_combine_and_normalize_sm89_b1(block, residual, normed, injection, weight, eps):
    combined = torch.empty_like(residual)
    normalized = torch.empty_like(residual)
    _hc_combine_norm_b1[(4,)](
        block, residual, normed, injection, weight, combined, normalized, eps, num_warps=8
    )
    return combined, normalized


@triton.jit
def _hc_mix_ordered_down_packed(
    x_ptr, base_ptr, delta_ptr, minimum_ptr, lookup_ptr, fallback_ptr, partial_ptr,
    pid, offs_m, mask_m, ROWS: tl.constexpr, BLOCK_K: tl.constexpr, SPLITS: tl.constexpr,
):
    # One K split and 64 outputs per CTA on the 128-SM Ada grid.
    lowrank: tl.constexpr = 256
    width: tl.constexpr = SPLITS * BLOCK_K
    block_n: tl.constexpr = 64
    n_blocks: tl.constexpr = lowrank // block_n
    n = (pid % n_blocks) * block_n + tl.arange(0, block_n)
    split = pid // n_blocks
    k = split * BLOCK_K + tl.arange(0, BLOCK_K)
    x = tl.load(
        x_ptr + offs_m[:, None] * width + k[None, :],
        mask=mask_m[:, None],
        other=0.0,
    )

    tile = n[:, None] * (width // 128) + k[None, :] // 128
    lane = k[None, :] % 128
    # Read the byte arrays as 16-bit words to retain the dense BF16 MMA
    # operand layout. Byte loads otherwise select a different K grouping.
    base = tl.load(base_ptr + tile * 64 + lane // 2).to(tl.int32)
    mantissa_sign = (base >> (8 * (lane % 2))) & 255
    packed_delta = tl.load(delta_ptr + tile * 32 + lane // 4).to(tl.int32)
    delta = (packed_delta >> (4 * (lane % 4))) & 15
    minima = tl.load(minimum_ptr + tile // 2).to(tl.int32)
    exponent = ((minima >> (8 * (tile % 2))) & 255) + delta
    bits = ((mantissa_sign & 128) << 8) | (exponent << 7) | (mantissa_sign & 127)
    decoded = bits.to(tl.uint16).to(tl.bfloat16, bitcast=True)
    index = tl.load(lookup_ptr + tile).to(tl.int32)
    use_fallback = index != 65535
    fallback = tl.load(fallback_ptr + index * 128 + lane, mask=use_fallback, other=0)
    weight = tl.where(use_fallback, fallback, decoded)
    partial = tl.dot(x, tl.trans(weight), tl.zeros((ROWS, block_n), tl.float32))
    tl.store(
        partial_ptr + split * (ROWS * lowrank) + offs_m[:, None] * lowrank + n[None, :],
        partial,
    )


@triton.jit
def _hc_mix_stable_persistent_kernel(
    x_ptr,
    w_down_ptr,
    w_up_ptr,
    t_raw_ptr,
    partial_ptr,
    out_ptr,
    counters_ptr,
    K,
    LOWRANK,
    HS,
    num_rows,
    num_ctas,
    inv_hc,
    ROWS: tl.constexpr,
    HC: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    BLOCK_J: tl.constexpr,
    BLOCK_R: tl.constexpr,
    SPLITS: tl.constexpr,
    packed_delta_ptr=None,
    packed_minimum_ptr=None,
    packed_lookup_ptr=None,
    packed_fallback_ptr=None,
    PACKED_DOWN: tl.constexpr = False,
):
    pid = tl.program_id(0)
    offs_m = tl.arange(0, ROWS)
    mask_m = offs_m < num_rows

    offs_k = tl.arange(0, BLOCK_K)
    offs_n = tl.arange(0, BLOCK_N)
    n_blocks = tl.cdiv(LOWRANK, BLOCK_N)
    k_chunks = tl.cdiv(K, BLOCK_K)
    # Each split owns disjoint scratch; one later CTA reduces splits in a
    # fixed order. This preserves the one-launch persistent schedule while
    # removing the floating-point atomic order from short extend batches.
    if PACKED_DOWN:
        _hc_mix_ordered_down_packed(
            x_ptr, w_down_ptr, packed_delta_ptr, packed_minimum_ptr, packed_lookup_ptr,
            packed_fallback_ptr, partial_ptr, pid, offs_m, mask_m, ROWS, BLOCK_K, SPLITS,
        )
    else:
        for tile in range(pid, n_blocks * SPLITS, num_ctas):
            nb = tile % n_blocks
            split_id = tile // n_blocks
            n = nb * BLOCK_N + offs_n
            mask_n = n < LOWRANK
            partial = tl.zeros((ROWS, BLOCK_N), dtype=tl.float32)
            for part in range(0, tl.cdiv(k_chunks, SPLITS)):
                kc = split_id + part * SPLITS
                k = kc * BLOCK_K + offs_k
                mask_k = k < K
                xt = tl.load(
                    x_ptr + offs_m[:, None] * K + k[None, :],
                    mask=mask_m[:, None] & mask_k[None, :],
                    other=0.0,
                )
                w = tl.load(
                    w_down_ptr + n[:, None] * K + k[None, :],
                    mask=mask_n[:, None] & mask_k[None, :],
                    other=0.0,
                )
                partial = tl.dot(xt, tl.trans(w), partial)
            tl.store(
                partial_ptr
                + split_id * (ROWS * LOWRANK)
                + offs_m[:, None] * LOWRANK
                + n[None, :],
                partial,
                mask=mask_n[None, :],
            )
    _grid_barrier(counters_ptr + 0, num_ctas)

    for nb in range(pid, n_blocks, num_ctas):
        n = nb * BLOCK_N + offs_n
        mask_n = n < LOWRANK
        reduced = tl.zeros((ROWS, BLOCK_N), dtype=tl.float32)
        for reduce_split in range(SPLITS):
            reduced += tl.load(
                partial_ptr
                + reduce_split * (ROWS * LOWRANK)
                + offs_m[:, None] * LOWRANK
                + n[None, :],
                mask=mask_n[None, :],
                other=0.0,
            )
        tl.store(
            t_raw_ptr + offs_m[:, None] * LOWRANK + n[None, :],
            reduced,
            mask=mask_n[None, :],
        )
    _grid_barrier(counters_ptr + 1, num_ctas)

    offs_j = tl.arange(0, BLOCK_J)
    offs_r = tl.arange(0, BLOCK_R)
    offs_g = tl.arange(0, HC)
    up_pipeline_stages: tl.constexpr = 2 if BLOCK_J == 16 else None
    if BLOCK_J == 16:
        # J16 stores the lower shuffle pair. Swap the pairs so that it
        # contracts the same two products into FMAs as the J32 epilogue.
        offs_g = offs_g ^ 2
    j_blocks = tl.cdiv(HS, BLOCK_J)
    for jb in range(pid, j_blocks, num_ctas):
        j = jb * BLOCK_J + offs_j
        mask_j = j < HS
        gj = offs_g[:, None] * HS + j[None, :]
        gj_flat = tl.reshape(gj, (HC * BLOCK_J,))
        mask_gj = tl.reshape(
            tl.broadcast_to(mask_j[None, :], (HC, BLOCK_J)), (HC * BLOCK_J,)
        )
        acc = tl.zeros((ROWS, HC * BLOCK_J), dtype=tl.float32)
        for r0 in tl.range(0, LOWRANK, BLOCK_R, num_stages=up_pipeline_stages):
            r = r0 + offs_r
            mask_r = r < LOWRANK
            a = tl.load(
                t_raw_ptr + offs_m[:, None] * LOWRANK + r[None, :],
                mask=mask_r[None, :],
                other=0.0,
            )
            a = a * inv_hc
            t = (a * tl.sigmoid(a)).to(x_ptr.dtype.element_ty)
            w = tl.load(
                w_up_ptr + gj_flat[:, None] * LOWRANK + r[None, :],
                mask=mask_gj[:, None] & mask_r[None, :],
                other=0.0,
            )
            acc = tl.dot(t, tl.trans(w), acc)
        gate = tl.sigmoid(tl.reshape(acc, (ROWS, HC, BLOCK_J)))
        xg = tl.load(
            x_ptr
            + offs_m[:, None, None] * (HC * HS)
            + offs_g[None, :, None] * HS
            + j[None, None, :],
            mask=mask_m[:, None, None] & mask_j[None, None, :],
            other=0.0,
        ).to(tl.float32)
        out = tl.sum(gate * xg, axis=1) * inv_hc
        tl.store(
            out_ptr + offs_m[:, None] * HS + j[None, :],
            out.to(out_ptr.dtype.element_ty),
            mask=mask_m[:, None] & mask_j[None, :],
        )

    ticket = tl.atomic_add(counters_ptr + 2, 1, sem="acq_rel", scope="gpu")
    if ticket == num_ctas - 1:
        tl.store(counters_ptr + 0, 0)
        tl.store(counters_ptr + 1, 0)
        tl.store(counters_ptr + 2, 0)


@cache
def _device_sm_count(device: torch.device) -> int:
    return torch.cuda.get_device_properties(device).multi_processor_count


def fused_hc_mix_sm89_ordered(x, w_down, w_up, *, block_j=32, packed_down=None):
    """Launch the fixed-order Qwen4 HC geometry with one scratch allocation."""
    rows, width = x.shape
    hidden_size, lowrank = 2048, 256
    out = x.new_empty((rows, hidden_size))
    if rows == 0:
        return out

    rows_pad, splits = 16, 32
    num_ctas = _device_sm_count(x.device)
    partials = torch.empty((splits, rows_pad, lowrank), dtype=torch.float32, device=x.device)
    packed_args = {}
    if packed_down is not None and num_ctas == 128 and (rows, width) == (3, 8192):
        w_down = packed_down.base.view(torch.uint16)
        packed_args = dict(
            packed_delta_ptr=packed_down.deltas.view(torch.uint16),
            packed_minimum_ptr=packed_down.tile_min_exponent.view(torch.uint16),
            packed_lookup_ptr=packed_down.fallback_lookup,
            packed_fallback_ptr=packed_down.fallback_values,
            PACKED_DOWN=True,
        )
    # Each reduction CTA owns disjoint columns and consumes its split 0
    # entries before writing the sum there. The up projection starts after
    # the existing grid barrier, when split 0 contains the full down result.
    _hc_mix_stable_persistent_kernel[(num_ctas,)](
        x, w_down, w_up, partials, partials, out, _get_counters(x.device),
        width, lowrank, hidden_size, rows, num_ctas, 0.25,
        ROWS=rows_pad, HC=4, BLOCK_N=32, BLOCK_K=256, BLOCK_J=block_j, BLOCK_R=64,
        SPLITS=splits, num_warps=8, **packed_args,
    )
    return out


def fused_hc_mix_supported(
    hyper_input_normed: torch.Tensor,
    w_down: torch.Tensor,
    w_up: torch.Tensor,
    *,
    stable: bool = False,
) -> bool:
    # Only the ordinary path uses floating-point atomics. The stable path
    # writes fixed split-K partials and is safe for batch-invariant inference.
    if _deterministic_inference() and not stable:
        return False
    return (
        hyper_input_normed.is_cuda
        and hyper_input_normed.dtype in (torch.bfloat16, torch.float16)
        and w_down.dtype == hyper_input_normed.dtype
        and w_up.dtype == hyper_input_normed.dtype
        and hyper_input_normed.shape[0] <= _FUSED_MIX_MAX_ROWS
        and hyper_input_normed.dim() == 2
        and hyper_input_normed.shape[1] % 2048 == 0
        and hyper_input_normed.is_contiguous()
        and w_down.is_contiguous()
        and w_up.is_contiguous()
    )


def fused_hc_mix(
    hyper_input_normed: torch.Tensor,
    w_down: torch.Tensor,
    w_up: torch.Tensor,
    hc: int,
    hs: int,
    *,
    stable: bool = False,
    stable_splits: int = 4,
) -> torch.Tensor:
    rows, k = hyper_input_normed.shape
    lowrank = w_down.shape[0]
    rows_pad = 16
    device = hyper_input_normed.device
    num_ctas = torch.cuda.get_device_properties(device).multi_processor_count
    t_raw = torch.empty((rows_pad, lowrank), dtype=torch.float32, device=device)
    partials = (
        torch.empty(
            (stable_splits, rows_pad, lowrank), dtype=torch.float32, device=device
        )
        if stable
        else t_raw
    )
    out = torch.empty((rows, hs), dtype=hyper_input_normed.dtype, device=device)
    if rows == 0:
        return out
    common = dict(
        ROWS=rows_pad,
        HC=hc,
        BLOCK_N=32,
        BLOCK_K=256,
        BLOCK_J=32,
        BLOCK_R=64,
        num_warps=8,
    )
    if stable:
        _hc_mix_stable_persistent_kernel[(num_ctas,)](
            hyper_input_normed,
            w_down,
            w_up,
            t_raw,
            partials,
            out,
            _get_counters(device),
            k,
            lowrank,
            hs,
            rows,
            num_ctas,
            1.0 / hc,
            SPLITS=stable_splits,
            **common,
        )
    else:
        _hc_mix_persistent_kernel[(num_ctas,)](
            hyper_input_normed,
            w_down,
            w_up,
            t_raw,
            out,
            _get_counters(device),
            k,
            lowrank,
            hs,
            rows,
            num_ctas,
            1.0 / hc,
            **common,
        )
    return out
