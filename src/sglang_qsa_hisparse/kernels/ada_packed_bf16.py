"""Lossless device layout for the single-row Qwen4 BF16 projections on Ada."""

from dataclasses import dataclass

import torch
import triton
import triton.language as tl

_TILE = 128
_CONFIGURATIONS = {"1x4": (1, 4), "2x4": (2, 4), "4x4": (4, 4), "8x8": (8, 8)}


@triton.jit
def _packed_bf16_gemv(
    base_ptr,
    deltas_ptr,
    min_exp_ptr,
    fallback_index_ptr,
    fallback_values_ptr,
    x_ptr,
    out_ptr,
    M: tl.constexpr,
    K: tl.constexpr,
    TILE_K: tl.constexpr,
    FALLBACK_SENTINEL: tl.constexpr,
    BLOCK_M: tl.constexpr,
):
    rows = tl.program_id(0) * BLOCK_M + tl.arange(0, BLOCK_M)
    lanes = tl.arange(0, TILE_K)
    row_valid = rows < M
    accumulator = tl.zeros((BLOCK_M,), dtype=tl.float32)

    for k_tile in range(0, K // TILE_K):
        tile_ids = rows * (K // TILE_K) + k_tile
        base = tl.load(
            base_ptr + tile_ids[:, None] * TILE_K + lanes[None, :],
            mask=row_valid[:, None],
            other=0,
        ).to(tl.int32)
        packed_delta = tl.load(
            deltas_ptr + tile_ids[:, None] * (TILE_K // 2) + (lanes[None, :] // 2),
            mask=row_valid[:, None],
            other=0,
        ).to(tl.int32)
        exponent_delta = tl.where((lanes % 2)[None, :] == 0, packed_delta & 15, packed_delta >> 4)
        min_exp = tl.load(min_exp_ptr + tile_ids, mask=row_valid, other=0).to(tl.int32)
        exponent = min_exp[:, None] + exponent_delta
        bits = ((base & 128) << 8) | (exponent << 7) | (base & 127)
        decoded = bits.to(tl.uint16).to(tl.bfloat16, bitcast=True)

        fallback_index = tl.load(
            fallback_index_ptr + tile_ids, mask=row_valid, other=FALLBACK_SENTINEL
        ).to(tl.int32)
        use_fallback = fallback_index != FALLBACK_SENTINEL
        fallback_index = tl.where(use_fallback, fallback_index, 0)
        fallback_values = tl.load(
            fallback_values_ptr + fallback_index[:, None] * TILE_K + lanes[None, :],
            mask=row_valid[:, None] & use_fallback[:, None],
            other=0,
        )
        values = tl.where(use_fallback[:, None], fallback_values, decoded)
        activation = tl.load(x_ptr + k_tile * TILE_K + lanes).to(tl.float32)
        accumulator += tl.sum(values.to(tl.float32) * activation[None, :], axis=1)

    tl.store(out_ptr + rows, accumulator, mask=row_valid)


@triton.jit
def _packed_bf16_gemv_blocked(
    base, deltas, minimum, lookup, fallback, x, out,
    N: tl.constexpr, K: tl.constexpr, BM: tl.constexpr,
    BK: tl.constexpr, SENTINEL: tl.constexpr, HC_SILU: tl.constexpr,
):
    rows = tl.program_id(0) * BM + tl.arange(0, BM)
    row_valid = rows < N
    tiles = tl.arange(0, BK // 128)
    lanes = tl.arange(0, 128)
    accumulator = tl.zeros((BM, BK), tl.float32)
    for start_tile in range(0, K // 128, BK // 128):
        tile_ids = rows[:, None] * (K // 128) + start_tile + tiles[None, :]
        offsets = tile_ids[:, :, None] * 128 + lanes[None, None, :]
        sign_mantissa = tl.load(
            base + offsets, mask=row_valid[:, None, None], other=0
        ).to(tl.int32)
        pairs = tl.load(
            deltas + tile_ids[:, :, None] * 64 + lanes[None, None, :] // 2,
            mask=row_valid[:, None, None], other=0,
        ).to(tl.int32)
        delta = tl.where((lanes & 1)[None, None, :] == 0, pairs & 15, pairs >> 4)
        min_exp = tl.load(minimum + tile_ids, mask=row_valid[:, None], other=0).to(tl.int32)
        exponent = min_exp[:, :, None] + delta
        bits = ((sign_mantissa & 128) << 8) | (exponent << 7) | (sign_mantissa & 127)
        decoded = bits.to(tl.uint16).to(tl.bfloat16, bitcast=True)

        fallback_index = tl.load(lookup + tile_ids, mask=row_valid[:, None], other=SENTINEL)
        use_fallback = fallback_index.to(tl.int32) != SENTINEL
        fallback_offsets = tl.where(use_fallback, fallback_index.to(tl.int32), 0) * 128
        original = tl.load(
            fallback + fallback_offsets[:, :, None] + lanes[None, None, :],
            mask=row_valid[:, None, None] & use_fallback[:, :, None], other=0,
        )
        values = tl.reshape(tl.where(use_fallback[:, :, None], original, decoded), (BM, BK))
        activation = tl.load(x + start_tile * 128 + tl.arange(0, BK)).to(tl.float32)
        accumulator += values.to(tl.float32) * activation[None, :]
    result = tl.sum(accumulator, axis=1)
    if HC_SILU:
        scaled = result * 0.25
        result = scaled * tl.sigmoid(scaled)
    tl.store(out + rows, result, mask=row_valid)


@dataclass(frozen=True)
class PackedBF16Weight:
    base: torch.Tensor
    deltas: torch.Tensor
    tile_min_exponent: torch.Tensor
    fallback_lookup: torch.Tensor
    fallback_values: torch.Tensor
    fallback_sentinel: int

    def linear(
        self, x: torch.Tensor, *, configuration: str, block_k: int | None = None,
        hc_silu: bool = False,
    ) -> torch.Tensor:
        rows, cols = self.base.shape
        block_m, warps = _CONFIGURATIONS[configuration]
        output = x.new_empty((1, rows))
        grid = (triton.cdiv(rows, block_m),)
        arguments = (
            self.base,
            self.deltas,
            self.tile_min_exponent,
            self.fallback_lookup,
            self.fallback_values,
            x,
            output,
        )
        if block_k is None:
            _packed_bf16_gemv[grid](
                *arguments, rows, cols, _TILE, self.fallback_sentinel, block_m, num_warps=warps
            )
        else:
            if block_k < _TILE or block_k & (block_k - 1) or cols % block_k:
                raise ValueError("packed GEMV requires complete reduction blocks")
            _packed_bf16_gemv_blocked[grid](
                *arguments, rows, cols, block_m, block_k, self.fallback_sentinel, hc_silu,
                num_warps=warps,
            )
        return output


@torch.no_grad()
def pack_bf16_weight(weight: torch.Tensor) -> PackedBF16Weight:
    """Pack sign and mantissa separately from the four-bit exponent deltas."""
    rows, cols = weight.shape
    if not weight.is_cuda or weight.dtype != torch.bfloat16 or not weight.is_contiguous():
        raise ValueError("packed GEMV requires a contiguous CUDA BF16 weight")
    if cols % _TILE:
        raise ValueError("packed GEMV requires a whole number of exponent tiles")

    tiles_per_row = cols // _TILE
    base = torch.empty((rows, cols), dtype=torch.uint8, device=weight.device)
    deltas = torch.empty((rows, cols // 2), dtype=torch.uint8, device=weight.device)
    minimum = torch.empty((rows, tiles_per_row), dtype=torch.uint8, device=weight.device)
    overflow = torch.empty((rows, tiles_per_row), dtype=torch.bool, device=weight.device)
    source_tiles = weight.view(rows, tiles_per_row, _TILE)

    for start in range(0, rows, 2048):
        stop = min(rows, start + 2048)
        tiles = source_tiles[start:stop]
        bits = tiles.view(torch.int16).to(torch.int32) & 0xFFFF
        exponent = (bits >> 7) & 255
        min_exp = exponent.amin(dim=-1)
        delta = exponent - min_exp[..., None]
        sign_mantissa = ((bits >> 8) & 128) | (bits & 127)
        packed_delta = (delta[..., 0::2] & 15) | ((delta[..., 1::2] & 15) << 4)
        base[start:stop].copy_(sign_mantissa.reshape(stop - start, cols))
        deltas[start:stop].copy_(packed_delta.reshape(stop - start, cols // 2))
        minimum[start:stop].copy_(min_exp)
        overflow[start:stop].copy_(delta.amax(dim=-1) > 15)

    # The boolean selection compacts outlier tiles once, at weight load.
    # A GPU prefix sum builds the corresponding lookup in the same tile order.
    fallback = source_tiles[overflow]
    narrow = fallback.shape[0] <= 65535
    sentinel = 65535 if narrow else -1
    flat_overflow = overflow.flatten()
    ranks = torch.cumsum(flat_overflow, dim=0, dtype=torch.int32) - 1
    lookup = torch.where(flat_overflow, ranks, sentinel)
    if narrow:
        lookup = lookup.to(torch.uint16)
    return PackedBF16Weight(base, deltas, minimum, lookup, fallback, sentinel)
