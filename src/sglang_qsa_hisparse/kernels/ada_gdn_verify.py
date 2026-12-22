"""GDN verification with the same recurrence as packed one-token decode."""

import torch
import triton
import triton.language as tl
from sglang.kernels.ops.attention.fla.op import exp

from sglang_qsa_hisparse.hisparse.gdn_handoff import capturing


@triton.jit
def _packed_verify_chain(
    q, k, v, a, b, A_log, dt_bias, initial, initial_index, snapshots, snapshot_index, out,
    previous_step, Q_STEP: tl.constexpr, K_STEP: tl.constexpr, V_STEP: tl.constexpr,
    A_STEP: tl.constexpr, B_STEP: tl.constexpr, INITIAL_SLOT: tl.constexpr,
    SNAPSHOT_SLOT: tl.constexpr, SCALE: tl.constexpr,
    HEADS: tl.constexpr, VALUE_HEADS: tl.constexpr, WIDTH: tl.constexpr,
    TILE_V: tl.constexpr, STEPS: tl.constexpr,
):
    value_head = tl.program_id(1)
    qk_head = value_head // (VALUE_HEADS // HEADS)
    vk = tl.arange(0, WIDTH)
    vv = tl.program_id(0) * TILE_V + tl.arange(0, TILE_V)
    source_slot = tl.load(initial_index).to(tl.int64)
    verify_slot = tl.load(snapshot_index).to(tl.int64)
    output_offsets = value_head * WIDTH + vv

    if source_slot < 0:
        for step in tl.static_range(STEPS):
            tl.store(out + step * VALUE_HEADS * WIDTH + output_offsets,
                     tl.zeros((TILE_V,), out.dtype.element_ty))
        return

    state_offsets = value_head * WIDTH * WIDTH + vv[:, None] * WIDTH + vk[None, :]
    source = initial + source_slot * INITIAL_SLOT
    if previous_step is not None:
        # Each program loads exactly the tile it later overwrites. No other
        # program reads those rows, including when the accepted step was 0.
        previous = tl.load(previous_step)
        if (previous >= 0) & (previous < STEPS):
            source = snapshots + previous * VALUE_HEADS * WIDTH * WIDTH
    state = tl.load(source + state_offsets).to(tl.float32)
    for step in tl.static_range(STEPS):
        query = tl.load(q + step * Q_STEP + qk_head * WIDTH + vk).to(tl.float32)
        key = tl.load(k + step * K_STEP + qk_head * WIDTH + vk).to(tl.float32)
        value = tl.load(v + step * V_STEP + output_offsets).to(tl.float32)
        query = query / tl.sqrt(tl.sum(query * query) + 1e-6)
        key = key / tl.sqrt(tl.sum(key * key) + 1e-6)
        query = query * SCALE

        a_value = tl.load(a + step * A_STEP + value_head).to(tl.float32)
        b_value = tl.load(b + step * B_STEP + value_head).to(tl.float32)
        log_decay = tl.load(A_log + value_head).to(tl.float32)
        bias = tl.load(dt_bias + value_head).to(tl.float32)
        x = a_value + bias
        softplus = tl.where(x <= 20.0, tl.log(1.0 + tl.exp(x)), x)
        gate = -tl.exp(log_decay) * softplus
        # Packed decode rounds the sigmoid to the gate input dtype.
        beta = tl.sigmoid(b_value).to(b.dtype.element_ty).to(tl.float32)

        state *= exp(gate)
        value -= tl.sum(state * key[None, :], 1)
        value *= beta
        state += value[:, None] * key[None, :]
        result = tl.sum(state * query[None, :], 1)
        tl.store(out + step * VALUE_HEADS * WIDTH + output_offsets, result)
        if verify_slot >= 0:
            snapshot_offset = verify_slot * SNAPSHOT_SLOT + step * VALUE_HEADS * WIDTH * WIDTH
            tl.store(snapshots + snapshot_offset + state_offsets, state)


def packed_gdn_verify(
    A_log, dt_bias, q, k, v, a, b, *,
    ssm_states, cache_indices, intermediate_states_buffer, intermediate_state_indices,
):
    """Verify one Qwen4 linear chain, preserving each commit snapshot."""
    steps = q.shape[1]
    if (
        not q.is_cuda
        or steps not in (3, 4, 5)
        or q.shape != (1, steps, 16, 128)
        or k.shape != q.shape
        or v.shape != (1, steps, 32, 128)
        or any(t.dtype != torch.bfloat16 or t.stride()[-2:] != (128, 1) for t in (q, k, v))
        or any(t.shape != (steps, 32) or t.stride(-1) != 1 or t.dtype != q.dtype for t in (a, b))
        or any(t.shape != (32,) or not t.is_contiguous() for t in (A_log, dt_bias))
        or not cache_indices.numel()
        or not intermediate_state_indices.numel()
        or ssm_states.shape[1:] != (32, 128, 128)
        or intermediate_states_buffer.shape[1:] != (steps, 32, 128, 128)
        or any(
            t.dtype != torch.float32 or not t.is_contiguous()
            for t in (ssm_states, intermediate_states_buffer)
        )
    ):
        return None

    _, steps, heads, width = q.shape
    value_heads = v.shape[2]
    # Smaller V tiles retain the same ordered K reductions and give the
    # independent state rows enough CTAs to hide snapshot store latency.
    block = 4
    out = q.new_empty(v.shape)
    handoff = capturing.get()
    if handoff is not None:
        handoff.layers.add((ssm_states.data_ptr(), intermediate_states_buffer.data_ptr()))
    _packed_verify_chain[(width // block, value_heads)](
        q, k, v, a, b, A_log, dt_bias, ssm_states, cache_indices,
        intermediate_states_buffer, intermediate_state_indices, out,
        handoff.step if handoff is not None else None,
        q.stride(1), k.stride(1), v.stride(1), a.stride(0), b.stride(0),
        ssm_states.stride(0), intermediate_states_buffer.stride(0), width ** -0.5,
        heads, value_heads, width, block, steps, num_warps=1, num_stages=3,
    )
    return out
