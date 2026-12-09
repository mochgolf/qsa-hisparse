"""Batched QSA P2 EAGLE verify-KV commit for short top-1 chains.

The target verify writes proposal K/V into each lease's fixed scratch rows.
This helper copies only the accepted prefix into the lease's four-row ring and
closes a C4 record directly into its pinned host slab when an accepted token
ends a four-token group. It never reads or changes logical KV allocator state.

The launch is asynchronous on the caller's current CUDA stream. The returned
event marks completion of both the GPU ring writes and any UVA stores into
``host_slabs``; host readers must wait on it before inspecting a closed record.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl


@triton.jit
def _commit_verify_rows(
    K_ADDRS,
    V_ADDRS,
    HOST_ADDR,
    SLOTS,
    LENGTHS,
    ACCEPT_INDICES,
    NUM_LAYERS: tl.constexpr,
    NUM_SLOTS: tl.constexpr,
    HOST_BLOCKS: tl.constexpr,
    RING_START: tl.constexpr,
    PROPOSAL_START: tl.constexpr,
    WIDTH: tl.constexpr,
    TOKEN_BYTES: tl.constexpr,
    PLANE_BYTES: tl.constexpr,
    ITEM_BYTES: tl.constexpr,
    BLOCK_TOKEN: tl.constexpr,
    BLOCK_PLANE: tl.constexpr,
):
    row = tl.program_id(0)
    layer = tl.program_id(1)

    slot = tl.load(SLOTS + row).to(tl.int32)
    prefix_len = tl.load(LENGTHS + row).to(tl.int32)
    first = row * WIDTH
    prefix_valid = tl.load(ACCEPT_INDICES + first) == first
    accept_count = tl.full((), 1, tl.int32)
    for j in tl.static_range(1, WIDTH):
        index = tl.load(ACCEPT_INDICES + first + j)
        accepted = index == first + j
        prefix_valid &= (index == -1) | (accepted & (accept_count == j))
        accept_count += accepted.to(tl.int32)
    valid = (
        prefix_valid
        & (slot >= 0)
        & (slot < NUM_SLOTS)
        & (prefix_len >= 0)
        & (prefix_len + accept_count <= HOST_BLOCKS * 4)
    )

    if valid:
        k_base = tl.load(K_ADDRS + layer).to(tl.pointer_type(tl.uint8))
        v_base = tl.load(V_ADDRS + layer).to(tl.pointer_type(tl.uint8))
        byte = tl.arange(0, BLOCK_TOKEN)
        token_slot = slot.to(tl.int64)

        # A closing group uses the old ring tail and the initial proposals.
        # Save the old tail before a later proposal can wrap over it.
        tail = prefix_len % 4
        will_close = tail + accept_count >= 4
        pack_byte = tl.arange(0, BLOCK_PLANE)
        member = pack_byte // TOKEN_BYTES
        token_byte = pack_byte % TOKEN_BYTES
        old_ring_row = RING_START + token_slot * 5 + 1 + member
        old_k4 = tl.load(
            k_base + old_ring_row * TOKEN_BYTES + token_byte,
            mask=will_close & (pack_byte < PLANE_BYTES) & (member < tail),
            other=0,
        )
        old_v4 = tl.load(
            v_base + old_ring_row * TOKEN_BYTES + token_byte,
            mask=will_close & (pack_byte < PLANE_BYTES) & (member < tail),
            other=0,
        )
        if will_close:
            tl.debug_barrier()

        # Close any complete C4 groups directly from their proposal rows.
        for j in tl.static_range(WIDTH):
            if accept_count > j:
                token_pos = prefix_len + j
                proposal_row = PROPOSAL_START + token_slot * WIDTH + j
                ring_row = (
                    RING_START
                    + token_slot * 5
                    + 1
                    + (token_pos % 4)
                )
                k_src = tl.load(
                    k_base + proposal_row * TOKEN_BYTES + byte,
                    mask=byte < TOKEN_BYTES,
                    other=0,
                )
                v_src = tl.load(
                    v_base + proposal_row * TOKEN_BYTES + byte,
                    mask=byte < TOKEN_BYTES,
                    other=0,
                )
                tl.store(
                    k_base + ring_row * TOKEN_BYTES + byte,
                    k_src,
                    mask=byte < TOKEN_BYTES,
                )
                tl.store(
                    v_base + ring_row * TOKEN_BYTES + byte,
                    v_src,
                    mask=byte < TOKEN_BYTES,
                )

                close_len = prefix_len + j + 1
                if close_len % 4 == 0:
                    block = close_len // 4 - 1
                    proposal_index = block * 4 + member - prefix_len
                    from_proposal = proposal_index >= 0
                    pack_proposal_row = (
                        PROPOSAL_START
                        + token_slot * WIDTH
                        + tl.maximum(proposal_index, 0)
                    )
                    proposal_k = tl.load(
                        k_base + pack_proposal_row * TOKEN_BYTES + token_byte,
                        mask=(pack_byte < PLANE_BYTES) & from_proposal,
                        other=0,
                    )
                    proposal_v = tl.load(
                        v_base + pack_proposal_row * TOKEN_BYTES + token_byte,
                        mask=(pack_byte < PLANE_BYTES) & from_proposal,
                        other=0,
                    )
                    pack_k = tl.where(from_proposal, proposal_k, old_k4)
                    pack_v = tl.where(from_proposal, proposal_v, old_v4)

                    host_base = tl.load(HOST_ADDR).to(
                        tl.pointer_type(tl.uint8)
                    )
                    record = (
                        (token_slot * NUM_LAYERS + layer) * HOST_BLOCKS + block
                    ) * ITEM_BYTES
                    tl.store(
                        host_base + record + pack_byte,
                        pack_k,
                        mask=pack_byte < PLANE_BYTES,
                    )
                    tl.store(
                        host_base + record + PLANE_BYTES + pack_byte,
                        pack_v,
                        mask=pack_byte < PLANE_BYTES,
                    )


class PackedVerifyCommit:
    """Commit accepted top-1 EAGLE verify rows with one Triton launch.

    ``ring_start`` is the physical row at the start of lease slot zero's
    five-row ring (including its unused padding row). ``proposal_start`` is
    the first verify scratch row for lease slot zero. The caller supplies
    physical lease slots and the pre-verify sequence lengths as device tensors.

    This helper supports QSA's byte KV layout, widths two through five, positive
    head counts, and head dimension 256.
    """

    RING_ROWS_PER_SLOT = 5

    def __init__(
        self, full, host_slabs, ring_start: int, proposal_start: int, device,
        *, verify_width: int = 2,
    ):
        if verify_width not in (2, 3, 4, 5):
            raise ValueError("verify commit supports widths two through five")
        self.verify_width = verify_width
        self.device = torch.device(device)
        self._full = full
        self._host_slabs = host_slabs
        self.ring_start = int(ring_start)
        self.proposal_start = int(proposal_start)

        if not host_slabs.is_pinned() or host_slabs.dtype != torch.uint8:
            raise ValueError("verify commit requires a pinned uint8 host slab")
        if host_slabs.ndim != 4 or host_slabs.shape[0] > 8:
            raise ValueError("verify commit expects [slots, layers, blocks, bytes]")
        self.num_slots, self.num_layers, self.host_blocks, item_bytes = map(
            int, host_slabs.shape
        )
        if not (
            1 <= self.num_slots <= 8
            and self.num_layers > 0
            and self.host_blocks > 0
        ):
            raise ValueError("verify commit needs 1-8 slots and nonempty host slabs")
        if (
            len(full.k_buffer) != self.num_layers
            or len(full.v_buffer) != self.num_layers
        ):
            raise ValueError("verify commit KV layer count differs from host slabs")
        if not full.k_buffer:
            raise ValueError("verify commit needs at least one KV layer")

        first = full.k_buffer[0]
        if first.ndim != 3 or first.shape[-1] != 256 or first.element_size() != 1:
            raise ValueError("verify commit requires byte KV rows with head_dim=256")
        self.heads = int(first.shape[1])
        self.head_dim = int(first.shape[2])
        if self.heads <= 0:
            raise ValueError("verify commit needs a positive KV head count")
        self.token_bytes = self.heads * self.head_dim
        self.plane_bytes = 4 * self.token_bytes
        self.item_bytes = 2 * self.plane_bytes
        self.raw_rows = int(first.shape[0])
        if item_bytes != self.item_bytes:
            raise ValueError("verify commit host record size differs from K/V geometry")
        if (
            self.ring_start < 0
            or self.ring_start + self.num_slots * self.RING_ROWS_PER_SLOT
            > self.raw_rows
            or self.proposal_start < 0
            or self.proposal_start + self.num_slots * self.verify_width
            > self.raw_rows
        ):
            raise ValueError("verify commit ring/proposal rows exceed the raw pool")

        k_ptrs, v_ptrs = [], []
        for keys, values in zip(full.k_buffer, full.v_buffer):
            if (
                keys.shape != first.shape
                or values.shape != first.shape
                or keys.element_size() != 1
                or values.element_size() != 1
                or not keys.is_contiguous()
                or not values.is_contiguous()
                or keys.device != first.device
                or values.device != first.device
            ):
                raise ValueError(
                    "verify commit KV buffers must share contiguous byte geometry"
                )
            k_ptrs.append(keys.data_ptr())
            v_ptrs.append(values.data_ptr())
        if first.device.type != self.device.type or (
            self.device.index is not None and first.device.index != self.device.index
        ):
            raise ValueError("verify commit device differs from the raw KV pool")
        if not host_slabs.is_contiguous():
            raise ValueError("verify commit host slabs must be contiguous")

        # Triton receives device-resident pointer arrays. Keeping both owners on
        # the instance keeps the raw K/V pools and pinned slab alive as well.
        self._k_addrs = torch.tensor(k_ptrs, dtype=torch.int64, device=self.device)
        self._v_addrs = torch.tensor(v_ptrs, dtype=torch.int64, device=self.device)
        self._host_addr = torch.tensor(
            [host_slabs.data_ptr()], dtype=torch.int64, device=self.device
        )

    def commit(
        self,
        slots: torch.Tensor,
        lengths: torch.Tensor,
        accept_indices: torch.Tensor,
    ):
        """Asynchronously append the accepted prefix for each request.

        ``slots`` contains physical lease slots, ``lengths`` contains each
        request's pre-verify sequence length. ``accept_indices`` is EAGLE's
        device result with one column per proposal. The caller validates that
        the first row is retained and rejected columns form a suffix of -1s.
        The device also checks this before writing either KV backing.

        Returns an event recorded after the sole kernel launch. Host code that
        reads a newly closed C4 record must wait on this event first.
        """
        if (
            slots.ndim != 1
            or lengths.ndim != 1
            or not 1 <= slots.numel() <= self.num_slots
            or lengths.numel() != slots.numel()
            or accept_indices.shape != (slots.numel(), self.verify_width)
        ):
            raise ValueError(
                "verify commit inputs must contain one fixed-width record per request"
            )
        for name, value in (
            ("slots", slots),
            ("lengths", lengths),
            ("accept_indices", accept_indices),
        ):
            if not value.is_cuda or value.device.type != self.device.type or (
                self.device.index is not None and value.device.index != self.device.index
            ):
                raise ValueError(f"verify commit {name} must be on {self.device}")
            if not value.is_contiguous():
                raise ValueError(f"verify commit {name} must be contiguous")
        if slots.dtype not in (torch.int32, torch.int64):
            raise ValueError("verify commit slots must be int32 or int64")
        if lengths.dtype not in (torch.int32, torch.int64):
            raise ValueError("verify commit lengths must be int32 or int64")
        if accept_indices.dtype not in (torch.int32, torch.int64):
            raise ValueError("verify commit accept_indices must be int32 or int64")

        batch_size = slots.numel()
        block_token = triton.next_power_of_2(self.token_bytes)
        block_plane = triton.next_power_of_2(self.plane_bytes)
        _commit_verify_rows[(batch_size, self.num_layers)](
            self._k_addrs,
            self._v_addrs,
            self._host_addr,
            slots,
            lengths,
            accept_indices,
            NUM_LAYERS=self.num_layers,
            NUM_SLOTS=self.num_slots,
            HOST_BLOCKS=self.host_blocks,
            RING_START=self.ring_start,
            PROPOSAL_START=self.proposal_start,
            WIDTH=self.verify_width,
            TOKEN_BYTES=self.token_bytes,
            PLANE_BYTES=self.plane_bytes,
            ITEM_BYTES=self.item_bytes,
            BLOCK_TOKEN=block_token,
            BLOCK_PLANE=block_plane,
            num_warps=4,
        )
        done = torch.cuda.Event()
        done.record(torch.cuda.current_stream(self.device))
        return done
