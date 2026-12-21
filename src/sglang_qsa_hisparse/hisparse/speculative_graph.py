"""CUDA-graph-safe packed-C4 resolve for QSA target verification.

This is a standalone adapter for the plugin's host layout. One pinned record
contains four K rows followed by four V rows. A request's verification queries
resolve their old complete C4 blocks as one unique set into a persistent
per-lease hot cache; the compact output then reads the current partial C4 from
the committed ring and proposals from their separate, uncommitted rows.

The resolver deliberately does not write through proposals or a partial C4 to
the host slab. Its only host reads are complete committed C4 records, through
the pinned slab's UVA address, and every output operation is guarded by
``real`` so graph capture can use a zero real-request count.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl


_C4 = 4
_TOPK_COLUMNS = 2051
_BLOCK_TOPK = 512
_EXTRA_COLUMNS = _TOPK_COLUMNS - _BLOCK_TOPK * _C4
_HOT_BLOCKS = 2048
_LRU_TILE = 1024
_COPY_RECORDS = 4
_COPY_PROGRAMS = 128
_WORD_TILE = 128
_COMPACT_COLUMNS = 16
_BIG = tl.constexpr(1 << 30)


@triton.jit
def _take_fifo_victims(Mark, Victim, State, lease, g, step, n_miss,
                       HOT: tl.constexpr, BLOCK_U: tl.constexpr, BH: tl.constexpr):
    cursor = tl.load(State + lease)
    found = tl.full([], 0, tl.int32)
    scanned = tl.full([], 0, tl.int32)
    next_cursor = cursor
    offset = tl.arange(0, BH)
    while found < n_miss:
        distance = scanned + offset
        from_cache = distance < HOT
        slot = (cursor + distance) % HOT
        protected = tl.load(Mark + lease * HOT + slot, mask=from_cache, other=-1) == step
        available = from_cache & ~protected
        rank = found + tl.cumsum(available.to(tl.int32), axis=0) - 1
        chosen = available & (rank < n_miss)
        tl.store(Victim + g * BLOCK_U + rank, slot, mask=chosen)
        final_slot = tl.max(tl.where(chosen & (rank == n_miss - 1), slot + 1, 0), axis=0)
        next_cursor = tl.where(final_slot > 0, final_slot % HOT, next_cursor)
        found += tl.sum(available.to(tl.int32), axis=0)
        scanned += BH
    tl.store(State + lease, next_cursor)


@triton.jit
def _resolve_verify_kernel(
    TopK,
    StrideTopK,
    Slots,
    Lengths,
    BlkSlot,
    SlotBlk,
    Mark,
    LRU,
    EvictionState,
    PlanSrc,
    PlanDst,
    PlanN,
    Uniq,
    Victim,
    Step,
    Real,
    MissBytes,
    MAXB: tl.constexpr,
    HOT: tl.constexpr,
    NR: tl.constexpr,
    BLOCK_U: tl.constexpr,
    KB: tl.constexpr,
    Q: tl.constexpr,
    CR: tl.constexpr,
    XT: tl.constexpr,
    BH: tl.constexpr,
    ITEM_BYTES: tl.constexpr,
    TRACK_STATS: tl.constexpr,
    FIFO: tl.constexpr,
    DIRECT: tl.constexpr,
):
    """Plan one request's unique old C4 blocks and protect the current hits."""
    g = tl.program_id(0)
    if g >= tl.load(Real):
        tl.store(PlanN + g, 0)
        return

    lease = tl.load(Slots + g).to(tl.int64)
    committed = tl.load(Lengths + g).to(tl.int64)
    complete_end = committed // CR * CR

    # The first 2048 columns are expanded C4 selections: one aligned first
    # token names each record. The final three are individual tail positions.
    u = tl.arange(0, BLOCK_U)
    uq = u // KB
    uj = u % KB
    in_block_rows = uq < Q
    pos = tl.load(
        TopK + (g * Q + uq) * StrideTopK + uj * CR,
        mask=in_block_rows,
        other=-1,
    ).to(tl.int64)
    selected_block = (
        in_block_rows
        & (pos >= 0)
        & (pos < complete_end)
        & (pos % CR == 0)
    )

    tx = u - Q * KB
    in_tail = (tx >= 0) & (tx < Q * XT)
    tq = tl.where(in_tail, tx // XT, 0)
    tj = tl.where(in_tail, tx % XT, 0)
    tail_pos = tl.load(
        TopK + (g * Q + tq) * StrideTopK + KB * CR + tj,
        mask=in_tail,
        other=-1,
    ).to(tl.int64)
    selected_tail = in_tail & (tail_pos >= 0) & (tail_pos < complete_end)
    selected = selected_block | selected_tail
    block_id = tl.where(selected_tail, tail_pos // CR, pos // CR)
    if DIRECT:
        # Every host block has its own device slot. Only the first miss for
        # each block reserves a copy, even when several verify rows select it.
        block = tl.where(selected, block_id, 0).to(tl.int32)
        cached = tl.load(BlkSlot + lease * MAXB + block, mask=selected, other=0)
        miss = selected & (cached < 0)
        step = tl.load(Step + lease) + 1
        tl.store(Step + lease, step)
        stamp = tl.atomic_xchg(Mark + lease * HOT + block, step, mask=miss, sem="relaxed")
        first = miss & (stamp != step)
        count = first.to(tl.int32)
        rank = tl.cumsum(count, axis=0) - count
        tl.store(BlkSlot + lease * MAXB + block, block, mask=first)
        tl.store(PlanSrc + g * BLOCK_U + rank, block, mask=first)
        tl.store(PlanDst + g * BLOCK_U + rank, block, mask=first)
        n_miss = tl.sum(count, axis=0)
        tl.store(PlanN + g, n_miss)
        if TRACK_STATS:
            tl.store(MissBytes + lease, n_miss.to(tl.int64) * ITEM_BYTES)
        return

    sorted_blocks = tl.sort(tl.where(selected, block_id.to(tl.int32), _BIG))
    tl.store(Uniq + g * BLOCK_U + u, sorted_blocks)
    tl.debug_barrier()
    previous = tl.load(Uniq + g * BLOCK_U + u - 1, mask=u > 0, other=-1)
    unique = (sorted_blocks != previous) & (sorted_blocks < _BIG)
    unique_block = tl.where(unique, sorted_blocks, 0).to(tl.int64)

    # The lease owns an immutable position-addressed host slab, so unlike the
    # upstream logical-slot cache there is no stale-source/remap check here.
    cached_slot = tl.load(
        BlkSlot + lease * MAXB + unique_block, mask=unique, other=-1
    ).to(tl.int64)
    hit = unique & (cached_slot >= 0)
    miss = unique & (cached_slot < 0)
    n_miss = tl.sum(miss.to(tl.int32), axis=0)
    # A real lease is present once in the batch, so its planner also owns
    # the hit-mark epoch for the current layer.
    step = tl.load(Step + lease) + 1
    tl.store(Step + lease, step)
    tl.store(Mark + lease * HOT + cached_slot, step, mask=hit)
    tl.debug_barrier()

    if FIFO:
        # The cursor advances only far enough to accommodate this verify's misses.
        _take_fifo_victims(Mark, Victim, EvictionState, lease, g, step, n_miss,
                           HOT, BLOCK_U, BH)
    else:
        # Hits move to the tail of the least-to-most-recent, double-buffered LRU.
        n_hit = tl.sum(hit.to(tl.int32), axis=0)
        parity = tl.load(EvictionState + lease)
        current_lru = LRU + (parity * NR + lease) * HOT
        next_lru = LRU + ((1 - parity) * NR + lease) * HOT
        carry_nonhit = tl.full([], 0, tl.int32)
        carry_hit = tl.full([], 0, tl.int32)
        for c0 in range(0, HOT, BH):
            i = c0 + tl.arange(0, BH)
            in_hot = i < HOT
            slot_id = tl.load(current_lru + i, mask=in_hot, other=0).to(tl.int64)
            is_hit = (
                tl.load(Mark + lease * HOT + slot_id, mask=in_hot, other=-1) == step
            ) & in_hot
            is_nonhit = (~is_hit) & in_hot
            nonhit_i = is_nonhit.to(tl.int32)
            hit_i = is_hit.to(tl.int32)
            nonhit_rank = tl.cumsum(nonhit_i, axis=0) - nonhit_i + carry_nonhit
            hit_rank = tl.cumsum(hit_i, axis=0) - hit_i + carry_hit
            evict = is_nonhit & (nonhit_rank < n_miss)
            new_pos = tl.where(
                is_hit,
                HOT - n_hit - n_miss + hit_rank,
                tl.where(evict, HOT - n_miss + nonhit_rank, nonhit_rank - n_miss),
            )
            tl.store(next_lru + new_pos, slot_id.to(tl.int32), mask=in_hot)
            tl.store(Victim + g * BLOCK_U + nonhit_rank, slot_id.to(tl.int32), mask=evict)
            carry_nonhit += tl.sum(nonhit_i, axis=0)
            carry_hit += tl.sum(hit_i, axis=0)
        tl.store(EvictionState + lease, 1 - parity)
    tl.debug_barrier()

    # Sorted misses consume the selected victims in eviction order.
    miss_i = miss.to(tl.int32)
    miss_rank = tl.cumsum(miss_i, axis=0) - miss_i
    new_slot = tl.load(
        Victim + g * BLOCK_U + miss_rank, mask=miss, other=0
    ).to(tl.int64)
    old_block = tl.load(
        SlotBlk + lease * HOT + new_slot, mask=miss, other=-1
    ).to(tl.int64)
    tl.store(
        BlkSlot + lease * MAXB + tl.maximum(old_block, 0),
        -1,
        mask=miss & (old_block >= 0),
    )
    tl.debug_barrier()
    tl.store(SlotBlk + lease * HOT + new_slot, sorted_blocks, mask=miss)
    tl.store(BlkSlot + lease * MAXB + unique_block, new_slot.to(tl.int32), mask=miss)
    tl.store(Mark + lease * HOT + new_slot, step, mask=miss)
    tl.store(PlanSrc + g * BLOCK_U + miss_rank, sorted_blocks, mask=miss)
    tl.store(PlanDst + g * BLOCK_U + miss_rank, new_slot.to(tl.int32), mask=miss)
    tl.store(PlanN + g, n_miss)
    if TRACK_STATS:
        # One sorted unique C4 miss costs one packed host record, irrespective
        # of duplicate tokens or query rows that refer to it.
        tl.store(MissBytes + lease, n_miss.to(tl.int64) * ITEM_BYTES)


@triton.jit
def _copy_packed_plan_kernel(
    PlanSrc,
    PlanDst,
    PlanN,
    Slots,
    Real,
    HostAddr,
    Hot,
    BLOCK_U: tl.constexpr,
    HOT: tl.constexpr,
    NUM_LAYERS: tl.constexpr,
    NUM_BLOCKS: tl.constexpr,
    LAYER: tl.constexpr,
    ITEM_WORDS: tl.constexpr,
    PER_PROGRAM: tl.constexpr,
    WORD_TILE: tl.constexpr,
):
    """Coalesced UVA copy of packed C4 records into their LRU cache slots."""
    g = tl.program_id(0)
    c = tl.program_id(1)
    wc = tl.program_id(2)
    if g >= tl.load(Real):
        return
    n = tl.load(PlanN + g)
    lease = tl.load(Slots + g).to(tl.int64)
    word = wc * WORD_TILE + tl.arange(0, WORD_TILE)
    for start in range(c * PER_PROGRAM, n, tl.num_programs(1) * PER_PROGRAM):
        entry = start + tl.arange(0, PER_PROGRAM)
        ok = entry < n
        block = tl.load(PlanSrc + g * BLOCK_U + entry, mask=ok, other=0).to(tl.int64)
        dst_slot = tl.load(PlanDst + g * BLOCK_U + entry, mask=ok, other=0).to(tl.int64)
        mask = ok[:, None] & (word[None, :] < ITEM_WORDS)
        source_word = (
            ((lease * NUM_LAYERS + LAYER) * NUM_BLOCKS + block[:, None]) * ITEM_WORDS
            + word[None, :]
        )
        destination_word = (
            (lease * HOT + dst_slot[:, None]) * ITEM_WORDS + word[None, :]
        )
        host = (HostAddr + source_word * 8).to(tl.pointer_type(tl.int64))
        value = tl.load(host, mask=mask, other=0)
        tl.store(Hot + destination_word, value, mask=mask)


@triton.jit
def _compact_verify_kernel(
    TopK,
    StrideTopK,
    Slots,
    Lengths,
    BlkSlot,
    Hot,
    FullK,
    FullV,
    Compact,
    Table,
    Errors,
    Real,
    RING_START: tl.constexpr,
    PROPOSAL_START: tl.constexpr,
    MAXB: tl.constexpr,
    HOT_BLOCKS: tl.constexpr,
    Q: tl.constexpr,
    CR: tl.constexpr,
    W: tl.constexpr,
    CAPACITY: tl.constexpr,
    ROW_WORDS: tl.constexpr,
    ITEM_WORDS: tl.constexpr,
    PLANE_ROWS: tl.constexpr,
    COLS_PER_PROGRAM: tl.constexpr,
    WORD_TILE: tl.constexpr,
):
    """Write valid K/V rows and absolute-position maps for each verify query."""
    row = tl.program_id(0)
    column_tile = tl.program_id(1)
    word_tile = tl.program_id(2)
    request = row // Q
    query = row % Q
    if request >= tl.load(Real):
        return

    lease = tl.load(Slots + request).to(tl.int64)
    committed = tl.load(Lengths + request).to(tl.int64)
    query_length = committed + query + 1
    complete_end = committed // CR * CR
    col = column_tile * COLS_PER_PROGRAM + tl.arange(0, COLS_PER_PROGRAM)
    pos = tl.load(
        TopK + row * StrideTopK + col, mask=col < W, other=-1
    ).to(tl.int64)
    valid = (col < W) & (pos >= 0) & (pos < query_length) & (pos < CAPACITY)
    from_host = valid & (pos < complete_end)
    from_ring = valid & (pos >= complete_end) & (pos < committed)
    from_proposal = valid & (pos >= committed)
    block_id = tl.where(from_host, pos // CR, 0)
    cache_slot = tl.load(
        BlkSlot + lease * MAXB + block_id, mask=from_host, other=-1
    ).to(tl.int64)
    cached = from_host & (cache_slot >= 0)
    unresolved = from_host & (cache_slot < 0)
    mapped = valid & ~unresolved

    word = word_tile * WORD_TILE + tl.arange(0, WORD_TILE)
    word_ok = word < ROW_WORDS
    member = pos % CR
    host_record = (lease * HOT_BLOCKS + cache_slot) * ITEM_WORDS
    host_k_word = host_record[:, None] + member[:, None] * ROW_WORDS + word[None, :]
    host_v_word = (
        host_record[:, None]
        + CR * ROW_WORDS
        + member[:, None] * ROW_WORDS
        + word[None, :]
    )
    ring_row = RING_START + lease * 5 + 1 + pos % CR
    proposal_row = PROPOSAL_START + lease * Q + pos - committed
    ring_k_word = ring_row[:, None] * ROW_WORDS + word[None, :]
    proposal_k_word = proposal_row[:, None] * ROW_WORDS + word[None, :]
    value_mask = mapped[:, None] & word_ok[None, :]
    host_mask = cached[:, None] & word_ok[None, :]
    ring_mask = from_ring[:, None] & word_ok[None, :]
    proposal_mask = from_proposal[:, None] & word_ok[None, :]
    host_k = tl.load(Hot + host_k_word, mask=host_mask, other=0)
    host_v = tl.load(Hot + host_v_word, mask=host_mask, other=0)
    ring_k = tl.load(FullK + ring_k_word, mask=ring_mask, other=0)
    ring_v = tl.load(FullV + ring_k_word, mask=ring_mask, other=0)
    proposal_k = tl.load(FullK + proposal_k_word, mask=proposal_mask, other=0)
    proposal_v = tl.load(FullV + proposal_k_word, mask=proposal_mask, other=0)
    key = tl.where(
        cached[:, None],
        host_k,
        tl.where(from_ring[:, None], ring_k, proposal_k),
    )
    value = tl.where(
        cached[:, None],
        host_v,
        tl.where(from_ring[:, None], ring_v, proposal_v),
    )

    out_row = row * 2052 + 1 + col
    out_k_word = out_row[:, None] * ROW_WORDS + word[None, :]
    out_v_word = (PLANE_ROWS + out_row[:, None]) * ROW_WORDS + word[None, :]
    tl.store(Compact + out_k_word, key, mask=value_mask)
    tl.store(Compact + out_v_word, value, mask=value_mask)

    # The table is zeroed by the wrapper once per call. If duplicate positions
    # occur, every candidate compact row contains identical raw K/V bytes; an
    # atomic exchange may select any of them without changing attention input.
    if word_tile == 0:
        tl.atomic_xchg(
            Table + row * CAPACITY + pos,
            out_row.to(tl.int32),
            sem="relaxed",
            mask=mapped,
        )
        if tl.sum(unresolved.to(tl.int32), axis=0) > 0:
            tl.atomic_add(
                Errors + lease,
                tl.sum(unresolved.to(tl.int32), axis=0),
                sem="relaxed",
            )


class PackedVerifyCache:
    """Per-lease packed-C4 hot cache for graph-able target verify.

    Args:
        host_slabs: pinned CPU ``uint8`` slab shaped
            ``[lease, layer, C4_block, 8*heads*head_dim]``. A record stores all
            four K token rows followed by all four V token rows.
        device: device for cache state and compact output, normally CUDA.
        heads: local KV-head count in each raw token row.
        head_dim: per-head dimension. The row byte count must be 8-byte aligned.
        verify_width: fixed number of target query rows per request.
        hot_blocks: packed C4 slots per layer and lease.
        fifo: evict in circular slot order while protecting the current hits.
        refetch_stats: allocate ``miss_bytes[layer, lease]`` device counters.

    ``gather`` takes one committed length and physical lease slot per request.
    Its ``raw_indices`` has ``verify_width`` contiguous 2051-column query rows per
    request, with lengths starting at ``committed+1``. It mutates and
    returns ``(compact_uint8, table)``. For each selected valid position, the
    compact record is at ``row*2052 + 1 + column`` and the position table maps
    that absolute token position to the compact row.
    """

    def __init__(
        self,
        host_slabs: torch.Tensor,
        device,
        *,
        heads: int,
        head_dim: int,
        verify_width: int = 2,
        refetch_stats: bool = False,
        hot_blocks: int | None = None,
        fifo: bool = False,
        demand_map: bool = False,
    ):
        if (
            host_slabs.device.type != "cpu"
            or host_slabs.dtype != torch.uint8
            or host_slabs.ndim != 4
            or not host_slabs.is_contiguous()
        ):
            raise ValueError(
                "host_slabs must be a contiguous CPU uint8 [lease,layer,block,bytes] tensor"
            )
        if heads <= 0 or head_dim <= 0:
            raise ValueError("positive head geometry required")
        self.device = torch.device(device)
        if self.device.type == "cuda" and self.device.index is None:
            self.device = torch.device("cuda", torch.cuda.current_device())
        self.host_slabs = host_slabs
        self.num_leases, self.num_layers, self.num_blocks, item_bytes = host_slabs.shape
        self.heads, self.head_dim = heads, head_dim
        self.capacity = self.num_blocks * _C4
        self.row_bytes = heads * head_dim
        self.item_bytes = _C4 * 2 * self.row_bytes
        if item_bytes != self.item_bytes or self.row_bytes % 8:
            raise ValueError(
                "packed host item must be four K plus four V rows, 8-byte aligned"
            )
        if self.device.type == "cuda" and not host_slabs.is_pinned():
            raise ValueError("CUDA UVA reads require pinned host_slabs")

        self.hot_blocks = _HOT_BLOCKS if hot_blocks is None else hot_blocks
        self.fifo = fifo
        self.row_words = self.row_bytes // 8
        self.item_words = self.item_bytes // 8
        self.verify_width = verify_width
        max_selected = verify_width * (_BLOCK_TOPK + _EXTRA_COLUMNS)
        if verify_width not in (2, 3, 4, 5) or max_selected > self.hot_blocks:
            raise ValueError("verify query union must fit the per-lease hot cache")
        self.block_u = triton.next_power_of_2(max_selected)
        dev = self.device
        i32 = dict(dtype=torch.int32, device=dev)

        self.pages = None
        shape = self.num_layers, self.num_leases, self.hot_blocks, self.item_bytes
        if demand_map:
            if not (dev.type == "cuda" and fifo and self.hot_blocks >= self.num_blocks):
                raise ValueError("on-demand verify backing requires CUDA DIRECT addressing")
            from .verify_pages import DirectVerifyPages

            self.pages = DirectVerifyPages(*shape, dev)
            self.hot = self.pages.tensor
        else:
            self.hot = torch.empty(shape, dtype=torch.uint8, device=dev)
        self.blk_slot = torch.full(
            (self.num_layers, self.num_leases, self.num_blocks), -1, **i32
        )
        self.slot_blk = torch.full(
            (self.num_layers, self.num_leases, self.hot_blocks), -1, **i32
        )
        self.mark = torch.full_like(self.slot_blk, -1)
        if fifo:
            self.lru = torch.empty(0, **i32)
        else:
            initial_lru = torch.arange(self.hot_blocks, **i32)
            self.lru = initial_lru.view(1, 1, 1, -1).expand(
                self.num_layers, 2, self.num_leases, self.hot_blocks
            ).clone()
        self.eviction_state = torch.zeros((self.num_layers, self.num_leases), **i32)
        self.step = torch.zeros((self.num_layers, self.num_leases), **i32)
        self.plan_src = torch.zeros(
            (self.num_leases, self.block_u), **i32
        )
        self.plan_dst = torch.zeros_like(self.plan_src)
        self.plan_n = torch.zeros(self.num_leases, **i32)
        self.uniq = torch.zeros_like(self.plan_src)
        self.victim = torch.zeros_like(self.plan_src)
        self.errors = torch.zeros(
            (self.num_layers, self.num_leases), **i32
        )
        self._stats_dummy = torch.zeros(self.num_leases, dtype=torch.int64, device=dev)
        self.miss_bytes = (
            torch.zeros(
                (self.num_layers, self.num_leases), dtype=torch.int64, device=dev
            )
            if refetch_stats
            else None
        )

    def reset(self, slot: int) -> None:
        """Forget one physical lease before that slot is assigned to a new request."""
        if not 0 <= slot < self.num_leases:
            raise ValueError("physical lease slot is out of range")
        self.blk_slot[:, slot].fill_(-1)
        self.slot_blk[:, slot].fill_(-1)
        self.mark[:, slot].fill_(-1)
        if not self.fifo:
            self.lru[:, :, slot].copy_(
                torch.arange(self.hot_blocks, dtype=torch.int32, device=self.device)
            )
        self.eviction_state[:, slot].zero_()
        self.errors[:, slot].zero_()
        if self.miss_bytes is not None:
            self.miss_bytes[:, slot].zero_()

    def gather(
        self,
        layer_idx: int,
        raw_indices: torch.Tensor,
        slots: torch.Tensor,
        lengths: torch.Tensor,
        real: torch.Tensor,
        full_k_uint8: torch.Tensor,
        full_v_uint8: torch.Tensor,
        ring_start: int,
        proposal_start: int,
        compact_uint8: torch.Tensor,
        table: torch.Tensor,
    ):
        """Resolve a fixed-width verify batch without host synchronization.

        ``slots`` and ``lengths`` have one entry per request; ``real`` is a
        device scalar containing the number of real requests in a possibly
        padded graph batch. ``ring_start`` and ``proposal_start`` are raw-pool
        row offsets. Each lease reserves five ring rows and verify_width proposal rows.

        The first 2048 raw columns must be expanded C4 selections (four ordered
        tokens per C4 record); the final three columns are individual pending
        positions. Repeated valid C4 selections are deduplicated for cache fill,
        while every valid raw column is written to its own compact position.
        """
        if not 0 <= layer_idx < self.num_layers:
            raise ValueError("layer_idx is out of range")
        if raw_indices.ndim != 2 or raw_indices.shape[1] != _TOPK_COLUMNS:
            raise ValueError("raw_indices must have 2051 columns per query")
        rows = raw_indices.shape[0]
        requests, remainder = divmod(rows, self.verify_width)
        if remainder or not 1 <= requests <= self.num_leases:
            raise ValueError("raw_indices must contain verify_width rows per bounded lease")
        if slots.shape != (requests,) or lengths.shape != (requests,):
            raise ValueError("slots and lengths must have one value per request")
        if real.numel() != 1:
            raise ValueError("real must be a one-element device tensor")
        if (
            raw_indices.dtype != torch.int32
            or slots.dtype != torch.int32
            or lengths.dtype not in (torch.int32, torch.int64)
            or real.dtype != torch.int32
        ):
            raise ValueError("indices/slots/real must be int32 and lengths integer")
        tensors = (raw_indices, slots, lengths, real)
        if any(t.device != self.device for t in tensors):
            raise ValueError("device metadata must share the cache device")
        if not raw_indices.is_contiguous() or not slots.is_contiguous():
            raise ValueError("raw_indices and slots must be contiguous")
        if not lengths.is_contiguous() or not real.is_contiguous():
            raise ValueError("lengths and real must be contiguous")
        for name, tensor in (("full_k_uint8", full_k_uint8), ("full_v_uint8", full_v_uint8)):
            if (
                tensor.device != self.device
                or tensor.dtype != torch.uint8
                or tensor.ndim != 3
                or tuple(tensor.shape[1:]) != (self.heads, self.head_dim)
                or not tensor.is_contiguous()
            ):
                raise ValueError(f"{name} must be contiguous uint8 [rows,heads,dim]")
        if full_k_uint8.shape != full_v_uint8.shape:
            raise ValueError("full K and V backing shapes differ")
        if (
            compact_uint8.device != self.device
            or compact_uint8.dtype != torch.uint8
            or compact_uint8.ndim != 4
            or compact_uint8.shape[0] != 2
            or compact_uint8.shape[1] < rows * 2052
            or tuple(compact_uint8.shape[2:]) != (self.heads, self.head_dim)
            or not compact_uint8.is_contiguous()
        ):
            raise ValueError("compact_uint8 must be contiguous [2,rows*2052,heads,dim]")
        if (
            table.device != self.device
            or table.dtype != torch.int32
            or table.ndim != 2
            or table.shape[0] < rows
            or table.shape[1] != self.capacity
            or not table.is_contiguous()
        ):
            raise ValueError("table must be contiguous int32 [rows,host_capacity_tokens]")
        if not isinstance(ring_start, int) or not isinstance(proposal_start, int):
            raise TypeError("ring_start and proposal_start must be Python row offsets")

        # The position table is an output workspace and must not retain a
        # previous verify selection. This is a fixed-shape CUDA graph operation.
        table[:rows].zero_()
        if self.miss_bytes is None:
            miss_bytes = self._stats_dummy
            track_stats = False
        else:
            miss_bytes = self.miss_bytes[layer_idx]
            track_stats = True

        _resolve_verify_kernel[(requests,)](
            raw_indices,
            raw_indices.stride(0),
            slots,
            lengths,
            self.blk_slot[layer_idx],
            self.slot_blk[layer_idx],
            self.mark[layer_idx],
            self.lru if self.fifo else self.lru[layer_idx],
            self.eviction_state[layer_idx],
            self.plan_src,
            self.plan_dst,
            self.plan_n,
            self.uniq,
            self.victim,
            self.step[layer_idx],
            real,
            miss_bytes,
            MAXB=self.num_blocks,
            HOT=self.hot_blocks,
            NR=self.num_leases,
            BLOCK_U=self.block_u,
            KB=_BLOCK_TOPK,
            Q=self.verify_width,
            CR=_C4,
            XT=_EXTRA_COLUMNS,
            BH=_LRU_TILE,
            ITEM_BYTES=self.item_bytes,
            TRACK_STATS=track_stats,
            FIFO=self.fifo,
            DIRECT=self.fifo and self.hot_blocks >= self.num_blocks,
            num_warps=8,
        )

        host_address = self.host_slabs.data_ptr()
        hot_layer = self.hot[layer_idx].view(torch.int64)
        _copy_packed_plan_kernel[(
            requests,
            _COPY_PROGRAMS,
            triton.cdiv(self.item_words, _WORD_TILE),
        )](
            self.plan_src,
            self.plan_dst,
            self.plan_n,
            slots,
            real,
            host_address,
            hot_layer,
            BLOCK_U=self.block_u,
            HOT=self.hot_blocks,
            NUM_LAYERS=self.num_layers,
            NUM_BLOCKS=self.num_blocks,
            LAYER=layer_idx,
            ITEM_WORDS=self.item_words,
            PER_PROGRAM=_COPY_RECORDS,
            WORD_TILE=_WORD_TILE,
            num_warps=4,
        )

        compact_columns = _COMPACT_COLUMNS
        compact_word_tile = min(_WORD_TILE, triton.next_power_of_2(self.row_words))
        if self.pages is not None and self.verify_width == 4 and self.row_words == 64:
            # SM89 four-row DIRECT: use two word tiles per 512-byte row.
            # Only tile zero updates the position table and error counts.
            compact_columns, compact_word_tile = 8, 32
        _compact_verify_kernel[(
            rows,
            triton.cdiv(_TOPK_COLUMNS, compact_columns),
            triton.cdiv(self.row_words, compact_word_tile),
        )](
            raw_indices,
            raw_indices.stride(0),
            slots,
            lengths,
            self.blk_slot[layer_idx],
            hot_layer,
            full_k_uint8.view(torch.int64),
            full_v_uint8.view(torch.int64),
            compact_uint8.view(torch.int64),
            table,
            self.errors[layer_idx],
            real,
            ring_start,
            proposal_start,
            self.num_blocks,
            self.hot_blocks,
            self.verify_width,
            _C4,
            _TOPK_COLUMNS,
            self.capacity,
            self.row_words,
            self.item_words,
            compact_uint8.shape[1],
            compact_columns,
            compact_word_tile,
            num_warps=4,
        )
        return compact_uint8, table
