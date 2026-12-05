"""Small CPU-host gather for QSA target-verify KV rows."""

import torch


def gather_verify_kv(
    indices: torch.Tensor,
    query_length: int,
    committed_length: int,
    host_records: torch.Tensor,
    ring_k: torch.Tensor,
    ring_v: torch.Tensor,
    proposal_k: torch.Tensor,
    proposal_v: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, int]:
    """Gather one query's selected raw K/V rows without materializing its prefix.

    ``indices`` contains absolute token positions. Positions outside
    ``[0, query_length)`` are ignored. Old complete C4 blocks come from the CPU
    records (four K rows followed by four V rows); the current committed
    partial block comes from ring slots ``1 + position % 4``; verify proposals
    come from proposal row ``position - committed_length``.

    Only unique old C4 blocks referenced by this query are copied to the ring
    device. ``h2d_bytes`` counts those uint8 KV record bytes; it does not count
    position metadata.
    """
    if indices.ndim != 1:
        raise ValueError("verify indices must be one raw top-k row")
    if query_length < 0 or committed_length < 0 or query_length < committed_length:
        raise ValueError("query_length must be at least committed_length >= 0")
    if host_records.device.type != "cpu" or host_records.dtype != torch.uint8:
        raise ValueError("host_records must be a CPU uint8 tensor")
    if host_records.ndim != 2:
        raise ValueError("host_records must have shape [C4 blocks, packed bytes]")
    if ring_k.dtype != torch.uint8 or ring_v.dtype != torch.uint8:
        raise ValueError("ring K/V must use uint8 storage")
    if ring_k.ndim != 3 or ring_k.shape[0] != 5 or ring_k.shape != ring_v.shape:
        raise ValueError("ring K/V must have matching shape [5, heads, head_dim]")
    if proposal_k.dtype != torch.uint8 or proposal_v.dtype != torch.uint8:
        raise ValueError("proposal K/V must use uint8 storage")
    if proposal_k.ndim != 3 or proposal_k.shape != proposal_v.shape:
        raise ValueError("proposal K/V must have matching shape [rows, heads, head_dim]")
    if proposal_k.shape[1:] != ring_k.shape[1:]:
        raise ValueError("proposal and ring K/V geometries must match")
    if proposal_k.device != ring_k.device or proposal_v.device != ring_v.device:
        raise ValueError("proposal and ring K/V must be on matching devices")
    if ring_k.device != ring_v.device:
        raise ValueError("ring K/V must be on the same device")

    heads, head_dim = ring_k.shape[1:]
    plane_bytes = heads * head_dim
    record_bytes = 8 * plane_bytes
    if host_records.shape[1] != record_bytes:
        raise ValueError(
            f"packed C4 records must contain {record_bytes} bytes, "
            f"got {host_records.shape[1]}"
        )

    positions_cpu = indices.detach().to(device="cpu", dtype=torch.int64)
    valid_positions = positions_cpu[
        (positions_cpu >= 0) & (positions_cpu < query_length)
    ]
    complete_committed_end = (committed_length // 4) * 4
    host_mask = valid_positions < complete_committed_end
    ring_mask = (valid_positions >= complete_committed_end) & (
        valid_positions < committed_length
    )
    proposal_mask = valid_positions >= committed_length

    host_positions = valid_positions[host_mask]
    host_blocks = torch.unique(host_positions // 4, sorted=True)
    if host_blocks.numel() and int(host_blocks[-1]) >= host_records.shape[0]:
        raise IndexError("a selected committed C4 block is missing from host_records")

    copied_records = host_records.index_select(0, host_blocks).to(device=ring_k.device)
    h2d_bytes = int(copied_records.numel())

    positions_device = valid_positions.to(device=ring_k.device)
    gathered_k_uint8 = torch.empty(
        (valid_positions.numel(), heads, head_dim),
        dtype=torch.uint8,
        device=ring_k.device,
    )
    gathered_v_uint8 = torch.empty_like(gathered_k_uint8)

    if host_positions.numel():
        host_rows = torch.searchsorted(host_blocks, host_positions // 4)
        token_rows = host_positions % 4
        packed = copied_records.view(-1, 2, 4, heads, head_dim)
        kv_rows = packed[host_rows, :, token_rows]
        output_rows = torch.nonzero(host_mask, as_tuple=False).flatten().to(
            device=ring_k.device
        )
        gathered_k_uint8.index_copy_(0, output_rows, kv_rows[:, 0])
        gathered_v_uint8.index_copy_(0, output_rows, kv_rows[:, 1])

    if ring_mask.any():
        output_rows = torch.nonzero(ring_mask, as_tuple=False).flatten().to(
            device=ring_k.device
        )
        ring_slots = (1 + valid_positions[ring_mask] % 4).to(device=ring_k.device)
        gathered_k_uint8.index_copy_(0, output_rows, ring_k.index_select(0, ring_slots))
        gathered_v_uint8.index_copy_(0, output_rows, ring_v.index_select(0, ring_slots))

    if proposal_mask.any():
        proposal_rows = valid_positions[proposal_mask] - committed_length
        if int(proposal_rows.max()) >= proposal_k.shape[0]:
            raise IndexError("a selected verify position has no proposal KV row")
        output_rows = torch.nonzero(proposal_mask, as_tuple=False).flatten().to(
            device=ring_k.device
        )
        proposal_rows = proposal_rows.to(device=ring_k.device)
        gathered_k_uint8.index_copy_(
            0, output_rows, proposal_k.index_select(0, proposal_rows)
        )
        gathered_v_uint8.index_copy_(
            0, output_rows, proposal_v.index_select(0, proposal_rows)
        )

    return positions_device, gathered_k_uint8, gathered_v_uint8, h2d_bytes
