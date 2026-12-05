"""CPU reference for QSA target-verify KV gathering across C4 boundaries."""

import pytest
import torch

from sglang_qsa_hisparse.hisparse.speculative import gather_verify_kv


def _record(block: int, heads: int, head_dim: int) -> torch.Tensor:
    count = 4 * heads * head_dim
    offsets = torch.arange(count, dtype=torch.int64)
    k = ((block * 29 + offsets * 3 + 1) % 251).to(torch.uint8)
    v = ((block * 43 + offsets * 5 + 7) % 251).to(torch.uint8)
    return torch.cat((k, v))


def _reference_rows(
    positions: list[int],
    committed_length: int,
    host_records: torch.Tensor,
    ring_k: torch.Tensor,
    ring_v: torch.Tensor,
    proposal_k: torch.Tensor,
    proposal_v: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    heads, head_dim = ring_k.shape[1:]
    plane_bytes = heads * head_dim
    k_rows, v_rows = [], []
    complete_end = committed_length // 4 * 4
    for position in positions:
        if position < complete_end:
            record = host_records[position // 4]
            token = position % 4
            k_rows.append(record[: 4 * plane_bytes].view(4, heads, head_dim)[token])
            v_rows.append(
                record[4 * plane_bytes :].view(4, heads, head_dim)[token]
            )
        elif position < committed_length:
            slot = 1 + position % 4
            k_rows.append(ring_k[slot])
            v_rows.append(ring_v[slot])
        else:
            row = position - committed_length
            k_rows.append(proposal_k[row])
            v_rows.append(proposal_v[row])
    return torch.stack(k_rows), torch.stack(v_rows)


@pytest.mark.parametrize("heads", [1, 2])
def test_one_query_gathers_only_valid_host_blocks_and_keeps_order(heads):
    head_dim = 3
    committed_length = 11
    host_records = torch.stack(
        [_record(block, heads, head_dim) for block in range(4)]
    )
    ring_k = torch.full((5, heads, head_dim), 251, dtype=torch.uint8)
    ring_v = torch.full((5, heads, head_dim), 252, dtype=torch.uint8)
    for position in range(8, committed_length):
        slot = 1 + position % 4
        ring_k[slot].fill_(position + 31)
        ring_v[slot].fill_(position + 61)
    proposal_k = torch.stack(
        [torch.full((heads, head_dim), 101 + row, dtype=torch.uint8) for row in range(2)]
    )
    proposal_v = torch.stack(
        [torch.full((heads, head_dim), 151 + row, dtype=torch.uint8) for row in range(2)]
    )

    # q0 ends before proposal position 12; q1 can see it. Position 18 is
    # future in both rows, and -1 is the indexer's padding sentinel.
    raw_topk = torch.tensor([4, 0, 8, 11, 4, 12, -1, 18], dtype=torch.int32)
    record_bytes = 8 * heads * head_dim
    for query_length, expected_positions in (
        (12, [4, 0, 8, 11, 4]),
        (13, [4, 0, 8, 11, 4, 12]),
    ):
        positions, got_k, got_v, h2d_bytes = gather_verify_kv(
            raw_topk,
            query_length,
            committed_length,
            host_records,
            ring_k,
            ring_v,
            proposal_k,
            proposal_v,
        )
        expected_k, expected_v = _reference_rows(
            expected_positions,
            committed_length,
            host_records,
            ring_k,
            ring_v,
            proposal_k,
            proposal_v,
        )

        assert positions.tolist() == expected_positions
        assert torch.equal(got_k, expected_k)
        assert torch.equal(got_v, expected_v)
        # The selected old positions use complete blocks 0 and 1, with block 1
        # duplicated in the row. Each record is transferred once.
        assert h2d_bytes == 2 * record_bytes
