import json
from types import SimpleNamespace

import pytest
import torch

from sglang_qsa_hisparse.patches.hisparse.draft_vocab import _copy_head_rows, _read_token_ids


@pytest.mark.parametrize("ids", [[1, 1], [16], [0, True], []])
def test_invalid_draft_vocabulary(tmp_path, ids):
    path = tmp_path / "tokens.json"
    path.write_text(json.dumps(ids))
    with pytest.raises(ValueError, match="unique in-range"):
        _read_token_ids(path, 16)


def test_remap_draft_vocabulary_across_unbalanced_target_shards(tmp_path):
    path = tmp_path / "tokens.json"
    path.write_text("[13, 0, 5, 4, 2]")
    ids = _read_token_ids(path, 16)
    weights = torch.arange(32, dtype=torch.bfloat16).reshape(16, 2)
    original = weights.clone()

    def pack_shard(rank):
        picked = [token for token in ids if token // 8 == rank]
        shard = torch.zeros((4, 2), dtype=weights.dtype)
        shard[:len(picked)] = weights[picked]
        return shard

    compact_rows = []
    for rank in (0, 1):
        def all_gather(output, local):
            torch.testing.assert_close(local, pack_shard(rank), rtol=0, atol=0)
            output.copy_(torch.cat([pack_shard(0), pack_shard(1)]))

        old = SimpleNamespace(
            weight=weights[rank * 8:(rank + 1) * 8],
            tp_size=2,
            tp_group=SimpleNamespace(rank_in_group=rank, all_gather_into_tensor=all_gather),
        )
        start, end = rank * 3, min((rank + 1) * 3, len(ids))
        new = SimpleNamespace(
            weight=torch.full((3, 2), -1, dtype=weights.dtype),
            shard_indices=SimpleNamespace(
                org_vocab_start_index=start, org_vocab_end_index=end,
            ),
        )
        _copy_head_rows(old, new, ids)
        compact_rows.append(new.weight)
    assert ids == [0, 2, 4, 5, 13]
    assert torch.equal(torch.cat(compact_rows)[:len(ids)], weights[ids])
    assert torch.equal(compact_rows[-1][-1], torch.zeros(2))
    assert torch.equal(weights, original)
