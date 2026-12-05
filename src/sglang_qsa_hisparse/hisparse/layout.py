"""C4 byte layout shared by the single- and multi-request runtimes.

One record stores four K tokens followed by four V tokens, including every
local KV head. Logical token/index-K addresses remain in SGLang's ordinary
paged allocator.
"""

from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class QSAHiSparseGeometry:
    """Runtime KV geometry used by the opaque C4 host-cache records."""

    profile: str
    tp_size: int
    layer_count: int
    head_num: int
    head_dim: int

    C4_TOKENS = 4
    TOKEN_TOPK = 2048

    @property
    def token_bytes(self):
        return self.head_num * self.head_dim * 2

    @property
    def plane_bytes(self):
        return self.C4_TOKENS * self.head_num * self.head_dim

    @property
    def item_bytes(self):
        return self.plane_bytes * 2

    @property
    def blocks_per_selection(self):
        return self.TOKEN_TOPK // self.C4_TOKENS

    @property
    def index_width(self):
        return self.TOKEN_TOPK * self.head_num * 2

    @property
    def index_stride(self):
        return self.blocks_per_selection * 8 * self.head_num


def geometry_from_full_pool(full, layer_count=12, *, profile="legacy_tp2", tp_size=2):
    """Infer byte geometry for isolated helpers that have no model config."""
    if not full.k_buffer:
        raise ValueError("QSA raw KV pool has no attention layers")
    _, head_num, head_dim = full.k_buffer[0].shape
    return QSAHiSparseGeometry(
        profile=profile,
        tp_size=tp_size,
        layer_count=layer_count,
        head_num=head_num,
        head_dim=head_dim,
    )


def pack_c4(k, v):
    """Pack complete raw byte rows; also used by the CPU layout check."""
    if (
        k.shape != v.shape
        or k.ndim != 3
        or k.shape[-1] != 256
        or k.shape[0] % QSAHiSparseGeometry.C4_TOKENS
    ):
        raise ValueError("complete C4 K/V rows required")
    plane_bytes = QSAHiSparseGeometry.C4_TOKENS * k.shape[1] * k.shape[2]
    return torch.cat(
        (k.reshape(-1, plane_bytes), v.reshape(-1, plane_bytes)), dim=1
    )


def unpack_index(device, *, head_num=1, head_dim=256, token_topk=2048):
    """Map ordered C4 records back to token-major local KV-head rows."""
    if head_num <= 0 or head_dim != 256 or token_topk <= 0:
        raise ValueError("QSA C4 unpack geometry must use positive heads/topk and dim 256")
    rows = torch.arange(token_topk * head_num, device=device, dtype=torch.int64)
    token, head = rows // head_num, rows % head_num
    k = (token // 4) * (8 * head_num) + (token % 4) * head_num + head
    return torch.cat((k, k + 4 * head_num))


def stage_short_prefix(hot, tokens, records):
    """HiSparse's <=HOT fast path assumes a fully resident ordered prefix."""
    count = records.shape[0]
    if count <= 2048:
        hot[:count].copy_(records, non_blocking=True)
        tokens[0, :count] = torch.arange(count, dtype=torch.int32, device=hot.device)
