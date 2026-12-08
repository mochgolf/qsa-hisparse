"""Graph-safe ordered radix selection for TP1 QSA decode on Ada."""

from pathlib import Path

import torch
from sglang.kernels.jit.utils import cache_once, load_jit


@cache_once
def _decode_topk_module():
    source = Path(__file__).parent / "csrc" / "ada_qsa_topk" / "decode.cuh"
    return load_jit(
        "qsa_stable_decode_topk",
        cuda_files=[str(source)],
        cuda_wrappers=[("stable_decode_topk", "QsaStableDecodeTopK::run")],
    )


def stable_decode_topk_512(scores, lengths):
    """Select the top 512 in index order, breaking score ties by smaller index."""
    output = scores.new_empty((scores.shape[0], 512), dtype=torch.int32)
    if scores.shape[0]:
        _decode_topk_module().stable_decode_topk(scores, lengths, output)
    return output
