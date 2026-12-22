"""A compact, vocabulary-parallel BF16 head for Qwen4 MTP."""

import bisect
import json
import logging
import os
from pathlib import Path

import torch
from sglang.srt.layers.vocab_parallel_embedding import ParallelLMHead
from sglang.srt.runtime_context import get_lora, get_parallel, get_spec

from sglang_qsa_hisparse import scope
from sglang_qsa_hisparse.features import HISPARSE
from sglang_qsa_hisparse.patching import patch


logger = logging.getLogger(__name__)


def _read_token_ids(path, vocab_size):
    ids = json.loads(Path(path).read_text())
    if (
        not isinstance(ids, list)
        or not 1 <= len(ids) < vocab_size
        or any(type(token) is not int or not 0 <= token < vocab_size for token in ids)
        or len(set(ids)) != len(ids)
    ):
        raise ValueError("Qwen4 draft vocabulary must be a JSON list of unique in-range token IDs")
    return sorted(ids)


def _copy_head_rows(source, compact, ids):
    weight = source.weight
    tp_size = source.tp_size
    rank = source.tp_group.rank_in_group if tp_size > 1 else 0
    shard_rows = weight.shape[0]
    cuts = [bisect.bisect_left(ids, idx * shard_rows) for idx in range(tp_size + 1)]
    max_rows = max(end - start for start, end in zip(cuts, cuts[1:]))
    local_ids = ids[cuts[rank]:cuts[rank + 1]]
    indices = torch.tensor(local_ids, device=weight.device, dtype=torch.long) - rank * shard_rows
    packed = weight.new_zeros((max_rows, weight.shape[1]))
    packed[:len(local_ids)].copy_(weight.index_select(0, indices))
    if tp_size == 1:
        gathered = packed
    else:
        gathered = weight.new_empty((tp_size * max_rows, weight.shape[1]))
        source.tp_group.all_gather_into_tensor(gathered, packed)

    start = compact.shard_indices.org_vocab_start_index
    end = compact.shard_indices.org_vocab_end_index
    rows = []
    for compact_id in range(start, end):
        owner = ids[compact_id] // shard_rows
        rows.append(owner * max_rows + compact_id - cuts[owner])
    compact.weight.zero_()
    compact.weight[:len(rows)].copy_(
        gathered.index_select(0, torch.tensor(rows, device=weight.device, dtype=torch.long))
    )


@patch(
    "sglang.srt.speculative.eagle_worker_v2.EagleDraftWorker.init_lm_head",
    "after",
    feature=HISPARSE,
    row="D03",
    reason="Score a configured token subset in the BF16 draft head with native EAGLE token remapping.",
)
@torch.no_grad()
def _compact_draft_head(_result, worker):
    path = os.environ.get("SGLANG_QSA_MTP_DRAFT_VOCAB")
    if not path or not scope.target_model_active():
        return

    from sglang.srt.models.qwen4_exp_mtp import Qwen4ExpForCausalLMMTP

    config = get_spec()
    parallel = get_parallel()
    model = worker.draft_runner.model
    target_head = worker.target_worker.model_runner.model.lm_head
    if (
        config.speculative_algorithm != "EAGLE"
        or not isinstance(model, Qwen4ExpForCausalLMMTP)
        or config.speculative_token_map is not None
        or config.speculative_use_rejection_sampling
        or parallel.pp_size != 1
        or parallel.attn_dp_size != 1
        or get_lora().enable_lora
        or model.lm_head is not target_head
        or type(target_head) is not ParallelLMHead
        or target_head.use_attn_tp_group
        or target_head.tp_size != parallel.tp_size
        or target_head.num_embeddings != target_head.org_vocab_size
        or target_head.bias is not None
        or target_head.weight.dtype != torch.bfloat16
        or not target_head.weight.is_cuda
    ):
        raise ValueError("Qwen4 compact draft vocabulary requires a shared, unquantized BF16 EAGLE head without PP, DP attention, LoRA, or rejection sampling")

    weight = target_head.weight
    ids = _read_token_ids(path, target_head.org_vocab_size)
    with torch.device(weight.device):
        compact = ParallelLMHead(len(ids), weight.shape[1], params_dtype=weight.dtype)
    _copy_head_rows(target_head, compact, ids)
    if (
        os.environ.get("SGLANG_QSA_TP1_INT8_DRAFT_HEAD") == "1"
        and os.environ.get("SGLANG_QSA_HISPARSE_V3") == "p2-offload"
        and parallel.tp_size == 1
        and compact.weight.shape[1] == 2048
        and compact.weight.shape[0] % 8 == 0
        and torch.cuda.get_device_capability(weight.device) == (8, 9)
    ):
        from sglang_qsa_hisparse.kernels.ada_draft_head import quantize_draft_head

        compact._qsa_int8_draft_head = quantize_draft_head(compact.weight)
        logger.info("Qwen4 MTP uses INT8 for the compact proposal head")

    # The native EAGLE worker maps compact proposal indices back to target IDs.
    # Leave the original shared object and target logits processor untouched.
    model.lm_head = compact
    model.logits_processor.vocab_size = len(ids)
    if (
        os.environ.get("SGLANG_QSA_TP1_MTP_EXTEND_LAST") == "1"
        and os.environ.get("SGLANG_QSA_HISPARSE_V3") == "p2-offload"
        and os.environ.get("SGLANG_QSA_TP1_ORDERED_ATTENTION") == "1"
        and parallel.tp_size == parallel.attn_cp_size == parallel.moe_ep_size == 1
        and (model.hidden_size, model.hc_count) == (2048, 4)
        and config.speculative_eagle_topk == 1
        and config.speculative_num_steps == 3
        and torch.cuda.get_device_capability(weight.device) == (8, 9)
    ):
        # Only the single-layer MTP wrapper consumes both outputs by select_index.
        model.model._qsa_extend_last = True
        logger.info("Qwen4 MTP enabled selected-row QSA and routed experts for draft extend")
    worker.hot_token_id = torch.tensor(ids, device=weight.device, dtype=torch.long)
    logger.info("Qwen4 MTP draft head: %d tokens (full target head: %d)", len(ids), target_head.org_vocab_size)
