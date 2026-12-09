#!/usr/bin/env python3
"""Generate the activation manifest from docs/patch-inventory.md.

The manifest lists, per inventory row, the patches and attachments a feature
must declare. Activation requires the declared set for each requested
feature to equal the manifest exactly, so a missing patch module, a missing
row, or an extra undeclared hook fails closed. Rows that need several hook
types or name new members are completed by OVERRIDES below.

    tools/manifest.py          # write src/sglang_qsa_hisparse/manifest.json
    tools/manifest.py --check  # fail if the file is stale
"""

import argparse
import json
import re
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
INVENTORY = REPO / "docs" / "patch-inventory.md"
OUT = REPO / "src" / "sglang_qsa_hisparse" / "manifest.json"
HOOK_TYPES = ("before", "after", "around", "replace")
BACKEND = "sglang.srt.layers.attention.qwen_sparse_attn_backend.QwenSparseAttnBackend"

OVERRIDES = {
    "D14": {
        "patches": [
            {"target": "sglang.srt.managers.scheduler.Scheduler._forward_isolation", "hook_type": "around"},
            {"target": "sglang.srt.speculative.eagle_worker_v2.EAGLEWorkerV2.verify", "hook_type": "after"},
            {"target": "sglang.srt.managers.utils.GenerationBatchResult.copy_to_cpu", "hook_type": "around"},
        ],
    },
    "D16": {
        "patches": [
            {"target": "sglang.srt.speculative.eagle_draft_cuda_graph_runner.EAGLEDraftCudaGraphRunner.execute", "hook_type": "around"},
            {"target": "sglang.kernels.ops.memory.small_copy.try_small_copy", "hook_type": "around"},
        ],
    },
    "D17": {
        "patches": [
            {"target": "sglang.srt.model_executor.runner.decode_cuda_graph_runner.DecodeCudaGraphRunner.capture_one_shape", "hook_type": "around"},
            {"target": "sglang.srt.model_executor.runner.decode_cuda_graph_runner.DecodeCudaGraphRunner._resolve_lora_variant", "hook_type": "around"},
        ],
    },
    "E08": {
        "patches": [
            {"target": "sglang.srt.models.qwen4_exp.Qwen4ExpForConditionalGeneration.load_weights", "hook_type": "replace"},
            {"target": "sglang.srt.models.qwen3_5.Qwen3_5GatedDeltaNet.finalize_fused_in_proj", "hook_type": "after"},
        ]
    },
    "H08": {
        "patches": [
            {"target": "sglang.srt.layers.hyperconnection.GatedResidual.mix", "hook_type": "around"},
            {"target": "sglang.srt.layers.hyperconnection.GatedResidual.combine_and_normalize", "hook_type": "around"},
        ]
    },
    "K03": {
        "patches": [
            {"target": "sglang.srt.mem_cache.qsa_kv_pool.QSATokenToKVPool.__init__", "hook_type": "around"},
            {"target": "sglang.srt.mem_cache.memory_pool.HybridLinearKVPool.__init__", "hook_type": "before"},
        ]
    },
    # Deviation D6: the replay scope around execute, finish in the v0.5.21 seam.
    "G03": {
        "patches": [
            {"target": "sglang.srt.model_executor.runner.decode_cuda_graph_runner.DecodeCudaGraphRunner.execute", "hook_type": "around"},
            {"target": "sglang.srt.model_executor.runner.decode_cuda_graph_runner.DecodeCudaGraphRunner._process_output_after_replay", "hook_type": "after"},
        ]
    },
    "Q01": {
        "patches": [
            {"target": "sglang.srt.layers.attention.qwen_sparse_attn_backend._resolve_flash_attn_varlen_func", "hook_type": "replace"},
        ],
        # HookRegistry's REPLACE wrapper drops lru_cache's cache_clear (inventory G5).
        "attach": [
            {"owner": "sglang.srt.layers.attention.qwen_sparse_attn_backend._resolve_flash_attn_varlen_func", "name": "cache_clear"},
        ],
    },
    # The runtime turns the pin's fused #40972 KV path off (reference _fused_kv_eligible).
    "Q03": {
        "patches": [{"target": f"{BACKEND}.__init__", "hook_type": "after"}],
        "attach": [{"owner": BACKEND, "name": "_fused_kv_eligible"}],
    },
    "Q04": {
        "attach": [
            {"owner": BACKEND, "name": "_kv_descales"},
            {"owner": BACKEND, "name": "_kv_descale_kwargs"},
            {"owner": BACKEND, "name": "_store_kv"},
        ]
    },
    "Q09": {
        "attach": [
            {"owner": BACKEND, "name": "_qsa_local_head_shape"},
            {"owner": BACKEND, "name": "_ensure_fa2_graph_wrapper"},
            {"owner": BACKEND, "name": "_can_run_fa2_graph"},
        ]
    },
    # Production's NUMA interleave switch (eec9df4723).
    "U02": {"attach": [{"owner": "sglang.srt.environ.Envs", "name": "SGLANG_NUMA_INTERLEAVE"}]},
}

FRAMEWORK_ROWS = {
    "FW1": {
        "feature": "framework",
        "patches": [
            {
                "target": "sglang.srt.managers.scheduler.configure_scheduler_process",
                "hook_type": "before",
            }
        ],
        "attach": [],
    }
}


def build() -> dict:
    rows: dict = {}
    for line in INVENTORY.read_text().splitlines():
        match = re.match(r"^\| ([A-Z]+\d+[a-z]?) \|", line)
        if not match:
            continue
        cells = [c.strip() for c in line.strip().strip("|").split("|")]
        if len(cells) < 9 or cells[0] in rows or cells[0] in FRAMEWORK_ROWS:
            continue  # Appendix tables repeat IDs with fewer columns.
        row, feature_cell, target_cell, hook_cell = cells[0], cells[3], cells[4], cells[5]
        feature = feature_cell.split(":")[0].split(" ")[0].strip("*")
        if feature not in ("model_compat", "hisparse"):
            continue
        entry = {"feature": feature, "patches": [], "attach": []}
        if row in OVERRIDES:
            entry.update(OVERRIDES[row])
        else:
            kind = hook_cell.split(":")[0].split(" ")[0].strip(".,(")
            targets = re.findall(r"`(sglang\.[A-Za-z0-9_.]+)`", target_cell)
            if kind in HOOK_TYPES:
                if len(targets) != 1:
                    raise SystemExit(f"{row}: expected one target, found {targets}")
                entry["patches"] = [{"target": targets[0], "hook_type": kind}]
            elif kind not in ("moved/owned", "moved", "none"):
                raise SystemExit(f"{row}: unknown hook kind {kind!r}")
        if entry["patches"] or entry["attach"]:
            rows[row] = entry
    rows.update(FRAMEWORK_ROWS)
    return {"source": "docs/patch-inventory.md", "rows": dict(sorted(rows.items()))}


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    text = json.dumps(build(), indent=2) + "\n"
    if args.check:
        if not OUT.exists() or OUT.read_text() != text:
            print("manifest.json is stale; run tools/manifest.py", file=sys.stderr)
            return 1
        return 0
    OUT.write_text(text)
    rows = json.loads(text)["rows"]
    print(f"wrote {len(rows)} rows to {OUT.relative_to(REPO)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
