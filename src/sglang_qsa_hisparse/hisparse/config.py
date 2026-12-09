"""Startup contract for the bounded QSA HiSparse execution modes."""

import os

import torch

from sglang_qsa_hisparse.hisparse.layout import QSAHiSparseGeometry


def prefix_cache_options():
    try:
        mb = int(os.environ.get("SGLANG_QSA_HISPARSE_PREFIX_CACHE_MB", "0"))
        entries = int(
            os.environ.get("SGLANG_QSA_HISPARSE_PREFIX_CACHE_MAX_ENTRIES", "256")
        )
    except ValueError as error:
        raise ValueError(
            "QSA prefix host budget and entry limit must be integers"
        ) from error
    if mb < 0 or entries <= 0:
        raise ValueError(
            "QSA prefix host budget must be nonnegative and entry limit positive"
        )
    return mb * 1024 * 1024, entries


def parallel_tp_rank() -> int:
    """Tensor-parallel rank of this process.

    ``ModelRunner`` no longer carries a ``tp_rank`` attribute; the parallel
    bundle published at startup is the only source (``model_runner.py`` reads
    ``get_parallel().tp_rank`` the same way). Reading the runner attribute
    raised ``AttributeError`` during QSA runtime construction.
    """
    from sglang.srt.runtime_context import get_parallel

    return get_parallel().tp_rank


def qsa_hisparse_geometry(args, pool, model_config=None):
    """Resolve one explicitly supported P2 KV profile from the live pool."""
    hf_config = getattr(model_config, "hf_config", model_config)
    text_config = getattr(hf_config, "text_config", hf_config)
    source_model_type = getattr(text_config, "source_model_type", None)
    tp_size = getattr(args, "tp_size", None)
    if source_model_type == "qwen4_moe":
        if tp_size not in (1, 2):
            raise ValueError("QSA P2 Qwen4 requires tp_size in (1, 2)")
        expected = (10, 2 // tp_size, 256)
        profile = "qwen4_moe"
    else:
        expected = (12, 1, 256)
        profile = "legacy_tp2"
        if tp_size != 2:
            raise ValueError("QSA P2 legacy geometry requires tp_size=2")

    actual = (pool.full_layer_nums, pool.head_num, pool.head_dim)
    if actual != expected:
        raise ValueError(
            f"QSA P2 {profile} pool geometry expected {expected}, got {actual}"
        )
    return QSAHiSparseGeometry(
        profile=profile,
        tp_size=tp_size,
        layer_count=actual[0],
        head_num=actual[1],
        head_dim=actual[2],
    )


def speculative_width(args):
    algorithm = getattr(args, "speculative_algorithm", None)
    if algorithm is None:
        return 0
    steps = args.speculative_num_steps
    width = args.speculative_num_draft_tokens
    if (
        algorithm != "EAGLE"
        or args.speculative_eagle_topk != 1
        or steps not in (1, 2, 3, 4)
        or width != steps + 1
    ):
        raise ValueError("QSA P2 speculative decode requires a top-1 EAGLE chain")
    return width


def validate_configuration(
    args, pool, *, p2=False, graph=False, strict=True, model_config=None
):
    budget, _ = prefix_cache_options()
    if budget and not p2:
        raise ValueError("QSA host prefixes require the multi-request offload runtime")
    if graph and not p2:
        raise ValueError("only QSA P2 offload supports the bounded graph path")
    max_requests = getattr(args, "max_running_requests", None) if p2 else 1
    if p2 and max_requests not in (2, 4, 8):
        raise ValueError("QSA P2 requires max_running_requests in (2, 4, 8)")
    geometry = qsa_hisparse_geometry(args, pool, model_config) if p2 else None
    verify_width = speculative_width(args) if p2 else 0
    if verify_width and geometry.profile != "qwen4_moe":
        raise ValueError("QSA P2 speculative decode requires the Qwen4 MoE profile")
    if verify_width > 3 and (
        geometry.tp_size != 1
        or not graph
        or os.environ.get("SGLANG_QSA_TP1_VERIFY_PARITY") != "1"
        or not torch.cuda.is_available()
        or torch.cuda.get_device_capability() != (8, 9)
    ):
        raise ValueError("QSA P2 chains wider than three rows require TP1 Ada verify graphs")
    if verify_width and budget:
        raise ValueError("QSA host prefixes do not store the MTP draft's KV history")
    if graph and not (geometry.profile == "legacy_tp2" or verify_width):
        raise ValueError("QSA P2 graphs require legacy decode or Qwen4 EAGLE verify")
    required = {
        "max_running_requests": max_requests,
        "tp_size": geometry.tp_size if geometry is not None else 2,
        "pp_size": 1,
        "disable_radix_cache": True,
        "disable_overlap_schedule": True,
        "cuda_graph_backend_decode": "full" if graph else "disabled",
        "cuda_graph_backend_prefill": "disabled",
        "context_length": 262144,
        "max_total_tokens": max_requests * 262144,
        "skip_server_warmup": True,
        "random_seed": 147342228,
        "speculative_algorithm": "EAGLE" if verify_width else None,
        "disaggregation_mode": "null",
    }
    # The strict comparison oracle needs batch-invariant math. P2 light runtime
    # can use the user's native GEMM path; deterministic GEMM dominates B1 cost.
    if not p2 or strict:
        required["enable_deterministic_inference"] = True
    if graph:
        required.update(
            disable_cuda_graph_padding=True,
            cuda_graph_bs_decode=list(range(1, max_requests + 1)),
            cuda_graph_max_bs_decode=max_requests,
            enable_torch_compile=False,
        )
    for name, value in required.items():
        if getattr(args, name, None) != value:
            raise ValueError(f"QSA V3 requires {name}={value!r}")
    chunks = (2048, 4096) if p2 else (2048,)
    if getattr(args, "chunked_prefill_size", None) not in chunks:
        raise ValueError(f"QSA requires chunked_prefill_size in {chunks}")
    if getattr(args, "enable_hisparse", False):
        raise ValueError("QSA V3 cannot use the MLA HiSparse coordinator")
    if any(
        getattr(args, x, False)
        for x in (
            "enable_dp_attention",
            "enable_two_batch_overlap",
            "enable_single_batch_overlap",
            "enable_streaming_session",
        )
    ):
        raise ValueError("QSA V3 does not support DP/overlap")
    full = pool.full_kv_pool
    if (
        pool.size != max_requests * 262144
        or pool.page_size != 64
        or pool.qsa_compress_ratio != 4
        or pool.qsa_token_topk != 2048
        or (
            (pool.full_layer_nums, pool.head_num, pool.head_dim) != (12, 1, 256)
            if geometry is None
            else (
                pool.full_layer_nums != geometry.layer_count
                or pool.head_num != geometry.head_num
                or pool.head_dim != geometry.head_dim
            )
        )
        or pool.dtype != torch.float8_e4m3fn
        or full.use_hnd
        or full.kv_cache_layout == "vectorized_5d"
        or full.post_capture_active
        or full.is_quantized_kv_cache
    ):
        raise ValueError("QSA V3 requires a supported plain NHD FP8 C4/page64 pool")
    return geometry
