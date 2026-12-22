# QSA HiSparse — SGLang plugin

QSA HiSparse adds request-scoped CPU KV offload and host prefix reuse (text
and images) for Qwen Sparse Attention to an unmodified SGLang, as an
out-of-tree SGLang general plugin (entry point group `sglang.srt.plugins`).

> **Migration.** This repository used to hold a source fork of SGLang. That
> code is preserved unchanged in the branch
> [`legacy/sglang-fork`](../../tree/legacy/sglang-fork) and the tag `fork-final`.
> The plugin reproduces the fork's behavior; see [Validation](#validation).

## Supported versions

The plugin is pinned to one SGLang revision and verifies it at startup:

- SGLang main snapshot `582168dd7c3821198c92766f0319b9e1c8c17bd3`
  (2026-11-02), unmodified;
- torch 2.14.1, sglang-kernel 0.4.10, flashinfer-python 0.7.2, triton 3.8.0
  ([`environment.lock.json`](src/sglang_qsa_hisparse/environment.lock.json)),
  with SGLang's other requirements (including transformers 5.19.0,
  sgl-deep-gemm 0.2.3.post2 and humming-kernels 0.1.18); SGLang builds
  its radix tree core with a Rust toolchain (`cargo`) on first start;
- model: Qwen3.8 Flash Next (`Qwen4ExpForConditionalGeneration`), TP2, FP8
  E4M3 KV cache, page size 64, up to 262,144 tokens per request, up to 8
  running requests; GPU-tested at this main snapshot on 2× RTX 4090 48 GB
  (SM89). See [`docs/phase7-results.md`](docs/phase7-results.md) for the
  exact qualified deterministic and native profiles.
- Qwen4-35B-A3B W4A16 with HiSparse P2 and synchronous EAGLE/MTP. The
  Qwen4 profile was tested with a 131,072-token request on 2× RTX 4090
  48 GB using FP8 E4M3 KV and page size 64.

Activation compares the source bytes of every patched SGLang module with
pinned fingerprints and stops the process on any mismatch, so a different
SGLang revision fails at startup instead of misbehaving. The previous
qualified revision is plugin `983603dc7c`, for SGLang v0.5.22 (`baa9befa38`).
The earlier `35f3c96ff4` release is the tag `pin-35f3c96ff4-final`.

## Install

```bash
# SGLang at the pinned revision, in its own environment
git clone https://github.com/sgl-project/sglang.git
git -C sglang checkout 582168dd7c3821198c92766f0319b9e1c8c17bd3
python -m pip install -e sglang/python

# the plugin
python -m pip install git+https://github.com/mochgolf/qsa-hisparse.git
```

## Run

Start the server through the plugin's launcher. It enables the plugin in
every scheduler process, checks the native library versions, and reports
ready only after each TP rank recorded a verified activation:

```bash
export SGLANG_QSA_MODEL_COMPAT=1            # the model's shared-path changes
export SGLANG_QSA_HISPARSE_V3=p2-offload    # the offload runtime (needs the line above)
export SGLANG_QSA_HISPARSE_PREFIX_CACHE_MB=32768        # host prefix cache per TP rank
export SGLANG_QSA_HISPARSE_PREFIX_CACHE_MAX_ENTRIES=256
python -m sglang_qsa_hisparse.launch -- \
  --model-path <Qwen3.8 Flash Next W4A16 AutoRound INT8PLE checkpoint> \
  --model-impl sglang --dtype bfloat16 --tp-size 2 \
  --ple-offload-embedding --json-model-override-args '{"text_config":{"ple_embedding_dtype":"int8_row"}}' \
  --kv-cache-dtype fp8_e4m3 --page-size 64 --context-length 262144 \
  --linear-attn-backend triton --mamba-ssm-dtype float32 \
  --mamba-radix-cache-strategy extra_buffer --mamba-track-interval 64 --max-mamba-cache-size 40 \
  --mem-fraction-static 0.96 --max-running-requests 8 --max-total-tokens 2097152 \
  --chunked-prefill-size 2048 --prefill-decode-interval 1 \
  --disable-radix-cache --disable-overlap-schedule \
  --cuda-graph-backend-decode full --cuda-graph-backend-prefill disabled \
  --disable-cuda-graph-padding --cuda-graph-max-bs-decode 8 --cuda-graph-bs-decode 1 2 3 4 5 6 7 8 \
  --image-processor-backend pil --mm-preprocess-cache-size-mb 2048 \
  --reasoning-parser qwen3 --tool-call-parser qwen3_coder --enable-cache-report
```

This is the maintainer's v0.5.22 production configuration (optionally under
`numactl --interleave=all` with `SGLANG_NUMA_INTERLEAVE=1`).

- With no switch set the plugin registers nothing. `SGLANG_QSA_MODEL_COMPAT=1`
  alone applies only the model-compatibility changes.
- Keep `--disable-radix-cache`: prefix reuse is the plugin's CPU host prefix
  cache. Repeated prefixes are reused at 64-token page boundaries;
  `usage.prompt_tokens_details.cached_tokens` reports the hit.
- Image prompts are reused too, including at boundaries inside an image.
  Images are identified by content, preprocessing, order, position and grid.
  This needs `--mm-preprocess-cache-size-mb > 0` (a CPU-only cache, no GPU
  memory). Video, audio and caller-supplied features bypass reuse.
- Unsupported configurations fail at startup.

### Qwen4-35B-A3B with MTP

Use a W4A16 checkpoint exported for SGLang with its MTP weights, and pass
that export as both `--model-path` and `--speculative-draft-model-path`.
The dual-GPU profile uses `--tp-size 2`, `--max-running-requests 2`,
`--max-total-tokens 524288`, `--cuda-graph-max-bs-decode 2` and
`--cuda-graph-bs-decode 1 2`. Keep the checkpoint's PLE config and
`--ple-offload-embedding`. Set `SGLANG_QSA_HISPARSE_PREFIX_CACHE_MB=0`
for this profile.

Add `--speculative-algorithm EAGLE --speculative-num-steps 1
--speculative-eagle-topk 1 --speculative-num-draft-tokens 2
--speculative-draft-model-quantization unquant`. Keep the full decode
graph, disabled prefill graph, and `--disable-overlap-schedule`.

For two top-1 draft steps, use `--speculative-num-steps 2` with
`--speculative-num-draft-tokens 3`. The target verifies all three rows in
one graph replay and commits the accepted prefix to the offloaded KV cache.
The target and draft QSA indexers keep two pending C4 key groups so a
proposal crossing a group boundary preserves the earlier group's keys.
With this fix, a deterministic dual-GPU run of a 128,345-token input
produced the same 801 output tokens with one and two draft steps.

Set `SGLANG_QSA_MTP_DRAFT_VOCAB` to the absolute path of a JSON list of
unique target token IDs to enable a compact BF16 draft head. The target
evaluates the full vocabulary. This option requires the built-in Qwen4 MTP
model and excludes rejection sampling, LoRA, PP and DP attention.

For one request on SM89 with TP1 P2, a compact draft vocabulary and
`SGLANG_QSA_TP1_ORDERED_ATTENTION=1`, set
`SGLANG_QSA_TP1_MTP_EXTEND_LAST=1` to try selected-row draft extension.
Use three top-1 draft steps and four draft tokens. The draft writes KV
and compressed index state for all four positions, then scores the QSA
query and runs routed experts for the last accepted position. The BF16
router and shared expert keep their four-row shapes to preserve rounding.
The switch defaults to off. Prefill and target verification are unchanged.

Two additional experimental switches reduce the delay between rounds in
that profile. Both default to off. Use synchronous scheduling, light P2
observation, no prefix cache, `SGLANG_QSA_DEFER_VERIFY_HOST_COMMIT=1`,
`SGLANG_QSA_TP1_VERIFY_SCHEDULER_COMMIT=1` and
`SGLANG_QSA_TP1_EARLY_VERIFY_OUTPUT=1`.

- `SGLANG_QSA_TP1_EARLY_DRAFT=1` queues the next greedy draft after
  selected-row extension. Both four-token windows must fit in the current
  reservation. Only the immediately following forward for the same
  request, KV lease and sequence can consume that draft.
- `SGLANG_QSA_TP1_GDN_HANDOFF=1` additionally lets the certified greedy
  graph read the last accepted FP32 GDN snapshot directly. This requires
  `SGLANG_QSA_TP1_CERTIFIED_GREEDY_HEAD=1`, disabled radix caching, and
  no ReplaySSM or state tracking. All layers must use the packed GDN
  recurrence. A batch or graph change or request release commits the
  pending state through the native scatter before scratch reuse.

The following independent switches default to off. They target the same
SM89 TP1 P2 profile with G128 W4A16 experts and BF16 activations.

- `SGLANG_QSA_TP1_PREFILL_MOE_CLEAR=1` with stable Marlin placement
  initializes only skipped expert routes before each projection in a full
  4096-token prefill chunk. The projections overwrite all live rows.
- `SGLANG_QSA_TP1_VERIFY_SHARED_EXPERTS=1` with
  `SGLANG_QSA_TP1_VERIFY_GROUPED_MARLIN=1` and
  `SGLANG_QSA_TP1_VERIFY_PARITY=1` reuses down-projection weights across
  four target rows on 128 SMs. Gate/up keeps its row-wise split-K order.
- `SGLANG_QSA_TP1_PREFILL_QSA=1` passes known lengths to chunked attention
  for a single 4096-token chunk with a prefix. FP8 K/V uses one pipeline
  stage with the same ordered 16-token tiles.
- `SGLANG_QSA_TP1_VERIFY_SHARED_K=1` with
  `SGLANG_QSA_TP1_VERIFY_PARITY=1` shares compressed keys across a single
  four-row top-1 target verification chain. This needs 65536 compressed
  positions and the stable ordered top-512 path. Every row retains its
  own visible length.

Set `SGLANG_QSA_SM89_SKINNY_BF16=1` for the experimental Ada TP2
small-batch projections in draft decode and draft extend.

Set `SGLANG_QSA_STABLE_MARLIN_PLACEMENT=1` to keep the expert route order
stable in P2 W4A16 prefill and verification with 256 local experts and
BF16 scales. Three and four concurrent four-row verification chains exceed
the native 64-route stable sort limit. The fast split-K GEMM still runs.
Repeatability for a fixed schedule does not imply invariance across batches.

For TP1 DIRECT verification, `SGLANG_QSA_TP1_VERIFY_HOT_VMM=1` maps
committed prefixes on demand. `SGLANG_QSA_TP1_VERIFY_HOT_KEEP_TOKENS=131072`
allows the first slot to retain up to 128K tokens of physical backing at
idle. With `SGLANG_QSA_TP1_VERIFY_HOT_DEFER_UNMAP=1`, secondary mappings
within the same per-slot limit can survive a short batch tail. The scheduler
returns logical slots immediately. It releases deferred mappings when a
new request arrives, the last request exits, or the round limit is reached,
whichever comes first. The limit equals the verification width (four rounds
for three-step MTP). This can move cleanup past the last response.

Set `SGLANG_QSA_DEFER_VERIFY_HOST_COMMIT=1` with P2 offload and light
observation to enqueue draft extend before waiting for the acceptance
copy to the host. The device commit checks the accepted prefix before
writing KV rows.

The tuned dual-GPU profile also sets
`SGLANG_OPT_SPEC_VERIFY_REUSE_STAGED_INPUTS=1`,
`SGLANG_OPT_SMALL_FIELD_COPY_VECTORIZED=1`, and
`SGLANG_OPT_SCHEDULER_SHM_SYNC=1`.

## Validation

The main-snapshot source port, selected PRs and current checks are recorded
in [`docs/phase7-results.md`](docs/phase7-results.md). The declared GPU matrix
passes, including exact deterministic token/logprob/state comparisons through
262,016 tokens and both image-cache sessions. Production promotion is a
separate decision.

At the previous production pin, the plugin was checked against the code it replaces, in the same GPU window
and environment, on GPU-kernel probes and tests, a deterministic TP2 server
qualification to 262,016 tokens (token IDs, cached tokens, logprobs and
byte digests of every restored state), a compatibility-only profile, memory
figures, image prefix evidence, and native latency/smoke checks. Results:
[`docs/phase6-results.md`](docs/phase6-results.md) (previous pin v0.5.22,
reference = the fork's production build),
[`docs/phase5-results.md`](docs/phase5-results.md), [`docs/phase4-results.md`](docs/phase4-results.md),
[`docs/phase2-results.md`](docs/phase2-results.md),
[`docs/window3-results.md`](docs/window3-results.md) (images). Intentional
differences from the fork are listed in [`docs/DEVIATIONS.md`](docs/DEVIATIONS.md).

## How it works

Patches are declared per inventory row ([`docs/patch-inventory.md`](docs/patch-inventory.md))
and applied through SGLang's `HookRegistry` (before/after/around hooks, and
whole-definition replacement where no narrower seam exists). Activation is
fail-closed: the declared patches must equal [`manifest.json`](src/sglang_qsa_hisparse/manifest.json),
every target and dependency must match its pinned fingerprint, and no other
plugin may hook the same targets. The plan, rules and history are in
[`docs/GOAL.md`](docs/GOAL.md), [`docs/PLAN.md`](docs/PLAN.md),
[`docs/STATUS.md`](docs/STATUS.md) and `reviews/` (independent reviews per gate).
Paths written `qwen:…` in the docs refer to the maintainer's private
workspace (raw GPU evidence, service profiles) and are not part of this
repository.

## Development

CPU tests (no GPU; select SGLang sources with `QSA_PIN_ROOT`, an interpreter
with `QSA_PYTHON`):

```bash
QSA_PIN_ROOT=<sglang checkout at 582168dd7c> QSA_PYTHON=<python> tools/run_cpu_tests.sh
```

## License

Apache-2.0 ([LICENSE](LICENSE)). Parts of the plugin are copied from SGLang
(Apache-2.0) and from the QSA HiSparse fork of it.
