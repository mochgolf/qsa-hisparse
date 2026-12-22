# Patch inventory (P0-A)

Every change in `fork:` `ee8fe158d6` relative to the pin `76e06febab` under
`python/sglang`, mapped to a plugin mechanism. Source of truth for hunks:
`git -C ../qsa-hisparse diff -U0 76e06febab ee8fe158d6 -- python/sglang`
(196 hunks in 31 modified files: 28 under `srt/`, the Marlin op wrapper, and
two Marlin headers; plus 15 new files). Appendix A maps every
hunk to exactly one row and was produced by a script that fails on an
unmapped or doubly mapped hunk.

Conventions:

- **Fork lines** are new-side lines at `ee8fe158d6`. File paths are relative
  to `python/sglang/srt/` unless they start with `kernels/`.
- **Targets** are dotted paths verified at the pin with
  `sglang_qsa_hisparse.fingerprint.resolve_file` and `_locate` (all resolve;
  `pin` gives the definition's first line).
- **Types**: `before` / `after` / `around` / `replace` follow HookRegistry.
  `replace (class)` substitutes a subclass. `attach` means adding a new member
  to a pinned class; HookRegistry cannot do that (see §6, G1).
  `moved/owned` means a plugin-owned copy with no hook. `none` means another
  row covers the change. `drop` means the change is not reproduced (with a
  reason).
- **Copy size** (in parentheses after `replace`) is the length of the fork
  definition that is copied, including decorators.
- A narrower hook placed at a different point than the fork's insertion is
  proposed only when the row states why it is equivalent on every pinned path.
  Each such row names a REPLACE fallback in case review rejects the argument.
- **depends** lists the key pinned definitions whose behavior the copy or hook
  assumes. Appendix B has the complete auto-derived callee list for each
  REPLACE copy.
- **WS**: workstreams W1–W7 from PLAN.md. **U**: the upstream PR U1–U9 that
  would remove the REPLACE or hook. "gap" means no planned PR covers it.

## 1. Inventory

> **Reconciled with [DEVIATIONS.md](DEVIATIONS.md) after G0 (2026-10-07).**
> F01 is now a hisparse `after` hook on `ForwardBatch.init_new` (D3); U01 and
> Z05 are drops (D2, D1). Counts in §5 predate this change: one fewer
> model_compat class replace and one fewer model_compat function replace.
> Generic shared-path rows (M04, J03, Z01, Z02, Z03, E-rows) are subject to
> the target-model scope in PLAN.md rule 9.

### W2: scheduler and lifecycle

| ID | Fork file:lines | Behavior | Feature: justification | Hook target (pin) | Type: why | depends (key) | WS | U |
|---|---|---|---|---|---|---|---|---|
| S01 | managers/scheduler.py:617-632 | Once the coordinator is set, wrap the ChunkCache in `QSAHostPrefixCache` when the runtime has a host prefix cache. Reject the hierarchical cache and the Mamba extra buffer | hisparse: needs `kvcache.qsa_hisparse.prefix_cache`; no upstream kvcache has `qsa_hisparse` | `sglang.srt.managers.scheduler.Scheduler.init_hisparse_coordinator` (v0.5.22 1271) | none (P6: removed; was after): v0.5.22 has no ChunkCache (#43201). M05's factory hook builds `QSAHostPrefixCache`, a `UnifiedRadixCache` subclass that reads its runtime from the kvcache (attached by Q03 in `init_model_worker`, before `build_kv_cache`), and raises the same rejections (HiCache or an enabled radix cache; the Mamba extra buffer). Every later capture of `tree_cache` sees that cache, as it saw the wrapped one | none | W2 (W6) | U23 |
| S02 | managers/scheduler.py:1277-1278, 1279 (del), 1282-1283 | Adopt the runner's coordinator when the kvcache adapter uses QSA leases. Guard `set_decode_producer_stream` on None | hisparse: with no adapter the gate reduces to `not enable_hisparse`. Upstream the coordinator is non-None exactly when `enable_hisparse` (`ModelRunner.maybe_init_hisparse_coordinator`; `TpModelWorker.register_hisparse_coordinator` has no callers) | `sglang.srt.managers.scheduler.Scheduler.init_hisparse_coordinator` (v0.5.22 1271-1278) | after (P4: narrowed from replace (9)): the original leaves `hisparse_coordinator` None exactly when `enable_hisparse` is unset, and only then does production differ (adopt the runner's coordinator under QSA leases); with `enable_hisparse` set the None guard is unreachable. Unchanged at v0.5.22 (`maybe_init_hisparse_coordinator` gained `num_draft_tokens`, #37771) | `ModelRunner.maybe_init_hisparse_coordinator`, R01 | W2 | U1 |
| S03 | managers/scheduler.py:3620-3621 | A rebuilt HiSparse decode batch carries each request's `multimodal_inputs` | model_compat: changes upstream `--enable-hisparse` decode batches for multimodal requests | `sglang.srt.managers.scheduler.Scheduler._build_hisparse_decode_batch` (v0.5.22 3702) | after: nothing later in the body reads `batch.multimodal_inputs` (`SamplingBatchInfo.from_schedule_batch` reads only `batch.reqs` and `batch.device`, also at v0.5.22, whose new speculative `make_staged_spec_input` reads only `req_pool_indices`), so `result.multimodal_inputs = [r.multimodal_inputs for r in reqs]`. D5 still applies: production keeps the whole-prompt `token_ids_logprobs` | `ScheduleBatch.init_new`, `SamplingBatchInfo.from_schedule_batch` | W2 | U9 |
| S04 | managers/scheduler.py:3701, 3714 | The staging-to-decode transition and the last-batch merge gate on `hisparse_coordinator is not None` instead of `enable_hisparse` | hisparse: equivalent upstream (coordinator present ⇔ enable_hisparse) | `sglang.srt.managers.scheduler.Scheduler.get_next_batch_to_run` (main 582168dd7c:4074-4207) | replace (141): two mid-function predicates. Flipping `self.enable_hisparse` in an around would leak into callees (the PP mixin, disagg). P4/P5/P6: keep; the transition must follow the pending-chunked-abort, HiCache-event and chunked-stash steps and rebinds the local `running_batch`, so no hook seam reproduces it. v0.5.22 (`reqs_to_exclude`, `extend_end > prefix_len`, in-place `update_running_batch`) merges with production's change mechanically Main port retains running-set ownership joins, unconditional finished-row filtering, running-set invariants, the new prefill-deferral argument and removal of FPM/spec-sync flags. | S03, `Scheduler.update_running_batch`, `.get_new_batch_prefill`, `.stash_chunked_request`, `.process_pending_chunked_abort`; Appx B | W2 | U1 |
| S05 | managers/scheduler.py:3825-3831 | Under QSA leases, allocate at most 1 request and no more than the free QSA slots, and 0 while a prefill owns a slot. Raise for beam width > 1 | hisparse: gated on `coordinator.uses_qsa_hisparse_leases` | `sglang.srt.managers.scheduler.Scheduler.get_num_allocatable_reqs` (main 582168dd7c:4209) | after: the original has no side effects, and with beam width None or 1 its beam cap is a no-op. So `min(result, 1, free_slots)`, or 0, applied after return equals production. Fallback: replace (26) Main hook accepts and preserves the new num_held_rows argument; the lease cap applies to the computed row budget. | `BeamCoordinator.pending_member_rows` | W2 | U1 |
| S06 | managers/scheduler.py:3953-3954 | `PrefillAdder(prefill_max_requests=1)` under QSA leases | hisparse: gated on `coordinator.uses_qsa_hisparse_leases` | `sglang.srt.managers.scheduler.Scheduler.get_prefill_adder_class` (v0.5.22 2362) | after (P6: narrowed from replace (332) of `_get_new_batch_prefill_raw`): v0.5.22's seam (#43870, 7e3da1b784) returns the class its only caller (`_get_new_batch_prefill_raw`) builds with `prefill_max_requests=get_schedule().prefill_max_requests`. Under leases the hook returns the plugin's `QSAPrefillAdder`, whose `__init__` sets `prefill_max_requests = 1` after `super().__init__` (which only stores it; only `add_one_req` reads it). `QSAPrefillAdder` also carries P01 and P02. `dllm/mixin/scheduler.py` builds its own `PrefillAdder` and is unaffected, as with the replace | `Scheduler._get_new_batch_prefill_raw`, `PrefillAdder.__init__`, `.add_chunked_req`, `.add_one_req`, `.add_one_req_ignore_eos`, `.budget_state`, `._select_prefill_admission`, `._commit_prefill_admission`, `._update_prefill_budget`, `prefill_budget.PrefillBudget`, `BaseTokenToKVPoolAllocator.create_prefill_budget` | W2 | U1 |
| S07 | managers/scheduler.py:4998 | Skip the idle pool-leak and invariant checks whenever a coordinator exists | hisparse | `sglang.srt.managers.scheduler.Scheduler.on_idle` (main 582168dd7c:5546-5642) | replace (90): the predicate gates a mid-function block. P4/P5/P6: keep; hooks on the gated callees would also change their other callers (`SchedulerInvariantChecker._check_all_pools` is called again at `invariant_checker.py:534`). v0.5.22's new first statement (`drop_sync_wait_carry`) merges mechanically Main port retains deferred-response streaming, polling and request-receiver progress waits. | `Scheduler.is_fully_idle`, invariant checker methods; Appx B | W2 | U1 |
| S08 | managers/scheduler.py:5088 | Fully-idle also waits for coordinator staging when a coordinator exists | hisparse | `sglang.srt.managers.scheduler.Scheduler.is_fully_idle` (v0.5.22 5168) | after: `if not for_health_check and not self.enable_hisparse and self.hisparse_coordinator is not None: result = result and not has_ongoing_staging()`. The original is a conjunction of side-effect-free terms. The `ignore_waiting` parameter only replaces the waiting-queue term (v0.5.22: by a side-effect-free check that no waiting request holds a row); the hook accepts it. Fallback: replace (65) | plugin `QSAHiSparseCoordinator.has_ongoing_staging` (pure) | W2 | U1 |
| S09 | managers/scheduler.py:5457-5460 | `abort_request` also considers QSA staging requests (`ack_staging_queue`) | hisparse | `sglang.srt.managers.scheduler.Scheduler.collect_inflight_reqs` (v0.5.22 5440) | after: under leases, add staging requests to the returned set. The callers are `abort_request` (same set object and same update as production) and `record_weight_version_change` (already unions `ack_staging_queue` when a coordinator exists, so it gets the same set). The running-timeout sweep reads `_collect_inflight_batches`, not this method. Fallback: replace `abort_request` (142) | `Scheduler.abort_request`, `Scheduler.record_weight_version_change` | W2 | U1 |
| B01 | managers/scheduler_components/batch_result_processor.py:43 (del) | Drop the unused `get_memory` import | drop: no behavior. The pinned unit test patches this name | none | none | none | W2 | none |
| B02 | batch_result_processor.py:126 | `request_finished` gate: `get_memory().enable_hisparse` becomes `self.hisparse_coordinator is not None` | hisparse: equivalent upstream (S04 argument) | `sglang.srt.managers.scheduler_components.batch_result_processor.SchedulerBatchResultProcessor.process_batch_result_prebuilt` (main 582168dd7c:159) | replace (18): the predicate is mid-function. `get_memory` cannot be rebound for one module because `_propagate_patch` rebinds every module's reference. P4/P5/P6: keep; the next callee, `release_kv_cache`, is also reached from abort and retract paths that do not call `request_finished` Main definition plus the existing QSA coordinator gate; no additional change. | `mem_cache.common.release_kv_cache` | W2 | U1 |
| B03 | batch_result_processor.py:384 | `admit_request_into_staging` gate on coordinator presence | hisparse | `sglang.srt.managers.scheduler_components.batch_result_processor.SchedulerBatchResultProcessor.process_batch_result_prefill` (main 582168dd7c:316) | replace (258): same reason as B02 (P4/P5/P6: keep). v0.5.22's new `request_finished` gate for requests finishing in a prefill batch (#37771, 18210ed849) keeps `get_memory().enable_hisparse`, which QSA leaves unset: production does not notify QSA leases there (design decision 4 iv) Main port preserves KV weight-version finalization, typed customized-info materialization and embedding response formats. | `mem_cache.common.checkpoint_kv_cache`, `release_kv_cache`; Appx B | W2 | U1 |
| B04 | batch_result_processor.py:1332 | `request_finished` gate on coordinator presence | hisparse: equivalent upstream (S04 argument); the hook acts only for a coordinator while `enable_hisparse` is unset (QSA leases) | `sglang.srt.managers.scheduler_components.batch_result_processor.SchedulerBatchResultProcessor._prepare_kv_cache_release` (v0.5.22 1346) | before (P6: narrowed from replace (12) of `_handle_sampling_mask_abort`; also carries B05) on v0.5.22's `_prepare_kv_cache_release` (46498bc8c5): `if self.hisparse_coordinator is not None and not get_memory().enable_hisparse: request_finished(req)`. Its callers: `_handle_sampling_mask_abort` (B04) and `_handle_finish_state_updated_req` (B05) call it directly after their `enable_hisparse` `request_finished` gate and before `release_kv_cache`, so the hook equals production's flipped gate in production's order (request_finished, the worker's `prepare_for_kv_cache_release`, release); with `enable_hisparse` set the gate already notified and the hook does nothing. `process_batch_result_prefill` (B03) calls it only for a request in `batch.decoding_reqs`, set only by a mixed-chunk prefill (`_get_new_batch_prefill_raw`) or `convert_decode_to_extend`; the QSA P2 runtime that builds the lease coordinator refuses `enable_mixed_chunk`, and the conversion needs the decode batch's prefill-graph vote, which `_local_prefill_cuda_graph_vote` refuses for models with SSM state (the QSA model), so that caller is unreachable while the hook acts | `._handle_sampling_mask_abort`, `._handle_finish_state_updated_req`, `.process_batch_result_prefill`, `Scheduler._get_new_batch_prefill_raw`, `ScheduleBatch.convert_decode_to_extend`, `SchedulerDPAttnAdapter.maybe_convert_decode_to_extend`, `dp_attn._local_prefill_cuda_graph_vote`, `release_kv_cache` | W2 | U1 |
| B05 | batch_result_processor.py:1419 | `request_finished` gate on coordinator presence | hisparse | `sglang.srt.managers.scheduler_components.batch_result_processor.SchedulerBatchResultProcessor._handle_finish_state_updated_req` (v0.5.22 1367) | none (P6: was replace (90)): B04's before hook on `_prepare_kv_cache_release` (46498bc8c5), which this method calls directly after its `request_finished` gate, notifies the QSA coordinator (B04 states the argument) | B04's | W2 | U1 |
| B06 | managers/scheduler_components/weight_updater.py:111-116 | Before any weight update, call `tree_cache.invalidate_model()` if it exists | hisparse: only `QSAHostPrefixCache` defines it | `sglang.srt.managers.scheduler_components.weight_updater.SchedulerWeightUpdaterManager._observe_weight_load` (v0.5.22 105) | before: a `@contextmanager`. All four call sites are `with self._observe_weight_load(...)`, so the generator prefix runs at `__enter__`, directly after the call. The `begin_weight_update`/`end_weight_update` session (P2P/RDMA writes) bypasses `_observe_weight_load`, as it does in production: weight updates through that session are outside the HiSparse contract (host prefixes are not invalidated); orchestrator 2026-10-08, no code change. `QSAHostPrefixCache.invalidate_model` drops only the host prefixes, not the tree (unchanged at v0.5.22; #43758 changes only the flush-failure return) | the four `update_weights_from_*` call sites | W2 (W6) | U23 |
| P01 | managers/schedule_policy.py:1148-1154 | `add_chunked_req` caps `_rem_tokens` at `tree_cache.prefill_checkpoint_limit(req)` | hisparse: only with `QSAHostPrefixCache` | `sglang.srt.managers.schedule_policy.PrefillAdder.add_chunked_req` (v0.5.22 1092) | none (P6: was before): `QSAPrefillAdder.add_chunked_req` (S06) lowers `chunked_req_limit` to the checkpoint limit, then calls the original. The pin caps the chunk at `self.chunked_req_limit` after the prefill delayer, which does not read the budget, so this equals production's cap before the delayer; the scheduler sets `chunked_req_limit` just before its only `add_chunked_req` call per adder, and nothing else reads it (v0.5.22 1121-1123) | S06's | W2 (W6) | U23 |
| P02 | managers/schedule_policy.py:1375-1405, 1410-1415 | New `add_one_req` wrapper: charge pending host-prefix pages to the memory budget offsets, cap `rem_chunk_tokens` at the checkpoint limit, then restore both. The original body is renamed `_add_one_req`, whose `ignore_eos` fast path is skipped while a host prefix is pending | hisparse: only with `QSAHostPrefixCache` | `sglang.srt.managers.schedule_policy.PrefillAdder.add_one_req` (v0.5.22 1336) | none (P6: was replace (193)): `QSAPrefillAdder.add_one_req` (S06), no copied body. M05's cache reports a hit as `host_hit_length` (`prefix_len` 0), so admission's `total_tokens` already counts the L restored pages: `(F+X) < avail-off` equals production's `(F-L+X) < avail-(off+L)` under the base `PrefillBudget` of the paged allocator (`check_prefill` reads only `remaining_total`), and `_select_prefill_admission(host_hit_length=L)` selects production's shape. After an admission L is added to both offsets and `budget_state()` recomputed before `rem_chunk_tokens` is restored, as production returned it. With a pending hit `sampling_params.ignore_eos` is cleared around the original, whose fast-path predicate is its only read: production's predicate. Admission metrics book L as host-tier hits (production: device tier) | S06's | W2 (W6) | U23 |
| M01 | mem_cache/allocation.py:346-361, 372 (del), 392-395, 433-436, 457-458, 474-477 | `alloc_for_extend` gains a rollback wrapper. `prepare_prefix_for_extend` runs after request-slot allocation, and `prefix_tensors` is read after it. `note_extend_allocation` runs after KV allocation. `out_cache_loc` is not freed on a write failure when the cache owns it. `restore_prefix_for_extend` runs at the end | hisparse: acts only for `QSAHostPrefixCache` | `sglang.srt.mem_cache.allocation.alloc_for_extend` (main 582168dd7c:331-534) | around (P6: narrowed from replace (133)): v0.5.22 calls the cache at production's points itself: `prefix_device_indices` before `alloc_req_slots` for a request without a row and `prefix_len > 0` (the cache allocates the fresh logical pages there, production's `prepare_prefix_for_extend`), and `maybe_hand_to_session` per request after the row write and the `kv_allocated_len` update (the restore, production's `restore_prefix_for_extend`). The hook calls `prepare_prefix_for_extend` first (per-request record and TP convergence) and on any exception `rollback_prefix_for_extend` (production's wrapper). `note_extend_allocation` is gone: the rollback reads the new suffix from the row once `kv_allocated_len` moved; before that upstream allocated no suffix or freed `out_cache_loc` itself, which only `alloc_aux_to_lengths` triggers (QSA pools have no aux cache) Main allocates through typed storage (#46988/#46989); cache callback order and rollback ownership stay unchanged. | `allocation._prefix_kv_indices`, `.alloc_req_slots`, `.write_cache_indices`, `.alloc_paged_token_slots_extend`, `UnifiedRadixCache.prefix_device_indices`, `.maybe_hand_to_session` | W2 (W6) | U23 |
| M02 | mem_cache/allocator/paged.py:336-340 | After `free_group_end`, notify the QSA adapter (`after_logical_flush`, or `after_release(pending_release)`) | hisparse: requires `kvcache.qsa_hisparse` | `sglang.srt.mem_cache.allocator.paged.PagedTokenToKVPoolAllocator.free_group_end` (v0.5.22 386) | after: the insertion is at the end of the body, which has no early return | `PagedTokenToKVPoolAllocator._release_page_ids` | W2 | U23 |
| M03 | mem_cache/common.py:16, 318-322, 334-335, 344-354, 359-360 | `release_kv_cache`, after the tree's `claim_kv_row` (where `QSAHostPrefixCache` refuses a pending restore), reads the kvcache's QSA runtime. On insert the tree's `checkpoint` runs (where `QSAHostPrefixCache` captures the host prefix, observing the live lease), then the runtime releases the lease (drain) before the logical free (`free_kv_row`, `unpin`, overallocation, `on_release`). When the tree does not manage mamba state on a `HybridReqToTokenPool` (M05's ChunkCache on hybrid-SSM models; #42354 moved this free into UnifiedRadixCache), the request's mamba slot is freed here. `after_release(lease)` follows the request-pool free and `mark_kv_released`. Production replaced the fork's `before_release(req, is_insert)` hook, which ran before `claim_kv_row`, with the tree's `checkpoint` | hisparse: `getattr` on the kvcache | `sglang.srt.mem_cache.common.release_kv_cache` (main 582168dd7c:449-495) | replace (54): the lease release sits between `checkpoint` and `free_kv_row`, and `after_release` follows `req_to_token_pool.free` / `mark_kv_released`. P6: kept (design 3.1.6 fallback): the drain also serves QSA leases without host prefixes, whose tree is upstream's disabled `UnifiedRadixCache`, so a `QSAHostPrefixCache.free_kv_row` override cannot carry it, and an upstream seam would need the lease threaded between calls. Hand merge (`RESOLVED`): `checkpoint=` keyword, `unlock(req.lock)`, `on_release(checkpointed=)` are v0.5.22's; production's mamba free is dropped, because the disabled `UnifiedRadixCache` (and `QSAHostPrefixCache`) frees the slot in `checkpoint` for a finished request or in `on_release`, and `create_tree_cache` rejects every other hybrid-SSM tree without mamba support Main retains kv_storage_of state-slot/row releases (#46988/#46989); lease drain stays after checkpoint and completion stays after mark_kv_released. | `common._release_overallocated_kv_indices`, `ReqToTokenPool.free`, `BasePrefixCache.claim_kv_row`, `.checkpoint`, `.free_kv_row`, `UnifiedRadixCache.checkpoint_into_tree`, `.on_release`, `MambaComponent.cleanup_after_caching_req` | W2 (W6) | U23 |
| M04 | mem_cache/memory_pool.py:367-369 | `ReqToTokenPool.clear` no longer zeroes `req_generation`, so generations stay monotonic across flushes | drop (P6): v0.5.22's `ReqToTokenPool.clear` (memory_pool.py 465-471) no longer zeroes `req_generation` (#43439, e8fb52c526), which is the fork's change for every model; was an around (P4 narrowing of a replace (7)) scoped to the target model | none | none | none | W2 | U9 |
| M05 | mem_cache/registry.py:14, 81-104, 110-113 | `default_radix_cache_factory` returns `ChunkCache` under `--disable-radix-cache` when `qsa_private_host_prefix_active` (`SGLANG_QSA_HISPARSE_V3` is a P2 mode, the host-prefix budget is positive, and the pool is `QSATokenToKVPool`), where #42354 builds UnifiedRadixCache for hybrid-SSM models; S01 wraps that ChunkCache | hisparse: the predicate is False without the P2 mode, the budget and the QSA pool, and then the original runs | `sglang.srt.mem_cache.registry.default_radix_cache_factory` (main 582168dd7c:84) | around: under `--disable-radix-cache` the original returns `create_unified_radix_cache(ctx)` for every model that is not pure SWA, after only reading `ctx`; the hook returns `create_unified_radix_cache(ctx, cache_class=QSAHostPrefixCache)` (P6, design (a1)+H: the `cache_class` seam of v0.5.22 replaces production's ChunkCache, S01's wrap and M06), after S01's rejections. The predicate is a plugin-owned copy (production registry.py 81-102; config import rewritten) Main constructs tree components from storage-provided tree_slots (#46991); rollback releases a state slot through StaticKVStorage, replacing the removed free_mamba_cache method. | `registry.create_tree_cache` (only caller), `.create_unified_radix_cache`, `qsa_kv_pool.QSATokenToKVPool`, `Scheduler.__init__`, `.init_model_worker`, `.init_all_attention_backends` (the runtime is attached before the cache is built), `UnifiedRadixCache` and the methods `QSAHostPrefixCache` overrides, `Req.init_next_round_input`, `common.match_kv_cache`, `.checkpoint_kv_cache`, `BasePrefixCache.finish`, `StreamingSession.take`, and what `prefix_cache.py` reads itself (`MatchPrefixParams`, `MatchResult`, `RadixKey`, `Envs`, `ReqToTokenPool.free`, `StaticKVStorage`, `StateStorage`, `CacheInitParams`, `registry._static_tree_shape`, `PagedTokenToKVPoolAllocator.alloc`/`.free`; moved here from `RUNTIME_DEPENDS`) | W2 (W6) | U23 |
| M06 | mem_cache/registry.py:328-343 | `create_tree_cache` lets a hybrid-SSM model keep a tree without mamba support when `qsa_private_host_prefix_active` (M05), logging that `release_kv_cache` frees the mamba slots (M03); every other such tree still raises | drop (P6): M05's `QSAHostPrefixCache` is a `UnifiedRadixCache` with the MAMBA component (`supports_mamba()` True), so `create_tree_cache`'s hybrid-SSM guard passes unchanged; was a replace (91) | none | none | none | W2 (W6) | U23 |

### W3: pools and graph

| ID | Fork file:lines | Behavior | Feature: justification | Hook target (pin) | Type: why | depends (key) | WS | U |
|---|---|---|---|---|---|---|---|---|
| K01 | mem_cache/kv_cache_configurator.py:1309 | Pass `max_running_requests=sizes.max_running_requests` to `_build_hybrid_linear_kv_pool` | hisparse: only K02's env-gated branch reads it | `sglang.srt.mem_cache.kv_cache_configurator.KVCacheConfigurator._build_token_to_kv_pool` (pin 1619) | around: `sizes` is a keyword argument. Bind `sizes.max_running_requests` in a contextvar for K02's adapter. `_build_hybrid_linear_kv_pool` has exactly one caller (pin 1729; since v0.5.22 it also passes the `mla_pool_class`/`dsa_pool_class` that #35594 resolves through the platform). Fallback: replace (134) Main 582168dd7c keeps this hook and adds explicit StateStorage to the caller (#46980); the context still carries only max_running_requests. | `KVCacheConfigurator._build_hybrid_linear_kv_pool` | W3 | U4 |
| K02 | kv_cache_configurator.py:6, 1879, 1963-1980 | With `SGLANG_QSA_HISPARSE_V3=p2-offload`, validate the bounded logical capacity and build a raw staging `MHATokenToKVPool` passed as `full_kv_pool` | hisparse: env-gated | `sglang.srt.mem_cache.kv_cache_configurator.KVCacheConfigurator._build_hybrid_linear_kv_pool` (pin 2288-2395) | replace (127), with an adapter that supplies `max_running_requests` from K01: `full_kv_pool` must enter `extra_args` mid-function, before `pool_class(...)`. Kept at v0.5.21, 35f3c96ff4 and v0.5.22 (P3): a hook on the callee `QSATokenToKVPool.__init__` would not see the configurator's `use_mla_backend` and would restructure K03; the pin's `--qsa-indexer-dtype` resolution is part of the copied body. v0.5.22 (#35594, `c892301ff7`) picks the full-attention class with `_hybrid_full_attention_pool_class` from the caller's platform-resolved classes (merged cleanly; production's `full_pool_class is not MHATokenToKVPool` check now reads that result); its `get_kv_pool_cls` platform seam does not remove the copy, because the class it returns is built with the hybrid pool's logical size at every MHA site, while the staging pool has the bounded raw size and exists only under p2-offload Main 582168dd7c (#46980) passes an explicit state_pool; the copy forwards that pool to the hybrid constructor rather than reading request-pool state (mechanical merge passes). | `memory_pool.MHATokenToKVPool`, `qsa_kv_pool.QSATokenToKVPool.__init__`, `qsa_kv_pool.resolve_qsa_indexer_dtype`, `runtime_context.get_model`, `KVCacheConfigurator._build_mha_quant_method`, `._hybrid_full_attention_pool_class`; Appx B | W3 | U4 |
| K03 | mem_cache/qsa_kv_pool.py:97, 130 | `QSATokenToKVPool.__init__` accepts `full_kv_pool` and forwards it to `HybridLinearKVPool` | hisparse: the default None equals upstream | `sglang.srt.mem_cache.qsa_kv_pool.QSATokenToKVPool.__init__` (pin 75) + `sglang.srt.mem_cache.memory_pool.HybridLinearKVPool.__init__` (pin 4154) | around (QSA: pop `full_kv_pool` into a contextvar) + before (HybridLinear: inject it while the contextvar is set). The pinned `HybridLinearKVPool.__init__` already accepts `full_kv_pool` (memory_pool.py:4183; v0.5.22 moved only the class choice for a pool it builds itself to the configurator), and QSA's `super().__init__` is the only nested pool construction. Parameters are keyword-only, so production placing `full_kv_pool` before the pin's `qsa_indexer_dtype` is immaterial. Fallback: replace (154) | `HybridLinearKVPool.__init__` | W3 | U4 |
| F01 | model_executor/forward_batch_info.py:600-605, 983-988, 1011-1018, 1021 | Production keeps upstream's `ForwardBatch.req_pool_indices_cpu` (read by `hisparse/runtime.py` `begin_batch`) and also fills it in `init_new` for decode when the ScheduleBatch's `hisparse_coordinator` uses QSA leases (the fork: every batch); adds `kv_allocated_lens_cpu` (from `req.kv.kv_allocated_len` when `seq_lens_cpu` is None, never read) | hisparse (deviation D3, `kv_allocated_lens_cpu` only): upstream `HiSparseCoordinator` has no `uses_qsa_hisparse_leases`; `kv_allocated_lens_cpu` dropped (no reader; it would make two-batch overlap's `filter_batch` raise) | `sglang.srt.model_executor.forward_batch_info.ForwardBatch.init_new` (pin 936) | after: for decode under a QSA lease coordinator set `ret.req_pool_indices_cpu` from the ScheduleBatch (production's expression); decode is never extend, so every other batch keeps upstream's value, which is production's condition. At v0.5.22 the field, its extend-only fill and its pad/trim are unchanged; the new keyword-only `kv_loc_plan`/`write_cols` and the plan `bind` after construction do not read it. `EagerRunner.load_batch`'s `dataclasses.replace` copy carries the field (the eager registry has no slot for it), so the W3 second hook there is dropped at v0.5.21 Main 582168dd7c uses RunnerIds/IterationIds (#46990) and adds other forward metadata; the decode-only after hook still sets exactly the reference CPU request rows and leaves those upstream fields intact. | `sglang.srt.managers.schedule_batch.ScheduleBatch`, `ForwardBatch` (class; the fields are not definitions), `ForwardMode.is_decode`, `ForwardMode.is_extend_without_speculative`, `EagerRunner.load_batch`, `CudaGraphBufferRegistry.extract_buffer`, `build_eager_registry`, `build_decode_registry` | W3 | U5 |
| R01 | model_executor/model_runner.py:1044-1052 | `init_attention_backends` creates `QSAHiSparseCoordinator` when the kvcache adapter uses leases, with the live TP CPU group `get_parallel().tp_group.cpu_group` (production; the pin's `ModelRunner` has no `tp_group`) | hisparse | `sglang.srt.model_executor.model_runner.ModelRunner.init_attention_backends` (pin 1083) | after: the remaining tail only prepares the DCP-replicated `q_proj` and does not touch the coordinator Main 582168dd7c binds the single attn_backend via RunnerIds (#46990); the QSA coordinator is still installed after construction with the live TP CPU group. | `ModelRunner._prepare_replicated_q_proj`, `runtime_context.get_parallel` | W3 | U1 |
| R02 | model_executor/model_runner.py:1896-1902, 1910-1913 | Raise when QSA full-graph decode cannot run the graph. Skip `num_real_reqs.fill_` when the QSA graph is enabled | hisparse (deviation D7): gated on `hisparse_coordinator.adapter`, which upstream `HiSparseCoordinator` lacks | `sglang.srt.model_executor.model_runner.ModelRunner._prepare_eager_forward_batch` (pin 1696) | before (deviation D7): raise for decode under the QSA graph. The only caller is `_forward_raw`'s eager branch, reached exactly when the decode graph cannot run, so the raise now follows `_forward_raw`'s coordinator block (`wait_for_pending_backup` is a no-op for QSA). The fill is upstream's: under the QSA graph it writes the batch size that `prepare_graph_replay` (G02) writes into the runtime's real-row count before every replay. Was replace (110) of `_forward_raw` | `ModelRunner._forward_raw` | W3 | U5 |
| C01 | model_executor/pool_configurator.py:12, 224, 317-365 | `DefaultPoolConfigurator`: `_bias = 0`. With p2-offload, bias = the fixed raw + ring bytes, and the cell size becomes compressed-only | hisparse: env-gated; `_bias` is 0 otherwise | `sglang.srt.model_executor.pool_configurator.DefaultPoolConfigurator.__init__` (pin 222) | after: the block is appended at the end of the body, which has no early return and does not read `_bias`. The class has no subclasses | `DefaultPoolConfigurator._compute_qsa_cell_size`, `layers.attention.qsa.config.parse_qsa_profile`, `sglang.srt.mem_cache.qsa_kv_pool.QSATokenToKVPool` (class; `index_state_dtype` is a class attribute, not a definition) | W3 | U4 |
| C02 | pool_configurator.py:648 | `calculate_pool_sizes` subtracts `self._bias` | hisparse | `sglang.srt.model_executor.pool_configurator.DefaultPoolConfigurator.calculate_pool_sizes` (pin 614) | before: pass `available_bytes - self._bias`. The first statement re-clamps it with `max(..., 0)` and is the argument's only use. R2: v0.5.22 subtracts its own fixed reservation there (`_fixed_overhead_bytes`, the logical-page KV sharding scratch, 0 without sharding; `de487f8039`, #40102), so both are charged once each, as a hand merge of the two edits would (test with a nonzero scratch) | none | W3 | U4 |
| C03 | pool_configurator.py:216-220 | Class docstring | drop: docstring only | none | none | none | W3 | none |
| G01 | model_executor/runner/decode_cuda_graph_runner.py:91, 1175-1184, 1255 (del), 1262-1268 | `capture_one_shape`: require `FullCudaGraphBackend` under the QSA graph. Compute `shape_key` before `forward_context` (moved out of `canary_ctx`). Enter `qsa.graph_capture`. Chain `qsa.after_graph_warmup` after the attention warmup hook | hisparse: everything is gated on the adapter, and the `shape_key` move is pure (§4 item 3) | `sglang.srt.model_executor.runner.decode_cuda_graph_runner.DecodeCudaGraphRunner.capture_one_shape` (pin 1236-1360) | replace (135): the context enters mid-function, after `capture_prepare`, and the warmup hook is a closure. Kept at v0.5.21, 35f3c96ff4 and v0.5.22 (P3): `capture_prepare` fills `num_real_reqs` (the runtime's `real`), which `graph_capture` zeroes, so an around on the method is not equivalent. v0.5.22's edits (dLLM input preparation in `run_once`, a removed comment; `capture_prepare` now also binds the KV index translator's runner slots, still before `graph_capture`) merge cleanly Main 582168dd7c retains the copy with a hand merge: #43898 removes stream_idx/PD keys; #44994 publishes the live batch context; capture_head_hooks, UOCR prologue and forked metadata-prep join are kept. QSA capture enters after capture_prepare; its native key uses the new three-argument API. RESOLVED documents the conflict. | `DecodeCudaGraphRunner._make_graph_key`, `._capture_graph_size`, `.capture_prepare`, `._run_in_graph_metadata_prep`, `._forks_draft_metadata_prep`, `runner_utils.forked_metadata_prep.join_in_graph_metadata_prep`, `FullCudaGraphBackend`, `forward_context`, `maybe_flashinfer_autotune_speculative_draft` | W3 | U5 |
| G02 | decode_cuda_graph_runner.py:1307-1311, 1396-1398, 1490 | `load_batch`: reject external preplanning under the QSA graph. Call `qsa.prepare_graph_replay` before the buffer fill. Skip `num_real_reqs.fill_` | hisparse | `sglang.srt.model_executor.runner.decode_cuda_graph_runner.DecodeCudaGraphRunner.load_batch` (pin 1377-1591) | replace (223): three mid-function insertions. Kept at v0.5.21, 35f3c96ff4 and v0.5.22 (P3): no seam lies between the bucket choice and `fill_from`. v0.5.22's edits (dLLM input preparation on the preplanned path, `_set_dp_real_num_tokens` after the input copy / `fill_from`, the capture size passed to `_resolve_attention_variant`) merge cleanly Main 582168dd7c retains the copy with a hand merge: #43898 removes stream keys, #34031/#34038 carry the ragged layout directly, and the new early-verify staging, skip_slots and factored replay metadata helpers are preserved. QSA preparation remains immediately before fill_from; RESOLVED documents the conflict. | `buffer_registry.fill_from`, `._set_dp_real_num_tokens`, `._glue_key`, `._take_early_verify_metadata`, `._init_replay_attn_metadata`, `._init_replay_attn_metadata_from_view`, `._copy_replay_inputs`, `EarlyVerifyMetadata`; Appx B | W3 | U5 |
| G03 | decode_cuda_graph_runner.py:1516-1519, 1539-1541 | `execute`: enter `qsa.graph_replay_scope` inside `replay_session`. Call `qsa.finish_graph_replay` directly after `backend.replay` | hisparse (deviation D6) | `sglang.srt.model_executor.runner.decode_cuda_graph_runner.DecodeCudaGraphRunner.execute` (pin 1598) + `sglang.srt.model_executor.runner.decode_cuda_graph_runner.DecodeCudaGraphRunner._process_output_after_replay` (pin 1677) | around (deviation D6; `execute`: enter `qsa.graph_replay_scope` around the call, which now also encloses `timer_ctx` and `replay_session`, a bare yield for the full backend) + after (`_process_output_after_replay`, the v0.5.21 seam called only by `execute`: `qsa.finish_graph_replay`, which now follows `_publish_read_done`; for QSA decode on CUDA that publish is an attribute assignment `finish` does not read; without an in-graph marker the pin resolves IN_REPLAY to POST_REPLAY, so the event is recorded before `finish`, whose copies read only runtime-owned buffers). Was replace (84) of `execute`. At v0.5.22 `execute`, the seam, `_publish_read_done`, `_resolve_shared_read_ends` and every `shared_read_ends` above are unchanged, and neither QSA nor GDN overrides it Main 582168dd7c adds model_context and backend.prepare_replay before load_batch. FullCudaGraphBackend inherits the base prepare_replay=False, so QSA still always passes G02; both that base contract and supports_shared_read_events are fingerprinted along with BaseRunner.model_context. The finish ordering in D6 is unchanged. | `DecodeCudaGraphRunner._publish_read_done`, `._resolve_shared_read_ends`, `FullCudaGraphBackend.replay_session`, `AttentionBackend.shared_read_ends`, `HybridLinearAttnBackend.shared_read_ends`, `QwenSparseAttnBackend`, `GDNAttnBackend` | W3 | U5 |

### W4: QSA attention

| ID | Fork file:lines | Behavior | Feature: justification | Hook target (pin) | Type: why | depends (key) | WS | U |
|---|---|---|---|---|---|---|---|---|
| Q01 | layers/attention/qwen_sparse_attn_backend.py:130-138 | On SM86/SM89 without `flash_attn`, use SGLang's vendored varlen flash-attention instead of FA4 cute | model_compat: changes the kernel on consumer GPUs | `sglang.srt.layers.attention.qwen_sparse_attn_backend._resolve_flash_attn_varlen_func` (pin 82) | replace (55): inserted between two try-blocks (after the pin's ROCm aiter probe). The copy equals the reference's definition, keeps `@lru_cache(maxsize=1)`, and the wrapper must expose `cache_clear` (§6, G5) | `sglang.kernels.ops.attention.flash_attention.flash_attn_varlen_func`, `utils.is_hip`, `utils.is_sm121` | W4 | U6 |
| Q02 | qwen_sparse_attn_backend.py:274-278 | `__init__`: FA2 graph-wrapper state (`_fa2_graph_wrappers`, `_workspace`, `_shape`, `_unavailable`, `_active_logged`) | model_compat (rule 2): Q12's compat-owned verbatim body reads `_fa2_graph_wrappers` and `_fa2_graph_active_logged`; inert without the runtime | `sglang.srt.layers.attention.qwen_sparse_attn_backend.QwenSparseAttnBackend.__init__` (pin 210) | after: also sets `qsa_hisparse = None` only if absent (§2, C3). The reference's statements after the block are plain assignments that nothing in `__init__` reads | `QwenSparseAttnBackend.__init__` | W4 | U6 |
| Q03 | qwen_sparse_attn_backend.py:11, 237 (del), 281-299, 994, 1444-1455 | `__init__`: with `SGLANG_QSA_HISPARSE_V3` set, build `QSAHiSparseRuntime`/`SingleRequest` and attach it as `token_to_kv_pool.qsa_hisparse`. While a runtime is attached the pin's fused #40972 KV path (`_fused_kv_pool_eligible`, block-expansion deferral) stays off: the reference adds `_fused_kv_eligible()` (`qsa_hisparse is None and _supports_fused_kv_pool(pool)`) and computes the flag after the runtime (production merge 80dc48ddfc) | hisparse: env-gated; with no runtime `_fused_kv_eligible()` equals the pin's `_supports_fused_kv_pool(pool)` | `sglang.srt.layers.attention.qwen_sparse_attn_backend.QwenSparseAttnBackend.__init__` (pin 210) + new member `sglang.srt.layers.attention.qwen_sparse_attn_backend.QwenSparseAttnBackend._fused_kv_eligible` | after (same argument as Q02; with a runtime the hook recomputes `_fused_kv_pool_eligible`, which nothing in `__init__` reads) + attach. The reference's other call, the late pool binding in `_capture_cuda_graph_metadata` (line 994), runs only without a runtime (attaching one needs the pool at construction), where it equals the pin's expression: no hook | `QwenSparseAttnBackend.__init__`, `._supports_fused_kv_pool`, `._can_defer_block_expansion` | W4 | U23/U6 |
| Q04 | qwen_sparse_attn_backend.py:38, 306-343 | New `_kv_descales` and `_store_kv`: for FP8 KV with non-unit scales, `set_kv_buffer` gets scales and cloned K/V; with a runtime, `write_locations` remaps. New `_kv_descale_kwargs` (production bdb935d70f): `{k_scale, v_scale}` for FP8 buffers, else `{}`, passed by the prefill and reference reads (Q08, Q12) | model_compat: FP8 KV path. The `qsa_hisparse` branch is inert (rule 2) | new members on `sglang.srt.layers.attention.qwen_sparse_attn_backend.QwenSparseAttnBackend` | attach: new methods (§6, G1) | `memory_pool.HybridLinearKVPool.set_kv_buffer`, `MHATokenToKVPool.set_kv_buffer` (divides in place), A01 | W4 | U6 |
| Q05 | qwen_sparse_attn_backend.py:756, 793-802, 843 | Eager plain decode (no spec) sets `decode_score_width = ceil(max_blocks/page)*page`, matching the CUDA graph | model_compat: changes eager decode score width (§4 item 6) | `sglang.srt.layers.attention.qwen_sparse_attn_backend.QwenSparseAttnBackend._metadata_from_forward_batch` (pin 578) | after: when the batch is not idle or empty, `should_reuse_mtp_sparse_indices` is false (pure), the mode is decode, and `spec_info` is None, `msgspec.structs.replace` `indexer_metadata` with the width. Requires T04. Fallback: replace (199) | `QwenSparseAttnBackend.should_reuse_mtp_sparse_indices`, `._empty_metadata`, T04 | W4 | U8 (gap: not named) |
| Q06 | qwen_sparse_attn_backend.py:865-866 | `init_forward_metadata` calls `qsa_hisparse.begin_batch(fb)` for non-idle batches | hisparse | `sglang.srt.layers.attention.qwen_sparse_attn_backend.QwenSparseAttnBackend.init_forward_metadata` (pin 765) | before: skip when the batch is idle (the fork's early return) | none | W4 | U6 |
| Q07 | qwen_sparse_attn_backend.py:1067-1078 | `_capture_cuda_graph_metadata` plans an SM89 FlashInfer ragged FA2 graph wrapper for P2 graph decode | hisparse | `sglang.srt.layers.attention.qwen_sparse_attn_backend.QwenSparseAttnBackend._capture_cuda_graph_metadata` (pin 883) | after: all inputs are keyword arguments, and `metadata_rows = bs` for decode with no spec. The insertion is at the end | `._is_speculative_paged_mode`, Q09 | W4 | U5/U6 |
| Q08 | qwen_sparse_attn_backend.py:1581, 1602-1603, 1606-1607, 1610, 1648-1651, 1654-1656, 1658, 1673 | `forward_extend`: store through `_store_kv`. Chunk prefill gathers raw slots via `qsa_hisparse.prefill_slots`. The reference and cached-prefix chunk-prefill reads pass the FP8 descales (`_kv_descale_kwargs`, production bdb935d70f). P6 (R2): v0.5.22 packs cached-prefix K/V with `pack_qsa_prefill_kv(..., output_dtype=q.dtype)` (#41933, `047405f534`), a cast without the scale; without a runtime the copy packs with it but without `output_dtype`, so FP8 K/V reach A05 raw and the descales are applied exactly once, in the A04 kernel, on bytes identical to production's `index_select` gather; with a runtime it keeps production's `prefill_slots` gather | model_compat (both features; rule 2 copies the inert `qsa_hisparse` branch) | `sglang.srt.layers.attention.qwen_sparse_attn_backend.QwenSparseAttnBackend.forward_extend` (pin 1430-1535) | replace (125): mid-function call changes. P6: keep; hand merge with #41933 (`RESOLVED`): the descales need the layer inside the chunk kernel call, so no hook on `pack_qsa_prefill_kv` reproduces it without cross-call state. The runtime requires the prefill graph disabled, so the reference's breakable-graph slot table (removed by #41933) never applied with a runtime | Q04, Q13, A03, A05, A12, `._forward_extend_cp`, `._resolve_metadata`, `._forward_paged_attention`, `layers.cp.utils.is_cp_active`, `sparse_attn.pack_qsa_prefill_kv` | W4 | U6 |
| Q09 | qwen_sparse_attn_backend.py:69-79, 1805-1903 | `_resolve_flashinfer_qsa_ragged` (module) + `_qsa_local_head_shape`, `_ensure_fa2_graph_wrapper`, `_can_run_fa2_graph` | model_compat (rule 2): `_can_run_fa2_graph` is called by Q12's verbatim body. All four are inert without the runtime; only Q07 (hisparse) calls the other two | new members on `sglang.srt.layers.attention.qwen_sparse_attn_backend.QwenSparseAttnBackend` | attach (3 methods); the module function lives in the plugin | flashinfer `BatchPrefillWithRaggedKVCacheWrapper` (external) | W4 | U6 |
| Q10 | qwen_sparse_attn_backend.py:1962, 2010-2011 | `_forward_trtllm_sparse` passes FP8 descales to compact extraction (the gather branch; the pin's fused #40972 branch is reached only with unit descales, Q13) | model_compat: FP8 KV | `sglang.srt.layers.attention.qwen_sparse_attn_backend.QwenSparseAttnBackend._forward_trtllm_sparse` (pin 1682-1815) | replace (137): extra arguments in a mid-function call. P6: keep; the copy is v0.5.22's definition (its fused branch passes `visible_page_size`, #41933; `_get_fa2_scratch` now zero-fills new scratch) plus the reference's change, a clean merge | A09, `._get_trtllm_sparse_tables`, `._get_fa2_scratch`, `._uses_block_indices`, `qsa.fused_kv.fused_kv_prepare`, `sparse_attn.qwen_sparse_valid_counts_triton` | W4 | U6 |
| Q11 | qwen_sparse_attn_backend.py:2074-2082 | `forward_decode`: store through `_store_kv`, then `qsa_hisparse.after_store(layer[, graph=True])` | model_compat (both; rule 2) | `sglang.srt.layers.attention.qwen_sparse_attn_backend.QwenSparseAttnBackend.forward_decode` (pin 1817) | replace (30): `after_store` must follow the store (after the pin's fused attempt, off under the runtime, Q03) and precede paged attention. The copy equals the reference's definition | Q04, Q12, Q13, `._resolve_metadata` | W4 | U6 |
| Q12 | qwen_sparse_attn_backend.py:61, 2100-2107, 2111-2130, 2143-2192, 2195-2251, 2253-2255 (del) | `_forward_paged_attention`: `qsa_hisparse.selected()` buffers. trtllm is disabled under HiSparse. NVTX ranges (the pin's ROCm packed decode merged into `qsa.fa2_attention`). FP8 scratch dtype and descales, also on the reference read (production bdb935d70f). FA2 graph wrapper. `capture_decode`. In D04, gather a single query after KV storage and restore its position before the in-place gate. | model_compat (both; rule 2) | `sglang.srt.layers.attention.qwen_sparse_attn_backend.QwenSparseAttnBackend._forward_paged_attention` (pin 1842-1953) | replace (171): the copy equals the reference's definition | Q01, Q09, Q10, A09, A11, A12, `_resolve_trtllm_sparse_decode`, `qwen_sparse_fa2_cu_seqlens_triton`, `._expand_block_indices`, `utils.common.is_hip`, `._get_fa2_scratch`, `utils.nvtx_utils.profile_range` (`operations_nvtx_range` is a module-level `partial`, not fingerprintable) | W4 | U6 |
| Q13 | qwen_sparse_attn_backend.py:1526-1531 | `_try_fused_kv_attention` returns None (keeps the descaling `_store_kv` and gather path) when the K buffer is FP8 and the layer's descales are not unit: the pin's fused KV prepare stores `cast_fp8(x)` without the write divide and packs cached FP8 without the read scale (production merge 80dc48ddfc) | model_compat: FP8 KV with calibrated scales, HiSparse unset | `sglang.srt.layers.attention.qwen_sparse_attn_backend.QwenSparseAttnBackend._try_fused_kv_attention` (pin 1363) | around: the reference evaluates the guard after checks that only return None and have no side effects, so returning None first gives the same result. The hook evaluates it under the reference's first preconditions (eligible pool, CUDA q, K/V present, decode or target-verify); there every caller (Q08, Q11) reads the same layer's K buffer in `_forward_paged_attention` when this returns None, so `get_key_buffer`'s only side effect (HiCache's per-layer load wait) occurs in the same step, earlier. Fallback: replace (72) | `._supports_fused_kv_pool`, `MHATokenToKVPool.get_key_buffer`, Q04 | W4 | U6 |
| T01 | layers/attention/qsa/kernel.py:12-61 | Exact stable top-k (`_qsa_stable_topk`) with tile sizing | model_compat (deterministic inference) | none | moved/owned: `kernels/qsa_topk.py` | none | W4 | U8 |
| T02 | qsa/kernel.py:78, 80-85, 89-90, 123-124; qsa/metadata.py:15, 129-138; qsa/qsa_indexer.py:32, 454-458, 485 | `qsa_fast_topk(deterministic=)` routes to the stable top-k. `topk_transform` and `select_prefill_tokens` pass the exec-config flag. The kernel.py:123-124 `torch.topk` rewrite is behavior-identical | model_compat: active whenever `enable_deterministic_inference` | `sglang.srt.layers.attention.qsa.kernel.qsa_fast_topk` (pin 23) | around: accept `deterministic`. When it is omitted, compute it with the fork's expression (`get_context().is_config_namespace_published("exec") and get_exec().deterministic.enable_deterministic_inference`). At the pin the only callers are these two and T03, and in the fork each passes exactly that expression. With deterministic inference disabled, a T06-prefill scope uses the stable prefill selector. Other calls delegate to the original. Fallback: replace `topk_transform` (24) and `select_prefill_tokens` (61) | `QSAIndexerMetadata.topk_transform`, `QSAIndexer.select_prefill_tokens` (rely on the default) | W4 | U8 |
| T03 | qsa/qsa_indexer.py:516-520, 534-538 | `select_decode_tokens`: under deterministic inference, skip the JIT `fast_topk` and pass the flag. In D04, select matching Q, page table, lengths and position after updating all pending and compressed keys. Expose the result to the native anchor gather at its original row. | model_compat | `sglang.srt.layers.attention.qsa.qsa_indexer.QSAIndexer.select_decode_tokens` (pin 491) | replace (55): mid-function branch predicate. P6: keep; hand merge with #43463 (`23a1f53fc3`, `RESOLVED`), which bounds the decode MQA by the context length when `fast_topk` selects (`min_scored_len`: short rows unscored, logits past each length unset). The deterministic flag is read before `qsa_mqa_decode` and folded into `use_fast_topk`, so the bound is never requested for the stable top-k, which reads every score; deterministic decode scores every row as in the reference. On Ada, TP1 P2 decode and speculative steps collect the radix result in index order, resolving cutoff ties by smaller index without reading unscored rows | T02, T05, `qsa.mqa.qsa_mqa_decode`, `qsa.kernel.expand_qsa_block_indices`, `sglang.kernels.ops.attention.fast_topk.fast_topk` | W4 | U8 |
| T04 | qsa/metadata.py:89-91, 234-235, 247-248 | `QSAIndexerMetadata.decode_score_width` field; `get_decode_mqa_inputs` uses it as the score stride | model_compat (with Q05) | `sglang.srt.layers.attention.qsa.metadata.QSAIndexerMetadata` (pin 46) | replace (class): a frozen msgspec subclass adding the field (default None) and overriding `get_decode_mqa_inputs` verbatim (53). A Struct field cannot be added otherwise (`test_replace_deltas.py` lists it in RESOLVED: the copy is a subclass, not the whole class) | `metadata.compressed_decode_view` | W4 | U8 |
| T05 | kernels/jit/csrc/elementwise/fast_topk.cuh (12 hunks) | JIT `fast_topk` keeps every candidate when a radix threshold bin overflows the 4K shared-memory stage: it detects the overflow and refines from a full-row rescan (production 773f3c2d84, fork PR #6; upstream #36807) | model_compat: changes decode/prefill top-k selection on overflowing rows with HiSparse unset | `sglang.kernels.ops.attention.fast_topk.fast_topk` (pin 38) | around: in scope every call runs the plugin copy of the op wrapper (`kernels/fast_topk.py`: the pinned wrapper, identical in the reference, with its own JIT module name, cache directory and export) on the moved/owned kernel (`kernels/csrc/fast_topk/fast_topk.cuh`, byte-identical to the reference), so the in-tree module is never built there; out of scope the original. Callers (T03's copy, the pinned `qsa_fast_topk`) import the module attribute at call time. P6: the in-tree kernel and op wrapper are unchanged at v0.5.22 (sglang-kernel 0.4.9); the plugin kernel keeps the pinned `length <= k` path (indices 0..length-1, no score read) and bounds every rescan by the row length, as #43463's `min_scored_len` requires | `fast_topk._jit_fast_topk_module`, `sglang.kernels.jit.utils` (`load_jit`, `resolve_sources`, `make_cpp_args`, `cache_once`, `is_arch_support_pdl`) | W4 | U8 |
| T06 | TP1 P2 prefill drift on Ada | Stable QSA block order with smaller-index ties | model_compat: Qwen4 TP1 P2 on Ada | `sglang.srt.layers.attention.qsa.qsa_indexer.QSAIndexer.select_prefill_tokens` | around: scope the stable CUDA selector to prefill without changing the global inference flags. An extra radix candidate detects cutoff ties. Unique membership only needs a sort, and tied rows use the stable collector. | `qsa.kernel.qsa_fast_topk`, `runtime_context.get_parallel` | W4 | U8 |
| A01 | layers/attention/qsa/sparse_attn.py:9-40 | `is_fp8_kv_dtype`, `_validate_sparse_gqa_dtypes`, `_unit_scale` | model_compat | none | moved/owned: `kernels/qsa_sparse_attn.py` | none | W4 | U6 |
| A02 | sparse_attn.py:70-71, 93, 135-137, 143-148, 152-160 | `_sparse_gqa_prefill` Triton kernel: FP8 K/V cast, k/v scales, separate accumulation | model_compat | none (JITFunction, not hookable) | moved/owned | none | W4 | U6 |
| A03 | sparse_attn.py:174-185, 200-201, 223 | `sparse_gqa_fwd_interface_triton`: dtype validation, scales, `KV_IS_FP8`, launch of the plugin kernel | model_compat | `sglang.srt.layers.attention.qsa.sparse_attn.sparse_gqa_fwd_interface_triton` (pin 125) | replace (54): the kernel signature changed, so the wrapper must launch the plugin copy. Main maintenance also owns the unchanged reference `_get_best_config` locally: #42087 overrides its tile choice under global batch-invariant mode. The pinned helper dependency remains to fingerprint the full module and imported launch table data | `sparse_attn._get_best_config` | W4 | U6 |
| A04 | sparse_attn.py:241-242, 264, 307-308, 314-319, 323-331 | `_sparse_gqa_chunk_prefill` kernel: FP8-only cast and scales (the unconditional cast is removed) | model_compat | none | moved/owned | none | W4 | U6 |
| A05 | sparse_attn.py:345-356, 358, 376-377, 399 | `sparse_gqa_fwd_interface_triton_ck`: validation, scales, plugin kernel | model_compat | `sglang.srt.layers.attention.qsa.sparse_attn.sparse_gqa_fwd_interface_triton_ck` (pin 369) | replace (59): same reason as A03; local reference launch selector preserves global batch-invariant ON geometry, while the native helper dependency guards imported table data | `sparse_attn._get_best_config` | W4 | U6 |
| A06 | sparse_attn.py:440-442 | Comment | drop: comment only | none | none | none | W4 | none |
| A07 | sparse_attn.py:474-475, 484, 519-525 | `_compact_kv` kernel: FP8 dequant with scales; implicit store cast | model_compat | none | moved/owned | none | W4 | U6 |
| A08 | sparse_attn.py:529-531 | Docstring | drop: docstring only | none | none | none | W4 | none |
| A09 | sparse_attn.py:622-623, 642-644, 659-660, 669 | `qwen_sparse_kv_extraction_compact_triton`: scale kwargs, dtype-pair check, `DEQUANTIZE_FP8`, plugin kernel | model_compat | `sglang.srt.layers.attention.qsa.sparse_attn.qwen_sparse_kv_extraction_compact_triton` (pin 606) | replace (63): same reason as A03 | none beyond A07 | W4 | U6 |
| A10 | sparse_attn.py:609 | `__all__` adds `is_fp8_kv_dtype` | drop: the plugin exports it from its own module | none | none | none | W4 | none |
| A11 | sparse_attn.py:406-417, 426, 443-444, 466 | `sparse_gqa_packed_decode_triton` (the pin's ROCm packed decode, which reuses the chunk-prefill kernel): optional `k_scale`/`v_scale`, dtype validation and `KV_IS_FP8` for A04's signature (production's re-merge of the fork's kernel change) | model_compat | none | moved/owned: `kernels/qsa_sparse_attn.py` (the reference's definition and local reference launch selector, launching the A04 copy; the native selector dependency fingerprints imported table data), bound by Q12's copy as an import-level mechanical edit; the only pinned caller is Q12's target | `sparse_attn._get_best_config` | W4 | U6 |
| A12 | qsa/kernel.py:334-335, 351, 361-362, 364-368, 371-372, 383-385, 388-390 | `qsa_sparse_attention` and `qsa_sparse_attention_reference` accept `k_scale`/`v_scale` and restore `stored * scale` in the torch reference (production bdb935d70f) | model_compat | none | moved/owned: `kernels/qsa_sparse_attn.py` (the reference's definitions), bound by Q08's and Q12's copies as an import-level mechanical edit; their targets are the only pinned callers, so pinned callers never pass scales | none | W4 | U6 |

### W5: model compatibility

| ID | Fork file:lines | Behavior | Feature: justification | Hook target (pin) | Type: why | depends (key) | WS | U |
|---|---|---|---|---|---|---|---|---|
| J01 | kernels/ops/moe/moe_wna16_marlin.py:20-23, 25, 73, 75-84, 153-155 | Op wrapper: `use_deterministic_reduce` kwarg and a 4th template arg. Requires blockM8 and no atomics | model_compat | none | moved/owned: `kernels/marlin_moe.py`, with its own JIT module (§3) | `sglang.kernels.jit.utils.load_jit` / `make_cpp_args` / `cache_once` | W5 | U8 |
| J02 | kernels/jit/csrc/gemm/marlin_moe/marlin_template.h (4 hunks), moe_wna16_marlin.cuh (10 hunks), stripe_schedule.h (new) | `kDeterministicReduce` template parameter: whole-K stripe iteration and a fixed launch config | model_compat | none | moved/owned: `kernels/csrc/marlin_moe/` (§3) | in-tree `csrc/gemm/marlin/*.cuh` headers | W5 | U8 |
| J03 | layers/moe/fused_moe_triton/fused_marlin_moe.py:9-12, 213-222, 271-274, 333-339, 368, 432 | Under deterministic inference: stable token alignment, `block_size_m = 8`, no atomic add, `use_deterministic_reduce` | model_compat: any Marlin MoE model with deterministic inference | `sglang.srt.layers.moe.fused_moe_triton.fused_marlin_moe.fused_marlin_moe` (pin 149) | replace (315): mid-function. The pinned attribute is the eager custom-op packet `torch.ops.sglang.fused_marlin_moe`, so the copy must be registered with `register_custom_op(op_name=<distinct>, out_shape="hidden_states")` (§6, G4) | `fused_moe_triton.moe_align_block_size`, `fused_marlin_moe.get_scalar_type`, `situ_and_mul`, `swiglu_limit_func`, J01, J04 (`register_custom_op` cannot be fingerprinted: 5 overloads) | W5 | U8 |
| J04 | layers/moe/fused_moe_triton/stable_align.py (new) | `moe_align_block_size_stable` | model_compat | none | moved: `kernels/stable_align.py` (done) | none | W5 | U8 |
| Z01 | hardware_backend/gpu/quantization/gptq_kernels.py:3-4, 279-280, 289-290, 294-299, 316-317 | Call `gc.collect()` and `torch.cuda.empty_cache()` after each repack. The w13 scale permute uses `size_k = scales.shape[1] * group` instead of `intermediate_size_per_partition` | model_compat: every GPTQ Marlin MoE load | `sglang.srt.hardware_backend.gpu.quantization.gptq_kernels.GPTQMarlinMoEKernel.process_weights_after_loading` (pin 225) | replace (91): mid-function | `gptq_kernels.gptq_marlin_moe_repack`, `layers.quantization.marlin_utils.marlin_moe_permute_scales`, `layers.quantization.utils.replace_parameter` | W5 | U7 |
| Z02 | layers/quantization/gptq/schemes/gptq_moe.py:200, 239, 247 | w2 group scales are sized without `moe_tp_size`; w13/w2 scales use `params_dtype` instead of fp16 | model_compat | `sglang.srt.layers.quantization.gptq.schemes.gptq_moe.GPTQMarlinMoEScheme.create_weights` (pin 180) | none: superseded by upstream #35955 (`3256c33825`); BF16 scales and local non-act-order groups now native; act-order retains the full TP scale table | `utils.common.set_weight_attrs`, `FusedMoeWeightScaleSupported` | W5 | U7 |
| Z03 | layers/quantization/auto_round.py:524-532 | When Marlin rejects g128 but accepts g64, use Marlin g64 and set `layer._marlin_g64_expand_scales` | model_compat | `sglang.srt.layers.quantization.auto_round.AutoRoundConfig.apply_gptq_quant_layer` (pin 437) | replace (142): mutates mid-function locals | `check_moe_marlin_supports_layer`, `AutoRoundConfig.get_layer_config`, `.get_gptq_config_kwargs` | W5 | U7 |
| Z04 | layers/moe/fused_moe_triton/layer.py:1028-1032 | `weight_loader` applies `repeat_interleave(2, dim=0)` to `*_scales`/`*_qzeros` on flagged layers | model_compat (part of Z03) | `sglang.srt.layers.moe.fused_moe_triton.layer.FusedMoE.weight_loader` (pin 1012) | before: the only preceding branch is the static-mxfp4 path, unreachable for AutoRound-flagged layers. Must handle positional and keyword calls. The bound `weight_loader` is captured at layer construction, after activation | `FusedMoE.weight_loader` | W5 | U7 |
| Z05 | layers/moe/fused_moe_triton/layer.py:497 | Deferred-finalize log message changes from debug to info | drop (deviation D1, owner-accepted 2026-10-07): log-only; reproducing it needs a 235-line replace of `FusedMoE.__init__` | none | none | none | W5 | none |
| H01 | layers/hc_mix_triton.py:3-27 | Module docstring | drop | none | none | none | W5 | none |
| H02 | hc_mix_triton.py:67 | Kernel docstring | drop: changes only the Triton source hash | none | none | none | W5 | none |
| H03 | hc_mix_triton.py:161-297 | `_hc_mix_stable_persistent_kernel` (fixed-order split-K) | model_compat | none | moved/owned: `kernels/hc_mix.py` (calls the pinned `_grid_barrier`) | `sglang.kernels.ops.gemm.hc_mix._grid_barrier` (v0.5.21 moved `layers/hc_mix_triton.py` there unchanged, #41243) | W5 | U8 |
| H04 | hc_mix_triton.py:317 (del) | Blank line | drop | none | none | none | W5 | none |
| H05 | hc_mix_triton.py:319-323, 325-327 | `fused_hc_mix_supported(stable=)`: the stable path bypasses the deterministic early return | model_compat | none: only H08's copy passes `stable`; for every pinned caller the fork's predicate equals the pinned `sglang.kernels.ops.gemm.hc_mix.fused_hc_mix_supported` | moved/owned: `kernels/hc_mix.py` (verbatim), bound by H08's copy as an import-level mechanical edit. Was replace (23) until v0.5.21 | `sglang.kernels.ops.gemm.hc_mix._deterministic_inference` (declared by H08) | W5 | U8 |
| H06 | kernels/ops/gemm/hc_mix.py:349-351, 359-365, 369, 378-411 | `fused_hc_mix(stable=, stable_splits=)` launches the stable kernel | model_compat | `sglang.kernels.ops.gemm.hc_mix.fused_hc_mix` (pin 182; moved unchanged from `layers/hc_mix_triton.py`, #41243) | around: `stable=True` runs the plugin copy of the fork body (70). H09 also uses it for the Ada TP1 P2 HC decode down projection without changing global inference flags | `gemm.hc_mix._get_counters`, H03 | W5 | U8 |
| H07 | layers/hyperconnection.py:93 | `HyperConnectionBase.mix(stable=)` signature | drop: unreachable. `GatedResidual`, the only subclass, overrides `mix`, and no caller passes `stable` to the base | none | none | none | W5 | none |
| H08 | hyperconnection.py:222, 236-258 | `GatedResidual.mix(stable=)`: stable fused kernel, falling back to the torch.compile chain | model_compat | `sglang.srt.layers.hyperconnection.GatedResidual.mix` (pin 236) | around: `stable` defaults to E01's `_stable_hc()` when omitted. False goes to the original (identical to the fork's non-stable branch); True runs the plugin copy (79), whose `fused_hc_mix_supported` is the plugin copy of the fork's predicate (H05). P6 (#42175): `mix` takes `normalized_input` and returns `(hyper_input, normed, partials)`, partials being the SM100 batch-1 decode gate; the hook forwards `normalized_input` to the original, and the stable path (the reference's copy, unchanged) returns partials None, so `combine`/`combine_and_normalize` run the reference's combine and no prepared norm reaches a stable mix. Fallback: replace (79) plus E02's three replaces | H05, H06, `GroupedGemmaRMSNorm.forward`, `GatedResidual.combine`, `.combine_and_normalize` | W5 | U8 |
| H09 | TP1 P2 decode | Fixed-order HC down projection on Ada | model_compat | `sglang.srt.models.qwen4_exp.Qwen4ExpModel.forward` | around: scope H06 to decode, target verify and draft extend v2. The HC launch sums K tiles in ascending order and stores the result in the consumed first split of its scratch. Single-request, three-row target verify supports a 16-column two-stage up projection via `SGLANG_QSA_TP1_VERIFY_HC_J16=1` and a losslessly packed down projection on 128-SM Ada via `SGLANG_QSA_TP1_VERIFY_HC_PACKED_DOWN=1`. | H06, `runtime_context.get_parallel` | W5 | U8 |
| E01 | models/qwen4_exp.py:85, 141-147 | `_stable_hc()` (reads `get_exec`) | model_compat | none | moved/owned: plugin helper used by H08 | none | W5 | U8 |
| E02 | qwen4_exp.py:1407-1409, 1421-1423, 1772-1774 | The three `mix()` calls pass `stable=_stable_hc()` | model_compat | none (covered by H08's default; at v0.5.22 the only `mix()` call sites are `_MixStreams.__call__`, `Qwen4ExpLayerExtensionMixin._attn_mix` and `._ffn_mix`, which replaced the reference's three) | none. Fallback: replace those three (4, 13, 7) | H08 | W5 | U8 |
| E03 | qwen4_exp.py:621-623, 628 (del), 632-649 | `Qwen4ExpNGramEmbedding.__init__`: the embedding is built on `meta` whenever `ple_offload_embedding`. int8/int8_row dtype. `ple_row_scale_mode` validation | model_compat | `sglang.srt.models.qwen4_exp.Qwen4ExpNGramEmbedding.__init__` (pin 547) | replace (110): mid-function. Rewrite the zero-argument `super()` (§6, G2). The pin already builds the table on `meta` for offload and wraps it in `Qwen4ExpPinnedHostEmbedding` here; the reference sets the int8 dtype and `ple_row_scale_mode` before the wrapping (the copy equals its definition) | `VocabParallelEmbedding.__init__`, `qwen4_exp._ple_table_is_fp8`, `._use_attn_tp_ngram`, `Qwen4ExpNGramEmbedding._build_head_vocab_and_offsets`, `runtime_context.get_parallel`, E06 | W5 | U7 |
| E04 | qwen4_exp.py:769, 774-775, 786-787, 795-798 | `_gather_ple_embedding_from_pinned_kernel`: int8 pointer and per-row scale | model_compat | none | moved/owned: `kernels/ple_gather.py` | none | W5 | U7 |
| E05 | qwen4_exp.py:811-813 | Class docstring | drop | none | none | none | W5 | none |
| E06 | qwen4_exp.py:953-957, 959-960, 997-1008 | `Qwen4ExpPinnedHostEmbedding.__init__`: accept int8; pinned NaN-filled `row_scale` buffer | model_compat | `sglang.srt.models.qwen4_exp.Qwen4ExpPinnedHostEmbedding.__init__` (pin 909) | replace (70): mid-function | `qwen4_exp_ple_table.allocate_ple_host_table`, `make_ple_file_prefetcher`, `make_ple_file_rss_trimmer` | W5 | U7 |
| E07 | qwen4_exp.py:1054, 1059-1060 | `gather` passes the `row_scale` pointer and the `is_int8`/`has_row_scale` constexprs to E04 | model_compat | `sglang.srt.models.qwen4_exp.Qwen4ExpPinnedHostEmbedding.gather` (pin 976) | replace (40): kernel arguments changed | `Qwen4ExpPinnedHostEmbedding.allocate_output`, E04 | W5 | U7 |
| E08 | qwen4_exp.py:2243-2245, 2254-2279, 2321-2331, 2539-2549 | `load_weights`: `row_scale` shards, int8 storage consistency errors, post-load NaN coverage check | model_compat | `sglang.srt.models.qwen4_exp.Qwen4ExpForConditionalGeneration.load_weights` (pin 2203) | replace (415): changes are inside the nested closure `load_qwen4_exp_ple_shard`, which cannot be hooked | `Qwen4ExpForConditionalGeneration._load_qwen4_exp_ple_buffer`, `layers.utils.common.get_layer_id`, E06 | W5 | U7 |
| E09 | Qwen4 HTTP chat | Preserve the Qwen4 tokenizer's `</think>` token for the qwen3 reasoner | model_compat | `sglang.srt.entrypoints.openai.serving_chat.OpenAIServingChat._patch_reasoning_skip_special_tokens` | after: preserve the delimiter before request sampling parameters are built | `OpenAIServingChat._process_messages` | W5 | HTTP streaming and non-streaming |
| E10 | Qwen4 HTTP chat | Preserve structured content for the checkpoint's native chat encoder | model_compat | `sglang.srt.parser.template_manager.TemplateManager.load_chat_template` | after: use OpenAI content parts and order paired tool media for the multimodal Qwen4 tokenizer fallback | `TemplateManager._resolve_hf_chat_template`, `OpenAIServingChat._apply_jinja_template`, `OpenAIServingChat._canonicalize_tool_message_order` | W5 | HTTP image and tool-call regression |
| E11 | Qwen4 HTTP chat | Pass native chat token IDs through to vision preprocessing | model_compat | `sglang.srt.entrypoints.openai.serving_chat.OpenAIServingChat._engine_prompt` | after: preserve token IDs for the native tokenizer and processor pair | `OpenAIServingChat._convert_to_internal_request` | W5 | HTTP image and tool-call regression |
| E12 | Qwen4 vision | Load media for native IDs directly | model_compat | `sglang.srt.multimodal.processors.base_processor.BaseMultimodalProcessor.load_mm_data` | around: load media in request order and keep the tokenizer's IDs | `BaseMultimodalProcessor.fast_load_mm_data`, `.validate_mm_data`, `._all_mm_data_is_preprocessed` | W5 | HTTP image regression |
| E13 | Qwen4 vision | Expand vision pads in token space | model_compat | `sglang.srt.multimodal.processors.base_processor.BaseMultimodalProcessor.process_and_combine_mm_data` | before: pass the IDs to Qwen4VLProcessor | `BaseMultimodalProcessor._process_and_collect_mm_items`, `._call_processor` | W5 | HTTP image regression |
| E14 | Qwen4 vision | Keep the expanded processor IDs | model_compat | `sglang.srt.multimodal.processors.qwen_vl.QwenVLImageProcessor.__init__` | after: declare that Qwen4VLProcessor preserves the native prompt IDs | `BaseMultimodalProcessor.process_and_combine_mm_data` | W5 | HTTP image regression |
| E15 | Qwen4 HTTP chat | Keep segment-based tokenization | model_compat | `sglang.srt.entrypoints.openai.serving_chat.OpenAIServingChat._probe_prompt_text_round_trip` | after: select the native tokenizer's ID path since flattening segments changes literal control-token text | `OpenAIServingChat._render_and_encode_chat_template` | W5 | HTTP image and tool-call regression |
| U01 | utils/common.py:4001 | `freeze_gc` logs at info instead of debug (fork commit 39a3373d77) | drop (deviation D2, owner-accepted 2026-10-07): log-only | none | none | none | W5 | none |

### W1: new files (moved)

| ID | Fork file | Feature | Plugin location | WS |
|---|---|---|---|---|
| N01 | mem_cache/qsa_hisparse/{__init__,config,coordinator,layout,runtime,single_request,slots}.py | moved | `hisparse/` (done; imports rewritten) | W1 |
| N02 | mem_cache/qsa_hisparse/{prefix,prefix_cache}.py | moved | `hisparse/` (done); behavior is owned by W6 | W1/W6 |
| N03 | layers/attention/qsa/hisparse_graph.py | moved | `hisparse/graph.py` (done) | W1 |
| N04 | mem_cache/qsa_hisparse_{p2,slots,v3}.py | drop: aliases for legacy import paths; nothing in fork `python/`, `test/` or `scripts/` imports them | none | W1 |

W6 owns no fork hunks outside N02. The call sites its prefix cache depends on
are S01, B06, P01, P02, M01 and M03 (all W2); W6 must verify them.

### P5-D: NUMA interleave (production `eec9df4723`)

Production-only rows (Phase 5). Lines are production `897286b12a` lines.
Upstream (pin) runs the NUMA V2 path (`configure_subprocess`) in the server's
main process, after `load_plugins()`.

| ID | Fork file:lines | Behavior | Feature: justification | Hook target (pin) | Type: why | depends (key) | WS | U |
|---|---|---|---|---|---|---|---|---|
| U02 | environ.py:1537-1539 | Register `SGLANG_NUMA_INTERLEAVE = EnvBool(False)` in `Envs` (NUMA section) | model_compat: changes worker memory placement while `SGLANG_QSA_HISPARSE_V3` is unset (opt-in, default off = upstream). Not scoped: its own opt-in, host memory policy, and the main process publishes no served-model config | new member `SGLANG_NUMA_INTERLEAVE` on `sglang.srt.environ.Envs` (pin 251) | attach: a field absent at the pin; its `name` is set by hand (setattr does not call `EnvField.__set_name__`); `exportable_env_vars` lists it like production's | `environ.Envs`, `EnvField`, `EnvBool`, `exportable_env_vars` | P5-D | none |
| U03 | utils/numa_utils.py:217-221, 224, 231-235 | `_numactl_cpu_mem_args`: memory argument `--interleave=all` instead of `--membind=<node>` when `SGLANG_NUMA_INTERLEAVE` is set; CPU binding and the None (empty CPU intersection) path unchanged | model_compat (as U02) | `sglang.srt.utils.numa_utils._numactl_cpu_mem_args` (pin 223) | after: every non-None pinned result is `<cpu binding> --membind=<node>` with a space-free CPU binding; the hook swaps the last argument, as production builds `f"{cpu_arg} {memory_arg}"` | `numa_utils.configure_subprocess` (calls it by module global), `_probe_numactl_args` | P5-D | none |
| U04 | utils/numa_utils.py:241-243 | `_strip_memory_args` also drops `--interleave` tokens, so a rejected interleave policy falls back to the CPU-only binding | model_compat (as U02) | `sglang.srt.utils.numa_utils._strip_memory_args` (pin 238) | after: the pinned result is the kept tokens joined by single spaces; dropping `--interleave` tokens from it equals production's single filter. `_probe_numactl_args` skips its `--membind` → `--preferred` step for interleave and reaches this step directly | `numa_utils._probe_numactl_args` | P5-D | none |
| U05 | utils/numa_utils.py:239, 262, 311-312 | Docstring of `_strip_memory_args`, docstring and comment of `_probe_numactl_args` describe the interleave fallback | drop: docstring/comments only | none | none | none | P5-D | none |

## 2. Cross-feature conflicts (rule 2)

No target receives a REPLACE from both features, and hisparse adds no hook to
any model_compat REPLACE target.

| # | Target(s) | Model compat | Hisparse | Resolution |
|---|---|---|---|---|
| C1 | `QwenSparseAttnBackend.forward_extend` / `forward_decode` / `_forward_paged_attention` (Q08, Q11, Q12) | REPLACE with the verbatim fork body, including the `qsa_hisparse` branches (`prefill_slots`, `after_store`, `selected`, `capture_decode`, FA2 graph) | none | Rule 2. Hisparse behavior arrives only through `self.qsa_hisparse`, set by Q03 |
| C2 | New members `_store_kv`, `_kv_descales`, `_can_run_fa2_graph`, `_qsa_local_head_shape`, `_ensure_fa2_graph_wrapper` (Q04, Q09) | attach, verbatim and inert without the runtime | Q07's after hook calls `_ensure_fa2_graph_wrapper` and `_qsa_local_head_shape` | Model compat owns the definitions because its verbatim bodies call them; hisparse only calls them. Needs the G1 mechanism |
| C3 | `QwenSparseAttnBackend.__init__` (Q02, Q03) | after: FA2 state; `qsa_hisparse = None` | after: build and attach the runtime | Two after hooks, no replace. HookRegistry runs them in registration order, and `patching.collect` imports model_compat first, so compat runs first. To make the order irrelevant, the compat hook must set `qsa_hisparse` only when absent |
| C4 | `ForwardBatch.init_new` (F01) | none (D3) | after: set `req_pool_indices_cpu` for decode under a QSA lease coordinator (production's condition) | Resolved by deviation D3: upstream's field, no class replace |
| C5 | `Scheduler._build_hisparse_decode_batch` (S03) | after | S04's replace calls it through `self`, which reaches the hooked method | Composition; nothing to resolve |
| C6 | `DecodeCudaGraphRunner.capture_one_shape` (G01) | none | replace | The `shape_key` relocation is pure (§4 item 3), so model_compat has no claim. If review reclassifies it, model_compat would own this replace and hisparse would have to move its capture context into an around, which cannot reproduce the context placement |
| C7 | `Scheduler.init_hisparse_coordinator` (S01, S02) | none | replace + after | Same feature. HookRegistry applies the replace first, then wraps it with the after hook |
| C8 | `QSAIndexerMetadata` (T04) and `qsa_fast_topk` (T02) | class replace; around | none | none |

## 3. Non-Python changes: a plugin-owned Marlin MoE JIT copy

Files: `kernels/jit/csrc/gemm/marlin_moe/{marlin_template.h, moe_wna16_marlin.cuh}`
(modified) and `stripe_schedule.h` (new), plus `kernels/ops/moe/moe_wna16_marlin.py`.
With `kDeterministicReduce = false` (the template default, gated by
`if constexpr`) the fork's kernel is source-equivalent to upstream. The plugin
therefore needs its copy only for J03, and the in-tree op is left unpatched.

**Confirmed feasible** at the pin:

- `load_jit(*args, cuda_files=..., cuda_wrappers=..., extra_include_paths=..., ...)`
  is at `kernels/jit/utils/compile/loader.py:48`. `resolve_sources`
  (`spec.py:125-134`) passes absolute paths through unchanged; relative paths
  resolve against the in-tree `csrc/`. With `header_only=True` (the default)
  the generated `cuda.cu` does `#include "<absolute path>"` and exports each
  wrapper with `TVM_FFI_DLL_EXPORT_TYPED_FUNC` inside `namespace sglang`
  (`spec.py:111-122`).
- Include flags are plain `-I` in this order: toolchain base, then
  `DEFAULT_INCLUDE = [KERNEL_PATH/include]` (`paths.py:30`), then
  `extra_include_paths` (`loader.py:89`, `ninja.py:83-84`). Quoted includes
  search the including file's directory first, then the `-I` list.
- The plugin copy lives at `kernels/csrc/marlin_moe/` and holds all four files:
  the fork's `moe_wna16_marlin.cuh`, `marlin_template.h` and
  `stripe_schedule.h`, plus `kernel.h`, which is unchanged but copied so that
  no `marlin_moe` sibling can resolve to the in-tree copy. It is shipped by the
  existing `kernels/csrc/**/*` package-data rule.
- The fork headers include `"../marlin/{dequant.h,marlin.cuh,marlin_dtypes.cuh}"`,
  and `kernel.h` includes `"../marlin/..."`. Pass
  `extra_include_paths=[str(KERNEL_PATH / "csrc" / "gemm" / "marlin")]` so that
  `../marlin/x` resolves to the installed in-tree `csrc/gemm/marlin/x`. Those
  headers include only siblings and `<sgl_kernel/...>` (from `DEFAULT_INCLUDE`).
  Do not use `.../gemm/marlin_moe` as the include path: a header the plugin
  forgot to copy would then silently resolve to the unmodified in-tree file.
  With `.../gemm/marlin` a missing `kernel.h` resolves to the dense-Marlin
  `kernel.h` and fails to compile loudly instead.
- Cache identity. `module_name = "sgl_kernel_jit_" + "_".join(args)`
  (`spec.py:20,55-57`). The cache directory is
  `<SGLANG_JIT_CACHE_DIR>/<target>/<module_name>/build-<build_key>/deps-<deps_key>/`
  (`cache.py:306`). `build_key` hashes `module_args`, the direct source
  contents, the generated ninja text and the environment (`cache.py:259-289`).
  `deps_key` hashes the transitive includes, so an edit to the in-tree
  `../marlin` headers rebuilds the plugin module. Pruning is scoped per
  build-key directory (`cache.py:441-466`).
- **Args that avoid collisions**: use a distinct marker as the first
  positional arg and append the fourth template arg:
  `load_jit("qsa_hisparse_moe_wna16_marlin", *make_cpp_args(dtype, is_ep, has_bias, use_deterministic_reduce), cuda_files=[str(PLUGIN_CSRC / "marlin_moe/moe_wna16_marlin.cuh")], cuda_wrappers=[("qsa_moe_wna16_marlin_gemm", f"moe_wna16_marlin_gemm<{args}>")], extra_include_paths=[...])`.
  The module name becomes
  `sgl_kernel_jit_qsa_hisparse_moe_wna16_marlin_<dtype>_<ep>_<bias>_<det>`,
  which differs from the in-tree `sgl_kernel_jit_moe_wna16_marlin_<dtype>_<ep>_<bias>`.
  The `.so` basename and cache directory are therefore distinct. A distinct
  export name (`qsa_moe_wna16_marlin_gemm`) also avoids two loaded libraries
  exporting the same `extern "C"` `__tvm_ffi_*` symbol. `build_key` would
  differ even with the same marker, but the shared `<module_name>` directory
  and `.so` basename are avoidable.
- Residual risk: both libraries define C++ entities in
  `sglang::device::marlin_moe`. Every template the fork changed gained the
  extra `bool` parameter, so its mangled names differ. The remaining
  non-template inline code is identical, so symbol interposition would be
  harmless. W5 should still confirm how `tvm_ffi.load_module` calls `dlopen`
  (`RTLD_LOCAL` avoids interposition entirely). `SGLANG_CRASH_ON_JIT_COMPILE`
  (`loader.py:131`) also applies to the plugin module: GPU windows that set
  it need the cache seeded.

## 4. Hidden shared-path changes (behavior changes with HiSparse unset)

Status: **confirmed** (as described), **corrected**, or **new** (not in the
known list).

1. **Confirmed (M04).** `ReqToTokenPool.clear` no longer zeroes
   `req_generation`. Readers: `managers/overlap_utils.py:212,232`
   (stale-result generation ring) and `speculative/dspark_components/dspark_planner.py:349,398`.
   The disaggregated `DecodeReqToTokenPool.clear` (`disaggregation/decode.py:230`)
   still zeroes its own copy, which the fork leaves inconsistent.
2. **Confirmed, and stronger (F01).** The new `ForwardBatch` fields are not
   just passive. `req_pool_indices_cpu` is non-None for scheduled batches, and
   `kv_allocated_lens_cpu` is non-None whenever `seq_lens_cpu` is None.
   `TboForwardBatchPreparer.filter_batch` raises for any non-None field it does
   not handle (`batch_overlap/two_batch_overlap.py:845-851`), so with the fork
   two-batch overlap fails for every model. `kv_allocated_lens_cpu` has no
   reader anywhere in the fork, and it adds a per-batch Python list build.
3. **Corrected (G01).** Moving `shape_key` out of `canary_ctx` is
   behavior-identical. `_make_graph_key` builds a `ShapeKey` from its arguments,
   and `_capture_graph_size` reads `self.ragged_verify_mode`, set at
   construction. Every subclass that overrides `_make_graph_key` (EAGLE draft,
   draft-extend, multi-layer EAGLE, frozen-KV MTP) also overrides
   `capture_one_shape`. XPU and NPU inherit both. G01 is therefore hisparse.
4. **Confirmed, with detail (Q04, Q10, Q12, A01-A09).** QSA FP8 descale:
   - `_store_kv` passes k/v scales and cloned K/V to `set_kv_buffer` for FP8
     caches with non-unit `k_scale_float`/`v_scale_float`.
   - Decode and trtllm extraction dequantize with those scales.
   - The FP8 path of the prefill Triton kernels changes accumulation order
     (`acc*alpha + dot*v_scale`) even with unit scales: callers pass no scales.
   - New `ValueError`s: K/V dtype mismatch, queries not BF16/FP16, non-FP8 K/V
     dtype different from Q.
   - The decode scratch dtype becomes `k_buffer.dtype` for non-FP8 KV
     (previously `q.dtype`). This is identical when the dtypes match.
5. **Confirmed (Q01).** The SM86/SM89 fallback applies only when FA2
   `flash_attn` is not importable. It selects SGLang's vendored
   `flash_attn_varlen_func` instead of FA4 cute. Separately, the SM89 FlashInfer
   ragged FA2 path (Q07, Q09) is hisparse-only. PLAN's "SM89 fallback" covers
   both SM86 and SM89 for the first.
6. **Confirmed (Q05, T04).** `decode_score_width` changes only eager plain
   decode, without spec decoding or MTP reuse: the MQA score stride becomes
   `ceil(ceil(context_len/ratio)/page)*page`, matching the graph, instead of the
   batch's page-table width. Graph decode is unchanged.
7. **Confirmed, plus new items (Z01, Z02).** In `create_weights`, the w2 group
   scales are sized without `moe_tp_size` and the scales are `params_dtype`
   instead of fp16. **New:** in `process_weights_after_loading`, the w13
   `marlin_moe_permute_scales(size_k=...)` now derives K from the scale tensor
   instead of `intermediate_size_per_partition`, and each repack is followed by
   `gc.collect()` and `torch.cuda.empty_cache()`. This changes load-time peak
   memory for every GPTQ Marlin MoE model.
8. **Confirmed (Z03, Z04).** For AutoRound g128 MoE layers that Marlin rejects
   (TP2, K=320), the fork switches to Marlin g64 and expands each scale and
   qzero row twice at load. Upstream would use the non-Marlin MoE path.
9. **Confirmed, plus new items (E03, E06, E07, E08).** INT8-row PLE. **New:**
   `Qwen4ExpNGramEmbedding` now builds its table on the `meta` device for
   *every* `ple_offload_embedding` config, including bf16 and fp8 (a
   memory-peak change). `load_weights` adds hard errors for int8 storage
   mismatches and NaN row-scale coverage.
10. **Confirmed (U01), plus a new item (Z05).** Log level: `freeze_gc` changes
    from debug to info. **New:** `FusedMoE.__init__`'s deferred-finalize log
    also changes from debug to info.
11. **Confirmed (S03).** `multimodal_inputs` is set on the HiSparse decode
    batch. This affects only upstream `--enable-hisparse` with multimodal
    requests.
12. **New (J01-J04).** Deterministic Marlin MoE: with
    `enable_deterministic_inference`, every Marlin MoE model uses stable token
    alignment, `block_size_m = 8`, no atomic add, and the whole-K reduce.
13. **New (T01-T03).** Deterministic QSA top-k: with deterministic inference,
    selection is the stable top-k and decode skips the JIT `fast_topk`.
14. **New (H03-H08, E01-E02).** Stable HC: with deterministic inference,
    Qwen4Exp's `GatedResidual.mix` uses the stable fused kernel when it is
    supported. Previously the fused path was disabled and the torch.compile
    chain ran.
15. **New, negligible (Q12).** NVTX ranges in `_forward_paged_attention` are
    emitted only when operations NVTX profiling is enabled.

Verified inert with HiSparse unset (classified hisparse): the scheduler and
batch-result gates. Upstream `hisparse_coordinator` is non-None exactly when
`enable_hisparse`, and `register_hisparse_coordinator` is never called. Also
inert: S05, S08, S09, M01 (the `prefix_tensors` move is pure), M02, M03, P01,
P02, B06, K01-K03, C01, C02, R01, R02, G01-G03, Q03, Q06 and Q07.

## 5. Counts and risk

- Rows: **89**. All 196 hunks in 31 modified files are mapped (Appendix A),
  plus 15 new files (rows J02, J04, N01-N04).
- After G0 reconciliation (D1–D3): 37 replace (36 function or method,
  1 class: T04), 13 after (F01 added), 5 before (B06, C02, Q06, Z04, and K03's
  half), 5 around (K01, T02, H06, H08, and K03's half), 2 attach rows
  (5 methods), 14 moved/owned, 14 drop (Z05, U01 added), 1 none. The
  executable form is `src/sglang_qsa_hisparse/manifest.json`, generated by
  `tools/manifest.py` from this file.
- REPLACE per workstream (copied lines):

| WS | Count | Rows | Copied lines |
|---|---|---|---|
| W2 | 13 | S02, S04, S06, S07, B02-B05, P01, P02, M01, M03, M04 | ~1314 |
| W3 | 5 | K02, R02, G01, G02, G03 | ~601 |
| W4 | 10 | Q01, Q08, Q10, Q11, Q12, T03, T04 (class), A03, A05, A09 | ~657 |
| W5 | 9 | J03, Z01, Z02, Z03, H05, E03, E06, E07, E08 | ~1317 |
| W1, W6, W7, W8 | 0 | | |
| **Total** | **37** (20 model_compat, 17 hisparse) | | **~3890** |

  If review rejects the equivalence-based narrow hooks, the fallbacks add up
  to 10 more replaces: S05, S08, S09 (`abort_request`), K01, K03, Q05, T02
  (two), and E02 (three). H08 becomes a replace of the same size.
- **10 riskiest REPLACE targets** (largest copy × upstream churn):

| # | Target | Copied lines | Row | Feature / U | Why risky |
|---|---|---|---|---|---|
| 1 | `Qwen4ExpForConditionalGeneration.load_weights` | 392 | E08 | compat / U7 | Changes sit in a nested closure; active model loader |
| 2 | `Scheduler._get_new_batch_prefill_raw` | 316 | S06 | hisparse / U1 | A one-kwarg change in the highest-churn scheduler function |
| 3 | `fused_marlin_moe` | 315 | J03 | compat / U8 | Eager custom-op re-registration; MoE hot path |
| 4 | `SchedulerBatchResultProcessor.process_batch_result_prefill` | 238 | B03 | hisparse / U1 | A one-line gate; high churn |
| 5 | `DecodeCudaGraphRunner.load_batch` | 175 | G02 | hisparse / U5 | Graph replay contract; high churn |
| 6 | `Scheduler.get_next_batch_to_run` | 148 | S04 | hisparse / U1 | Core loop |
| 7 | `PrefillAdder.add_one_req` + `_add_one_req` | 145 | P02 | hisparse / U23 | Fork split the function; admission budget logic |
| 8 | `AutoRoundConfig.apply_gptq_quant_layer` | 142 | Z03 | compat / U7 | Quant config dispatch |
| 9 | `GPTQMarlinMoEScheme.create_weights` | 142 | Z02 | compat / U7 | Parameter shapes (checkpoint compatibility) |
| 10 | `alloc_for_extend` + `_alloc_for_extend` | 133 | M01 | hisparse / U23 | Fork split; ownership and rollback ordering |

  Next by size: `capture_one_shape` 125, `_forward_paged_attention` 124,
  `_build_hybrid_linear_kv_pool` 119, `_forward_raw` 109, `forward_extend` 102,
  `Qwen4ExpNGramEmbedding.__init__` 100.

## 6. Implementation constraints and deviations from PLAN.md

- **G1. New members on pinned classes cannot be patched.** HookRegistry
  resolves `getattr(owner, name)`, so the attribute must already exist. A
  failure is logged and skipped, and `activate()` then raises "Hooks were not
  applied". This affects the new methods in Q04 and Q09, the `_add_one_req`
  split in P02 (a plugin function is enough there), and the dataclass/Struct
  fields in F01 and T04. PLAN rule 3 ("copied verbatim") cannot hold for
  bodies that call `self._store_kv(...)` and similar unless the framework
  gains an `attach` declaration: set a new attribute only after verifying it
  is absent at the pin, recorded as an "absent" fingerprint. The alternatives
  are a class replace or mechanical edits that call plugin functions.
  Orchestrator decision.
- **G2. Zero-argument `super()`** in a copied method fails outside its class.
  This affects E03 (`Qwen4ExpNGramEmbedding.__init__`), which must use
  `super(Qwen4ExpNGramEmbedding, self)`. That is a mechanical edit to a
  "verbatim" body.
- **G3. Copies run with the plugin module's globals.** Every private helper or
  constant a copy uses must be imported into the plugin module, for example
  `_TRTLLM_SPARSE_PAGE_SIZE`, `_get_best_config` and `logger`. Bindings made
  before `HookRegistry.apply_hooks` are rebound to patched objects by
  `_propagate_patch`. That is how copies reach other patched targets
  (Q12→Q01/A09, Q08→A03/A05, T03→T02).
- **G4. `fused_marlin_moe` is an eager custom op.** `register_custom_op`
  defaults to `eager=True`, so the module attribute is
  `torch.ops.sglang.fused_marlin_moe`. The copy must be registered under a
  distinct `op_name`; reusing the name would silently route to the upstream
  implementation (`CustomOpWrapper.real_impl` checks
  `hasattr(torch.ops.sglang, name)`). `register_custom_op` itself cannot be
  fingerprinted, because `fingerprint._locate` rejects its 5 `@overload`
  definitions.
- **G5. `lru_cache` targets.** The HookRegistry wrapper does not expose
  `cache_clear`. Fork `test/qsa_hisparse/test_flash_attention.py` and pinned
  `test/registered/kernel/qsa/test_qsa.py:162` call
  `_resolve_flash_attn_varlen_func.cache_clear()`. With the plugin on, W4 must
  expose `cache_clear` (and `_resolve_flashinfer_qsa_ragged`'s own cache)
  through the wrapper.
- **G6. Class REPLACE propagation (T04).** `_propagate_patch` rebinds
  every module-level reference to the original class, including the plugin's
  own alias. Define the subclass against an attribute read at class-creation
  time rather than a stored alias. (F01 no longer replaces `ForwardBatch`;
  see deviation D3.)
- **G7. Unit tests with hisparse on.** The pinned
  `test/registered/unit/managers/test_scheduler_chunked_req_gate.py` builds a
  Scheduler without `hisparse_coordinator`, which S04's copy reads. The fork
  edited that test (+1 line). W7's "installed but off" run is unaffected.
- **Contradictions with PLAN.md:**
  (a) Rule 3 vs G1/G2/G4/G5: some copies cannot be both verbatim and
  activatable.
  (b) U-list gaps: F01's `ForwardBatch` fields and Q05/T04's
  `decode_score_width` match no PR; the log-level changes (U01, Z05) have no
  PR; U7 should also list Z01's w13 `size_k` and gc changes and E03's
  meta-device NGram embedding.
  (c) The known hidden-change list includes the `shape_key` move, which is
  pure (§4 item 3).
  (d) PLAN W5 scope implies `moe/.../layer.py` is reproduced in full; Z05 (a
  log-only line) is proposed as drop.
  (e) PLAN says W4 handles "SM89 fallback"; the fork's fallback is SM86 and
  SM89 (§4 item 5).

## 7. Fork changes outside `python/sglang` (noted, not inventoried)

- `test/qsa_hisparse/*` are ported per PLAN by W1 (runtime, slots,
  single_request, gather), W4 (deterministic_topk, flash_attention), W5
  (marlin alignment, model_compatibility), W6 (prefix_cache) and W2/W7
  (service_control; assigned to W7).
- `test/registered/*`: test_hc_mix_triton (+7, W5), test_qsa (+36, W4),
  test_pool_configurator (+69, W3), test_batch_result_processor_hidden_states
  (−get_memory patch; needed only by the fork's import removal, B01) and
  test_scheduler_chunked_req_gate (+1, G7, W2).
- `test/manual/*` (GPU scripts: Marlin batch invariance and alignment, top-k
  probe, prefix acceptance, concurrency, latency, ledger, lifecycle) are
  Phase 2 inputs (P0-B).
- `scripts/qsa_service.py` and its tests: ported by W7 to use the plugin
  launcher. `scripts/test_qsa_hisparse_cpu.sh`, `examples/qsa_hisparse/*`:
  replaced by `tools/run_cpu_tests.sh` and the launcher.
- `python/pyproject.toml`: description and URLs only. `python/LICENSE` and
  `python/README.md` are added.
- Top-level docs and `archive/` (design notes, experiments, results): no code
  impact.

## 8. Track I: image prefix reuse (plugin-only, no fork hunks)

Rows added in Phase 3 (PLAN.md "Track I"). They map no fork hunk, so they are
outside §1 and Appendix A. The prefix matching rule and signatures (I2) are
plugin code in `hisparse/{image_request,prefix,prefix_cache,runtime}.py`, not
hooks.

| ID | Fork file:lines | Behavior | Feature: justification | Hook target (pin) | Type: why | depends (key) | WS | U |
|---|---|---|---|---|---|---|---|---|
| I1 | none | Record each Qwen-VL fast-path image item's full artifact key (content digest, modality, processor fingerprint, preprocessing kwargs) in `model_specific_data["artifact_key"]`, which the tokenizer-to-scheduler transport carries | hisparse: only host prefixes read the key; the extra string is inert upstream | `sglang.srt.multimodal.processors.qwen_vl.QwenVLImageProcessor.compose_image_artifacts` (pin 864) | after: the method builds one item per artifact, in order, from a deepcopy of the artifact's `model_specific_data`, and returns None on fallback | `cache.identity.build_artifact_key`, `MediaArtifactCacheMixin._artifact_key`, `MultimodalDataItem`, `MultimodalInputs.from_processor_output` | I-A | #41792 (`MultimodalDataItem.identity`; superseded by #43043, merged after v0.5.22) |

## 9. Main interface adaptations (plugin-only, no fork hunks)

These rows preserve the fork contract across interfaces introduced after the
reference fork. Like Track I above, they have no reference hunk in Appendix A.
S10 carries the staging ownership rule into main's new running-request holder
protocol (#43899); it does not describe a new fork edit. D01 is the target
NVIDIA CUDA adapter for native batch-invariant initialization; the native
module retains registration callbacks and mode/library/bmm lifecycle ownership.

| Row | Fork change | Behavior | Feature | Target | Hook | Dependencies | Owner | Upstream |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| S10 | main scheduler.py:4699-4713 | QSA final-prefill launch does not enter the running set; S04 joins only after host-ready staging | hisparse: only coordinator.uses_qsa_hisparse_leases | `sglang.srt.managers.scheduler.Scheduler._prefill_launch_starts_running` | after: return False for a QSA lease coordinator; otherwise preserve the original result. Main uses this pure predicate both in `_join_launched_reqs` and the invariant checker. This keeps parked requests exclusively in the coordinator request list and prevents prefill step batches from being mistaken for running decode requests | `Scheduler._join_launched_reqs`, `._on_step_launch`, `.init_invariant_checker`, `.request_lists`, `SchedulerInvariantChecker.maybe_check_running_reqs`, `.maybe_check_request_lists`, `RunningReqs` | W2 | U1 |
| D01 | main-only; reference HC fallback | Preserve reference compiled HC GEMMs when deterministic inference enables CUDA batch-invariant dispatch. Main #42087 adds `mm.out`, which changes both unchanged Inductor HC GEMMs before GDN0. Both TP ranks reproduce P with that sole registration and recover F without it on exact saved F/P inputs and weights | model_compat: target-model arithmetic with HiSparse unset | `sglang.srt.batch_invariant_ops.batch_invariant_ops.enable_batch_invariant_mode` | around: for the target CUDA model, initialize the native mode/library and optional bmm fallback with every current registration except `mm.out`; delegate other models/devices and already enabled initialization. Native disable retains lifecycle ownership. No global `Library.impl` interception. Full native module fingerprint guards the explicit callback list | native `disable_batch_invariant_mode`, current registered callbacks, `get_dispatch_device_backend`; full module source | W4 | #42087 overlap |
| D02 | main-only; reference shared gate | Preserve reference shared-expert gate reduction geometry under global batch-invariant mode: width2560 uses 16 warps for rows below1024, 8 otherwise; main #42087 caps all global-mode calls at8 | model_compat: target NVIDIA CUDA arithmetic with HiSparse unset | `sglang.kernels.ops.elementwise.elementwise._launch_fused_gate_sigmoid_mul` | around: only target NVIDIA CUDA calls with global mode enabled run the frozen reference launcher on the native kernel; other calls delegate. The reference helper digest guards all local launch constants; full-module target and native kernel fingerprints guard the dependency | native `_fused_gate_sigmoid_mul_add_kernel`, `is_arch_support_pdl`, `is_batch_invariant_mode_enabled`, `is_cuda` | W4 | #42087 overlap |

## 10. Qwen4 speculative P2 changes

These plugin-only rows have no reference hunk in Appendix A.

| Row | Source | Behavior | Feature | Target | Hook | Dependencies | Owner | Upstream |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Q14 | SGLang #47051 | Retain two pending index-key groups for speculative P2 | hisparse | `sglang.srt.layers.attention.qsa.metadata.build_pending_ring_slots` | around | K02 | W4 | follow-up |
| Q15 | SGLang #47051 | Read members from the matching widened pending ring | hisparse | `sglang.srt.layers.attention.qsa.metadata.build_group_ring_slots` | around | Q14 | W4 | follow-up |
| Q16 | SGLang #47051 | Use the widened addresses in the replay index metadata | hisparse | `sglang.srt.layers.attention.qsa.graph_metadata.launch_graph_metadata` | after | Q14, Q15 | W4 | follow-up |
| Q17 | SGLang #47051 | Use the widened addresses for the MTP draft graphs. With `SGLANG_QSA_TP1_FUSED_DRAFT_METADATA=1`, submit row metadata and widened ring addresses together for a single unpadded TP1 draft row. | hisparse | `sglang.srt.layers.attention.qsa.graph_metadata.launch_draft_graph_metadata` | around | Q14, Q15, native row metadata kernel | W4 | follow-up |
| Q18 | SGLang #47051 | Allow five TP1 verify rows when both C4 index groups are allocated | hisparse | `sglang.srt.layers.attention.qwen_sparse_attn_backend.QwenSparseAttnBackend._require_chain_speculation` | around | Q14, Q15, Q16 | W4 | follow-up |
| D03 | Qwen4 MTP | Optionally score a compact BF16 draft vocabulary with native EAGLE token remapping. With `SGLANG_QSA_TP1_MTP_EXTEND_LAST=1`, mark the SM89 TP1 P2 draft model for top-1 three-step extension with ordered attention. | hisparse | `sglang.srt.speculative.eagle_worker_v2.EagleDraftWorker.init_lm_head` | after | native EAGLE logits, draft-extend graph and vocab-parallel head | W4 | plugin-only |
| D04 | skinny86 | Capture the Qwen4 MTP draft-only scope for SM89 BF16 projections. Pass the CUDA select index to T03, Q12 and D12 only for the marked single-request four-row window. | model_compat | `sglang.srt.models.qwen4_exp_mtp.Qwen4ExpForCausalLMMTP.forward` | around | D05 | W4 | plugin-only |
| D05 | skinny86 | Select tuned SM89 BF16 projections. In the TP1 parity scope, share verified QSA, GDN, PLE and shared expert weights across three products with the single-token GEMV reduction order | model_compat | `sglang.srt.layers.quantization.unquant.UnquantizedLinearMethod.apply` | around | D04, D08 | W4 | plugin-only |
| D06 | Qwen4 MTP | Finish deferred host verification after the draft graph is queued | hisparse | `sglang.srt.speculative.eagle_worker_v2.EAGLEWorkerV2.forward_batch_generation` | around | PackedVerifyCommit, QSA P2 non-overlap scheduling | W4 | plugin-only |
| D07 | Qwen4 TP1 MTP | Finish deferred host verification after the scheduler copies new sequence lengths | hisparse | `sglang.srt.managers.scheduler.Scheduler.update_cache_from_scheduler` | after | D06, QSA P2 non-overlap scheduling | W4 | plugin-only |
| D08 | Qwen4 TP1 MTP | Scope Ada verify projection plans and the optional one-request P2 arithmetic to target verify | model_compat | `sglang.srt.models.qwen4_exp.Qwen4ExpForConditionalGeneration.forward` | around | D05, D09–D13, Q12 | W4 | plugin-only |
| D09 | Qwen4 TP1 MTP | Apply the scoped verify projection to the fused GDN input and share the validated BF16 weights while preserving single-token reduction | model_compat | `sglang.srt.models.qwen3_5.Qwen3_5GatedDeltaNet._forward_input_proj` | around | D08 | W4 | plugin-only |
| D10 | Qwen4 TP1 MTP | Use packed single-token GDN arithmetic on a linear three-token chain and save each commit snapshot | model_compat | `sglang.srt.layers.attention.linear.kernels.gdn_triton.TritonGDNKernel.target_verify` | around | D08, native packed decode recurrence | W4 | plugin-only |
| D11 | Qwen4 TP1 MTP | Compute full-vocabulary target logits with one-row projection arithmetic, sharing the validated BF16 head weight across target rows | model_compat | `sglang.srt.layers.logits_processor.LogitsProcessor._compute_lm_head` | around | D08 | W4 | plugin-only |
| D12 | Qwen4 TP1 MTP | Keep the native single-row Marlin split-K order during target verify. `SGLANG_QSA_TP1_VERIFY_GROUPED_MARLIN=1` groups the three W4A16 G128 expert rows on SM89 with 128 SMs. Each projection reuses the original resident CUDA grid with independent locks and partials per row. The J02 template exposes its existing row math to the grouped kernel. In the D04 extension scope, keep four rows for router logits and select one row of weights, IDs and input for the routed experts. | model_compat | `sglang.srt.models.qwen2_moe.Qwen2MoeSparseMoeBlock._forward_router_experts` | around | D08, J03, native MoE routing and Marlin runner | W4 | plugin-only |
| D13 | Qwen4 TP1 MTP | With `SGLANG_QSA_TP1_GDN_INPUT_EPILOGUE=1`, stream the BF16 input weights and write the contiguous QKV, Z, B and A tensors directly for three-row SM89 target verify. Preserve the single-row GEMV reduction and use the native Conv1D and state snapshot path. | model_compat | `sglang.srt.models.qwen3_5.Qwen3_5GatedDeltaNet.forward` | around | D08, D10, native contiguous GDN layout | W4 | plugin-only |
| D14 | Qwen4 TP1 MTP | With `SGLANG_QSA_TP1_EARLY_VERIFY_OUTPUT=1`, stage host-ready sequence lengths and accepted tokens before draft extend on the synchronous single-request P2 path. Optionally queue the next greedy chain within reserved KV with `SGLANG_QSA_TP1_EARLY_DRAFT=1`. Drain the queued draft before releasing its lease. | hisparse | `Scheduler._forward_isolation`, `EAGLEWorkerV2.verify`, `GenerationBatchResult.copy_to_cpu` | around, after, around | D06, D07, native pinned result copy | W4 | plugin-only |
| D15 | Qwen4 TP1 MTP | When the next draft fits the existing KV reservation, update the decode counter and host allocation bookkeeping directly. Page-boundary reservations use the native allocator. | hisparse | `sglang.srt.speculative.eagle_utils.eagle_prepare_for_decode` | around | D14, native page-aligned sizing | W4 | plugin-only |
| D16 | Qwen4 TP1 MTP | With `SGLANG_QSA_TP1_DRAFT_INPUT_COPY=1`, cache the native small-field copy descriptor for the unpadded single-request draft graph. Check destination addresses and layouts before reuse. | hisparse | `EAGLEDraftCudaGraphRunner.execute`, `sglang.kernels.ops.memory.small_copy.try_small_copy` | around | native draft input staging and small-field copy | W4 | plugin-only |
| D17 | Qwen4 TP1 MTP | Optionally record a certified full-vocabulary greedy graph alongside the full-logits graph for four-row target verification. | model_compat | `DecodeCudaGraphRunner.capture_one_shape`, `DecodeCudaGraphRunner._resolve_lora_variant` | around | D08, D11, native decode graph dispatch | W4 | plugin-only |
| D18 | Qwen4 TP1 MTP | Optionally carry the accepted FP32 GDN snapshot into the next verified single-request chain. Flush the native scatter on other paths and before release. | hisparse | `sglang.kernels.ops.mamba.mamba_state_scatter_triton.fused_mamba_state_scatter_with_mask` | around | D14, D17, G03, synchronous P2 without prefix caching | W4 | plugin-only |

## Appendix A. Hunk → row map (every hunk exactly once)

Reference since Phase 5: production `897286b12a` against its upstream base
`35f3c96ff4` (`git diff -U0 35f3c96ff4 897286b12a -- python/sglang`):
35 modified files, 248 hunks, 15 new files. Rows were carried from the
previous map (fork `ee8fe158d6` against `76e06febab`) by identical hunk
content (`tools/remap_hunks.py`); a `?` row is a production change the
previous reference did not have, or a fork change re-merged by production,
and must be mapped (Phase 5). Hunk = new-side `+start,count`.

| File (under python/sglang/) | Hunk | Row |
|---|---|---|
| kernels/jit/csrc/elementwise/fast_topk.cuh | +16,2 | T05 |
| kernels/jit/csrc/elementwise/fast_topk.cuh | +60,3 | T05 |
| kernels/jit/csrc/elementwise/fast_topk.cuh | +106,2 | T05 |
| kernels/jit/csrc/elementwise/fast_topk.cuh | +112,1 | T05 |
| kernels/jit/csrc/elementwise/fast_topk.cuh | +129,1 | T05 |
| kernels/jit/csrc/elementwise/fast_topk.cuh | +132,1 | T05 |
| kernels/jit/csrc/elementwise/fast_topk.cuh | +146,22 | T05 |
| kernels/jit/csrc/elementwise/fast_topk.cuh | +181,1 | T05 |
| kernels/jit/csrc/elementwise/fast_topk.cuh | +190,3 | T05 |
| kernels/jit/csrc/elementwise/fast_topk.cuh | +194,18 | T05 |
| kernels/jit/csrc/elementwise/fast_topk.cuh | +227,20 | T05 |
| kernels/jit/csrc/elementwise/fast_topk.cuh | +258,6 | T05 |
| kernels/jit/csrc/gemm/marlin_moe/marlin_template.h | +27,1 | J02 |
| kernels/jit/csrc/gemm/marlin_moe/marlin_template.h | +59,2 | J02 |
| kernels/jit/csrc/gemm/marlin_moe/marlin_template.h | +303,2 | J02 |
| kernels/jit/csrc/gemm/marlin_moe/marlin_template.h | +400,6 | J02 |
| kernels/jit/csrc/gemm/marlin_moe/moe_wna16_marlin.cuh | +318,2 | J02 |
| kernels/jit/csrc/gemm/marlin_moe/moe_wna16_marlin.cuh | +444,1 | J02 |
| kernels/jit/csrc/gemm/marlin_moe/moe_wna16_marlin.cuh | +480,1 | J02 |
| kernels/jit/csrc/gemm/marlin_moe/moe_wna16_marlin.cuh | +553,1 | J02 |
| kernels/jit/csrc/gemm/marlin_moe/moe_wna16_marlin.cuh | +591,1 | J02 |
| kernels/jit/csrc/gemm/marlin_moe/moe_wna16_marlin.cuh | +724,10 | J02 |
| kernels/jit/csrc/gemm/marlin_moe/moe_wna16_marlin.cuh | +740,1 | J02 |
| kernels/jit/csrc/gemm/marlin_moe/moe_wna16_marlin.cuh | +812,1 | J02 |
| kernels/jit/csrc/gemm/marlin_moe/moe_wna16_marlin.cuh | +863,1 | J02 |
| kernels/jit/csrc/gemm/marlin_moe/moe_wna16_marlin.cuh | +1100,1 | J02 |
| kernels/jit/csrc/gemm/marlin_moe/stripe_schedule.h | (new file) | J02 |
| kernels/ops/gemm/hc_mix.py | +3,25 | H01 |
| kernels/ops/gemm/hc_mix.py | +67,1 | H02 |
| kernels/ops/gemm/hc_mix.py | +161,137 | H03 |
| kernels/ops/gemm/hc_mix.py | +317,0 | H04 |
| kernels/ops/gemm/hc_mix.py | +319,5 | H05 |
| kernels/ops/gemm/hc_mix.py | +325,3 | H05 |
| kernels/ops/gemm/hc_mix.py | +349,3 | H06 |
| kernels/ops/gemm/hc_mix.py | +359,7 | H06 |
| kernels/ops/gemm/hc_mix.py | +369,1 | H06 |
| kernels/ops/gemm/hc_mix.py | +378,34 | H06 |
| kernels/ops/moe/moe_wna16_marlin.py | +20,4 | J01 |
| kernels/ops/moe/moe_wna16_marlin.py | +25,1 | J01 |
| kernels/ops/moe/moe_wna16_marlin.py | +73,1 | J01 |
| kernels/ops/moe/moe_wna16_marlin.py | +75,10 | J01 |
| kernels/ops/moe/moe_wna16_marlin.py | +153,3 | J01 |
| srt/environ.py | +1537,3 | U02 |
| srt/hardware_backend/gpu/quantization/gptq_kernels.py | +3,2 | Z01 |
| srt/hardware_backend/gpu/quantization/gptq_kernels.py | +279,2 | Z01 |
| srt/hardware_backend/gpu/quantization/gptq_kernels.py | +289,2 | Z01 |
| srt/hardware_backend/gpu/quantization/gptq_kernels.py | +294,6 | Z01 |
| srt/hardware_backend/gpu/quantization/gptq_kernels.py | +316,2 | Z01 |
| srt/layers/attention/qsa/hisparse_graph.py | (new file) | N03 |
| srt/layers/attention/qsa/kernel.py | +12,50 | T01 |
| srt/layers/attention/qsa/kernel.py | +78,1 | T02 |
| srt/layers/attention/qsa/kernel.py | +80,6 | T02 |
| srt/layers/attention/qsa/kernel.py | +89,2 | T02 |
| srt/layers/attention/qsa/kernel.py | +123,2 | T02 |
| srt/layers/attention/qsa/kernel.py | +334,2 | A12 |
| srt/layers/attention/qsa/kernel.py | +351,1 | A12 |
| srt/layers/attention/qsa/kernel.py | +361,2 | A12 |
| srt/layers/attention/qsa/kernel.py | +364,5 | A12 |
| srt/layers/attention/qsa/kernel.py | +371,2 | A12 |
| srt/layers/attention/qsa/kernel.py | +383,3 | A12 |
| srt/layers/attention/qsa/kernel.py | +388,3 | A12 |
| srt/layers/attention/qsa/metadata.py | +15,1 | T02 |
| srt/layers/attention/qsa/metadata.py | +89,3 | T04 |
| srt/layers/attention/qsa/metadata.py | +129,10 | T02 |
| srt/layers/attention/qsa/metadata.py | +234,2 | T04 |
| srt/layers/attention/qsa/metadata.py | +247,2 | T04 |
| srt/layers/attention/qsa/qsa_indexer.py | +32,1 | T02 |
| srt/layers/attention/qsa/qsa_indexer.py | +454,5 | T02 |
| srt/layers/attention/qsa/qsa_indexer.py | +485,1 | T02 |
| srt/layers/attention/qsa/qsa_indexer.py | +516,5 | T03 |
| srt/layers/attention/qsa/qsa_indexer.py | +534,5 | T03 |
| srt/layers/attention/qsa/sparse_attn.py | +9,32 | A01 |
| srt/layers/attention/qsa/sparse_attn.py | +70,2 | A02 |
| srt/layers/attention/qsa/sparse_attn.py | +93,1 | A02 |
| srt/layers/attention/qsa/sparse_attn.py | +135,3 | A02 |
| srt/layers/attention/qsa/sparse_attn.py | +143,6 | A02 |
| srt/layers/attention/qsa/sparse_attn.py | +152,9 | A02 |
| srt/layers/attention/qsa/sparse_attn.py | +174,12 | A03 |
| srt/layers/attention/qsa/sparse_attn.py | +200,2 | A03 |
| srt/layers/attention/qsa/sparse_attn.py | +223,1 | A03 |
| srt/layers/attention/qsa/sparse_attn.py | +241,2 | A04 |
| srt/layers/attention/qsa/sparse_attn.py | +264,1 | A04 |
| srt/layers/attention/qsa/sparse_attn.py | +307,2 | A04 |
| srt/layers/attention/qsa/sparse_attn.py | +314,6 | A04 |
| srt/layers/attention/qsa/sparse_attn.py | +323,9 | A04 |
| srt/layers/attention/qsa/sparse_attn.py | +345,12 | A05 |
| srt/layers/attention/qsa/sparse_attn.py | +358,1 | A05 |
| srt/layers/attention/qsa/sparse_attn.py | +376,2 | A05 |
| srt/layers/attention/qsa/sparse_attn.py | +399,1 | A05 |
| srt/layers/attention/qsa/sparse_attn.py | +406,12 | A11 |
| srt/layers/attention/qsa/sparse_attn.py | +426,1 | A11 |
| srt/layers/attention/qsa/sparse_attn.py | +443,2 | A11 |
| srt/layers/attention/qsa/sparse_attn.py | +466,1 | A11 |
| srt/layers/attention/qsa/sparse_attn.py | +507,3 | A06 |
| srt/layers/attention/qsa/sparse_attn.py | +541,2 | A07 |
| srt/layers/attention/qsa/sparse_attn.py | +551,1 | A07 |
| srt/layers/attention/qsa/sparse_attn.py | +586,7 | A07 |
| srt/layers/attention/qsa/sparse_attn.py | +596,3 | A08 |
| srt/layers/attention/qsa/sparse_attn.py | +622,2 | A09 |
| srt/layers/attention/qsa/sparse_attn.py | +642,3 | A09 |
| srt/layers/attention/qsa/sparse_attn.py | +659,2 | A09 |
| srt/layers/attention/qsa/sparse_attn.py | +669,1 | A09 |
| srt/layers/attention/qsa/sparse_attn.py | +676,1 | A10 |
| srt/layers/attention/qwen_sparse_attn_backend.py | +11,1 | Q03 |
| srt/layers/attention/qwen_sparse_attn_backend.py | +38,1 | Q04 |
| srt/layers/attention/qwen_sparse_attn_backend.py | +61,1 | Q12 |
| srt/layers/attention/qwen_sparse_attn_backend.py | +69,11 | Q09 |
| srt/layers/attention/qwen_sparse_attn_backend.py | +130,9 | Q01 |
| srt/layers/attention/qwen_sparse_attn_backend.py | +237,0 | Q03 |
| srt/layers/attention/qwen_sparse_attn_backend.py | +274,5 | Q02 |
| srt/layers/attention/qwen_sparse_attn_backend.py | +281,19 | Q03 |
| srt/layers/attention/qwen_sparse_attn_backend.py | +306,38 | Q04 |
| srt/layers/attention/qwen_sparse_attn_backend.py | +756,1 | Q05 |
| srt/layers/attention/qwen_sparse_attn_backend.py | +793,10 | Q05 |
| srt/layers/attention/qwen_sparse_attn_backend.py | +843,1 | Q05 |
| srt/layers/attention/qwen_sparse_attn_backend.py | +865,2 | Q06 |
| srt/layers/attention/qwen_sparse_attn_backend.py | +994,1 | Q03 |
| srt/layers/attention/qwen_sparse_attn_backend.py | +1067,12 | Q07 |
| srt/layers/attention/qwen_sparse_attn_backend.py | +1444,12 | Q03 |
| srt/layers/attention/qwen_sparse_attn_backend.py | +1526,6 | Q13 |
| srt/layers/attention/qwen_sparse_attn_backend.py | +1581,1 | Q08 |
| srt/layers/attention/qwen_sparse_attn_backend.py | +1602,2 | Q08 |
| srt/layers/attention/qwen_sparse_attn_backend.py | +1606,2 | Q08 |
| srt/layers/attention/qwen_sparse_attn_backend.py | +1610,1 | Q08 |
| srt/layers/attention/qwen_sparse_attn_backend.py | +1648,4 | Q08 |
| srt/layers/attention/qwen_sparse_attn_backend.py | +1654,3 | Q08 |
| srt/layers/attention/qwen_sparse_attn_backend.py | +1658,1 | Q08 |
| srt/layers/attention/qwen_sparse_attn_backend.py | +1673,1 | Q08 |
| srt/layers/attention/qwen_sparse_attn_backend.py | +1805,99 | Q09 |
| srt/layers/attention/qwen_sparse_attn_backend.py | +1962,1 | Q10 |
| srt/layers/attention/qwen_sparse_attn_backend.py | +2010,2 | Q10 |
| srt/layers/attention/qwen_sparse_attn_backend.py | +2074,9 | Q11 |
| srt/layers/attention/qwen_sparse_attn_backend.py | +2100,8 | Q12 |
| srt/layers/attention/qwen_sparse_attn_backend.py | +2111,20 | Q12 |
| srt/layers/attention/qwen_sparse_attn_backend.py | +2143,50 | Q12 |
| srt/layers/attention/qwen_sparse_attn_backend.py | +2195,57 | Q12 |
| srt/layers/attention/qwen_sparse_attn_backend.py | +2253,0 | Q12 |
| srt/layers/attention/qwen_sparse_attn_backend.py | +2254,0 | Q12 |
| srt/layers/attention/qwen_sparse_attn_backend.py | +2255,0 | Q12 |
| srt/layers/hyperconnection.py | +93,1 | H07 |
| srt/layers/hyperconnection.py | +222,1 | H08 |
| srt/layers/hyperconnection.py | +236,23 | H08 |
| srt/layers/moe/fused_moe_triton/fused_marlin_moe.py | +9,4 | J03 |
| srt/layers/moe/fused_moe_triton/fused_marlin_moe.py | +213,10 | J03 |
| srt/layers/moe/fused_moe_triton/fused_marlin_moe.py | +271,4 | J03 |
| srt/layers/moe/fused_moe_triton/fused_marlin_moe.py | +333,7 | J03 |
| srt/layers/moe/fused_moe_triton/fused_marlin_moe.py | +368,1 | J03 |
| srt/layers/moe/fused_moe_triton/fused_marlin_moe.py | +432,1 | J03 |
| srt/layers/moe/fused_moe_triton/layer.py | +514,1 | Z05 |
| srt/layers/moe/fused_moe_triton/layer.py | +1028,5 | Z04 |
| srt/layers/moe/fused_moe_triton/stable_align.py | (new file) | J04 |
| srt/layers/quantization/auto_round.py | +524,9 | Z03 |
| srt/layers/quantization/gptq/schemes/gptq_moe.py | +200,1 | Z02 |
| srt/layers/quantization/gptq/schemes/gptq_moe.py | +239,1 | Z02 |
| srt/layers/quantization/gptq/schemes/gptq_moe.py | +247,1 | Z02 |
| srt/managers/schedule_policy.py | +1148,7 | P01 |
| srt/managers/schedule_policy.py | +1375,31 | P02 |
| srt/managers/schedule_policy.py | +1410,6 | P02 |
| srt/managers/scheduler.py | +617,16 | S01 |
| srt/managers/scheduler.py | +1277,2 | S02 |
| srt/managers/scheduler.py | +1279,0 | S02 |
| srt/managers/scheduler.py | +1282,2 | S02 |
| srt/managers/scheduler.py | +3620,2 | S03 |
| srt/managers/scheduler.py | +3701,1 | S04 |
| srt/managers/scheduler.py | +3714,1 | S04 |
| srt/managers/scheduler.py | +3825,7 | S05 |
| srt/managers/scheduler.py | +3953,2 | S06 |
| srt/managers/scheduler.py | +4998,1 | S07 |
| srt/managers/scheduler.py | +5088,1 | S08 |
| srt/managers/scheduler.py | +5457,4 | S09 |
| srt/managers/scheduler_components/batch_result_processor.py | +43,0 | B01 |
| srt/managers/scheduler_components/batch_result_processor.py | +126,1 | B02 |
| srt/managers/scheduler_components/batch_result_processor.py | +384,1 | B03 |
| srt/managers/scheduler_components/batch_result_processor.py | +1332,1 | B04 |
| srt/managers/scheduler_components/batch_result_processor.py | +1419,1 | B05 |
| srt/managers/scheduler_components/weight_updater.py | +111,6 | B06 |
| srt/mem_cache/allocation.py | +346,16 | M01 |
| srt/mem_cache/allocation.py | +372,0 | M01 |
| srt/mem_cache/allocation.py | +392,4 | M01 |
| srt/mem_cache/allocation.py | +433,4 | M01 |
| srt/mem_cache/allocation.py | +457,2 | M01 |
| srt/mem_cache/allocation.py | +474,4 | M01 |
| srt/mem_cache/allocator/paged.py | +336,5 | M02 |
| srt/mem_cache/common.py | +16,1 | M03 |
| srt/mem_cache/common.py | +318,5 | M03 |
| srt/mem_cache/common.py | +334,2 | M03 |
| srt/mem_cache/common.py | +344,11 | M03 |
| srt/mem_cache/common.py | +359,2 | M03 |
| srt/mem_cache/kv_cache_configurator.py | +6,1 | K02 |
| srt/mem_cache/kv_cache_configurator.py | +1309,1 | K01 |
| srt/mem_cache/kv_cache_configurator.py | +1879,1 | K02 |
| srt/mem_cache/kv_cache_configurator.py | +1963,18 | K02 |
| srt/mem_cache/memory_pool.py | +367,3 | M04 |
| srt/mem_cache/qsa_hisparse/__init__.py | (new file) | N01 |
| srt/mem_cache/qsa_hisparse/config.py | (new file) | N01 |
| srt/mem_cache/qsa_hisparse/coordinator.py | (new file) | N01 |
| srt/mem_cache/qsa_hisparse/layout.py | (new file) | N01 |
| srt/mem_cache/qsa_hisparse/prefix.py | (new file) | N02 |
| srt/mem_cache/qsa_hisparse/prefix_cache.py | (new file) | N02 |
| srt/mem_cache/qsa_hisparse/runtime.py | (new file) | N01 |
| srt/mem_cache/qsa_hisparse/single_request.py | (new file) | N01 |
| srt/mem_cache/qsa_hisparse/slots.py | (new file) | N01 |
| srt/mem_cache/qsa_hisparse_p2.py | (new file) | N04 |
| srt/mem_cache/qsa_hisparse_slots.py | (new file) | N04 |
| srt/mem_cache/qsa_hisparse_v3.py | (new file) | N04 |
| srt/mem_cache/qsa_kv_pool.py | +97,1 | K03 |
| srt/mem_cache/qsa_kv_pool.py | +130,1 | K03 |
| srt/mem_cache/registry.py | +14,1 | M05 |
| srt/mem_cache/registry.py | +81,24 | M05 |
| srt/mem_cache/registry.py | +110,4 | M05 |
| srt/mem_cache/registry.py | +328,16 | M06 |
| srt/model_executor/forward_batch_info.py | +600,2 | F01 |
| srt/model_executor/forward_batch_info.py | +603,3 | F01 |
| srt/model_executor/forward_batch_info.py | +983,6 | F01 |
| srt/model_executor/forward_batch_info.py | +1011,8 | F01 |
| srt/model_executor/forward_batch_info.py | +1021,1 | F01 |
| srt/model_executor/model_runner.py | +1044,9 | R01 |
| srt/model_executor/model_runner.py | +1896,7 | R02 |
| srt/model_executor/model_runner.py | +1910,4 | R02 |
| srt/model_executor/pool_configurator.py | +12,1 | C01 |
| srt/model_executor/pool_configurator.py | +216,5 | C03 |
| srt/model_executor/pool_configurator.py | +224,1 | C01 |
| srt/model_executor/pool_configurator.py | +317,49 | C01 |
| srt/model_executor/pool_configurator.py | +648,1 | C02 |
| srt/model_executor/runner/decode_cuda_graph_runner.py | +91,1 | G01 |
| srt/model_executor/runner/decode_cuda_graph_runner.py | +1175,10 | G01 |
| srt/model_executor/runner/decode_cuda_graph_runner.py | +1255,0 | G01 |
| srt/model_executor/runner/decode_cuda_graph_runner.py | +1262,7 | G01 |
| srt/model_executor/runner/decode_cuda_graph_runner.py | +1307,5 | G02 |
| srt/model_executor/runner/decode_cuda_graph_runner.py | +1396,3 | G02 |
| srt/model_executor/runner/decode_cuda_graph_runner.py | +1490,1 | G02 |
| srt/model_executor/runner/decode_cuda_graph_runner.py | +1516,4 | G03 |
| srt/model_executor/runner/decode_cuda_graph_runner.py | +1539,3 | G03 |
| srt/models/qwen4_exp.py | +85,1 | E01 |
| srt/models/qwen4_exp.py | +141,7 | E01 |
| srt/models/qwen4_exp.py | +621,3 | E03 |
| srt/models/qwen4_exp.py | +628,0 | E03 |
| srt/models/qwen4_exp.py | +632,18 | E03 |
| srt/models/qwen4_exp.py | +873,1 | E04 |
| srt/models/qwen4_exp.py | +878,2 | E04 |
| srt/models/qwen4_exp.py | +890,2 | E04 |
| srt/models/qwen4_exp.py | +899,4 | E04 |
| srt/models/qwen4_exp.py | +915,3 | E05 |
| srt/models/qwen4_exp.py | +953,5 | E06 |
| srt/models/qwen4_exp.py | +959,2 | E06 |
| srt/models/qwen4_exp.py | +997,12 | E06 |
| srt/models/qwen4_exp.py | +1054,1 | E07 |
| srt/models/qwen4_exp.py | +1059,2 | E07 |
| srt/models/qwen4_exp.py | +1566,3 | E02 |
| srt/models/qwen4_exp.py | +1580,3 | E02 |
| srt/models/qwen4_exp.py | +2006,3 | E02 |
| srt/models/qwen4_exp.py | +2243,3 | E08 |
| srt/models/qwen4_exp.py | +2254,26 | E08 |
| srt/models/qwen4_exp.py | +2321,11 | E08 |
| srt/models/qwen4_exp.py | +2539,11 | E08 |
| srt/utils/common.py | +4294,1 | U01 |
| srt/utils/numa_utils.py | +217,5 | U03 |
| srt/utils/numa_utils.py | +224,1 | U03 |
| srt/utils/numa_utils.py | +231,5 | U03 |
| srt/utils/numa_utils.py | +239,1 | U05 |
| srt/utils/numa_utils.py | +241,3 | U04 |
| srt/utils/numa_utils.py | +262,1 | U05 |
| srt/utils/numa_utils.py | +311,2 | U05 |

## Appendix B. Candidate `depends` for copied bodies (generated)

Callees of each copied fork body that resolve to a pinned definition (re-exports followed to the defining module; each entry verified with `fingerprint.resolve_file` + `_locate` at the pin). `self.*` calls are resolved against the same class only (inherited callees are not listed). "needs" lists names the copy uses that the pinned module does not define or import: fork-new definitions the plugin must provide, plus names the copy imports locally that exist elsewhere upstream (`get_parallel`, `get_context`, `get_exec` from `sglang.srt.runtime_context`; these only need an import). J03 lists the in-tree `moe_wna16_marlin_gemm` because the fork module imports that name; the plugin copy must call J01's plugin op instead. Curate before writing fingerprints: everything here is a candidate, the key ones are named in §1.

| Row | Copied target | Candidate depends (pinned, verified) | needs (new in fork) |
|---|---|---|---|
| S04 | `managers.scheduler.Scheduler.get_next_batch_to_run` | `managers.schedule_batch.NextBatchPlan`, `managers.schedule_batch.ScheduleBatch`, `managers.scheduler.Scheduler._arm_prefill_decode_interval`, `managers.scheduler.Scheduler._build_hisparse_decode_batch`, `managers.scheduler.Scheduler._process_hicache_events`, `managers.scheduler.Scheduler._should_defer_prefill`, `managers.scheduler.Scheduler.get_new_batch_prefill`, `managers.scheduler.Scheduler.process_pending_chunked_abort`, `managers.scheduler.Scheduler.stash_chunked_request`, `managers.scheduler.Scheduler.update_running_batch`, `observability.req_time_stats.set_schedule_time_batch`, `observability.scheduler_stage_metrics.scheduler_stage_method`, `runtime_context.get_spec` | none |
| S07 | `managers.scheduler.Scheduler.on_idle` | `managers.scheduler.Scheduler.is_fully_idle`, `managers.scheduler.Scheduler.maybe_send_health_check_signal`, `managers.scheduler.Scheduler.maybe_sleep_on_idle`, `managers.scheduler.Scheduler.publish_load_snapshot`, `observability.scheduler_stage_metrics.scheduler_stage_method` | none |
| B02 | `managers.scheduler_components.batch_result_processor.SchedulerBatchResultProcessor.process_batch_result_prebuilt` | `mem_cache.common.release_kv_cache`, `runtime_context.get_disagg` | none |
| B03 | `managers.scheduler_components.batch_result_processor.SchedulerBatchResultProcessor.process_batch_result_prefill` | `managers.scheduler_components.batch_result_processor.SchedulerBatchResultProcessor._append_prefill_hidden_states`, `managers.scheduler_components.batch_result_processor.SchedulerBatchResultProcessor._apply_chunked_prefill_logprobs`, `managers.scheduler_components.batch_result_processor.SchedulerBatchResultProcessor._apply_prefill_grammar`, `managers.scheduler_components.batch_result_processor.SchedulerBatchResultProcessor._apply_prefill_logprobs`, `managers.scheduler_components.batch_result_processor.SchedulerBatchResultProcessor._convert_embeddings`, `managers.scheduler_components.batch_result_processor.SchedulerBatchResultProcessor._get_prefill_hidden_capture_mode`, `managers.scheduler_components.batch_result_processor.SchedulerBatchResultProcessor._maybe_collect_customized_info`, `managers.scheduler_components.batch_result_processor.SchedulerBatchResultProcessor._maybe_collect_indexer_topk`, `managers.scheduler_components.batch_result_processor.SchedulerBatchResultProcessor._maybe_collect_routed_experts`, `managers.scheduler_components.batch_result_processor.SchedulerBatchResultProcessor._maybe_update_reasoning_tokens`, `managers.scheduler_components.batch_result_processor.SchedulerBatchResultProcessor._validate_pp_skip_output_comm`, `managers.scheduler_components.batch_result_processor.SchedulerBatchResultProcessor.add_sampling_mask_return_values`, `managers.scheduler_components.batch_result_processor.SchedulerBatchResultProcessor.consume_auxiliary_output`, `managers.scheduler_components.batch_result_processor.SchedulerBatchResultProcessor.get_sampling_mask_finish_reason`, `managers.scheduler_components.batch_result_processor.SchedulerBatchResultProcessor.materialize_sampling_mask_output`, `managers.scheduler_components.batch_result_processor.SchedulerBatchResultProcessor.move_logprobs_to_cpu`, `managers.scheduler_components.batch_result_processor.SchedulerBatchResultProcessor.snapshot_auxiliary_output_starts`, `mem_cache.common.checkpoint_kv_cache`, `mem_cache.common.release_kv_cache` | none |
| M03 | `mem_cache.common.release_kv_cache` | `mem_cache.common._release_overallocated_kv_indices` | none |
| K02 | `mem_cache.kv_cache_configurator.KVCacheConfigurator._build_hybrid_linear_kv_pool` | `configs.model_config.dsa_layer_skips_topk`, `configs.model_config.get_dsa_index_head_dim`, `configs.model_config.get_dsa_index_kpool`, `configs.model_config.get_dsa_index_kpool_compress`, `configs.model_config.is_deepseek_dsa`, `layers.attention.qsa.config.parse_qsa_profile`, `mem_cache.kv_cache_configurator.KVCacheConfigurator._build_mha_quant_method`, `mem_cache.kv_cache_configurator.KVCacheConfigurator._hybrid_full_attention_pool_class`, `mem_cache.kv_cache_configurator.calculate_mla_kv_cache_dim`, `mem_cache.memory_pool.MHATokenToKVPool`, `mem_cache.qsa_kv_pool.resolve_qsa_indexer_dtype`, `runtime_context.get_exec`, `runtime_context.get_model`, `runtime_context.get_parallel`, `runtime_context.get_spec`, `runtime_context.max_speculative_num_draft_tokens` | `QSAHiSparseSlots` |
| F01 | `model_executor.forward_batch_info.ForwardBatch.init_new` (after, D3) | `managers.schedule_batch.ScheduleBatch` | none |
| G01 | `model_executor.runner.decode_cuda_graph_runner.DecodeCudaGraphRunner.capture_one_shape` | `layers.dp_attention.set_dp_buffer_len`, `layers.dp_attention.set_is_extend_in_batch`, `model_executor.forward_batch_info.PPProxyTensors`, `model_executor.forward_context.ForwardContext`, `model_executor.forward_context.forward_context`, `model_executor.runner.decode_cuda_graph_runner.DecodeCudaGraphRunner._capture_graph_size`, `model_executor.runner.decode_cuda_graph_runner.DecodeCudaGraphRunner._make_graph_key`, `model_executor.runner.decode_cuda_graph_runner.DecodeCudaGraphRunner._ragged_capture_slots`, `model_executor.runner.decode_cuda_graph_runner.DecodeCudaGraphRunner._record_in_graph_metadata_prep_done`, `model_executor.runner.decode_cuda_graph_runner.DecodeCudaGraphRunner._run_in_graph_metadata_prep`, `model_executor.runner.decode_cuda_graph_runner.DecodeCudaGraphRunner._forks_draft_metadata_prep`, `model_executor.runner_utils.forked_metadata_prep.join_in_graph_metadata_prep`, `model_executor.runner.decode_cuda_graph_runner.DecodeCudaGraphRunner.capture_prepare`, `model_executor.runner.flashinfer_autotune.maybe_flashinfer_autotune_speculative_draft`, `runtime_context.get_exec`, `utils.common.empty_context` | none |
| G02 | `model_executor.runner.decode_cuda_graph_runner.DecodeCudaGraphRunner.load_batch` | `model_executor.runner.decode_cuda_graph_runner.DecodeCudaGraphRunner._capture_graph_size`, `model_executor.runner.decode_cuda_graph_runner.DecodeCudaGraphRunner._global_num_tokens_for_graph`, `model_executor.runner.decode_cuda_graph_runner.DecodeCudaGraphRunner._make_graph_key`, `model_executor.runner.decode_cuda_graph_runner.DecodeCudaGraphRunner._max_dp_batch_size`, `model_executor.runner.decode_cuda_graph_runner.DecodeCudaGraphRunner._ragged_capture_slots`, `model_executor.runner.decode_cuda_graph_runner.DecodeCudaGraphRunner._resolve_attention_variant`, `model_executor.runner.decode_cuda_graph_runner.DecodeCudaGraphRunner._resolve_lora_variant`, `model_executor.runner.decode_cuda_graph_runner.DecodeCudaGraphRunner._set_dp_real_num_tokens`, `model_executor.runner.decode_cuda_graph_runner.DecodeCudaGraphRunner._stage_ragged_verify_layout`, `model_executor.runner.decode_cuda_graph_runner.DecodeCudaGraphRunner._validate_capture_hidden_mode`, `model_executor.runner.decode_cuda_graph_runner.build_replay_fb_view`; `DecodeCudaGraphRunner._glue_key`, `._take_early_verify_metadata`, `._init_replay_attn_metadata`, `._init_replay_attn_metadata_from_view`, `._copy_replay_inputs`, `._staged_signature`, `EarlyVerifyMetadata` | none |
| Q01 | `layers.attention.qwen_sparse_attn_backend._resolve_flash_attn_varlen_func` | `utils.common.is_sm121` | none |
| Q04 | `layers.attention.qwen_sparse_attn_backend.QwenSparseAttnBackend` | none | `QwenSparseAttnBackend._kv_descales`, `is_fp8_kv_dtype` |
| Q08 | `layers.attention.qwen_sparse_attn_backend.QwenSparseAttnBackend.forward_extend` | `layers.attention.qsa.kernel.qsa_sparse_attention`, `layers.attention.qsa.sparse_attn.pack_qsa_prefill_kv`, `layers.attention.qsa.sparse_attn.sparse_gqa_fwd_interface_triton`, `layers.attention.qsa.sparse_attn.sparse_gqa_fwd_interface_triton_ck`, `layers.attention.qwen_sparse_attn_backend.QwenSparseAttnBackend._forward_paged_attention`, `layers.attention.qwen_sparse_attn_backend.QwenSparseAttnBackend._is_speculative_paged_mode`, `layers.attention.qwen_sparse_attn_backend.QwenSparseAttnBackend._logical_to_physical`, `layers.attention.qwen_sparse_attn_backend.QwenSparseAttnBackend._pad_extend_output`, `layers.attention.qwen_sparse_attn_backend.QwenSparseAttnBackend._resolve_metadata` | `QwenSparseAttnBackend._store_kv` |
| Q09 | `layers.attention.qwen_sparse_attn_backend.QwenSparseAttnBackend` | none | `QwenSparseAttnBackend._qsa_local_head_shape`, `_resolve_flashinfer_qsa_ragged`, `get_parallel` |
| Q10 | `layers.attention.qwen_sparse_attn_backend.QwenSparseAttnBackend._forward_trtllm_sparse` | `layers.attention.qsa.sparse_attn.qwen_sparse_kv_extraction_compact_triton`, `layers.attention.qsa.sparse_attn.qwen_sparse_valid_counts_triton`, `layers.attention.qwen_sparse_attn_backend.QwenSparseAttnBackend._get_fa2_scratch`, `layers.attention.qwen_sparse_attn_backend.QwenSparseAttnBackend._get_trtllm_sparse_tables` | `QwenSparseAttnBackend._kv_descales` |
| Q11 | `layers.attention.qwen_sparse_attn_backend.QwenSparseAttnBackend.forward_decode` | `layers.attention.qwen_sparse_attn_backend.QwenSparseAttnBackend._forward_paged_attention`, `layers.attention.qwen_sparse_attn_backend.QwenSparseAttnBackend._resolve_metadata` | `QwenSparseAttnBackend._store_kv` |
| Q12 | `layers.attention.qwen_sparse_attn_backend.QwenSparseAttnBackend._forward_paged_attention` | `layers.attention.qsa.kernel.qsa_sparse_attention`, `layers.attention.qsa.sparse_attn.qwen_sparse_fa2_cu_seqlens_triton`, `layers.attention.qsa.sparse_attn.qwen_sparse_kv_extraction_compact_triton`, `layers.attention.qwen_sparse_attn_backend.QwenSparseAttnBackend._forward_trtllm_sparse`, `layers.attention.qwen_sparse_attn_backend.QwenSparseAttnBackend._get_fa2_scratch`, `layers.attention.qwen_sparse_attn_backend.QwenSparseAttnBackend._logical_to_physical`, `layers.attention.qwen_sparse_attn_backend.QwenSparseAttnBackend._resolve_metadata`, `layers.attention.qwen_sparse_attn_backend._resolve_flash_attn_varlen_func`, `layers.attention.qwen_sparse_attn_backend._resolve_trtllm_sparse_decode`, `layers.attention.qsa.sparse_attn.sparse_gqa_packed_decode_triton`, `utils.common.is_hip` | `QwenSparseAttnBackend._can_run_fa2_graph`, `QwenSparseAttnBackend._kv_descales`, `is_fp8_kv_dtype`, `operations_nvtx_range` |
| T03 | `layers.attention.qsa.qsa_indexer.QSAIndexer.select_decode_tokens` | `sglang.kernels.ops.attention.fast_topk.fast_topk`, `layers.attention.qsa.kernel.expand_qsa_block_indices`, `layers.attention.qsa.kernel.qsa_fast_topk`, `layers.attention.qsa.mqa.qsa_mqa_decode` | `get_context`, `get_exec` |
| T04 | `layers.attention.qsa.metadata.QSAIndexerMetadata` | `layers.attention.qsa.metadata.compressed_decode_view` | none |
| A03 | `layers.attention.qsa.sparse_attn.sparse_gqa_fwd_interface_triton` | `layers.attention.qsa.sparse_attn._get_best_config` | `_unit_scale`, `_validate_sparse_gqa_dtypes` |
| A05 | `layers.attention.qsa.sparse_attn.sparse_gqa_fwd_interface_triton_ck` | `layers.attention.qsa.sparse_attn._get_best_config` | `_unit_scale`, `_validate_sparse_gqa_dtypes` |
| A09 | `layers.attention.qsa.sparse_attn.qwen_sparse_kv_extraction_compact_triton` | none | `_unit_scale`, `is_fp8_kv_dtype` |
| J03 | `layers.moe.fused_moe_triton.fused_marlin_moe.fused_marlin_moe` | `sglang.kernels.ops.activation.activation.silu_and_mul`, `sglang.kernels.ops.moe.moe_align_single_token.moe_align_single_token`, `sglang.kernels.ops.moe.moe_topk_sum.moe_topk_sum`, `sglang.kernels.ops.moe.moe_wna16_marlin.moe_wna16_marlin_gemm`, `layers.moe.fused_moe_triton.fused_marlin_moe.get_scalar_type`, `layers.moe.fused_moe_triton.fused_marlin_moe.situ_and_mul`, `layers.moe.fused_moe_triton.fused_marlin_moe.swiglu_limit_func`, `layers.moe.moe_runner.triton_utils.moe_align_block_size.moe_align_block_size` | `get_context`, `get_exec`, plugin-local `swiglu_gpt_oss_sigmoid_alpha_contiguous` |
| Z01 | `hardware_backend.gpu.quantization.gptq_kernels.GPTQMarlinMoEKernel.process_weights_after_loading` | `hardware_backend.gpu.quantization.gptq_kernels.gptq_marlin_moe_repack`, `layers.quantization.marlin_utils.marlin_moe_permute_scales`, `layers.quantization.utils.replace_parameter` | none |
| Z02 | `layers.quantization.gptq.schemes.gptq_moe.GPTQMarlinMoEScheme.create_weights` | `utils.common.set_weight_attrs` | none |
| Z03 | `layers.quantization.auto_round.AutoRoundConfig.apply_gptq_quant_layer` | `layers.quantization.auto_round.AutoRoundConfig.check_cpu_support`, `layers.quantization.auto_round.AutoRoundConfig.check_quantized`, `layers.quantization.auto_round.AutoRoundConfig.get_gptq_config_kwargs`, `layers.quantization.auto_round.AutoRoundConfig.get_layer_config`, `layers.quantization.auto_round.AutoRoundConfig.log_gptq_default_assumptions_once`, `layers.quantization.marlin_utils.check_marlin_supported`, `layers.quantization.marlin_utils.check_moe_marlin_supports_layer`, `layers.quantization.unquant.UnquantizedLinearMethod` | none |
| H05 | `sglang.kernels.ops.gemm.hc_mix.fused_hc_mix_supported` (plugin copy, no hook) | `sglang.kernels.ops.gemm.hc_mix._deterministic_inference` | none |
| H06 | `sglang.kernels.ops.gemm.hc_mix.fused_hc_mix` | `sglang.kernels.ops.gemm.hc_mix._get_counters` | none |
| H08 | `layers.hyperconnection.GatedResidual.mix` | `sglang.kernels.ops.gemm.hc_mix_splitk.hc_mix`, `sglang.kernels.ops.gemm.hc_mix_splitk.permute_pad_up_weight`, `sglang.kernels.ops.gemm.hc_mix.fused_hc_mix`, `sglang.kernels.ops.gemm.hc_mix.fused_hc_mix_supported` | none |
| E03 | `models.qwen4_exp.Qwen4ExpNGramEmbedding.__init__` | `runtime_context.get_parallel`, `models.qwen4_exp.Qwen4ExpPinnedHostEmbedding`, `layers.dp_attention.is_dp_attention_enabled`, `layers.vocab_parallel_embedding.VocabParallelEmbedding`, `models.qwen4_exp.Qwen4ExpNGramEmbedding._build_head_vocab_and_offsets`, `models.qwen4_exp.Qwen4ExpNGramEmbedding._build_layer_multipliers`, `models.qwen4_exp._ple_table_is_fp8`, `models.qwen4_exp._use_attn_tp_ngram` | none |
| E06 | `models.qwen4_exp.Qwen4ExpPinnedHostEmbedding.__init__` | `models.qwen4_exp_ple_table.allocate_ple_host_table`, `models.qwen4_exp_ple_table.make_ple_file_prefetcher`, `models.qwen4_exp_ple_table.make_ple_file_rss_trimmer` | none |
| E07 | `models.qwen4_exp.Qwen4ExpPinnedHostEmbedding.gather` | `models.qwen4_exp.Qwen4ExpPinnedHostEmbedding.allocate_output` | none |
| E08 | `models.qwen4_exp.Qwen4ExpForConditionalGeneration.load_weights` | `layers.utils.common.get_layer_id`, `models.qwen4_exp.Qwen4ExpForConditionalGeneration._load_qwen4_exp_ple_buffer` | none |

Prefix `sglang.srt.` is omitted in this appendix; other prefixes (e.g. `sglang.kernels.`) are kept.

## Main maintenance (2026-11-02): model/QSA rows

Target `582168dd7c` retains A03/A05/A09, E03/E06/E07/E08, H06/H08,
J03, Q01/Q08/Q10/Q11/Q12, T03/T04 and Z01/Z03. Z02 is removed because
#35955 (`3256c33825`) supplies BF16 scales and local non-act-order w2
groups upstream, while correctly keeping full TP groups for act-order.
The latter is a correction outside the production AutoRound non-act-order
configuration; the old Z02 copy would discard it.

- A05 accepts #45753's optional host `max_q` without changing the reference
  FP8-descale kernel ABI. Plugin kernels use the local historical
  `_get_best_config`, preserving reference launch geometry even under global
  batch-invariant mode. Its unchanged native table data remains protected
  by the full-module fingerprint carried by the native selector dependency.
- Q12 packs shared draft indices before FA2 counting and extraction.
  The MTP lookup appends a live tail after a fixed-width selection that
  can contain padding. Packing preserves selection order and guarantees
  a producer for each row consumed by the compact attention path.
- Q08 and Q12 use #46990's typed KV read routes. Both declare the router
  factories and read/wait/key/value methods as model_compat dependencies,
  so compatibility-only activation also rejects router source drift and
  final verification protects their method identities. The source-drift
  regression mutates only a temporary verified module copy. Q04/Q11 keep the existing
  `_store_kv` path for physical HiSparse locations and exactly-once FP8
  scaling. Q10 keeps BF16 gathered scratch to avoid descaling into FP8
  after #44114; upstream's SM100 scratch optimization is not applied to
  the plugin's scaled contract.
- T03 preserves #42087's batch-invariant guard as well as the reference
  deterministic predicate. T02 still uses the reference stable top-k;
  replacing it by FlashInfer's new deterministic selection needs GPU parity
  evidence. #45791's request-relative prefill scoring remains upstream.
- J03 supports main's `no_combine` runner API. The reference deterministic
  Marlin GEMMs, workspaces, alignment and torch GPT-OSS activation stay
  together; #45462's inactive-prefix-count ABI and #46134's fused activation
  are not mixed into the reference kernel. H08 follows the `hc_mix_splitk`
  module relocation while keeping the stable reference arithmetic.
  With `SGLANG_QSA_STABLE_MARLIN_PLACEMENT=1`, P2 W4A16 batches with 256
  local experts and BF16 scales sort routes by flattened index within each
  expert above 32 rows or 64 token/expert pairs. This covers multi-request
  verification beyond the native stable placement limit. The fast tiled
  split-K GEMM still runs.
- E08 selectively includes #38900's nonlocal warning boolean (head
  `9f0056b7889362b66d899c5797bf527f034d85a0`): the nested loader no longer
  owns itself, releasing the pre-repack parameter snapshot before cyclic GC.
  Loading operations and loaded tensors are unchanged.

Hand merges are listed in `tests/regression/test_replace_deltas.py`.
Reference source digests remain fixed; only documented API/import edits
are reverted for comparison. CPU checks establish interfaces and regressions;
GPU numerical/graph/latency parity on this pin remains unmeasured.
