# ModelOS framework survey (2026-11-08)

Read-only research. Nothing in the repo, the Workspace or any lane was changed.

## 0. Conventions

Evidence tags, on every substantive claim:

- **[S]** read in source code at the cited path and line.
- **[L]** read in a run log.
- **[D]** read in the project's own docs or README.
- **[W]** read on a web page or GitHub file, usually through a summarizing fetch, so numbers are as reported by that page.
- **[I]** my inference or arithmetic from the cited facts.
- **[U]** could not verify.

Paths:

- `$STRATA` = `/workspaces/modelos/baselines/strata` (engine 0.1.45.3)
- `$LOG` = `/workspaces/modelos/jobs/uefi-paper-q4-strata-gpu-r1/strata-baseline/engine.log`, and `client.log` beside it
- `$VLLM` = `/workspaces/venvs/perf-vllm/lib/python3.12/site-packages/vllm` (0.32.0)
- `$SGL` = `/workspaces/venvs/perf-sglang/lib/python3.12/site-packages/sglang` (0.5.23)
- `$TRT` = `/workspaces/venvs/perf-trtllm/lib/python3.12/site-packages/tensorrt_llm` (1.2.1)
- `design` = `docs/design.md` of `yunwei37/modelos` as fetched 2026-11-08; `engineering` = `docs/engineering.md`

---

## 1. Frameworks suited to optimization by coding agents

### 1.1 Demonstrated results

| Project | What was demonstrated | Evidence and limits |
|---|---|---|
| **SGLang `kda_kernels/` and `cake_kernels/`** | Agent-generated kernels are a first-class backend in a production engine. `KernelBackend.KDA` and `CAKE` record provenance; ten KDA kernel families are listed with merge commits. | [S] `$SGL/kernels/README.md:~102-130` (section "Agent-generated kernel backends"), `$SGL/kernels/kda_kernels/README.md` table. |
| **SGLang Qwen3.8 QSA kernel on SM121** (development lanes) | "against an immutable replay of real decode tensors": 15/15 production tensors, 150,000 launches, 2.0702x all-shape geomean over the Triton fallback (1.6951x large, 2.3653x small). **Full serving gain was only 4.45% at C1 and 4.00% at C4.** GSM8K 49/50 on both. | [S/D] `$SGL/kernels/kda_kernels/qwen38_qsa_sm121/README.md`. This is the best single data point for what agents achieve on the exact model family ModelOS targets. |
| **KDA (NVlabs/kda, mit-han-lab)** | Workflow, not a framework: separate task workspace, task contract, candidates log, NCU report skill, KernelWiki. Its authors report 1st, 2nd and 3rd places on MLSys 2026 FlashInfer contest tracks. | [W] https://github.com/NVlabs/kda README. Placement is the team's statement, checked only against other team pages. |
| **KDA-Pilot (BBuf)** | "frozen production shapes, copied upstream baselines, symmetric benchmarks, correctness gates, Nsight Compute evidence". Ten tracked B200 diffusion tasks, 1.13x to 2.75x wall geomean on the kernel. Upstream PRs: 1.279x kernel, 1.125x request; 2.03x kernel, **1.021x E2E**; 1.032x E2E. | [W] https://github.com/BBuf/KDA-Pilot, https://www.lmsys.org/blog/2026-07-02-agent-assisted-sglang-development/ |
| **SGLang skills** | 31 skills in `.agents/skills` (add-jit-kernel, add-sgl-kernel, debug-cuda-crash, llm-torch-profiler-analysis, sglang-multi-graph-check, kl-consistency-test, mechanical-refactor-verify...). Merged results reported in the LMSYS post, e.g. Qwen3-Next allreduce fusion 5.49 to 9.41 req/s on H100 TP4. | [W] `gh api repos/sgl-project/sglang/contents/.agents/skills`; LMSYS post above. |
| **Harness Engineering paper** (Baidu, contest) | Largest gains were structural (sparse-attention route specialization, chunked GDN prefill path). Agent-assisted kernels: MoE FP8 1.62x, DSA top-k 18.05x, DSA sparse 29.68x, GDN decode 1.12x, GDN prefill 13.70x over supplied baselines. Full-agent artifacts were 1.35x to 13.25x slower than agent-assisted ones. Three-trial sweeps missed a boundary bug that 100-trial replay caught. | [W] https://www.alphaxiv.org/abs/2607.17979.md. Human-steered; local B200 numbers. |
| **KernelGenBench** | 210 operators on A100 plus 110 on six platforms. the coordinator with the evaluated model: 87% accuracy on NVIDIA, about 1.45M tokens per success. Specialized agents averaged 4.99M tokens. Interactive debugging gave about +27 accuracy points over fixed reflection. Median speedup on vLLM operators 1.24x, cuBLAS 0.53x. | [W] https://arxiv.org/html/2607.27231. Cost is real: 15 billion tokens for the study. |
| **Astra** | Multi-agent loop from existing SGLang CUDA kernels: average 1.32x with zero-shot o4-mini prompting. | [W] https://arxiv.org/abs/2509.07506 (abstract only). |
| **CUDA Agent (ByteDance, Tsinghua)** | RL-trained agent: 98.8% pass, 96.8% faster than torch.compile, 2.11x geomean on KernelBench. | [W] https://cuda-agent.github.io/. Leakage controls unquantified; 90 vs 92% L3 discrepancy on the page. KernelBench is synthetic PyTorch modules. |
| **vLLM + Helion LLM-guided tuner** | LLM proposes kernel configs; 9.8x fewer configs benchmarked (55 vs 546), 6.7x lower wall time (39 s vs 261 s) on 33 kernel-shape cases on B200; latency ratio 1.009x vs LFBO search. Results are model-independent (0.98x to 1.03x). | [W] https://pytorch.kr/blog/2026/from-minutes-to-seconds-llm-guided-autotuning-for-helion-kernels/. Tuning, not new kernels. |
| **vLLM skills** | `kernel-microbenchmark` (CUPTI timing, cold L2, correctness first, explanations are hypotheses until backed by an artifact), `model-microbenchmark`, `triton-kernel-writing`. `AGENTS.md` bans pure code-agent PRs. | [W] `gh api repos/vllm-project/vllm/contents/.agents/skills`, `AGENTS.md`. |
| **sgl-nvidia-mega, sgl-amd-mono** | Whole-step megakernels as a plugin for specific model, GPU and batch ranges, outputs handed through mailboxes and programmatic dependent launch. Bounded functional evidence; the README says it does not claim performance for the Kimi K3 adapter. | [W] https://github.com/sgl-project/sgl-nvidia-mega README; [S] `$SGL/srt/kernel_plugins/nvidia/binding.py:1-12`, `$SGL/kernels/plugin_kernels/nvidia/spec.py:14-45`. |

### 1.2 Candidates checked, with no demonstrated agent-optimization result found

| Candidate | What I found |
|---|---|
| **tinygrad** | Strongest structural candidate: CI caps the package at 26,500 lines (`sz.py`, `.github/workflows/test.yml:236-237`), `AGENTS.md` gives test and viz notes, user-space PCI drivers for AMD and NVIDIA. README line 169 closes new contributors' AI-written PRs. No published agent performance campaign found. [W] |
| **llama.cpp/ggml** | `AGENTS.md` at HEAD: "AI-generated code is allowed", human must understand it; older CONTRIBUTING mirrors are stricter. Simple C++ and a clean backend scheduler, but kernels are per-format hand code. No agent campaign found. [W] |
| **MLX** | `AGENTS.md` restricts agents (no PR descriptions, no push). No campaign found. [W] |
| **Mojo/MAX** | `modular/modular` has an `AGENTS.md`. No campaign found. [W] |
| **ExecuTorch** | `AGENTS.md`, `.coordinator`, skills for setup, export, profile, backends. No performance campaign found. [W] |
| **IREE** | Top-level listing shows CONTRIBUTING and governance files; I did not see an agent file in the truncated listing. [U] |
| **Avelang** | Experimental tile-based language; the GitHub description says it is designed for LLM agents. Alpha; no result. [W] https://github.com/causalflow-ai/avelang |
| **UT-InfraAI/cuco, AutoKernel, AKO4all, CUDA Optimized Skill** | Named in search results and KernelGenBench; I did not read their sources. [U] |

**Conclusion.** The demonstrated body of work is on **isolated GPU kernels inside SGLang and FlashInfer**, driven by harnesses. No framework has been shown to be agent-optimizable as a whole system. Claims about tinygrad, Mojo or IREE being better for agents are arguments from structure, and I found no measurement that supports or refutes them.

### 1.3 Properties that make a framework agent-optimizable, ranked

Ranked by strength of evidence.

1. **Frozen real-input replay of a single unit, in seconds, with baseline and candidate on one ABI.** KDA-Pilot and the SM121 QSA kernel. Strata's per-kernel parity programs are the same idea: 67 `*_parity*` files in `$STRATA/src/kernels` [S]. Reward hacking is prevented by the harness shape: matching ABI, identical wrappers and flags, paired same-round baselines [W].
2. **Attribution from the unit up to the request.** The strongest negative result in the literature: 2.07x kernel gave 4.45% serving; 2.03x kernel gave 1.021x E2E. "A visually hot kernel can mislead an agent." An agent needs a per-Step decomposition before it picks a target, and an estimate of what a win would yield.
3. **A stable operator facade with a registry of interchangeable backends.** SGLang: `register_kernel(KernelSpec(op, backend, target))`, metadata only, resolved to a fixed call path with no heuristic ranking [S] `$SGL/kernels/README.md`, `spec.py:203`, `selector.py:38`. An agent adds one file and one registration.
4. **Isolation of the task from the repository.** KDA-Pilot deliberately does not let agents edit the whole repo [W]. KDA's separate task workspace [W].
5. **Interactive execution with profiler evidence compressed into decision records.** +27 accuracy points for interactive debugging [W KernelGenBench]; the Harness paper's decision records of dominant kernel, bottleneck class, occupancy [W].
6. **Durable state in artifacts rather than chat, with negative results kept.** Candidates ledgers, `candidates.jsonl`, rejected probes archived [W].
7. **Distribution-level promotion rule, with rare-case replay.** Full-distribution comparison, per-shape regressions, high-trial replay as a final step [W].
8. **Small kernel surface and locality.** tinygrad's line cap is the extreme [W]. Counter-evidence: SGLang is very large (936,487 Python lines under `srt/` by `find | wc`, [S]) and is still where most agent results landed, because tasks are isolated and the kernel boundary is clean. **Locality of a task matters more than total code size.** [I]
9. **Declarative or data-defined choices.** SGLang's cookbook skill: "Adding a model = adding data" [W]. A kernel, batch or placement choice as a table value makes a search cheap (Helion).
10. **Anti-pattern evidence.** Strata: 760 distinct `STRATA_*` names across `src` and `include`, 464 `getenv` calls in the main files, one 18,474-line `generate.cpp` [S]. The project's rule "a new feature is opt-in, and the default path stays byte-identical" (`$STRATA/AGENTS.md`) made safe merging easy and grew a combinatorial flag space. Agents reading it pay for every flag.

### 1.4 What this means for ModelOS

ModelOS has an advantage none of these projects has: **a single owner loop, post/poll on every device and no threads means the whole system's scheduling behaviour is a deterministic function of a completion-event log**. Section 6.5 proposes using that.

---

## 2. vLLM 0.32.0

### Layering [S]

Client → `v1/engine/core_client.py:914,1106` (`SyncMPClient`, `AsyncMPClient`, ZMQ) → `EngineCoreProc.run_busy_loop` (`v1/engine/core.py:1547`) → `EngineCore.step` (`:657`) or `step_with_batch_queue` (`:698`) → `Scheduler.schedule` (`v1/core/sched/scheduler.py:591`) → `KVCacheManager` (`kv_cache_manager.py:131`) → `KVCacheCoordinator` (`kv_cache_coordinator.py:89`) → `SingleTypeKVCacheManager` → `BlockPool` (`block_pool.py:136`) → `MultiprocExecutor` (`v1/executor/multiproc_executor.py:111`) → `WorkerProc` (`:607`) → `gpu_worker.py` → `GPUModelRunner.execute_model` (`v1/worker/gpu_model_runner.py:3940`), `sample_tokens` (`:4304`).

`step_with_batch_queue` schedules the next batch while the previous one runs, and blocks only when the queue is full (`core.py:698-790`). The scheduler is synchronous Python, the worker is a separate process, and results come back through futures.

### Scheduling

- There is no prefill or decode phase in the scheduler. A comment states each request "just has the num_computed_tokens and num_tokens_with_spec", which "is general enough to cover chunked prefills, prefix caching, speculative decoding" (`scheduler.py:593-602`) [S]. This is the cleanest idea in vLLM's scheduler and ModelOS should copy it.
- Policies: `FCFS`, `PRIORITY` (`request_queue.py:13-17`). Preemption takes `running[-1]` or `max` by priority (`scheduler.py:796-834`) [S].
- Extension: `scheduler_cls` string or class (`config/scheduler.py:177`, `228-253`); the warning says the interface "is not public and compatibility may not be maintained" [S].

### KV and memory

- `BlockPool` with hash-keyed `BlockHashToBlockMap` (`block_pool.py:35`), prefix blocks by chained hash, free-queue LRU eviction [S].
- `KVCacheCoordinator` handles multiple attention groups per model (hybrid cache for full, sliding-window, mamba), with `find_longest_cache_hit` (`:460`) [S].
- `v1/kv_offload/`: `OffloadingManager` with `lookup/prepare_load/touch/complete_load/prepare_store` (`base.py:235-308`); CPU primary tier with LRU and ARC (`cpu/policies/`); `TieringOffloadingManager` (`tiering/manager.py:1-20`) cascading to fs, object, p2p, kvcr. Connector API: `start_load_kv`, `wait_for_layer_load`, `save_kv_layer`, `wait_for_save`, `get_finished` (`distributed/kv_transfer/kv_connector/v1/base.py:180-401`); connectors for LMCache, Mooncake, NIXL, HF3FS, MoRIIO, FlexKV, Multi, HiSparse [S].
- `v1/hisparse/`: "NVIDIA HiSparse resident, host, and hot-cache data plane" (`runtime.py:3`) for sparse-KV attention [S].
- Sleep: `SleepModeBackend` (`device_allocator/sleep_mode_backend.py:37`). Level 1 offloads weights to host RAM, level 2 discards weights and reloads (`suspend` docstring) [S]. Dispatch through `EngineCore.sleep` (`core.py:959`), `gpu_worker.py:294` [S].
- Expert memory: `FusedMoE`, `expert_map_manager`, `routed_experts.py`. I found **no expert paging or VRAM-tiering of experts** in the files I read; `v1/kv_offload` and `hisparse` are KV only. [U for absence]

### Compile and kernels

- `compilation/passes/pass_manager.py:155-223`: about 25 fusion and cleanup passes (`RMSNormQuantFusion`, `QkNormRopeKvCacheFusion`, `AttnQuantFusion`...), running on Inductor graphs [S].
- `vllm/ir/op.py`, kernel backends `vllm_c`, `triton`, `helion`, `oink`, `aiter` (`kernels/`) [S].
- `v1/cudagraph_dispatcher.py:15,71` pads batch sizes to captured graph sizes; `compilation/piecewise_backend.py`, `breakable_cudagraph.py` [S]. Modes: `NONE`, `PIECEWISE`, `FULL`, `FULL_DECODE_ONLY`, `FULL_AND_PIECEWISE` (`config/compilation.py:53-63`) [S].

### Adding a model

Copy the PyTorch module, add `prefix`, register; `docs/contributing/model/basic.md` [W]. Sizes [S]: `qwen3.py` 348, `qwen2.py` 521, `llama.py` 585, `qwen3_moe.py` 659, `qwen3_next.py` 926, `deepseek_v2.py` 2010 lines. 283 entries in `model_executor/models`. Shared layers give parallelism, quantization, weight loading, attention backends and graph capture. **So the marginal per-model cost for a known layer vocabulary is about 350 to 950 lines of Python.**

### Where performance comes from and where it goes [I from the above plus design]

- From: full CUDA graphs on decode, FlashInfer or Triton attention, fused MoE, and the batch queue overlapping CPU with GPU. design:95 records vLLM at 3.38x SGLang at B64.
- Lost: a process boundary (ZMQ) and Python on every step; padding to captured sizes; tens of seconds of graph capture and torch.compile at start; `step` allocating and rebuilding per-step Python objects.

---

## 3. SGLang 0.5.23

### Layering [S]

`TokenizerManager` (`srt/managers/tokenizer_manager.py`, ZMQ PULL/PUSH at `:679-689`) → `Scheduler` (`srt/managers/scheduler.py:447`), loops `event_loop_normal` (`:2026`) and `event_loop_overlap` (`:2061`) → `get_next_batch_to_run` (`:3894`), `_get_new_batch_prefill_raw` (`:4079`), `update_running_batch` (`:4459`), `run_batch` (`:4614`), `process_batch_result` (`:5074`) → `tp_worker.forward_batch_generation` (`srt/managers/tp_worker.py:622`) → `ModelRunner.forward` (`srt/model_executor/model_runner.py:1813`), `_forward_raw` (`:1963`) → `runner/{decode_cuda_graph_runner,prefill_cuda_graph_runner,eager_runner,row_bucket_graph_runner}.py` over `runner_backend/{full,breakable,tc_piecewise}_cuda_graph_backend.py` → `DetokenizerManager` (`detokenizer_manager.py:127-134`).

- Objects: `Req`, `ScheduleBatch`, `ForwardBatch`, `ForwardMode` = `EXTEND, DECODE, MIXED, IDLE, TARGET_VERIFY, DRAFT_EXTEND_V2, PREBUILT, SPLIT_PREFILL, DLLM_EXTEND` (`forward_batch_info.py:198-222`) [S]. Prefill and decode are separate modes here, the opposite of vLLM. The list of nine modes shows how each feature ended up added as a mode.
- Overlap loop: launches batch N, processes results of N-1 afterwards (`scheduler.py:2061-2130`) [S]. design:200 measures that the overlap keeps the decode step unchanged but costs about 15 ms per request.

### Policies and memory

- Cache-aware `LPM`, `DFS_WEIGHT`, `HRRN`, `SHORTEST_PREFILL_FIRST`; agnostic `FCFS`, `LOF`, `RANDOM`, `ROUTING_KEY` (`schedule_policy.py:172-187`) [S]. Selected by enum, with no plugin interface.
- `RadixCache` (`mem_cache/radix_cache.py:281`); `srt/mem_cache/README.md` specifies the stack: allocation policy → hybrid cache router → allocator → device pool L1 → host pool L2 → storage L3 [S]. `memory_pool.py` is 6,338 lines with per-format pools (`MHATokenToKVPool`, `...FP4`, `MLATokenToKVPool`, `DSATokenToKVPool`, `MiniMaxSparseKVPool`, `:2184-5847`) [S]. The doc's "Where does my class go?" table is a good example of an agent-legible layout.
- HiCache: `HiCacheStorage` (`hicache_storage.py:293`) with `get/set/batch_get/batch_set/exists`, backends under `storage/` [S].

### Paged Experts: the closest mainstream analogue to ModelOS's Select [S]

`srt/layers/moe/paged_experts/` is 1,198 lines in total:

- K-slot table per layer; a host store of all E experts per layer, page-locked (`store.py:10`); `page_in` copies experts into slots with `non_blocking=True` copies.
- `EagerExecutor`: host decides, splits a step's distinct experts into **waves** of at most K, resident ones first (`residency.py:49`, `executor.py:59-90`).
- `DeviceExecutor`: `paged_experts_decide` kernel chooses slots and an LRU on the GPU, and `paged_experts_gather` copies from pinned host through a UVA kernel, **inside the CUDA graph, with no host sync**; only for steps whose routed entries fit K, so decode up to `K // top_k` requests (`executor.py:1-7,92-137`).
- **Compute stays on the GPU**, no CPU execution of misses. Outputs are bit-identical for unquantized, FP8 and INT8 with deterministic inference [W doc]. Speculative decoding is rejected at startup, single GPU only [W doc].
- Residency is per-layer slots with LRU. Strata uses one tier across layers with frequency ranking.

Lesson: a working device-side residency decision exists, in 137 lines, keyed exactly to "routed entries ≤ K". It is limited because the CUDA-graph form must be statically captured.

### Kernels and graphs

- `kernels/{spec,registry,selector,fused_op}.py`, ops by group (`ops/moe`, `ops/attention`, `ops/kvcache`...) [S]. `BaseFusedOp` has `forward_triton/helion/kda/cake/plugin/...` and a declared capability set; `register_oot_forward` for out-of-tree platforms [S] `$SGL/kernels/README.md`.
- Backends per op with a fixed path and **no heuristic ranking** [S].
- `kernels/jit/` JIT-built CUDA with `csrc/` next to the Python entry [S].
- Megakernel plugin contract: `MegakernelSpec`, `Feature` list of what a plugin may refuse (speculative decoding, TBO, LoRA, KV offload, HiSparse, memory release...) (`plugin_kernels/nvidia/spec.py:21-45`) [S]. "replace a model's step with kernels specialized for one model, configuration and platform" [S README].

### Adding a model

`srt/models/*.py` [S]: `qwen2.py` 797, `qwen3.py` 808, `llama.py` 973, `qwen3_moe.py` 1298, `deepseek_v2.py` 3595 lines; 259 entries. About 800 to 1300 lines per architecture, and the bulk of feature work (kernels, overlap, memory pools) is shared but accumulates per-format branches.

### Where performance comes from and where it goes

- From: production kernels under CUDA Graph (design:103-105 gives 757/2339/6965 tok/s at 128/128 B1/B4/B16), overlap scheduling, and tuned fused kernels.
- Lost: design:228 records Python scheduling 0.78 to 1.23 ms/step against 0.005 to 0.016 ms in Rust; 15 ms per request (design:200-201); graph rebuild costing tens of seconds at startup (design:229). Bucketed graph sizes.

---

## 4. Strata 0.1.45.3

### 4.1 Real units [S]

| Unit | Where | What it is |
|---|---|---|
| `ExpertSource` | `include/strata/core/expert_source.hpp:168` | Blob provider with `blob`, `prefetch`, `warm`, `pinned`, `copy_blobs`. `FileExpertSource` (`:715`), `ArenaExpertSource` (`:1252`). |
| `ExpertCache` | `expert_cache.hpp` | VRAM slots and the `(layer, expert) → slot or -1` table. Static profile fill, per-slot offsets when slot sizes differ (`ExpertDispatch::cache_slot_off`). |
| `ExpertDispatch` | `expert_source.hpp:482` | Per-session join of pool, source, cache, plan sink, PCIe model. Decision state per layer. |
| `GpuPlanSink` | `:361` | Tables written by the host, read by the GPU: VRAM groups, PCIe groups, `dst`, `tok`, `ptr`. **The plan is data.** |
| `PcieModel` | `:395` | Online least-squares fit: CPU time `a + c n_c + d n_p`, GPU time `g0 + g n_p`, picks PCIe share minimizing `max(GPU, CPU)`. The `d` term is the PCIe copies' DRAM reads slowing the pool. **Bandwidth is a shared resource in the model.** |
| `Verifier` | `verify.hpp:79`, `verify.cpp` | The T-token verify window, one captured graph per T (and per row layout for batch). |
| Commit | `verify.cpp:3209`; header comment `verify.hpp:13-17` | Window leaves GDN state untouched; `commit(n_keep)` replays accepted tokens, restores indexer keys from a snapshot, resets PLE history. KV past the accepted prefix is overwritten later. **Speculative state protocol.** |
| `MtpDrafter` | `mtp.hpp` | Draft layer with its own KV, all 512 experts in VRAM, accepted greedy drafts 0.89/0.86/0.85 at steps 1-3 (`mtp.hpp:4`). |
| `Prefill` | `prefill.hpp`, `prefill.cpp:2660` | Chunked prompt path. Separate kernels, formats and memory layout. |
| Adaptive tier | `generate.cpp:358,11080+`; `docs/BATCHING.md:421+` | Every `--adapt-every` windows swap most-routed non-residents with least-routed residents. `res_patch` updates the device table by kernel on the verifier stream because a synchronous upload would wait on the copy engine (comment `generate.cpp:11098`). |
| Slots | `verify.hpp:200+`, `docs/BATCHING.md` | Each slot a separate `SessionState`; batch window has one row per slot token; row layout captured as its own graph (bounded by LRU: `set_batch_graph_limit`). |
| Token graph | `session.hpp:389-411` | Older single-token path with static residency. |
| Conversation cache | `core/conversation_*` | Checkpoints and parking of slot state to RAM and disk. |

### 4.2 General vs welded

General in idea: `ExpertSource`, the slot-table, `PcieModel`, plan-as-data, the seq/flag handshake, speculative window, adaptive tier, conversation cache.

Welded to this family:

- Geometry: `H = 2560`, `FF = 640`, `BLOB = 1,382,400` as a compile-time contract (`expert_source.hpp:18-21`); `kNative*`; `hc` four streams.
- Layer types in the core loops: `record_window` has GDN and QSA branches inline, PLE at layer 1, shared expert (`verify.cpp:1329-1500+`).
- Formats: i-quants, Q2_0, IQ4_NL, FP16/BF16, NVFP4 across `src/kernels/cuda/*`, `src/prefill/moe_*`.

**A new model needs a family table and an engine path.** `family_layout.hpp` holds geometry and tensor layout per family [S]. Qwen3.6-35B-A3B has **its own engine path** `src/qwen35` of 5,212 lines including `q36_engine.cu` (3,976) (`docs/QWEN36.md:3` "on its own engine path") [S/D]. So the design's generality test, Qwen3.6 from a catalog entry alone, is a test Strata itself fails and it would be a real achievement. It also needs an architecture description beyond a catalog entry: see 6.3 (F7).

### 4.3 Code size [S]

`src/` 150,443 lines in all files including vendored `mmq`; `include/` 19,383. `src/kernels` 67,456. `src/prefill` 26,584. `src/program/generate.cpp` 18,474, `expert_source.cpp` 6,243, `prefill.cpp` 5,329, `verify.cpp` 4,321, `iq_kernels.cu` 5,400. 67 kernel parity programs. The tiering logic is spread over `expert_source.cpp`, `generate.cpp`, `verify.cpp`, `expert_cache.cpp` and `prefill.cpp`.

### 4.4 One decode window, in order [S unless noted]

Before launch: `refresh_ar` picks all-resident or doorbell graph (`verify.cpp:2291`); capture on first use; `stage_inputs`; compute PLE rows and prefetch them (`:2738-2748`); pre-launch hook patches the device residency table; launch (`HostGraphLaunch`, `:2769`).

GPU graph, recorded in `record_window` (`verify.cpp:1023-2262`):

1. Inputs from mapped staging, embeddings broadcast to hc streams.
2. Per layer `pre(l)`: fold previous FFN write into the hyper-connection read; **GDN** path (projection, conv, recurrence over untouched state) or **QSA** path (projections, norm and RoPE, indexer keys, block scores, top-k, KV writes, attention); MLP hyper-connection; router GEMV and top-10 for all rows.
3. `doorbell_publish` or `doorbell_publish_res` copies activation, ids and weights to mapped memory, and rings `seq`. The `_res` form reads the device residency table and rings only when a non-resident expert exists (`:1927-1935`).
4. `post(l)` (`:1996-2110`): `wait_flag_ge(flagA)`, copy the plan; grouped VRAM expert kernel; `wait_flag_ge(flagB)`; PCIe share grouped kernel; `wait_flag_ge(flag)`, copy the CPU rows; add hits; combine with shared expert and router weights; residual write.
5. After the last layer: final mixer, head with T columns, argmax, nonfinite check.

CPU, per layer (`run`, `:2826-2935`): spin on `*seq`; `adapt_gate_wait`; `expert_pool_dispatch_multi` (`expert_source.cpp:4535`): lookahead for layer+1 (file tier only); usage counters; distinct experts over all rows; misses; optional tail skip; PCIe pick from `PcieModel`; publish plan (flagA); start DMA to staging (flagB); pool computes remaining misses (`split_rows`); write mapped rows; raise `flag`. In the all-resident graph the host raises one flag only (`:2814-2825`).

After the window (`generate.cpp:16611-16691`): `cudaStreamSynchronize`, optional host sampling, accepted-prefix check, adaptive tier on a thread, `commit(a+1)` graph (GDN replay, indexer restore), `mtp.draft`, emit tokens over **stdout** to the Python server.

Graph size: a comment reports "the 6-token verify graph is 1950 nodes instead of 2610" after batching some per-token launches, `verify.cpp` around line 1500 [S], which is 40 to 54 nodes per layer.

### 4.5 One prefill chunk, in order [S]

`Prefill::run_impl` (`prefill.cpp:2660`), comments from the header (`prefill.hpp:1-9`):

1. Embeddings, broadcast. PLE rows of the whole chunk are read by a batched SSD request on a thread.
2. QSA step records for the chunk.
3. Per layer and half: hyper-connection read; GDN recurrences walk the chunk inside one kernel, or QSA attention; projections are tensor-core GEMMs on FP16 dequantized weights.
4. MoE (`:3588`): router via GEMM and top-k; shared expert; then experts **grouped by expert**. Chunks of at least `stream_all_min` (1024 tokens) stream **every** non-resident expert of the layer in id order through a pinned ring on a copy stream; smaller chunks stage only routed experts on an 8-slot ring (`:139,2973`). Resident ones are read in VRAM. The buffers are borrowed from the expert cache's last slots and refilled afterwards (225 slots here, `$LOG`).
5. Combine, HC write, next half; end-of-chunk handoff; `draft_kv` builds MTP KV.

This run used `--prefill 512`, so the routed-only path [L].

### 4.6 Where the time goes

Measured on the RTX 5090, 20 cores, IQ3_S, `--batch 4 --batch-mtp --spec 6` [L]:

| Run | ms/window | GPU wait | CPU | commit | emit | adapt | rows | `$LOG` |
|---|---|---|---|---|---|---|---|---|
| 128/128 C4, tuned rounds | 16.7 to 19.0 | 12.3 to 12.7 | 0.6 to 1.35 | 1.25 to 1.6 | 1.1 | 0.3 to 1.6 | 7.86 to 7.92 | :152, :184, :217 |
| 2048/16 C4, slots decoding beside admissions | 8.3 to 9.9 | 6.6 to 7.0 | 0.2 to 0.8 | 0.3 | 0.26 | 0 to 0.5 | 1.88 to 2.0 | :263, :318 |

Routed entries per window: 3813 at 7.92 rows, 943 at 1.88 rows. 98.2% to 99.7% VRAM [L].

**Arithmetic [I]:**

- GPU wait fits `4.8 ms + 1.0 ms x rows` from these two points.
- Dense bytes per window: 1466 MiB + 2019 MiB + head 497 MiB = 4.18 GB ($LOG lines 6, 8, 22) at design's 1704.9 GB/s read floor (design:199) = **2.45 ms**, assuming all are read once per window.
- Experts: mean slot 1.94 MiB (23.38 GiB / 12317), so one row is at most 480 entries × 2.04 MB = 0.98 GB = **0.57 ms**, an upper bound because shared experts are read once.
- So fixed cost: 2.45 of 4.8 ms is reading dense weights; the remaining about 2.3 ms is excess. 1950 nodes at design's 1.326 µs per dispatch (design:245) is 2.6 ms, which would explain that excess. The dispatch cost was measured on a different model and the 1950-node count came from a comment, so this is a suggestive match only.
- Per row: 0.57 ms of 1.0 ms is bytes at most.
- **Strata's GPU part is mostly reading bytes plus dispatching about 2000 launches.** The window at 7.92 rows has a floor of at most 2.45 + 4.5 = 7.0 ms against 12.7 measured, 1.8x.

**Concurrency, from the same run [L, I]:**

- C4 128/128: 244 to 265 tok/s, TTFT 0.53 to 0.59 s. C1: 217 to 320 tok/s (`client.log`).
- Admissions are one at a time (`docs/BATCHING.md` "Limits"). Each 128-token prompt took 184 ms in warm runs (`$LOG:116,121`), so 4 prompts take about 0.74 s of a round of about 2.0 s.
- Decode windows took 1.07 s for 512 rows (`:217`), 473 rows/s.
- `--batch-mtp` carries **one proposal per slot** (`docs/BATCHING.md` Limits), so each slot has 2 rows.
- Prefill: 128 tokens 184 ms and 512 tokens about 253 ms (2048 in 1012 ms, four chunks) give about 160 ms fixed per chunk plus 0.18 ms per token. That is 3.4 ms per layer before any token. Paper finding 11: "bound by per-expert kernel launches and half-precision dequantization".

**Single stream, 128/128 C1 [L, I]:** warm rounds print "128 tokens read in 182 to 209 ms ... 128 generated in 264 to 299 ms", drafts accepted 108 of 108 (`$LOG:100-116`). That is 20 windows of 6 rows at about 13.2 ms each including commit, draft and emit, consistent with the `4.8 + 1.0 x rows` fit plus about 2.4 ms of those. So decode alone runs at about 485 tok/s, and **the 128-token prefill is 41% of the C1 request** (184 of 448 ms). The client-level 282 tok/s (`client.log`) is that sum. Draft acceptance in this benchmark is 98.8 to 100%, well above the 0.85 to 0.89 of `mtp.hpp:4`, so this workload is favorable to speculation.

**The prefill fixed cost is the largest single target at 128/128.** 160 ms per chunk is about 3.3 ms per layer against about 140 us per layer in a 2-row decode window. How much of it is expert misses over PCIe, launch count or dequantized GEMMs could not be split from this log; `PrefillStats` (`prefill.hpp`) has the counters and they were not printed here [U].

**Paper's breakdown on RTX 5070, 12 GB** (`docs/paper/Strata-Paper.pdf` section 5) [D]: 34.3 ms round = GPU 14.6, CPU experts 13.4, drafting 2.0, other 4.3; hit rate 0.72. On a 5090 with 98% hits the CPU term collapses, which means **any lesson about CPU balance applies to small GPUs and the GPU part dominates on the target machine**.

### 4.7 What an OS with full device control would do differently

Each is grounded in a specific Strata workaround [S unless noted]:

| Strata | With full device control |
|---|---|
| Spin kernels `wait_flag_ge` on mapped words at every layer, three per layer | Semaphore acquire in the pushbuffer; costs no launch, no SM, no PCIe polling |
| Doorbell by copying activations to mapped memory then host spin | Same, plus device semaphore release; workers wait via `UMWAIT` |
| Comment R4.2d: enqueued kernels "did not BEGIN until the host next entered the driver" (`expert_source.hpp:556-561`), a recurring finding | Direct GPFIFO doorbell; submission is explicit |
| One captured graph per T and per row layout, LRU bound, `--batch 4: 512 MiB of CUDA0 kept out of the expert cache` ($LOG), captures visible at run time | Program template parameterized by a row map in memory; about 0 capture cost |
| Host table upload blocked on copy engine, hence patch kernels | Copy engine queues under OS control; table publish as a method in the program |
| `cudaStreamSynchronize` for window end | Poll a completion word |
| 118 s to copy 23.89 GiB into page-locked memory; pinning retries for cgroup and NUMA (`expert_source.hpp:~82-130`, `$LOG`) | Physical memory is the OS's; the Image lays out RAM directly |
| RM grants 26 GiB free | 31.44 GiB (design:74), plus 512 MiB of graphs and CUDA context |
| 1.1 ms emit at 8 rows over stdout to Python | In-loop HTTP |
| Prompt path borrows cache slots, refills after | Same policy, but through the OS's one VRAM allocator |
| NVMe n-gram reads via `pread` on 16 threads | Polled NVMe rings |

Keep from Strata: exact multi-token verify windows, deduped grouped expert kernels, plan-as-data, PCIe share by a fitted joint model, adaptive tier, conversation cache.

### 4.8 Corrections to design's Strata paragraph (design:48, 73)

- "In its 128/128 run a window takes about 8.3 ms, of which 6.7 to 7.0 ms is GPU wait." **Those lines are the windows of the 2048-token cells** (slots decoding one at a time beside admissions, 1.88 rows, `$LOG:263-327`). The 128/128 C4 windows are 16.7 to 19 ms at 7.9 rows with 12.3 to 12.7 ms GPU wait (`:152,184,217`) [L].
- "A Step batches across Requests and computes an Expert shared by several Requests once. This is the largest opening." **Strata already does this**: "every routed expert two conversations share are read once per window" (`docs/BATCHING.md:5-6`), distinct experts per window (`expert_source.cpp:4604`) [S]. The real gaps at C4 are serialized admission and one proposal per slot [L, I]. The conclusion that concurrency is the largest opening stands; the reason changes.
- "All of this lives in one 6243-line `expert_source.cpp`." The logic is spread across at least `generate.cpp`, `verify.cpp` and `prefill.cpp` as well [S].
- "The next layer's router drives prefetch." `RouterLookahead` warms the **file tier** (`expert_source.hpp:486`, `$LOG` "routing-aware prefetch on (the next layer's router, file tier)"). With `--resident-experts`, this run read 0 blobs from the file [L]. Prediction-driven PCIe moves are listed as future work in the paper (section 7) [D].
- Tail skip is off under `--batch`, so this run's C4 rows were exact in routing (`docs/DETAILS.md:1976-1990`). It is on by default for solo CUDA serve with less than 90% cached, and it changes output. Comparisons at C1 should note that [D].

---

## 5. Other systems

**TensorRT-LLM 1.2.1** [S]: `PyExecutor` loops `_executor_loop` (`_torch/pyexecutor/py_executor.py:1380`), `_executor_loop_overlap` (`:1583`), `_executor_loop_pp` (`:989`). `scheduler.py`: `CapacityScheduler` (`:123`, `BindCapacityScheduler` wraps C++ policies, `GuaranteedNoEvictScheduler` `:167` reserves blocks to completion) and `MicroBatchScheduler` (`:221`), composed by `SimpleScheduler` (`:263`). **Two-level split: capacity decides who is active with KV reservation, micro-batch decides who runs now.** `_torch/autotuner.py:604` `AutoTuner` tunes cuBLAS and CuTe DSL kernels by shape. `_torch/compilation/` has pattern passes. The C++ batch manager is in a compiled binding and was not read [U]. Model files: 48 under `_torch/models`, `modeling_qwen.py` 366, `modeling_llama.py` 1481 lines [S].

**llama.cpp backend scheduler** [W via `ggml-org/ggml/src/ggml-backend.cpp`]: five passes (`:1495` assign to pre-allocated inputs, `:1532` expand, `:1612` upgrade to higher priority, `:1673` assign remaining, `:1705` split and find copies), `GGML_SCHED_MAX_COPIES 4` (`:1172`), `ggml_backend_sched_compute_splits` (`:2125`). **Static placement per graph, recomputed per graph, with no knowledge of routing.** mmap: `POSIX_MADV_RANDOM`, `WILLNEED`, lazy ranges (`llama.cpp src/llama-mmap.cpp:488-523`). FreeToken reports 62% and 89% miss rates for llama.cpp's routing-blind static split.

**FreeToken** [W https://www.alphaxiv.org/abs/2608.16157, abstract-level]: full pool in host memory, GPU slots shared across layers as an LRU; misses split by `q* ≈ m × B_P / B_H`, copied or CPU-computed concurrently; double-buffered prefill streaming the next layer. 16% vs KTransformers' 41% misses on Qwen3.6 on RTX 5090. Same algorithm class as Strata. No ablation of q*.

**Aegaeon** [W SOSP 2025]: GPU pooling with token-level model switching; component reuse, explicit memory management and KV synchronization cut auto-scaling overhead by 97%; 1.5x to 9x goodput. **Prism** [W arXiv 2505.04021]: `kvcached` balloon driver for weights and KV across models. Both relevant to Instance activation and the `batch` policy hook.

**ninfer** [W README]: native C++/CUDA per-model engine, RTX 5090 and Spark, CPU expert offload for Flash Next, CUDA Graph decode, up to eight active requests. **HyperQwen** [W README]: a patch series against pinned vLLM 0.32.0 plus a model preparation pipeline. **Splash** [W README]: Apple-silicon-specific Metal engine; DFlash 2 speculation, automatic memory planning. Strata's paper credits all three for ideas. I did not read their source [U].

**oom-inference**: GitHub search found no such project [U].

---

## 6. Synthesis

### 6.1 Side by side

| Concern | vLLM | SGLang | TRT-LLM | Strata | ModelOS design |
|---|---|---|---|---|---|
| Unit of scheduling | token count catching up | batch by ForwardMode | capacity then micro-batch | window of slots | Step of Requests |
| Graph form | captured FULL or PIECEWISE, padded | full/breakable, buckets | captured graphs | one captured graph per T and row layout, tables and flags as data | composed per round; captured as second path |
| Data-dependent routing | `FusedMoE` once per layer | paged experts waves or device decide | fused MoE | seq/flag per layer, plan tables | `Select` Op |
| Residency | KV only | per-layer K-slot LRU | KV | one tier, profile + adaptive swaps | residency table + policy |
| CPU compute of misses | no | no in paged experts | no | yes, overlapped | yes via Select |
| Speculative state | spec decode by token counts | `TARGET_VERIFY`, `DRAFT_EXTEND_V2` | spec decode | snapshot and commit replay | absent as abstraction |
| Policy interface | `scheduler_cls`, ARC/LRU for KV | enums | scheduler classes | flags and env | hooks + trace replay |
| Per-model cost | 350 to 950 lines | 800 to 1300 lines | 400 to 1500 lines | one engine per family | "one catalog entry" |
| Agent backbone | skills, microbench | skills, KernelSpec, KDA | autotuner | parity programs | `modelos perf`, one counter path planned |

### 6.2 Keep from the five-part design

- **Object groups declared by the Image as data.** Correct; fix the schema (F5).
- **Residency table readable by GPU programs.** Exactly what Strata and SGLang's device executor do.
- **`Move` as an Op overlapping compute, batched, published at its fence.** Paper findings 9 and 10 show that is where the overlap paid.
- **Policies as hooks over read-only counters, chosen per Instance, with recorded trace replay.** Strictly better than any baseline here. Keep them as table producers (F2).
- **Post/poll, owner core, Request/Job/Step, Image/Instance.**
- **Strata's algorithm as the parity target, tuning after.** This is the right order.

### 6.3 Flaws, each with the abstraction it would hurt

**F1. A Step is built each round by the owner and "what changes" is posted between Steps (design:23, 25). Routing changes inside a Step, 48 times per window.** The router output of layer l decides which expert work runs at layer l. So a Step needs internal, data-dependent rendezvous on a roughly 140 µs period (6.65 ms / 48). Composing or posting launches per layer from the owner is unaffordable, and design:20 notes the native Step is currently 23 times slower than captured programs. Strata's answer is the right one: **the program is static and all dynamism is in tables and flags read by the program.** Plan tables, residency, row maps. Design should say this.

**F2. `route` is listed as a between-Step hook.** Its decision happens per layer, per Step. The hook must output a table (per layer: PCIe share, thresholds), and the Join mechanism consumes it without any call. `PcieModel` is this: `pick(nmiss, ...)` is arithmetic over fitted coefficients.

**F3. `Select(group, keys)` is phrased as each key picking a variant.** The real operation is over the whole set of keys across rows, and it has at least three strategies:

- Probe, with grouped kernels: deduplicate, group by member, partition into VRAM / PCIe / CPU, gather at router index (`expert_source.cpp:4604+`, `native_expert_grouped`).
- **Scan**: for large fan-out, stream the whole layer in id order through a ring (`stream_all`, `prefill.cpp:2973`).
- No-op: all resident, no host rendezvous at all (`ar_on`, `verify.cpp:2291`).

This is a database join, with the optimizer choosing index-nested-loop or sort-merge by selectivity. As phrased, Select would produce a per-key loop, which loses by construction. In addition the split among misses is a joint choice across the set: the most-used misses get copied and admitted, others CPU, `fetch_admit`.

**F4. `Leases keep a member in place while an Op reads it.** Per-member leases are bookkeeping on the token path (3,800 entries per window). Strata and the paper use epochs: evict at once, admit only when the copy lands, swaps applied between windows, an adaptive gate (`AdaptGate`, `verify.hpp:47`, paper finding 10). Use fence-sequence epochs: a slot's previous content is reclaimed when the fence of the last Step that could read it has passed. A Program's table version is its epoch.

**F5. Group schema "stride".** Slot sizes differ by layer and format: "Size the cache in bytes, not slots", 13% decode gain at 1K (paper finding 8); `cache_slot_off`. **Format differs by variant too**: GPU hits, CPU rows and prefill all use different representations (repacks, dequant to FP16, `native` pack vs canonical). A group needs per-member offset, size and, per execution variant, a format. `Move` may transform.

**F6. Tiers carry independent bandwidth.** PCIe copies and CPU workers contend for the same DRAM; Strata's `PcieModel` `d` term and paper finding 9 ("DMA would only take bandwidth away") show that. FreeToken's q* assumes the same. Model tiers with a **shared-resource term** fitted online, and treat DRAM, PCIe and NVMe as resources that Ops declare they use.

**F7. "A model is one catalog entry" (design:68), tested by Qwen3.6 from a catalog entry alone.** Qwen3.6's layers differ from Flash-Next's; Strata needed a separate engine for it; ninfer has separate model engines; even vLLM needs 350 to 950 lines per architecture. engineering's own wording is more accurate: one catalog file per model of a known architecture, one directory per new architecture. **Resolve the conflict in favor of engineering, and make the architecture directory a declarative graph.**

**F8. "Kernels come from the compiler" (design:55, 68).** design:748-749 calls compilers the earlier route, reopenable. The repo tree has no file with "compiler" in its path outside docs, results and experiments [S, tree query 2026-11-08]. The five-part design hangs variant generation on something that is undecided. Strata needed tens of thousands of lines of kernels for this family, tuned for IQ3_S and Q2_0, with specific fused forms. **State plainly: variants are registered kernels** (Op id, format, shape class), produced by adaptation of production sources and by agents, and compiled from source by the build. A generator can arrive later as another backend of the same registry. This fits quote 61's "no kernel written from scratch" if read as compile the production sources and adapt them; **I flag the question whether agent-adapted kernels satisfy quote 61 for the coordinator to settle**.

**F9. The hardware list applies faults to experts.** A replayable fault on a routed miss stalls that row and forecloses CPU-in-place, which is what makes Strata's misses cheap. And hotness from GPU access counters adds little for experts, since router output already gives exact, free hotness per Request. Reserve faults for groups with no CPU variant (KV first touch, n-gram rows); reserve access counters for KV.

**F10. A wrong result depends on tier without a declared contract.** Strata's source: "That disagreement is why turning the cache on changed the generated tokens" (`expert_source.hpp:538`, 4.761e-04 relative on activation scales) and its log warning "it rounds differently from the CPU" (`$LOG`). SGLang claims bit-identical for paged experts with deterministic inference. The design's Select treats variants as interchangeable. Each variant needs a declared numeric contract (bit-exact or a tolerance) reported by the tools. Without it, agents chasing "wrong output" lose days to a difference that is expected. **The contract is reported, in line with quotes 142 and 157; it blocks nothing.**

**F11. "Whole bank resident" (design:71, 77) is ambiguous.** The bank is 47.27 GiB, so on 32 GB it means VRAM + RAM. The zero-doorbell path needs every expert in VRAM and is unavailable there. The Flash paragraph should say "resident across VRAM and RAM".

### 6.4 What is missing

- **M1. Speculative state.** No object for "written by this Step, kept only for a prefix". Needed for verify windows, MTP KV and GDN recurrence (commit replay), chunked prefill checkpoints, conversation park and restore. Proposal: a state group has **versions**; a Step writes a shadow; `Commit(n_keep)` is an Op generated from the group's declared rule (append, replay, snapshot). Strata's three rules (`verify.hpp:13-17`) are the catalog.
- **M2. Rows as data.** A window is `{(slot, T_slot)}` over rows, with a row map in memory. Strata cannot do this cheaply: it captures one graph per row layout and limits each slot to one proposal. This is an **OS-enabled** win, because the program is ours.
- **M3. Prefill batching across Requests and the prefill/decode interleave.** `batch` must return a chunk plan. Strata has one prompt at a time (`docs/BATCHING.md` Limits); decode shares between chunks by `STRATA_BATCH_DECODE_SHARE`. vLLM's unified "tokens catching up" view is the model to adopt.
- **M4. VRAM budget across groups.** Strata's expert cache gives up 0.91 GiB to slots (`$LOG`), 512 MiB to graphs, 0.43 GiB loaned to prefill, and `kvg_release` to elastic KV. Five parts handle each group's members; nothing arbitrates between groups. Add one VRAM budget with marginal-value inputs from each group's policy.
- **M5. Regions.** An Op sequence that may be lowered as composed launches, a captured program or a fused kernel. The two supported paths (design:20) and megakernels are the same concept. Every shape class is one Region program with named patch points. Captured and composed are producers of this one artifact; a kernel swap or fusion replaces one Region.
- **M6. A draft model in the Step.** The draft head (own KV, 512 experts in VRAM), and overlap of commit, draft and next window.
- **M7. Admission and the two-level split.** TRT's capacity (reserve to completion) plus micro-batch is a clean formulation of `batch`.
- **M8. Agent backbone**: see 6.5.

### 6.5 Proposed form

**Execution.** `Program(arch, shape class)`: a pushbuffer template plus patch points. Per Step the owner writes one small descriptor: row map, table pointers, table version. GPU programs read tables and run grouped kernels with indirect grids; rendezvous are semaphores; the common all-hit layer runs without host participation, decided on the device (SGLang's `DeviceExecutor` and Strata's `doorbell_publish_res`).

**Join.** `Join(group, keys, strategy, table)`:

- `probe`: dedupe, group; hits in place; PCIe; CPU worker rows; merge at router index.
- `scan`: ring-stream members in id order behind compute.
- `resident`: no rendezvous.

A policy chooses strategy by selectivity between Steps, and writes the split table; the mechanism runs at rendezvous time.

**State.** Versioned groups with declared commit rule. Rows as data, any `(slot, T)` mix. `Commit` is an Op.

**Per-model code.** `models/catalog/<model>.toml` for a checkpoint, and `models/<arch>/graph` as a **declarative Step graph** over a kernel vocabulary: layers, Join points, state groups and commit rules. Target 100 to 300 lines per architecture. New layer types or formats add kernels, registered as data. Everything else stays model-free.

**Agent backbone.** All report-only (quotes 142, 157; `no-extra-gates`, `no-self-added-rules`):

1. **Op registry**: `{op id, format, shape class, backend, provenance, numeric contract}`, file-per-backend, the SGLang form.
2. **Frozen rows**: each real run can emit input tensors per Op (in the data root, outside source, per engineering rule 8). `modelos perf --op <id>` runs candidate and baseline in the same process on same rows, on stock Linux with CUPTI and NCU where kernels are developed (design:108), in seconds.
3. **Step replay**: the owner's event log (arrival and completion words) replays through the CPU-only boot with a null GPU that returns recorded times, so a scheduler, batching or placement change is evaluated without a GPU. This generalizes design:56's Select trace replay. A cost table from level 2 predicts what a kernel win would yield at Step level, before any agent spends tokens. **This addresses the single strongest negative finding in the literature.**
4. **One table** from `modelos perf --compare` (as engineering specifies), full distribution over shapes, paired same-round, per-shape regressions shown.
5. **Ledger**: every attempted candidate with the outcome, including failures, in the repo.
6. **Budget awareness**: 1.45M to 4.99M tokens per kernel (KernelGenBench); `waiting-costs-tokens` already applies.

### 6.6 The three decisions that matter most

1. **Static Program + data tables as the canonical GPU form, with routing expressed as a bulk Join with strategies, decided on the device in the common case.** Rationale: Flash's window has 48 data-dependent rendezvous. The window's GPU time is bytes plus dispatch: about 2.45 ms dense read plus about 2.3 ms excess fixed, plus up to 0.57 + 0.43 per row. Dynamic composition per Step cannot win that; the 23x native gap is the warning. Cutting nodes per layer from about 40 toward single digits, and replacing spin kernels with semaphores, is the concrete target. If this decision goes wrong, no memory policy recovers it.
2. **Rows as data with versioned speculative state.** Rationale: Strata's C4 throughput is capped by one-at-a-time admission and one proposal per slot; both are consequences of its captured-graph design. Estimate [I]: batched admission takes 0.74 s to about 0.25 s; 4 slots × T = 4 at Strata's own measured cost gives 16 rows at about 20.8 ms, about 13.2 accepted tokens using the acceptance rates at `mtp.hpp:4`, about 630 tok/s decode; a round of about 1.05 s, about 480 tok/s against 255. That is about 1.9x **before any kernel improvement**, counting GPU wait only; with Strata's own commit and emit cost (2.4 ms per window) decode is about 570 tok/s and the round about 1.15 s, 1.7x. Acceptance from `mtp.hpp:4` is conservative for this benchmark. It is also the part Linux cannot copy cheaply: capturing a graph per row layout is what the CUDA Graph model forces.
3. **Agent backbone: Op registry, frozen rows, Step replay with null GPU, one table.** Rationale: agents write nearly all the code. The evidence is that agents are good at isolated kernels with frozen inputs and poor at choosing what matters. ModelOS's deterministic owner loop makes Step replay possible at a fidelity no other system can match, and it turns many GPU hours into CPU minutes.

### 6.7 Order, consistent with design:79

Fix Flash output; measure the split of the prefill chunk's fixed cost, since prefill is 41% of the 128/128 single-stream request; move to Program + tables with Flash and Qwen as users; first one-rendezvous-per-layer path with semaphores on the all-hit case; rows as data with commit; batched prefill; Join strategies including scan; then policies at parity, then the items in design:71-75.

### 6.8 Could not verify

- Paged Experts performance numbers: I read the design doc through "Choosing K" only in part.
- vLLM absence of expert paging: inferred from file layout.
- vLLM and SGLang runtime hot-spot figures other than those in `design`.
- Dispatch cost on Flash (the 1.326 µs is from Qwen3-0.6B B16); node count of this run's graph.
- Strata's solo window time at the T used in the C1 run; the log prints per-request timing only.
- Primary PDFs for Astra (certificate error on the Stanford link; arXiv abstract used) and 2608.14560 (PDF stream unreadable).
- TRT-LLM's C++ batch manager; ninfer, HyperQwen, Splash internals; oom-inference.
- The estimates in 4.6 and 6.6 are arithmetic on one run's logs and need a measurement.
