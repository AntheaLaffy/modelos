# Design status: what the code does against `docs/design.md`

Kept by the coordinator, who does the work alone (operator quotes 370, 371, 375). Each part names the design sentence, where the code is, and the gap. Every measurement is stopped until this file shows no gap in parts 1 to 8 (quote 370: "做好之前不要测量").

## 1. Image, Instance and activation

- **Design:** "An **Image** is what a model starts from ... An **Instance** is a running model." "Activating a model is itself a Step of disk and DMA Ops."
- **Code:** `os/image/activation/owner/mod.rs` runs the stages Body, Upload, Code, Resources and Acceptance for both Image kinds, every stage each owner pass in dependency order since `f0babd42` (before, one of 14 stages a pass): a Graph Image shares the Body Steps, `Code::new_graph`, Resources, Acceptance and the expert cache's `Upload::new_cache`. It adds one stage, `graph_residency` (`owner/graph.rs`), which places its groups in VRAM through one budget function, `place_vram` (`db2f0bbb`), and maps every part at its alias. `lifecycle.rs` branches on `is_native()` in 8 places for park, restore and pressure.
- **Gap:** (a) done in `8525e15a`: the activation's Upload copies every bank it placed in VRAM after the cache's chunks, and the model writes its first round's tables before that through the hook `initial_content` (Flash: `walk::mark_misses`); the moved ordering is checked by the one run at the end. (b) Park and restore differ by Image kind (part 5).

## 2. Requests, Steps and admission

- **Design:** "Requests are tokens catching up ... Admission has two levels: capacity ... and rows." "A Step is a small descriptor: row map, table pointers, table version. Rows are data."
- **Code:** `os/engine/objects.rs` (Instance queue, `budget`, `gather`), `os/engine/step.rs`; Flash's round building in `models/src/flash/runtime.rs` (`prepare_template`, `normalize`, `retire`).
- **Gap:** the engine-side channel `prompt_batch` is gone (`644bd73c`): the `batch` policy plans the Step from the Image's bound. Flash still narrows the Step by its own rules (`prompt_rows`, `normalize`, `lone`, slot windows). Step 4 of the work.

## 3. Programs and their two producers

- **Design:** "A Program is a pushbuffer template with named patch points ... Two producers make the same artifact: capture from a production engine, and composition from registered kernels ... This unifies the two GPU paths (quote 137)."
- **Code:** capture: `models/src/flash/program.rs` `compile_template`, the parts packs under `kernels/capture/`; composition: `compile_route` (`program.rs`), called from `tests/flash_program.rs` only. Flash chooses window or prefill templates by the compile-time `PREFILL_PROMPTS` (`runtime.rs:83`).
- **Gap:** composition is unwired at run time; the template choice is a build constant. Steps 4 and 10 of the work: the owner chooses the template per Step's shape, and composition becomes Flash's second producer (code recovered from Git where it was deleted, quote 346).

## 4. Join

- **Design:** "`Join(group, keys, strategy, table)` ... Strategies: `resident`, `probe`, `scan`. A policy picks the strategy by selectivity and writes the split table; the mechanism only reads it."
- **Code:** Flash's expert walk (`models/src/flash/walk.rs`): VRAM cache, RAM tier, disk fill and CPU workers. The `probe` share over PCIe is `Placement::pcie_share`, which the policy writes and the walk reads each round (`fb514586`); the RAM tier's eviction order is `Placement::lru`.
- **Gap:** the strategy per group (`resident`, `probe`, `scan`) is still the walk's own code rather than a Join the Image declares, and every policy writes share 0.

## 5. Versioned state and Commit

- **Design:** "A Step writes shadow state and `Commit(n_keep)` is an Op ... Verify windows, draft KV, recurrent state, prompt checkpoints and parking all use it."
- **Code:** `os/memory/state/commit.rs` (versioned `Commit`, `Version::checkpoint`) is used by `state/mod.rs` and `state/kv.rs`; Flash's verify windows commit through captured commit ports; a prompt checkpoint (`os/memory/prefix/snapshot.rs`) saves a `Version::checkpoint` of a frozen producer; parking (`os/image/activation/resources/retained.rs`) moves a drained Instance's state with the shared `CopyPlan`, one batched copy Step each way. (Corrected 11-21 evening: this file said parking and checkpoints bypass `Commit`; reading the code shows both use the versioned state and the shared copy plan.)
- **Gap:** a prompt checkpoint copies live state straight to RAM on the model's compute channel and holds the producer frozen until the copy lands, so it holds the next Step (27B B16: about 131 ms, part 11). The design's form is `Commit` into a VRAM shadow, then the shadows' `Move` to RAM on a copy engine of its own; the prefix store also takes one transfer at a time (`Store::pending`).

## 6. Memory: groups, tiers, Move, one VRAM budget

- **Design:** "Object groups are declared by the Image as data ... Tiers are VRAM, pinned RAM and disk ... `Move` is a batched Op ... One VRAM budget arbitrates between groups."
- **Code:** `os/memory/tier.rs` and `tier/` (the RAM tier Flash's walk uses, and the prefix tier, with measurement counters written into it), the expert cache loading in `os/image/activation/upload.rs` and `body.rs`, prefix medium rotation split between `os/engine/image_activation/prefix.rs` and `os/image/activation/owner/prefix.rs`. Disk reads take one path: `os/disk/reader.rs` ports, `extents.rs`, then a `SourceDisk` (`os/disk/weights.rs`), each read an `Op::Move` Step on its lanes; the prefix tier's `ObjectMove` posts on the same `DiskDevice`. Since `37504a8e` the Image's own disk (header, directory, native body, graph metadata) and the weight disk are one `SourceDisk` type built by one constructor, and the body polls and posts both through one lane loop; before it, the activation built its own `DiskDevice` and the body kept a second poll/post branch for it.
- **Gap:** tier logic in three places (the tiers, the activation's expert cache, the prefix rotation split in two). Step 5.

## 7. Policies produce tables

- **Design:** "Hooks `fill`, `observe`, `plan`, `route`, `batch` run between Steps and write tables the mechanisms read ... Each Instance names its policies."
- **Code:** `os/engine/policy.rs`. A `Policy` is an ordering (`round-robin`, `deadline`, `lru`) plus the `Placement` table it writes (`Policy::placement`); the control port reports the policy and that table, and scenes post only the policy name. Removed as side channels: `prompt_batch` and `ROTATE_PROMPTS_WITH_ONE_REQUEST` (`644bd73c`), `set_eviction` and `GPU_SHARE` (`fb514586`), the ten knobs no mechanism read and `Policy::Strata`, which ran as round robin (this commit; the 20 Flash scenes now name `round-robin`).
- **Gap:** Flash's round shape (part 2) is the last decision made beside the tables. Step 4.

## 8. Owner, devices and the hardware mechanisms (story section 3.4: "这些都要支持")

| Mechanism | Code | Gap |
|---|---|---|
| Device semaphores | Flash window rendezvous, prefill packet waits | none |
| UMWAIT/MWAIT | `os/platform/wait.rs` | none |
| Direct GPFIFO doorbell | `os/gpu/channel.rs` | none |
| Physical memory owned by the OS | bank mapping | none |
| Polled NVMe queues | `os/disk/` (one path, part 6) | none |
| Runlist priority, preemption | `os/gpu/runlist.rs` | priority read, preemption unused |
| Large GPU pages | 2 MiB leaves | none in code |
| Several copy engines | `os/gpu/dma.rs`, `os/gpu/runlist.rs` | every copy (activation Upload, prompt checkpoints, park) runs on the owner's compute channel; the owner loop computes `Pass::free_copy` each pass and nothing reads it, so no `Move` runs beside compute on a copy engine of its own (part 5). The inherited `COPY4`/`COPY5` channels have never carried a ModelOS copy (only a host test takes one), so whether they see the owner's private Space is unverified: the verification run below probes it before any `Move` moves there |
| BAR, NVMe peer-to-peer | `page_tables/bar.rs`, `disk/peer.rs` | P2P unavailable under KVM |
| GPU replayable faults | deleted in `f90d61d1` | absent: step 9 restores and wires |
| GPU access counters | deleted in `f90d61d1` | absent: step 9 |

## 9. Kernels

- **Design:** "no kernel, stand-in or fusion is written by us (quotes 204, 205)."
- **Code:** Flash runs Strata's captured kernels; Qwen3 runs SGLang 0.5.23's; Qwen3.8-27B NVFP4 runs the captured production kernels and vLLM's MTP kernels. No kernel of ours.
- **Gap:** none.

## 10. Code size and order (quote 371: "除了 kernel 以外的推理引擎很复杂吗??? 你是不是代码太混乱, 需要整理?")

`os/` 64.4k lines of Rust, `models/` 25.4k (11-21, about 17 UTC), after removing 64 items no build or test names (`707a9657`, `063d8ee3`: the C-era per-Instance facade in `engine/owner`, helpers in disk, gpu, image, memory, net and pci, and Flash's inherent `round_rows`) and folding six copies of the map/finish code into `Allocation::map_step` (`f0babd42`, `b2f058bb`). Kept on purpose: the `extern "C"` text exports, and eleven `compile_*` functions in `models/src/flash/{expert,mmq,prelude,qsa}.rs` that nothing calls, not even `compile_route`; they are composition pieces (quote 137, both GPU paths), so step 10's composition work decides them. The work, in order: (1) one activation path; (2) small duplicates (done: one `puts`, one guest clock `cb458af5`, one map step `f0babd42`, unused code `707a9657` `063d8ee3`); (3) policy channels into tables (done: `644bd73c`, `fb514586`, the knob removal); (4) the owner chooses window or prefill per Step; (5) one tier with `Move` and `Commit`; (6) one disk read path (done `37504a8e`: one `SourceDisk` for every model-source read, one poll/post loop in the body, and `post_lanes` no longer panics on a disk with fewer than four queues); (7) diagnostics into `experiments/` or deleted; (8) dependency direction (`os/image` reaching into `os/engine`); (9) page faults and access counters; (10) `engine/training.rs` and `models/src/flash/cpu_layer.rs` wired or deleted. Read on 11-21: `training.rs` is the design's training Job mechanism (adapters, Adam moments, Step-lived gradients), tested by `tests/core/training_job.rs` and not wired into the owner, since no training workload runs; `cpu_layer.rs` is a second CPU-expert path beside the walk's direct `engine::cpu` calls, used only by the CPU-kernel check `tests/flash_cpu_layer.py`. The pieces that move a runtime ordering (part 1 (a), step 4's prefill choice, which needs the prefill round to fence) are done last, before the one boot that checks the whole.

## 11. Key scenes against their hardware ceilings (quote 376: "要确保几个要顶着硬件上限来做")

The design's rule is "Budget first" (design.md, quote 182): each scene's budget comes from its strongest baseline and its hardware floor. The machine: RTX 5090, read peak 1,704.9 GB/s measured; PCIe Gen5 x16, about 63 GB/s a direction; DDR5-6000 dual channel, 96 GB/s; Crucial T710, rated 14.5 GB/s, 9.3 GB/s measured on the host, 8.9 GB/s in the guest (`docs/todo.md`). Every figure below is a recorded one; nothing is measured again until parts 1 to 8 show no gap (quote 370).

| Scene | Ceiling (floor per unit) | Best baseline | ModelOS, last record |
|---|---|---|---|
| 27B NVFP4 decode, B1 | 21 GB of weights a step: 12.3 ms a token, less with MTP drafts accepted | SGLang 12.74 ms; vLLM with MTP 7.44 ms a token (122.3 tok/s) | 14.56 ms a token (66.8 tok/s) |
| 27B NVFP4, B16 | the same 21 GB a step for 16 rows: about 1,280 tok/s before KV reads; a 16 x 128-token prefill is about 0.11 PFLOP | SGLang: first token 152.2 ms, 16.38 ms a token | first token 577.8 ms, 21.84 ms a token, 611 tok/s |
| Flash decode, one client | per window, 2.45 ms of dense reads plus at most 0.57 ms of Expert reads a row when every routed Expert is in VRAM (design.md); a miss of about 2 MB costs 38 us on the CPU workers (53 GB/s), 105 us read by the GPU over PCIe (19 GB/s), 215 us from the disk | Strata: 13.2 ms a 6-token window, prompt 184 to 209 ms | frozen until the design matches |
| Activation, 0.6B from RAM | about 19 ms of PCIe | | 0.593 s |
| Activation, 8B from disk | about 1.1 s at the rated 14.5 GB/s, 1.8 s at the measured 9.3 | | 3.4 s, of which the disk read is 1.86 s |

What in the design reaches each ceiling, and what keeps the code off it by construction:

- **27B:** the captured production kernels, batched Steps and vLLM's MTP kernels are in place. The record of `bench-qwen38-27b-nvfp4-modelos-prefix-large-r1` (after the map fix): B1 first token 63 ms for 128 prompt tokens and 190 ms for 2,048; B16 577.8 ms for 16 x 128 = 2,048. Its prefill runs as three Steps (1,024, 1,020 and 67 rows) because the model takes its prompt checkpoint at the 64-token block boundary, and after the first Step 16 checkpoints of about 156 MB, mostly recurrent state, are copied one after another (map 1.2 ms, copy 6.8 ms at about 23 GB/s, unmap 0.2 ms: about 131 ms), holding the second prefill Step. `19ae4fd5` (a Step answers at its compute fence) shortens only a Step that answers, so this scene's first token is unchanged by it (corrected 11-21 evening). Off the ceiling: (a) a checkpoint is a copy from live state to RAM that holds the next Step; the design's form is `Commit` into a VRAM shadow (156 MB at device bandwidth, about 0.1 ms) and then one batched `Move` of the shadows to RAM beside the next Step (part 5); (b) the MTP draft step, which leaves B1 at 14.56 ms a token against vLLM's 7.44. Read on 11-21: the kernels support a verify window (the GDN recurrence takes an accepted count per sequence, `qwen3_5/gdn.rs`) and the state holds the MTP fields (`TargetHidden`, `DraftHidden`, `Proposal`, `qwen3_5/state.rs`), but no round drafts, verifies 1 + k rows, keeps the matching prefix with `Commit(n_keep)` and answers it. Codex's unfinished draft recipe (`compile_draft`, saved as `ws/codex/wip-2026-11-21T1551.diff`, 246 lines) compiles the draft head only and is called by nothing, so it stays out of the tree until the round that uses it is written; whether drafts are accepted is a fact of the verification run; (c) about 2 ms a step above the weight read, which the record splits: a B1 decode Step is 13.41 ms of GPU time for 998 captured kernels (`ROLE_NATIVE_ROUND fenced ... gpu_ns`, 92% of the 12.3 ms read floor), and about 1 ms is the host's turn between a fence and the next post, which only a device-side chain of decode Steps (the design's semaphores at rendezvous) removes.
- **Flash:** in place: the resident Expert bank under one VRAM budget (`place_vram`), the captured windows with the MTP draft, several Requests sharing the slot window, and since 1a the activation's own DMA copies of the VRAM-tier banks. Off the ceiling: (a) prompts run in window rounds of 8 rows because the 512-row prefill Program does not fence yet (step 4); (b) the `probe` Join has nothing to read: nothing maps the RAM tier's pool for the GPU: its chunks were GPU-mapped only when the cache's chunks gave their RAM copies (`Filler::give`), the cache now streams through one reused staging buffer (`ROLE_GRAPH_RAM_TIER given=0` in every run since `bench-flash-cache-standard-r2`), and the obsolete give path is removed, so `Placement::pcie_share` reads no chunk until the activation maps the pool; (c) device-decided hits (G4) need the window recaptured with the device plan; (d) the miss path runs far below the disk: `ROLE_GRAPH_FILL_TIMING` in `bench-flash-cache-standard-r5` gives a first fill of 4 blobs, 8.7 MB, in 7.39 ms of wall time (1.2 GB/s against the drive's 9 GB/s), of which 4.36 ms is the owner core copying from the lanes' bounce buffers into the tier's slots (2 GB/s), and a replacement fill of 11.6 MB in 5.33 ms. Each read lands in a lane's bounce because a sector transfer writes on both sides of its payload; the copy then runs on the owner core one part at a time. Which of the two limits it is (the copy's cache behaviour, or the lanes' queue depth) needs the one run's records, so nothing is changed here on a guess.
- **Activation:** the disk read runs at 96% of the host's bandwidth and the 0.6B's 1.2 GB upload at about 45 GB/s, near PCIe. The 0.6B's 600.9 ms from RAM was Code 343.7 ms and Resources 209 ms (`bench-activation-modelos-qwen-head-r1`): the owner ran one of 14 stages a pass and each stage took one mapping action a call, so each of Code's 32 maps waited two full rotations (Flash's residency maps 463 parts the same way). Since `f0babd42` every stage runs each pass and a fenced map posts the next in the same call. Off the ceiling still: the stages run one after another, and Code relocates 114 MB of modules on the CPU before its one upload Step.

## 12. What the one verification run checks (after parts 1 to 8)

Quote 370 holds every boot until the design matches; these are the facts no host test can give, in the order the run takes them.

1. **Flash function:** the scene of `4ca8f338` (`inputs-flash-prefill.json`, one and four clients) for text, checking `06b9f0b4` (one live Request on slot 0, several on the slot window) and `8525e15a` (the activation copies the VRAM-tier banks; the walk's table written before them).
2. **Activation:** the 0.6B unload/load scene and Flash's activation, for the stage times after `f0babd42` (every stage each pass, one call a map) against 600.9 ms and its 343.7 ms Code.
3. **27B:** B1 and B16 at 128/128, for `19ae4fd5` (a Step answers at its compute fence) and the checkpoint split of part 11.
4. **Probes the design steps need:** one copy on `COPY4` over a mapping in the owner's Space (does the copy engine see it); the Flash fill's copy and lane depth separately (part 11 (d)); G2's prefill round fence, which step 4 (the prefill per Step's shape) waits on.

The commands, checked with `--dry` on 11-21 at 17:27 UTC (no boot): `./modelos bench run flash-sharegpt-1client`, `flash-sharegpt-4clients`, `flash-prefill-1client` (1), `activation-modelos-qwen` (2), `qwen38-27b-nvfp4-modelos` (3), and for the two-model scenes `flash-qwen-strata`, `flash-qwen-lru`, `flash-qwen-strata-spin`, `flash-qwen-policy48`, `smoke-fixed-share-128`; every scene edited today passes. The 27B scene's dry run stops on the carrier: the canonical Image in `/workspaces/core/mtp-build` is the 0.6B's, so (3) rebuilds it from the 27B inputs first. What each reads: (1) the streams' text against `…1795132715328585839`, and `ROLE_GRAPH_CACHE_UPLOAD fenced ... banks=`; (2) `ROLE_IMAGE activation_stage` per stage; (3) the closed-loop first token and time a token, and `ROLE_PREFIX_TRANSFER`; (4) `ROLE_GRAPH_FILL_TIMING`. A GPU MMU fault is invisible today: the harness watches the guest log for CPU faults (`eval/process.py` `GuestFaultWatch`), the GPU is passed through so the host sees none, and the owner reads no GPU fault state since `f90d61d1` removed the replayable fault ring. G2's prefill round, which omp's notes suspect faults on its constant bank (`ws/flash/cont.md` 06:34Z), would show only `flight=1`. Restoring that ring (`os/gpu/fault.rs`, `fault_buffer.rs` from `f90d61d1^`) needs a `Registers` implementation over the owner's MMU, which is the design's "GPU replayable faults" row (part 8); it is done with the run, since a wrong MMU register write affects every run. The `COPY4` probe is `POST /modelos/control/probe/copy` on a booted guest (`6d986d07`): one copy on the first copy channel over a 16 KiB mapping in the owner's Space, answered by the line `ROLE_COPY_PROBE fenced same=1` (or `same=0`, `failed code=`, `refused code=`).


## 13. The 27B MTP round, planned against the code (quote 376: 27B B1 at 14.56 ms a token against vLLM's 7.44)

Design: "A Step writes shadow state and `Commit(n_keep)` is an Op ... Verify windows, draft KV ... use it." Already in the tree (Codex, `eb92243a`, `2fde7985`, `f84633bf`, `18dc8dfb`): the MTP weights bound from the Image, the state layout's MTP columns, history and hidden rows (`qwen3_5/state.rs`), the checkpoint format with MTP fields, and the GDN verification command builder `MtpVerification` (`qwen3_5/gdn.rs`). The round, in four parts:

1. **Draft recipe** (`qwen3_5/compile.rs` `compile_draft`, `mtp.rs` `Draft`, from Codex's saved diff): the MTP block and the shared head over a target hidden row, k proposals into the state's `Proposal` rows.
2. **Verify wave** (`qwen3_5/forward.rs`, `metadata.rs`): a decode wave of 1 + k rows a Request, whose GDN layers run `MtpVerification` and whose attention takes k + 1 queries a Request through the existing query tables, sampling every row.
3. **Accept and Commit** (`qwen3/execution/mod.rs` retire): after the fence the runtime compares each row's sample with the proposal before it, keeps the matching prefix plus one, publishes it with `Commit(n_keep)` (the GDN canonical column and the KV Version), and answers the engine's next Steps for that Request from the kept tokens without GPU work, as Flash's held rounds do.
4. **Round choice** (`qwen3_5/rounds.rs` `prepare`): a Request with proposals takes a verify wave, one without takes a decode wave, and every verify is followed by a draft.

Each part is host-tested where its logic is CPU logic (the acceptance, the round choice); whether drafts are accepted, and the time a token, are facts of the verification run (part 12).

Status (11-21, about 17 UTC): part 1 is in (`dec0de7b`). Part 2 is where the work is: the verify metadata stages, a Request, k + 1 positions and KV store rows, the attention planner's query and KV tables for k + 1 queries, and for GDN the `state_indices` (requests x columns), `cu_seqlens`, accepted counts and the SG convolution histories `MtpVerification` takes (`qwen3_5/metadata.rs` writes only the one-row decode and the prompt forms today). Each kernel's argument convention has to match the captured one, which only a run shows, so parts 2 to 4 are written against the verification run rather than ahead of it.

The first convention part 2 needs, read on 11-21 at 17:50 UTC: the state layout names a canonical slot per lease and a recurrent slot per temporal column (`Layout::canonical_slot`, `recurrent_slot`), and `MtpVerification` takes an accepted count per Request (`1..=columns`). Two readings fit its notes: the previous window's accepted count, so the recurrence starts from that column (vLLM's `num_accepted_tokens`), or always 1, because the runtime promotes the accepted column into column 0 before the next window ("accepted cached suffixes are promoted before their own Commit"). A wrong choice only lowers the acceptance rate, which no host test sees, so the verification run checks it first with one Request and a fixed prompt.

## 14. The RAM tier's pool for the GPU, planned (the `probe` Join, part 4)

The pool is the RAM Flash's tier allocates when the model adopts the weights (`RamTier::adopt`, then `grow` between rounds), in chunks of `POOL_CHUNK` slots; the walk's `probe` share reads a chunk only where `Fills::gpu_chunks` holds its GPU address, and nothing sets one today. The plan: (1) a model hook names each pool chunk's Object and takes its GPU address; (2) after the cache upload hands the weights over, the activation maps each chunk in the owner's Space with `Allocation::map_step` and gives the model the address; (3) a chunk `grow` adds later stays unmapped and the walk skips it; (4) the order that makes it safe: before the model releases its reader on park or pressure (`Filler::release_reader` retires the pool), the owner unmaps every pool chunk, because Memory refuses to free a mapped Object and park would fail. Step (4) changes the graph park and pressure order that numbers 1 and 7 use, and the share it enables measured slower than the CPU workers (part 11), so it is done with the verification run rather than ahead of it.
