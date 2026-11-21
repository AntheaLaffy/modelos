# Design status: what the code does against `docs/design.md`

Kept by the coordinator, who does the work alone (operator quotes 370, 371, 375). Each part names the design sentence, where the code is, and the gap. Every measurement is stopped until this file shows no gap in parts 1 to 8 (quote 370: "做好之前不要测量").

## 1. Image, Instance and activation

- **Design:** "An **Image** is what a model starts from ... An **Instance** is a running model." "Activating a model is itself a Step of disk and DMA Ops."
- **Code:** `os/image/activation/owner/mod.rs` runs the stages Body, Upload, Code, Resources and Acceptance for both Image kinds: a Graph Image shares the Body Steps, `Code::new_graph`, Resources, Acceptance and the expert cache's `Upload::new_cache`. It adds one stage, `graph_residency` (`owner/graph.rs`), which places its groups in VRAM through one budget function, `place_vram` (`db2f0bbb`), and maps every part at its alias. Flash then copies its VRAM-tier banks up in its own first round (`round_copies` in `models/src/flash/runtime.rs`), because its walk rewrites the residency table's RAM copy at bind (`Walk::bind`). `lifecycle.rs` branches on `is_native()` in 8 places for park, restore and pressure.
- **Gap:** (a) the bank copies belong to activation's Upload, with the walk's table rewrite moved before it as a model hook; this moves a runtime ordering, so it is checked by the one boot at the end. (b) Park and restore differ by Image kind (part 5).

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
- **Code:** `os/memory/state/commit.rs` is used by `state/mod.rs` and `state/kv.rs`; parking runs its own phases in `os/image/activation/resources/retained.rs` (275 lines); Flash's verify windows commit through captured commit ports.
- **Gap:** parking and prompt checkpoints bypass `Commit`. Step 5.

## 6. Memory: groups, tiers, Move, one VRAM budget

- **Design:** "Object groups are declared by the Image as data ... Tiers are VRAM, pinned RAM and disk ... `Move` is a batched Op ... One VRAM budget arbitrates between groups."
- **Code:** `os/memory/tier.rs` and `tier/` (the RAM tier Flash's walk uses, and the prefix tier, with measurement counters written into it), the expert cache loading in `os/image/activation/upload.rs` and `body.rs`, prefix medium rotation split between `os/engine/image_activation/prefix.rs` and `os/image/activation/owner/prefix.rs`. Disk reads take one path: `os/disk/reader.rs` ports, `extents.rs`, then `weights.rs` lanes, each read an `Op::Move` Step on a `DiskDevice`; the prefix tier's `ObjectMove` posts on the same `DiskDevice`. (Corrected 11-21: this file said "two disk read paths"; reading the code shows one path with two clients.)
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
| Several copy engines | `os/gpu/dma.rs` | used by Moves, no policy choice |
| BAR, NVMe peer-to-peer | `page_tables/bar.rs`, `disk/peer.rs` | P2P unavailable under KVM |
| GPU replayable faults | deleted in `f90d61d1` | absent: step 9 restores and wires |
| GPU access counters | deleted in `f90d61d1` | absent: step 9 |

## 9. Kernels

- **Design:** "no kernel, stand-in or fusion is written by us (quotes 204, 205)."
- **Code:** Flash runs Strata's captured kernels; Qwen3 runs SGLang 0.5.23's; Qwen3.8-27B NVFP4 runs the captured production kernels and vLLM's MTP kernels. No kernel of ours.
- **Gap:** none.

## 10. Code size and order (quote 371: "除了 kernel 以外的推理引擎很复杂吗??? 你是不是代码太混乱, 需要整理?")

`os/` 64.8k lines of Rust, `models/` 25.5k (11-21 evening). The work, in order: (1) one activation path; (2) small duplicates (done in part: one `puts`, one guest clock, `cb458af5`); (3) policy channels into tables (done: `644bd73c`, `fb514586`, the knob removal); (4) the owner chooses window or prefill per Step; (5) one tier with `Move` and `Commit`; (6) one disk read path (verified already one, no work); (7) diagnostics into `experiments/` or deleted; (8) dependency direction (`os/image` reaching into `os/engine`); (9) page faults and access counters; (10) `engine/training.rs` and `models/src/flash/cpu_layer.rs` wired or deleted. Read on 11-21: `training.rs` is the design's training Job mechanism (adapters, Adam moments, Step-lived gradients), tested by `tests/core/training_job.rs` and not wired into the owner, since no training workload runs; `cpu_layer.rs` is a second CPU-expert path beside the walk's direct `engine::cpu` calls, used only by the CPU-kernel check `tests/flash_cpu_layer.py`. The pieces that move a runtime ordering (part 1 (a), step 4's prefill choice, which needs the prefill round to fence) are done last, before the one boot that checks the whole.
