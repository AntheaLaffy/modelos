# ModelOS todo

The coordinator acts as the lanes' advisor. It sets each lane's goal and ordered todo here, and it is the only one who edits this file. The operator's words (quote 244): "尽可能不需要向你申请和协调, 你要给他们准备好 todo … 你作为 advisor, 去 steer 和管理他们, 给他们设置目标和 todo … 多个的话让他们自己想办法协商".

- Lanes work down their list without asking the coordinator.
- When a lane finishes an item, it takes the next one and says so in its `cont.md`.
- The rules are only the operator's own: `AGENTS.md`, `docs/user-instruction.md`, and the shared Workspace rules. The shared rules sit in `/workspaces/.agent-state/codex/AGENTS.md`, which links to `workspace-rules.md`.
- Among the shared rules, "Batch, then confirm once" (quote 243) means:
  - finish every piece, checking each one only on what it touches;
  - run the full measurement once at the end;
  - dry-run every job before you submit it.

## Who owns which code (09:55 UTC on 11-14, quotes 270 and 271)
The operator: "不要互相等等", and "明确记录, 以后建议每个 lane 负责一部分代码. 所有 research 都生效". Each lane owns one part of the code, so its piece seldom needs another lane's part and no lane waits for another.

| Lane | Owns |
|---|---|
| `codex` (A, D) | `serve/image/`; `serve/core/src/image.rs` and `serve/core/src/image/`; `serve/platform/image.c` until its algorithm is in Rust; `serve/engine/`; `serve/gpu-native/` except the files listed for `dma` and `kv`; `bootstrap/`; the build (`serve/build.py`, `kernel/role/build-runtime.sh`) |
| `dma` (B) | `serve/hw/`; `serve/core/src/step.rs`, `step_tests.rs` and `worker.rs`; the Flash owner loop while it moves to Rust: `serve/core/engine.c`, `serve/offload/model.c` and `model.h`, and the window, prefill and graph files in `serve/offload/`; `serve/gpu-native/src/dma.rs`, `copy.rs`, `channel.rs` and `launch.rs` |
| `kv` (C) | `serve/memory/`; `serve/cache/` (the prefix cache); `serve/core/src/memory.rs`, `objects.rs`, `disk.rs` and `disk_extents.rs`; `serve/gpu-native/src/checkpoint.rs`, `checkpoint_copy.rs` and `commit.rs`; the checkpoint and state files in `serve/offload/` (`checkpoint-*`, `state-*`, `prepare.py`); `tools/offload`; `serve/platform/restore.c` |
| `flash` (E) | `serve/replay/`; `serve/core/src/policy.rs`; `serve/eval/`; `bench/`; the test framework (`tests/test_framework.py`, `tests/owner.py`); the READMEs; `docs/` except the coordinator's files (`docs/design.md`, `docs/osdi/story.md`, `docs/todo.md`, `docs/user-instruction.md`); removing superseded trees |

A file not in the table belongs to the lane whose piece it serves. The lane that takes one says so in COORDINATION.md.

Why this split, from the last two hours of commits:
- `serve/offload/model.c` was changed by all four lanes (nine commits), `kernel/role/build-runtime.sh` by all four, and `serve/build.py` by three.
- At 09:23 flash's full-image build failed on uncommitted edits in `serve/image/strata_data.py` (line 201, `with payload.open('rb') as source`, shadows the dict built at line 187). Flash then reported that its build "has to wait for NativeA's refactor to land". Sixteen files in the one tree were uncommitted.
- The GPU is a small wait while no speed tests run: three jobs between 08:00 and 09:40, each under five minutes.

How the shared spots work:
- **`model.c` and `engine.c` belong to `dma`.** Another lane changes them only to move its own code out into its Rust module, in one small commit, and says so in COORDINATION.md.
- **The build belongs to `codex`.** Its next item is to make the build pick up each lane's Rust modules and tests from that lane's own directories. After that, no other lane edits `serve/build.py` or `kernel/role/build-runtime.sh`. Until then, other lanes add only one-line entries for their own files.
- **`mod` lines in a crate's `lib.rs`** are one-line entries any lane adds for its own module.
- **Every lane builds whatever is in the one tree, including the other lanes' uncommitted edits.** So each step is committed and pushed as soon as it builds (the standing rule "commit and push every step"), and no lane ends a turn or starts a long step with edits in the tree that break the build.
- **No lane waits on another.** If your piece needs a change in another lane's part, make the smallest change yourself, say so in COORDINATION.md, and carry on; the owner reviews it at its next turn. If a lane's edits break your build, write the exact file and line to that lane's `resume-msg.md`, then work on the parts of your piece that need no full build.

## Policies that are hard to build on a Linux LLM server (10:45 UTC on 11-14, quote 274)
The operator: "我们是不是重点也需要考虑各种不同的 policy, 别的很难实现的 policy?"

**This section starts after the design is implemented** (quote 275: "先把设计实现做好"). Until then no lane works on it. The landing only keeps each mechanism drivable from a table, as `docs/design.md` item 7 already requires.

`docs/osdi/story.md` §3 makes the argument: our decision algorithms are no more complex than vLLM's, SGLang's or Strata's, and many are borrowed from them. The difference is what a policy can act on. So a policy counts as evidence only when both of these hold:
- it needs an action that a server on Linux reaches only at a large cost, or never reaches: physical placement, GPU page tables, copy-engine scheduling, runlist priorities, GPU faults and counters, another model's memory;
- it wins measurably in a real scene.

A policy that vLLM or SGLang can also run, such as prefix caching or chunked prefill, gives no evidence.

Each policy is a short function behind the design's hooks (`fill`, `observe`, `plan`, `route`, `batch`) in `os/engine/policy`, owned by `flash`. The mechanism it drives belongs to the lane in the "Mechanism" column. Each policy gets:
- its scene;
- its strongest Linux approximation;
- an on/off comparison.

The first five serve the many-model headline; P6 and P7 serve the Flash floor.

| # | Policy | Why a Linux server cannot do it cheaply | Mechanism (owner) | Scene |
|---|---|---|---|---|
| P1 | One VRAM budget across models by marginal value: shrink one model's expert or KV share when another model's queue grows | Each server process holds a static slice; the driver, MPS or MIG splits VRAM without the models' semantics | Placement and `Move` (`kv`) | Many-model host |
| P2 | Latency-sensitive models preempt batch work on the GPU, mid-Step | Stream priorities stop at the process boundary, and preemption across processes is the driver's | Runlist priorities and compute preemption (`dma`) | Many-model host, mixed SLOs |
| P3 | Activation while weights still stream: serve the first layers while the later ones copy | Process start and weight load come before the first request | Copy engines, activation as a Step (`codex`, `dma`) | Many-model host, cold models |
| P4 | Park a session's KV in RAM or NVMe during an agent's tool call, and restore it before the predicted next turn, under the global budget | Each engine parks only inside its own process and pool | Versioned state, tiers, Commit (`kv`) | Agent traces (quote 255) |
| P5 | Disk reads and copies ordered by the deadline of the request that needs them | The block layer and the driver's copy queues know no request deadlines | Polled NVMe queues, copy-engine runlists (`kv`, `dma`) | Many-model host, Flash under load |
| P6 | Router-driven expert prefetch: start the next layer's chosen Experts on their own copy engine as soon as the router picks them, and send the few-token Experts to CPU workers | The copy engine behind a stream is the driver's choice; graphs are captured per shape | Copy engines, device semaphores (`dma`) | Flash floor |
| P7 | Admission and batching free of shapes: any request into any row at any Step, with a different speculative proposal count per row | A captured graph per shape: Strata admits one new request per Step, with one proposal per slot | Rows as data (`dma`, `codex` D) | Flash floor, 8B at batch 16 |
| P8 | Placement driven by GPU faults and access counters: KV and n-gram rows on first touch, hot and cold tiers from the counters | Fault handling and counters sit inside the vendor driver, with its generic policy | Replayable faults, access counters (`kv`) | Long context, agent traces |

Order:
- the policies the headline needs go first (P1, P2, P3, then P4 and P5), as their mechanisms land;
- `flash` writes the policy functions, and the on/off and Linux-approximation scenes, as the mechanisms arrive;
- the capacity search reports the full set, then one policy removed at a time.

## After the landing: at most ten key numbers, from standard experiments (quote 276)
The operator: "先把设计实现做好", then "做好之后, 我们只需要 10 个以内的 kill 数字, 但是誓言要规范" (voice input: "killer 数字", "实验要规范").

Nothing here starts before the design is implemented.

The ten numbers below are the coordinator's proposal. They become the paper's claims only with the operator's yes (quotes 190 and 191). Each comes from one scene against its strongest baseline:

| # | Number | Scene | Strongest baseline |
|---|---|---|---|
| 1 | Models per GPU at the same SLO | Many-model host, Azure Functions arrivals, Azure LLM lengths | vLLM sleep levels 1 and 2, CRIU restore, ServerlessLLM-style |
| 2 | Cold start to the first token | Fresh guest, Qwen3-0.6B | CRIU restore, fresh SGLang |
| 3 | Activation to ready, including parking the model that was running | Parked model to its first token | vLLM sleep, run for real (its park takes 1.35 to 2.06 s in `bench-vllm-sleep1-*/lifecycle/activation.json`) |
| 4 | Qwen3-0.6B SLO goodput | Open loop, 128/128 | vLLM, SGLang |
| 5 | Qwen3-8B first token and time per token | Closed loop, B1 and B16 | vLLM, SGLang |
| 6 | Flash first token and throughput | 1 and 4 clients, distinct prompts | Strata |
| 7 | Models together beyond VRAM | Flash plus Qwen in 32 GiB | Strata and vLLM in the same guest |
| 8 | Agent traces with a prefix cache and disk offload | Standard agent traces (quote 255) | SGLang HiCache, Strata |
| 9 | What the OS-only policies add | Number 1 with the full set, then one policy removed at a time | The same system without that policy |
| 10 | Memory left for the model | The same machine | Linux with the strongest engine |

What "standard" means for each number:
- one entry point (`./modelos bench`, quote 232) and a committed configuration;
- cold runs, repeated, with the spread reported;
- outputs checked against the reference engine;
- the strongest baseline at its own best documented settings;
- raw data kept;
- the table regenerated from results by one command.

## Merging lanes and the repository layout (10:15 UTC on 11-14, quote 272)
The operator: "我觉得要不要合并一下? 另外代码库的组织结构要不要整理?"

**No merge.** The four pieces A/D, B, C and E land in four different parts of the target layout below. Lanes touched each other's work in three spots only: `serve/offload/model.c`, `serve/core/engine.c` and the build. They meet there because the Flash code was laid out by model (`serve/offload`), while the rest of the repository is laid out by lane history. The two C files get split by function, and the build learns to find modules by itself. After that, the coordinator checks the commits each hour. If `kv` and `dma` still keep changing the same files, `kv` merges into `dma`.

**Yes, the layout is reorganized**, to the target layout in `docs/engineering.md`, where every part is named for what it is. Each lane moves its own code into the directories below:

| Lane | Target directories |
|---|---|
| `codex` | `os/image` (Image, Programs, activation, binding); `models/<architecture>` and `models/catalog/`; `kernels/`; in `os/dev/gpu`, page tables and large pages; the build |
| `dma` | `os/engine` (Request, Job, Step, Op, Instance registry, the owner loop), except `os/engine/policy`; in `os/dev/gpu`, semaphores, copy engines, runlists and doorbells |
| `kv` | `os/mem` (model objects, versioned state, Commit, the prefix cache, tiers, placement, `Move`); `os/dev/disk` (NVMe, BAR with peer-to-peer); in `os/dev/gpu`, replayable faults and access counters |
| `flash` | `os/engine/policy`; `os/platform` and `os/boot` (cores, UMWAIT); `os/server`; `eval/` (bench, baselines, Step replay, tables); the test framework in `tests/`; READMEs and `docs/` except the coordinator's files |

How the moves happen:
- **One directory per commit**, with `git mv` so that history follows. A directory moves only after its code is committed and builds (`docs/engineering.md`: "No big-bang rename while three lanes share the tree").
- **A lane moves its own code**, at the time it lands that code in Rust. So the move costs no extra round.
- **The first move belongs to `dma`.** It splits `serve/offload/model.c` and `serve/core/engine.c` by function:
  - the owner loop and the Step go to `os/engine` (`dma`);
  - state and checkpoints go to `os/mem` (`kv`);
  - Image and Program parts go to `os/image` (`codex`);
  - policy calls go to `os/engine/policy` (`flash`).

  It does this one file per commit, at a moment when neither file has uncommitted edits, and writes the new paths in COORDINATION.md. Until then, a lane changes those two files only to move its own code out, as one small committed step.
- **`codex` makes the build find modules by directory**, so that a move needs no edit to a build script.
- **The ownership table above names today's paths.** It follows the files as they move.

**Clutter and duplicated modules (quotes 281 and 282: "代码文件夹组织和低耦合也要做, 减少无意义的代码混乱或者模块重复, 确保设计良好合理").** Each lane cuts its code to the coupling rules in `docs/engineering.md` ("Low coupling, one module per function") as it moves it. The table lists the duplicates found in the tree on 11-14, from file names and line counts. The owning lane checks each one, and merges or deletes:

| Duplicate or clutter | Where it is today | Becomes | Lane |
|---|---|---|---|
| Four owner loops, where the design has one owner core | `serve/core/engine.c`, `serve/offload/model.c`, `serve/engine/native-owner.c`, `serve/engine/native-vllm-owner.c` | One owner loop in `os/engine`. The native Qwen path moves onto it | `dma` (the loop), `codex` (the native Qwen path) |
| Three memory and placement modules | `serve/memory/` (C), `serve/core/src/memory.rs` and `objects.rs`, `os/mem` | `os/mem` | `kv` |
| Three policy places | `serve/memory/policy.c`, `serve/core/idle-policy.h`, `os/engine/policy` | `os/engine/policy` | `flash` |
| Image code in four places | `os/image` (Rust), `serve/engine/native-image*`, `serve/core/image.h` and `strata-image.c`, `serve/image/*.py` | `os/image` at run time, one build-time tool | `codex` |
| Runtime files named after another engine | `serve/core/strata-*.c` (about ten files), `serve/engine/native-vllm-*` | Named for what each does, in its module | Each file's owner |
| GPU code over four directories | `serve/gpu-native`, `serve/gpu-l1`, `serve/hw`, `serve/engine` | `os/dev/gpu` plus `kernels/` | `dma`, `codex`, `kv` by mechanism |
| Two HTTP and tokenizer paths | `serve/core/http-owner.c`, `serve/cpu-text/` | `os/server` | `flash` |
| Old bench scripts beside the one entry point | `serve/perf/` (13 files) | `eval/`; evidence that `results/` cites is kept | `flash` |
| Capture tools in three places | `serve/kernels/`, `serve/gpu-l1/production` and `generic`, `bootstrap/` | One capture tool | `codex` |


## Landing the architecture (08:00 UTC on 11-14, quote 265)
The operator: "你去吧这些架构都落地, 我们说的这些也都用上, 所有 lane 转去落地, 确保只有一个 代码. 按照良好的开源项目的形态去做. 速度先不测试. 旧的不合理的删掉, 确保完整符合设计先."

Every lane now builds its pieces of the design until the code matches `docs/design.md`.
- **One codebase.** Each piece replaces the old path in its area, and the old path is deleted in the same change. Git history keeps it. Raw data (`results/`, jobs, captures, logs) is never deleted.
- **Open-source form.** Clear module boundaries, a README per top-level directory, tests next to the code, no dead code, no copies, no ad hoc scripts in the tree.
- **The runtime core is Rust wherever possible** (quote 268: "运行时核心是 Rust 尽可能 rust"). Each piece is written in Rust and deletes the C it replaces in its area. Today the runtime in `serve/` is about 30k lines of Rust and 27k of C: `serve/offload` 7.8k C, `serve/core` 6.5k, `serve/hw` 3.6k, `serve/engine` 3.5k, `serve/platform` 2.3k, `serve/memory` 0.5k. C stays only at the Linux early-boot interface and for vendor ABI headers. Code carried from Linux unchanged, such as drivers, may stay in C, and the abstractions it brings that the design does not need are removed (quote 269). Python is for build-time tools and evaluation only.
- **No speed tests for now.** A piece is checked for function: it runs, and the output matches the reference engine. Timing waits until the design is complete.
- **Every hardware mechanism in `docs/osdi/story.md` §3.4 is supported** ("这些都要支持"). Each gets one probe that it works, then its use in the piece that owns it.

| Lane | Pieces (governing sentences in "Architecture first" below) | Mechanisms | Old code to delete in its area |
|---|---|---|---|
| `codex` (local Codex) | **A.** Models bound at activation: one build serves Qwen3-0.6B, Qwen3-8B and Flash. **D.** Any batch and prompt length through native composition | GPU large pages for weights, in the OS's GPU page tables | Compile-time model constants and per-family build paths in `serve/build.py`, `serve/image` and `serve/gpu-native`; fixed-shape compositions |
| `dma` (local Codex) | **B.** A device-driven Step: decisions and the hit and CPU split on the device, no per-layer host wait, rows as data, Programs with patch points | Device semaphores at every rendezvous; several copy engines, each on its own runlist; runlist priorities and compute preemption, so a latency-sensitive model goes ahead of batch work; direct GPFIFO doorbells | Spin waits, per-layer host loops and the probe hooks in `serve/offload` and `serve/hw` |
| `kv` (local Codex) | **C.** Versioned state and tiers: `Commit(n_keep)`, prefix reuse, checkpoints and parking across VRAM, RAM and NVMe, `Move` as a batched Op at its fence, Experts streamed from NVMe | GPU replayable page faults (KV first touch, n-gram rows); GPU access counters (KV hotness); full-VRAM BAR with NVMe peer-to-peer | Whole-state resets per request, and any second cache or offload path |
| `flash` (omp, Workspace) | **E.** Step replay on a null GPU with a cost table; the `route` and `batch` policy hooks wired; the repository in open-source form | CPU wait on a memory address (UMWAIT/MWAIT) for the owner and workers in place of interrupts and busy waits | Superseded code in `docs/perf` (195k lines), `experiments/pre-one-system`, `experiments/archive`, `serve/multi` (the design names it for removal) and other paths the design replaces. Keep evidence that `results/` cites, moved under `results/` if needed |

Designs and cross-lane changes go through COORDINATION.md. The omp lane asks a Codex lane to review a design with one line in that lane's `resume-msg.md`.

**After the 09 UTC audit on 11-14 (`audits/detour-2026-11-14T09.md`, checked by the coordinator):**
- **One function check on HEAD.** The last ModelOS run with correct model output was at 07:08 (`bench-flash-kv-disk24-r2`). The three function jobs after the audit, `dma-kv-flash-function-r1` to `r3`, failed, and no complete canonical build has finished since 08:46. So the landing's check, "the output matches the reference engine" (quote 265), becomes one smoke test in `./modelos test`. It checks Flash on the five ShareGPT prompts at 128 tokens against cold Strata `output_ids`, and Qwen3-0.6B and Qwen3-8B on one or two requests each against vLLM. It reports the common prefix and the agreement as ratios (quote 157). It runs on HEAD whenever a piece lands. `flash` owns it, and the joint function job of `dma` and `kv` moves onto it. A one-token oracle catches too little: the 47 garbled jobs of 11-13 shared 0 to 3 tokens with Strata.
- **No git stash in the shared tree** (standing rule). The tree holds 29 stash entries. Each lane lists its own in COORDINATION.md, turns what it still needs into commits, and drops the rest.
- **B deletes what it replaces.** Host-side code that the device-driven Step removes, such as the per-layer GPU-ready and CPU-finished handshake, is deleted when B lands, rather than translated to Rust first. A hardware probe runs together with its first use, in the same job. B's Programs record a start and an end time at each patch point; E's replay takes its cost table from those times instead of fitting the old records.
- **Quota.** The local Codex login was at 43% at 10:46 UTC and rises about 8 points an hour, so it reaches 95% near 17:00 UTC. Before then each lane commits its piece in a state that builds.
- **Notes.** COORDINATION.md sections before the 07:25 restart moved to `COORDINATION-archive-to-20261114T0725.md`. Each lane keeps the end of its `cont.md` and moves older parts to a dated archive file beside it.


## Architecture first (07:30 UTC on 11-14, quote 261: "我们是不是把这个架构做好更好? 不然优化太慢了. 这周看起来没进展")
This week went into tuning and re-measuring on a structure that departs from `docs/design.md` in the places listed in the next section. From now on every lane builds one piece of the design's architecture.

**What runs on the GPU while the pieces are built.** A check that the piece works runs once, on what it touches. Do not tune and do not run a full scene for a small change. The standard benchmark pass runs once A, B and C have landed (quote 243). Each piece is done when its "done when" holds. Performance numbers come after, from the standard pass.

| Piece | Governing design sentence | Done when | Lane |
|---|---|---|---|
| **A. Models bound at activation** | "An Image is what a model starts from … An Instance is a running model"; "Activating a model is itself a Step of disk and DMA Ops" | One build serves Qwen3-0.6B, Qwen3-8B and Flash. In one boot, each is activated from its own Image disk and parked again, with no rebuild | `codex` |
| **B. A device-driven Flash Step** | "Inside a Step everything dynamic is data … which rules out posting work per layer from the owner"; Join `resident`: "no host rendezvous, decided on the device"; "semaphores at rendezvous"; "Rows are data, so any mix of Requests … runs on one Program" | Prompt and decode passes run as Programs with patch points. The device decides hits and the split, with no per-layer host wait in the pass. Several requests share one Program | `dma` |
| **C. Versioned state and tiers** | "A Step writes shadow state and `Commit(n_keep)` … prompt checkpoints and parking all use it"; "Tiers are VRAM, pinned RAM and disk … `Move` is a batched Op overlapping compute, published at its fence" | A request that shares a prefix with an earlier one skips that prefix. Checkpoints move between VRAM, RAM and NVMe and come back. Experts stream from NVMe under a RAM limit | `kv` |
| **D. Any shape** | M6: "Qwen served with kernels launched for any batch size and prompt length" | 8B and 0.6B serve any prompt length and batch through native composition | `codex`, after A |
| **E. Step replay and policy tables** | "Step replay: … a recorded event log replays on a null GPU with a cost table; scheduling, batching and placement changes are then evaluated in CPU minutes"; "Policies produce tables. Hooks `fill`, `observe`, `plan`, `route`, `batch`" | A recorded Flash or 8B run replays on the CPU and predicts its first token and per-token time, close enough to rank policy changes. `route` and `batch` are wired and read by the mechanisms | `flash` (omp), with designs reviewed by a Codex lane |

E is what makes later optimization fast: a change is ranked in CPU minutes before it costs a GPU run.

**Measurement work in flight** stays at its next natural stop and does not grow: the agent-trace scenes, the many-model capacity search, and the 2K and 8K pairs. The agent-trace scenes are still needed for C, and the capacity search for A.

## Priority across lanes (06:00 UTC on 11-14, quote 259: "你现在最高收益的是啥? 是不是在绕圈这几天?")
1. **Numbers that can be trusted** (`flash` item 0a). Every results line reports its output agreement with the reference engine. Baselines are measured cold, tables compare medians, and corpora are real text. In the last three days, decisions rested on garbled outputs, a warm Strata, a minimum against a median, and a 43-token placeholder corpus.
2. **One kernel for every model** (`codex` item 1), then the **heterogeneous many-model host as a capacity search** on real traces at 100 and 500 ms (`flash`, the many-model host). This is the system result the paper still lacks, and it builds on the OS advantages already measured: cold start 7.00 s against 28.54 (CRIU) and 58.67 s (SGLang), and activation 0.30 s against 1.57 s (vLLM sleep).
3. **Flash on agent traces**: long context and the prefix cache (`kv`), and the fixed cost of each prompt pass (`dma`). Both sides are measured cold.
4. **The remaining 8B gaps**: the B16 first token at 0.55x, and prompts of any length.

Stop doing these:
- running one full scene for each small change;
- rerunning a scene only to add a table column;
- taking any number whose output was never checked.

## Where the code departs from `docs/design.md` (07:10 UTC on 11-14, quote 260: "我们的设计合理吗? 现在的设计实现是什么样的, 一致吗")
Each gap below quotes the governing sentence from the Target OS and Framework sections. The lane that closes it works toward that sentence.

| Design says | Code today | Lane |
|---|---|---|
| "An **Image** is what a model starts from … An **Instance** is a running model"; "Activating a model is itself a Step of disk and DMA Ops. Small model, offload and many models are the same engine" | `serve/build.py` lines 152 to 230 compile one model family into the kernel, so another model needs a rebuild, and the many-model host can only run copies | `codex` item 1 |
| "Inside a Step everything dynamic is data … which rules out posting work per layer from the owner"; Join `resident` means "no host rendezvous, decided on the device"; "semaphores at rendezvous" | The Flash prompt path loops over layers from the owner, with 14 host waits in `serve/offload/prefill.c`, around the per-layer readback and the CPU share. This is where the fixed cost of about 200 ms per pass is expected to be | `dma` |
| "Prefill, decode, prefix reuse and speculation are one rule"; "`Commit(n_keep)` … prompt checkpoints and parking all use it" | Every Flash request resets its whole state, and nothing reuses a prefix | `kv` |
| M6: "Qwen served with kernels launched for any batch size and prompt length" | The 8B vLLM family composes prefill only at 128 or 2048 rows; chunking is in progress (`2e474a8d`, `bd1efd6d`) | `codex` item 2a |
| "Policies produce tables. Hooks `fill`, `observe`, `plan`, `route`, `batch`" | `route` and `batch` are declared in `serve/memory/policy.h`, and no call site uses them | `dma` and `kv`, as they reach routing and batching |
| Agent backbone: "Op registry", "Step replay … evaluated in CPU minutes"; one declarative architecture graph per architecture | None of these exists. Per-model code is compile-time families | after the gaps above |

## Shared resources: the lanes settle them among themselves
- **The GPU.** There is one, held through `flock /workspaces/gpu.lock`, which `./modelos bench run` and `./modelos test` take.
- **The build.** Builds go through `flock /workspaces/core/mtp-build.lock`.
- **Coordination file:** `/workspaces/.agent-state/lanes/ws/COORDINATION.md`. A lane that needs something from another lane writes it there with its lane name and the time, and the other lane answers there. That covers a change in a file the other lane works on, a long hold on the GPU, or an interface. Agree among yourselves.
- **Who owns which code**: see the section of that name at the top (quotes 270 and 271). Lanes may change the split by agreement in the coordination file.
- **Model weights stay outside the boot image.** Each model is its own model Image on its own disk, loaded at activation (`docs/design.md` lines 23 and 553).

Since 06:50 UTC on 11-13, every lane holds at least a day of work as one large task. The operator: "能不能派一些比较大的任务", "确保至少一天的任务, 你去看看, 让它自由开发并且和 codex 讨论", "3个 research 都是这样的" (quotes 251 to 253). Each lane chooses its own way through its task. Designs and cross-lane changes are discussed with the Codex lanes in COORDINATION.md. The steps below are evidence and a suggested order.

Update at 23:20 UTC on 11-13, after the sixteenth audit (`audits/detour-2026-11-13T09.md`):
- The 06:43 message to `codex` was garbled in transport and carried flash's task, so Codex built many-model runtime pieces, which is flash's task, until the Workspace went down at about 10:52.
- g485 came back at 17:34, and the loops were restarted at 23:00.
- A lane keeper now restarts dead loops every ten minutes: spark-manage `c06bace7`, CronJob `modelos-lane-keeper`.

**Since 05:40 UTC on 11-14 the Codex lanes run on the local Codex** (operator: "云端 codex 换成本地的 codex", "可增加一个 codex lane"; quotes 257 and 258).
- `codex`, `dma` and the new `kv` run as Codex on the operator's Windows machine with its own login, and run project commands in this Workspace through `ws.sh`.
- Their notes and messages stay in `/workspaces/.agent-state/lanes/ws/<lane>/`. The Workspace loops of `codex` and `dma` have STOP files.
- `flash` (omp) stays in the Workspace.

## kv (local Codex): Flash for agent traces, meaning longer context, a prefix cache and disk offload
Quotes 255 and 256: "flash 这个你要加上磁盘 offload 和前缀缓存, 按照标准的办法测试 agent 轨迹吧? 而不是只是 sharegpt?"
1. Recapture the Flash Image at the largest context the GPU and RAM allow. It was captured at `--max-context 8192` (`serve/image/strata_data.py` line 213).
2. A prefix cache for Flash: keep finished requests' KV by prefix and reuse the longest match, in three tiers, VRAM, then RAM, then NVMe. Strata reuses checkpoints too (`generate.cpp:15503`).
3. Disk offload for Flash: stream Experts from NVMe under a guest RAM limit below the model size.
4. Measure on the agent-trace scenes from `flash` item 0, against Strata in its standard configuration, both sides cold at the start of each run.
The cache and offload go in their own modules. Agree changes to `dma`'s files in COORDINATION.md.

## codex (Codex, gpt-6.1-sol): one kernel for every model, then Qwen3-8B at or above vLLM and SGLang
This lane owns `serve/gpu-native`, except `dma.rs`, and the model-binding parts of `serve/build.py` and `serve/image`.

1. **Bind models at activation, not at build time.**
   - `serve/build.py` lines 152 to 230 compile the current model into the kernel: `native-image-data.h`, `native_expected_header[]`, `family-data.h` with `GENERIC_VOCAB`, and `image.rs`.
   - So every scene with another model rebuilds the kernel: 32 builds in 6 hours, build number 293 now. A rebuild under another lane's running job breaks it; 8 jobs failed that way. And the many-model host can only hold copies of one model family.
   - Read these constants from the model disk header at activation. The header already exists: 216 B for 0.6B, checked byte for byte in your Turn 75. Then one kernel serves Qwen3-0.6B, Qwen3-8B and Flash.
   - `docs/design.md` line 553 already defines the model Image that way.
   - The many-model runtime pieces you built this morning (activation post/poll `60e69f15`, native source enumeration `e038c822`, streamed external 0.6B `3e6e5cae`, request wake `699b434e`) stay in the tree. `flash` builds the host experiment on them; agree the handover in COORDINATION.md.
2. **Qwen3-8B.**
   - The time to first token at B16 is 275.6 ms against vLLM's 151.9 (0.55x).
   - Then the per-token overhead: 128/128 B1 is at 10.80 against 10.16 ms after the frame fix, a subset measurement.
   - Then compare kernel by kernel, and run the stock SGLang 8B reference.
2a. **Any prompt length on 8B.** The native vLLM family composes prefill only at 128 or 2048 rows (`native-vllm-owner.c:81`), so a real 43-token prompt fails with -EOPNOTSUPP. vLLM serves any length. Real traces need every length, and so does the many-model host.
3. Qwen3-0.6B at batch 128, at or above vLLM. It is 0.935x today.
4. At the end, run `qwen3-8b-modelos`, `qwen3-8b-vllm` and `qwen3-8b-sglang` in full, once.

## dma (Codex, gpt-6.1-sol): Flash at Strata's level, end to end
This lane owns `serve/offload`, `tools/offload`, `serve/hw/` and `serve/gpu-native/src/dma.rs`.

**Goal.** On `flash-sharegpt-1client`, the median first token at or under Strata's median of about 213 ms. Strata's five prompts measured 251.4, 236.7, 201.5, 186.5 and 213.1 ms.
- The floor table's 186.47 ms is Strata's fastest prompt, so the target was stricter than a fair comparison. `flash` fixes the table.
- ModelOS is at 489 ms today (`2e62f3d9`), down from 668. The automatic share measured 555 against 645 ms for the fixed 450 per mille, 3+3 on one build.
- On `flash-sharegpt-4clients`, aggregate throughput at or above Strata's 147.70 tok/s.

**Seventeenth audit, 03:41 UTC on 11-14** (`audits/detour-2026-11-14T03.md`):
- 47 Flash jobs between 11-12 23:16 and 11-13 05:24 produced garbled output, for example `"# C++ `!!add!!_!!_!!_…"`. Their numbers are withdrawn:
  - the fixed 450 share's 648 against 738 ms;
  - the 668.25 ms in the floor table;
  - the 24.96 ms per token at 4 clients, and with it the "4-client regression";
  - the ModelOS side of E1 in `strata-vs-modelos.md`.
  Outputs since 07:10 on 11-13 are sound. The valid comparison of the share is the r2 A/B: auto 555 against fixed 450 at 645 ms.
- The Strata baseline was measured warm. Before each timed request, the frozen client sends the same prompt untimed as a reference (`http_client.py` lines 139 to 147). Strata taken cold, at each prompt's first occurrence: about 224 ms for the prompt (about 234 ms at HTTP), and 6.5 ms per token for decode. The table shows 213 ms and 4.7 ms.
- Measured cold on both sides: `full-r1-c1` gives 435.9 ms against about 234. At 4 clients the first token is nearly level, 947 against 893 ms. The throughput comparison must use the same basis on both sides: 101.4 against Strata's whole-span 138.8 tok/s (0.73x), or decode only, 123.8 against 147.7.

**Order now:**
1. **Where the roughly 200 ms per prompt pass goes.** ModelOS moves fewer bytes than Strata and is still slower, and the gap does not grow with rows. From the QMD timestamps you already have (`qmd-timing-r1`), compute ModelOS's GPU kernel union per prompt and set it against Strata's 113 to 118 ms (`matched-clock-r1`). That costs no GPU job. It tells whether the gap is the GPU waiting or the kernels themselves.
2. **Long prompts.** Run one 2K and one 8K single prompt on each side, to see who leads at the lengths agent traces have.
3. **Start now** on recapturing the Flash Image at a larger context (it was captured at `--max-context 8192`), and on the prefix cache. The agent traces need both.
4. Retake E1 in `strata-vs-modelos.md` from `full-r1-c1`.
5. Stop running one c1 scene per small change. A 5-request scene cannot resolve 5 to 10%.

The prefix cache, disk offload and larger-context capture moved to `kv` at 05:40 UTC on 11-14.

Next, from the comparison table (`experiments/flash-path/strata-vs-modelos.md`) in order of cost:
1. **Move the reset off the first-token path.** `flash_begin_item` copies 464.5 MB of zeros at the start of every prompt: 57 to 69 ms in `ROLE_FLASH_FIRST_TOKEN_PHASES`, 12 to 14% of the first token. Post it after the previous request completes. Check: `reset_ns` near 0 on one prompt, with unchanged output.
2. **The grouping metadata.** Quantize, MMQ and combine read the grouping metadata from host-mapped memory, while Strata copies it to VRAM first (`prefill.cpp` lines 4030 and 4199). The ID48 gather alone takes 90.7 ms. Change it directly, without another instrumented run.
3. The parallel GEMM work (`7013103a`), the prompt copy rate, then copy-engine overlap.
4. At the end, run the two full scenes once.

## flash (omp, local-large): the many-model GPU host, ModelOS side; free development
This lane owns `bench/` and `serve/eval/`.
0. **Agent trajectories, the standard way** (quotes 255 and 256: "按照标准的办法测试 agent 轨迹吧? 而不是只是 sharegpt?"). Add an agent-trace scene family to `./modelos bench`, following the two methods the engines themselves use:
   - **SemiAnalysis AgentX v1.0**, the trace set vLLM uses for agentic serving. It holds 393 opt-in Claude Code sessions, each of at least 20 requests. Replay each session as a graph of main-agent turns, subagent branches and auxiliary calls, with the recorded tool and think gaps, in closed loop: a client sends its next request only when its dependencies are done.
     - Content is synthetic, built from 64-token hashed blocks, so prefix relationships hold without the original text.
     - Run a warmup, then a fixed measured window, then a concurrency sweep. On one GPU, sweep 1, 2 and 4 agents.
     - Report TTFT p50 and p90, p90 inter-token latency, output and input throughput, and where every prompt token came from: VRAM, RAM, disk or recompute.
   - **SGLang `bench_serving --dataset-name agentic-trace`** as a cross-check. It replays OpenHands and SWE-smith multi-turn traces round by round, feeding the server's real reply into the next round.
   - Every engine runs with prefix caching on in its standard configuration: Strata for Flash, and vLLM and SGLang for Qwen3-8B and Qwen3-0.6B. Use `--flush-cache` or `/reset_prefix_cache` so that every run starts cold.
   - ShareGPT stays as the single-request floor. The many-model host uses the same agent traces.
0a. **From the seventeenth audit, first:**
   - Report on every Flash results line the agreement of its output with Strata's output for the same prompts: common prefix length and agreement rate, as a proportion (quote 157). Strata's `output_ids` are in its own `http-requests.jsonl`.
   - Mark the 47 garbled jobs (11-12 23:16 to 11-13 05:24) as invalid output in `results/dispositions.json`. Mark them; never delete them.
   - Take them out of the floor table.
   - Recompute the Strata row from each prompt's first occurrence (cold). From now on, send the reference requests after the timed cohort, or warm both sides the same way.
   - Make the c4 throughput row compare the same basis on both sides.
1. **Fix the floor table's comparison.** `bench/bench.py` (`value_of` and `value_any`, lines 357 and 396) takes `min()` over a list. On the Strata side, that picks the fastest of five prompts against ModelOS's median. Report medians on both sides, or pair the prompts one by one. Then put the 8B rows in, from `core-qwen8b-codex-native-vllm032-r6` against `core-qwen8b-codex-vllm-reference-r1`.
2. **Hold the build lock in shared mode while a job runs**, so that a rebuild waits for running jobs instead of breaking them.
3. **The many-model host.**
   - One GPU serves many models under bursty real traces, and the measure is how many models it holds at the same SLO.
   - The comparisons are vLLM sleep mode (rows exist in `headline-real`), CRIU restore and a one-process multi-model engine.
   - **Make it a capacity search** (seventeenth audit). For ModelOS, vLLM sleep mode and CRIU, raise the number of models until the SLO fails, at 100 ms and at 500 ms, on the rebuilt corpora. A fixed M of 2 cannot give "models per GPU". `docs/design.md` line 521 predicts a tie at 500 ms and the lead at 100 ms. Compute table columns offline from the raw `requests-observed.jsonl`; run no scene again only to add a column.
   - Build it on the runtime pieces Codex made this morning. Use different models once `codex` item 1 lands; until then, copies are a stopgap only. Before any large change, write the design in COORDINATION.md and ask the Codex lanes to review it (one line in their `resume-msg.md`).
   - At the end, run the `headline-real` table once. The vLLM sleep rows there were measured on the placeholder corpus: every prompt was the same 43-token sentence (`7280b01f`). Rerun them on the rebuilt corpora as well.
4. The producer side of the zero-fill, if the reset still matters after `dma` item 1.

## All lanes
Stop only your own processes, by their exact pid. A broad `pgrep | kill` stopped Codex's guest this morning (omp Turn 346).

## Coordinator (advisor)
- Every hour: read the lanes' `cont.md`, their results and the coordination file; adjust goals and lists here; message a lane only to steer it.
- Draft the paper sections that need no results: background, design, implementation and related work. They come from `docs/design.md` and `docs/osdi/plan.md`, and go to the operator in batches (quote 243). Result sections wait for the final pass.
- Storage: the expansion of the `/workspaces` volume waits for the operator's word.
- The final standard pass: every paper table once, after the lanes' items land.
