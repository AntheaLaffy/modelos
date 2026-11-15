# ModelOS todo

The coordinator acts as the lanes' advisor. It sets each lane's goal and ordered todo here, and it is the only one who edits this file. The operator's words (quote 244): "尽可能不需要向你申请和协调, 你要给他们准备好 todo … 你作为 advisor, 去 steer 和管理他们, 给他们设置目标和 todo … 多个的话让他们自己想办法协商".

- Lanes work down their list without asking the coordinator.
- When a lane finishes an item, it takes the next one and says so in its `cont.md`.
- The rules are only the operator's own: `AGENTS.md`, `docs/user-instruction.md`, and the shared Workspace rules. The shared rules sit in `/workspaces/.agent-state/codex/AGENTS.md`, which links to `workspace-rules.md`.
- Among the shared rules, "Batch, then confirm once" (quote 243) means:
  - finish every piece, checking each one only on what it touches;
  - run the full measurement once at the end;
  - dry-run every job before you submit it.

## First boot, then one Qwen3-0.6B request on the GPU (14:00 UTC on 11-15; audit 09 UTC, review 12 UTC)
Where it stands:
- The path `start_kernel` → envelope and processor → `Disk::bring_up` → `create_image_from` → registry → `pass_once` → `serve` → `admit_ready` → `sched::admit` exists in code (review 12 UTC).
- The kernel links with nothing undefined. `flash` linked `vmlinux` at 13:46, and `llvm-nm -u` shows only four weak `std` probes (`8925efa7`).
- Nothing has executed that path yet:
  - no guest has booted the Rust tree;
  - the last GPU job ended at 22:44 UTC on 11-14;
  - every passing count since then is a CPU test.

The milestone (the coordinator's decision, audit 09 UTC finding 1):
- **Item 1 passed at 15:57 UTC.** Job `firstboot-control-r8`, no GPU: eight cores, NVMe ready, the System catalogue read, and the first GET answered HTTP 200 (`5de4b628`).
- **The GPU bring-up also passed, at about 16:10 UTC.** Job `gpu-bootstrap-r1`, real VFIO guest: the whole original bootstrap Step ran, the private MMU space was set up, and HTTP answered 200 (`ee001aa7`). QEMU reports BAR peer-to-peer as unsupported (-22).
- The boundary of every pass so far: no model arithmetic, parity or performance. Item 2 is next.
1. **Today, 11-15: first serial boot with no GPU.**
   - Boot the 13:46 build, or the next full `tools/build.py` build, in one guest with no GPU passed through.
   - Done when the serial log shows the Rust envelope running after `start_kernel`, the Image header read from disk, and the owner loop answering one HTTP request. The answer's text may still be empty.
   - Owner: `flash`. `codex` fixes any failure in its own areas the same hour.
2. **By 11-17: one Qwen3-0.6B request on the GPU, with output equal to the reference.** The review's five break points come first:
   - `flash`:
     - size the catalog buffer from the Image header (`entry.rs:151` holds 8,192 B; the native catalogs are 23,194 and 27,909 B);
     - read model disks with one reader. Today they are virtio-blk and the entry reads NVMe; `flash` and `codex` settle which, in `COORDINATION.md`;
     - make `GpuBootRestore` call `dev/gpu/bootstrap` (2,382 lines whose only callers are tests);
     - make `drain` carry text (`owner_loop.rs:300` yields empty frames);
     - commit the Linux tree's `init/modelos_role/Makefile`.
   - `codex`:
     - make `NativeAcceptance` call `bind_image_activation`, so `Gpu.native` is set at run time;
     - claim the real GPU BAR for the bring-up.
   - Each step runs in the real guest as soon as it exists, not only in CPU tests.
3. **Then 8B and Flash, then the cleanup list below.**

How progress is reported (audit 09 UTC finding 2):
- `cont.md` and commit messages keep two counts apart: CPU tests passing, and checks in a real guest. The second count is 0 until item 1 passes.
- Breadth past one 0.6B request waits until item 2 passes. That covers paged 8B inputs, 257-request KV cases and Flash binding.

Two small items from the audit:
- Commit inside a turn. `flash`'s three one-hour turns from 06:30 ended at the limit with `nic.rs` uncommitted.
- Write `cont.md` times in UTC. Some `flash` entries carry UTC+8 times labelled as UTC.

Cleanup list from the 12 UTC review, by owner. It comes after item 2, except pure deletions, which never wait for a build (quotes 302 to 305).
- **`codex`:**
  - one capture and Image tool in `kernels/capture`, absorbing `serve/kernels` (4,208 lines), `serve/image` (5,528), the capture parts of `tools/offload` and `bootstrap/` (3,321);
  - `serve/training` and `serve/offload` out of `serve/`;
  - `platform/disk.rs` into `os/dev/disk`, leaving one NVMe entry;
  - the 41 surplus C ABI functions in prefix (14), checkpoint (10), placement (9) and weights (1);
  - the aliases `checkpoint_copy` and `wait_chain` in `dev/gpu/mod.rs`;
  - about 12 model facts out of runtime code (review 3.4);
  - `engine/model/` into `models/qwen3`, with the 11 `vllm_*.rs` files named by function;
  - dependency direction: 7 `os/dev` files take their types from `os/resources`; `execution.rs`, `program/flag.rs` and `mem/prefix/snapshot.rs` stop using `engine`; `os/resources` is recorded in `docs/engineering.md`.
- **`flash`:**
  - one CPU worker (`worker.rs`, `mailbox.rs` and the `Mailbox` in `processor.rs`), using UMWAIT where it uses `hlt` today;
  - one owner-loop file (`sched.rs`, `turn.rs` and `drive.rs` into `owner_loop.rs`), with `serve`, `drain` and `admit_ready` moved into `os/server`;
  - one Step representation (`gpu-step/step.rs`);
  - the C ABI in rows (5) and inputs (2), and the five `_of` policy entries;
  - the glob re-export and `#[path]` renames in `lib.rs`, `request_rows`, and the `#[path]` include of `tests/net.rs`;
  - `platform/{nic,net,net/stack,pci}.rs` into `os/dev/nic`;
  - tokenizer chosen by the Image, not by name;
  - `Layer` in `prompt.rs` into `models/flash`;
  - `serve/client.py`.

## Code and documents in open-source form (07:50 UTC on 11-15, quote 310)
The operator: "代吗文档都需要按照高价值开源项目整理". Code and documents are organized the way a high-value open-source project organizes them: a reader finds what the project is, its status, how to build and test it, and where each piece lives, from the root README in a few minutes; every directory says what it is; no link points at a moved or deleted file. The design, paper, story and benchmark settings stay as they are (quote 300); only how they are presented and found changes.

Stale now (read at 07:40 UTC):
- `README.md` describes M5 offload, `./modelos bootstrap`, the `c33f97a` pair and the old serve path.
- `docs/README.md` links `architecture.md` and `STATUS.md` (now in `docs/tmp`), `serve/core/README.md`, `serve/gpu-l1/generic/README.md`, `experiments/README.md` and `test-plan.md`, all moved or deleted.
- `docs/repo-layout.md` lists `serve/core`, `serve/gpu-l1`, `serve/eval` and `experiments`, none of which exist.
- `CONTRIBUTING.md` tells lanes to use private worktrees; quote 290 allows one tree on main only.
- `os/dev`, `os/mem`, `os/resources`, `kernels/` and `models/catalog` have no README.

The form, with owners:
1. **Root `README.md` (`flash`).** It has:
   - one paragraph on what ModelOS is;
   - the status in two or three lines, from the latest architecture review: what boots and what does not yet;
   - a quick start (`./modelos build`, `./modelos test ...`, and what each needs);
   - one layout table, one line per top-level directory;
   - links to design, engineering, getting started, contributing and license.
   No history. Measured numbers appear only as the paper states them, with a link to where they come from.
2. **`docs/README.md` (`flash`).** An index by reader, in which every link resolves:
   - users: getting started, environment, bring-up;
   - developers: engineering, repo layout, conformance, kernels;
   - research: design, `osdi/`, related work, `research/`;
   - project records: user-instruction, todo, `audit/`, `history/`;
   - `docs/tmp`: superseded documents, kept for reference.
3. **`docs/repo-layout.md` (`flash`).** The current tree, one row per directory, with its owner and its one public interface (quote 282). The root README table is a short form of it.
4. **`CONTRIBUTING.md` (`flash`).** It covers:
   - one tree on main, with no worktrees, clones, branches or stash (quote 290);
   - the build and test commands;
   - the commit style;
   - where the rules live.
5. **Module READMEs, one screen at most.** Every module directory under `os/`, `models/`, `kernels/`, `kernel/`, `eval/`, `bench/`, `tests/` and `tools/` has one. It says:
   - what the module does;
   - its one public interface;
   - what it depends on;
   - how to test it.
   Each owner writes its own:
   - `codex`: `os/image`, `os/mem`, `os/dev`, `os/resources`, `models/`, `kernels/`, `kernel/`;
   - `flash`: `os/engine`, `os/server`, `os/platform`, `os/boot`, `tests/`, `eval/`, `bench/`, `tools/`.
6. **Doc comments.** Public Rust items carry `///` doc comments, and each module file starts with a `//!` paragraph. A lane that rewrites a module puts the README and the doc comments in the same commit.
7. **`serve/`.** It empties into the target layout as its code is rewritten or deleted (quote 304), and no document presents it as current.
8. **Kept as they are:**
   - the coordinator files `docs/design.md`, `docs/osdi/`, `docs/todo.md` and `docs/user-instruction.md` (quote 300);
   - `results/` and all other raw data, which is never deleted and is indexed from `results/README.md`.

Order: wiring the entry (06 UTC review, item 1) stays first for both lanes. `flash` does items 1 to 4 right after its current commit, because those files mislead readers today (quote 304), then returns to the wiring. Items 5 and 6 go with each module as it is wired.

## Two lanes since 01:00 UTC on 11-15: one omp, one Codex (quotes 301 to 305)
The operator: "每个 workspace 一个 omp 一个 codex?" and "是切换到集群里面 workspace 里面跑的 codex 吧". The other two projects run the same way.
- **`flash` (omp):** B, E, `os/server` and `os/platform`, as below.
- **`codex` (Codex on the cluster login):** A, D, the build, `models/`, `os/image` and `os/dev/gpu`. It also takes C from `kv`: `os/mem`, `os/dev/disk`, and the GPU faults, access counters and BAR. `kv` stops after its running turn, and `codex` starts from the end of `ws/kv/cont.md`.
- The ownership table below follows: every `kv` row is now `codex`.
- The operator also said: "旧的会误导的不要关闭, 要拆掉丢掉. 你看看有啥不符合设计的都要删掉. 免得误导." and "不需要编译通过, 先清理不干净的东西". Old code and documents that could mislead are deleted outright, never switched off; cleaning comes before compiling.

## Since 23:40 UTC on 11-14: the C is out, write the new runtime in Rust (quotes 292 and 293)
The operator: "你去直接停下来所有的. 把 c 直接删除到 tmp 里面. 要求他们直接开始写新的, 不需要确保编译过. 把 c 直接删除到 tmp 里面, 仅仅作为参考. 从项目里面移动出去", then "所有不符合设计的, 要拆掉的东西也立刻删掉, 不需要注意是不是编译过".

- **Every C-family file left the tree** (`3594c717`: 205 files moved, 265 files of removed directories deleted; the 7 left are evidence headers under `results/` and one file in `docs/`). They are in `/workspaces/tmp/c-reference-2026-11-14/`, as working-tree copies with uncommitted edits included. That directory is a reference only: read it to port what the code did, and never copy it back. Git history holds the same files.
- **Deleted, because the design and `docs/engineering.md` name them for removal:** `serve/gpu-l1/`, `experiments/` (one-off code; their results stay in `results/`), `serve/gpu/` and the `serve/` symlinks into `experiments/`.
- **Write the new runtime directly, in Rust, in the target layout** (`os/`, `models/`). The tree is not expected to compile for now. Commit and push every step anyway (quotes 141 and 288). The smoke runs again once the Rust runtime builds.
- **Who writes what** (the ownership table above still applies):
  - `flash`: `os/engine`, meaning the one owner loop, the Step, the prompt pass with no per-layer host post or wait, CPU workers, and the policy hooks; `os/server`, meaning HTTP and SSE; `os/platform`, meaning boot glue and cores.
  - `codex`: `os/image`, meaning activation and binding; `models/`; in `os/dev/gpu`, launch, channels and page tables; the build.
  - `codex` (C, from `kv` since 01:00 on 11-15): `os/mem`, meaning objects, versioned state, Commit, prefix and placement; `os/dev/disk`, meaning the NVMe queues, tiers and Moves; in `os/dev/gpu`, faults, access counters and BAR.
- **Suspended by these quotes until the runtime builds again:**
  - "no lane ends a turn with edits that break the build";
  - "a directory moves only after its code builds";
  - the per-landing smoke.
- **Still in force:**
  - one tree, one kernel, one image and base;
  - raw data is kept;
  - no GPU kernels of our own;
  - no SHA;
  - no optimization or timing until the design is implemented and reviewed clean.

**Architecture review, 06 UTC on 11-15** (`/workspaces/.agent-state/lanes/REVIEW/review-2026-11-15T06.md`). Since 00 UTC, 184 commits:
- `start_kernel` and `role_fault` are defined in Rust (`os/platform/entry.rs`);
- the 34 undefined `mos_engine_instance_*` are gone;
- `serve/gpu-native` is taken apart;
- `kernels/capture/` is the capture root;
- `serve/net` is in `os/dev/nic`.

But the entry neither links nor reaches a model. It externs seven `role_*` shell symbols that the Linux build no longer compiles (`obj-y := head.o role-runtime.o`, an uncommitted change in the Linux tree). The boot stages only record names, and the registry stays empty, because only a test calls `create_image`. `Gpu::load` records metadata only, `run_batch` returns an error, and nothing outside `os/` tests uses `models::`. None of A to E is done.

The coordinator deleted 16 whole files whose targets are gone (`b2134a65`): `tests/owner.py`, nine `tests/test_*.py` of the moved C, `tools/test_system.py`, `tools/test_runtime.py`, `tests/kernel_gpu_moves.rs`, `tests/core/image_moves.rs`, `kernel/role/test_wait.py` and the `tests/omp` link. In order, by owner:
1. **Wire what is written to the entry; this comes first.**
   - `flash`:
     - give the seven `role_*` shell symbols a home in Rust, or build them, and commit the Linux tree's change;
     - boot stages that read the Image header page and call `create_image`;
     - define `mos_owner_ram_address` and `mos_role_ram_alloc`.
   - `codex`: `Gpu::load` runs the Program builders of `models/{flash,qwen3}` and sets `native`, so that `with_native` has a caller outside tests.
2. **`flash`**: the dead references inside `tests/test_framework.py`. One owner loop: `sched.rs`, `server/cycle.rs`, `turn.rs` and `drive.rs` fold into `owner_loop.rs`, and `pass_once` drives the NIC, HTTP and the Step. Also:
   - `os/dev/nic` and `os/server/text` join `modelos-core`;
   - drop the 55 `extern "C"` exports that have no C caller in `owner.rs`, `policy.rs`, `rows.rs`, `mailbox.rs` and `inputs.rs`;
   - remove the `objects` and `mailbox` aliases;
   - make the runlist priorities and preemption write the hardware;
   - after item 1, delete the unbuilt `init/modelos_role/*.c` in the Linux tree.
3. **`codex`**: one capture and Image tool. `kernels/capture/` stays; `serve/kernels`, the capture and link parts of `tools/offload`, and `serve/image` fold into it or go. Also:
   - move `serve/training` to `tools/` or `models/`, which empties `serve/`;
   - drop the 36 exports that have no C caller in `mem/prefix`, `checkpoint.rs`, `placement` and `commit.rs`;
   - remove the `checkpoint_copy` and `wait_chain` aliases;
   - read the remaining model facts from the Image, with no tokenizer chosen by name;
   - `os/dev` takes its types from `os/resources`;
   - wire the faults, access counters and BAR into the owner loop.

**Architecture review, 00 UTC on 11-15** (`/workspaces/.agent-state/lanes/REVIEW/review-2026-11-15T00.md`). With the C gone, the Rust runtime is a set of libraries with no entry that runs:
- `kernel/role/runtime.rs` only re-exports `modelos_core`;
- `head.S` calls `start_kernel` and `role_fault`, and Rust defines neither;
- 62 of the 76 `extern "C"` symbols Rust declares are defined nowhere;
- none of A to E is done.

The coordinator deleted the review's items 1 and 4, which need nothing first: 59 files of tests, fixtures and probes of the moved C, plus runtime Rust that nothing built (`os/engine/role/`, `kernel/role/{gpu,capacity,training}.rs`, `serve/hw/runtime/`, `serve/offload/image-moves.rs`). The rest, by owner:
- **`flash`**:
  - item 5, one owner loop with the entry `head.S` needs: fold `os/server/owner.rs`, `os/engine/drive.rs`, `os/engine/owner.rs` and `registry` into `os/engine`, define `start_kernel` and `role_fault`, and replace the 34 undefined `mos_engine_instance_*` with Rust calls into `models/`;
  - item 6, one Step representation;
  - item 9, rename the strata symbols;
  - item 10, call `route` and `batch` from the Rust owner, and add `fill`, `observe` and `plan`;
  - item 11, runlist priorities, compute preemption and a runlist per copy engine, and put the semaphores to use;
  - move `kernel/role/wait.rs` into `os/platform`, so that UMWAIT is built into the runtime;
  - move `serve/net` to `os/dev/nic`;
  - item 12, move `os/objects.rs` and `os/training.rs` into `os/engine`.
- **`codex`**:
  - item 2, take apart the `serve/gpu-native` shell crate: tests of `models/qwen3/native` move to `tests/`, the rest goes;
  - item 3, one capture tool;
  - item 7, model facts from the Image, a Flash catalog entry, and no single-graph limit in `tools/build.py`;
  - item 8, dependency direction: shared types sit where `os/dev` can depend on them;
  - item 11, put the faults, access counters and BAR to use in the owner loop;
  - the model side of item 5: Step builders in `models/flash` and `models/qwen3`.


## Before any optimization: correct architecture, clean code (21:10 UTC on 11-14, quotes 285 and 286)
The operator asked: "代码和功能咋样了? 要不要清理? review 了设计混乱程度和 match 吗". Then: "我们是不是有定时跑的任务? 也要审查软件架构和代码质量? 开始优化之前必须确保架构正确, 代码干净, 清理掉不用的".

What the code holds at 21:00 UTC, counted with `git ls-files`:

| Area | Rust | C | Python |
|---|---|---|---|
| `os/` | 14.7k | 7.0k | 0.6k |
| `models/` | 2.5k | 0.3k | 1.9k |
| `serve/` | 26.9k | 24.7k | 38.3k |

- Since this morning Rust has grown by about 14k lines, while C stayed near 30k. The new Rust was built beside the old C, and most of that C is still there. The landing rule is that each piece deletes the C it replaces in the same change; that part is behind.
- Four owner loops are still in C: `serve/core/engine.c` (1,144 lines), `serve/offload/model.c` (2,232), `serve/engine/native-owner.c` (2,270) and `serve/engine/native-vllm-owner.c` (217). They sit beside the Rust engine in `os/engine`.
- `serve/offload/prefill.c` (1,736 lines) still holds the per-layer host posts and waits of the prompt pass. How busy the GPU is during the prompt pass has never been measured (see "After the 21 UTC audit").
- 35 files under `serve/` carry an engine name (`strata`). There are none under `os/`.
- `serve/kernels` (17k lines of Python), `serve/gpu-l1` and `bootstrap` are three capture paths.

So:
1. **Optimization starts only when** the architecture review reports every design piece done, and its cleanup list is empty. Until then no lane tunes or times anything; the function smoke keeps running.
2. **A review of the software architecture and code quality runs every six hours.** It runs at 00:41, 06:41, 12:41 and 18:41 UTC, from `/workspaces/.agent-state/lanes/REVIEW/review-loop.sh`: a fresh `claude -p` with the Agent tool disallowed, beside the detour audit, whose prompt stays fixed (quote 219). It writes `REVIEW/review-<UTC hour>.md` with four parts: design match per piece and per mechanism, duplication and dead code, layout and coupling, and a cleanup list per owning lane. The first one ran at about 21:10 UTC on 11-14. The coordinator checks each review, and moves its cleanup steps into the lanes' lists here.
3. **Cleanup is landing work, now.** Each lane deletes the old C that its Rust has replaced, starting with the largest. Owner loops: `flash` (B) folds the C loops into `os/engine`, and `codex` moves the native Qwen path onto it, then both delete the C loops. Capture paths: `codex` keeps one. Code nothing calls is deleted by whoever owns it. Git keeps history; raw data stays.

**First architecture review, 21 UTC on 11-14** (`/workspaces/.agent-state/lanes/REVIEW/review-2026-11-14T21.md`; the coordinator spot-checked three findings). None of A to E is done, so optimization stays off. The cleanup list, each item with its owner, starting with what can be done now:

| # | Cleanup | Removes | Owner | First needs |
|---|---|---|---|---|
| 1 | Build `os/` as one crate. Today `serve/core/kernel.rs` and `serve/core/src/lib.rs` both pull `os/image`, `os/mem`, `os/engine` and `models` in through `#[path]`, so the image holds two copies of their types and static state. `serve/gpu-native` pulls in `os/mem/state` a third time | part of `kernel.rs` (642 lines) | `codex` | nothing |
| 2 | One prefix cache: delete `PrefixCache`, `SLOTS` and `PREFIX_TOKENS` in `serve/core/src/objects.rs`, and use `os/mem/prefix` | unknown | `kv` | nothing |
| 3 | Delete probes nothing calls: `serve/hw/observer.c`, `capacity-probe.c`, `remap-*`, `m3/diff.py`, `m3/pte_capture.py`; plus `serve/prepare_model.py` (owner `codex`) | 575 lines | `flash` | nothing |
| 4 | Delete the three symlinks in `serve/` that point into `experiments/`, and `serve/gpu/`, which holds only a README | — | `flash` | nothing |
| 5 | Model facts from the Image, in the 8 places of review section 3.4 (`os/image/layout.rs`, `os/platform/service.c`, `native-vllm-owner.c`, `vllm_linear.rs`, `vllm_embedding.rs`, `loss.rs`, `instance.h`, `build.py`) | small; it is part of finishing A and D | `codex` (`objects.rs`: `kv`) | nothing |
| 6 | Rename the `strata` and `flash` symbols under `os/` to what they do | — | each file's owner | do it with item 7 |
| 7 | One owner loop in Rust in `os/engine`, replacing `engine.c`, `native-owner.c`, `native-vllm-owner.c`, `native-relocation.c`, `native-image-binding.c`, `model.c` and `prefill.c` | about 8,500 lines of C | `flash` (B, the loop and `prefill.c`), `codex` (the native Qwen path) | B's Programs join on the device, and the smoke stays at r11 or better |
| 8 | One CPU worker entry: `role-step.rs`, `role-experts.rs`, `offload/native.rs` and `mailbox.rs` into `os/engine/worker.rs` | 1,141 lines | `flash` | with item 7 |
| 9 | One capture tool, out of `serve/kernels`, `serve/gpu-l1`, `bootstrap`, `serve/hw/m3` and `tools/offload`; the runtime parts of `gpu-l1/generic` move to `os/dev/gpu` | thousands of lines | `codex` | the kept tool rebuilds every capture input that `inputs.json` names |
| 10 | Delete the `serve/core/strata-*.c` recorder fragments nothing calls | 1,839 lines | `codex` | confirm the recorder outside the tree reads none of them; if it does, move them into the one capture tool |
| 11 | The missing mechanisms: access counters, runlist priorities and preemption, BAR with NVMe peer-to-peer, replayable faults put to use | new code | `kv` (faults, counters, BAR), `flash` (runlists, preemption) | nothing |
| 12 | Move the rest of `serve/` into the target layout (about 63,000 lines, a move only) | — | each owner | item 7 |

**Where tests live (decided, review 3.1):** a module's unit tests stay beside it (Rust `#[cfg(test)]` modules and `*_tests.rs`). Fixtures, probes, job runners and tests that span modules go to `tests/`. So the 146 test files in runtime directories split by that line, and each owner moves its own share when it next touches the directory.

**Workspace inventory, 22 UTC on 11-14** (`/workspaces/.agent-state/lanes/REVIEW/inventory-2026-11-14.md`; quote 290: "不新建 worktree, 不能 clone, 不能有多个编译产物"). The coordinator deleted the paths the inventory found safe, about 2 GB. Each deletion is listed in `/workspaces/modelos/evidence/cleanup-2026-11-14/deleted.tsv`, and their small files were kept there. The large copies come from the build and the job framework, so they are fixed at the source:
- **`codex`: no second copy of a model's data.** `core/mtp-build/model-disks/flash.raw` (83 GB on disk) is a second physical copy of the Strata pack with two small parts appended (`serve/build.py:148`). Attach the pack read-only and the parts as their own small disk, then delete the copy.
- **`codex`: one place for compiled output.** The ignored cargo targets inside the tree (`serve/{gpu-native,core,hw/runtime,net}/target`, 1.3 GB) duplicate the build directory's targets; build into `/workspaces/core/mtp-build` only.
- **`codex`: one Image per model, one boot base.** The older Images (`modelos/assets/qwen3-8b-native-image-vllm032-r1`, `qwen3-0.6b-native-image-upstream-r2`, `uefi/qwen3-8b-image-r2`; 32.7 GB) and the older boot bases (`modelos/assets/native-capacity-boot-r2`, `core/native-capacity-boot`) go. First move `tests/test_native_descriptor.py` onto the current Images; the coordinator then keeps their small metadata in the evidence area and deletes them.
- **`flash`: no copies per submission or per run.** When the inventory began, `/var/tmp/modelos-timing` held 198 GB, from copies taken per submission, and the g485 root disk reached 93%; kubelet evicts near 90%. It also holds a copy of the repository with its own `.git`.
  - Keep one local copy of the inputs the timed jobs read, and copy no repository into it.
  - Remove the per-submission snapshots.
  - New job directories record the build number and commit of the kernel and inputs, instead of a copy of `bzImage`, init and objects. Existing job directories stay as they are, since they are raw data.
- **Coordinator, after a closer look:** unit-build directories that hold unique result files (`m6/unit-native-*`, `core/unit-*`), the second kernel builds (`core/producer3`, `kexec/build-state-cost-linux-2`) and the older text components (`core/text-models-r1`, `serve/text-build`). For each, keep its small files in the evidence area, then delete the build output. Raw evidence (`logs/audit/…`, `modelos/assets/offload-original-worker-r2`, `uefi/lifecycle-checkpoint-r1.raw`) stays.

## Who owns which code (09:55 UTC on 11-14, quotes 270 and 271)
The operator: "不要互相等等", and "明确记录, 以后建议每个 lane 负责一部分代码. 所有 research 都生效". The operator suggests that each lane own one part of the code, so its piece seldom needs another lane's part and no lane waits for another. The table is that suggestion; lanes change it by agreement.

| Lane | Owns |
|---|---|
| `codex` (A, D) | `serve/image/`; `serve/core/src/image.rs` and `serve/core/src/image/`; `serve/platform/image.c` until its algorithm is in Rust; `serve/engine/`; `serve/gpu-native/` except the files listed for `dma` and `kv`; `bootstrap/`; the build (`serve/build.py`, `kernel/role/build-runtime.sh`) |
| `dma` (B) | `serve/hw/`; `serve/core/src/step.rs`, `step_tests.rs` and `worker.rs`; the Flash owner loop while it moves to Rust: `serve/core/engine.c`, `serve/offload/model.c` and `model.h`, and the window, prefill and graph files in `serve/offload/`; `serve/gpu-native/src/dma.rs`, `copy.rs`, `channel.rs` and `launch.rs` |
| `kv` (C) | `serve/memory/`; `serve/cache/` (the prefix cache); `serve/core/src/memory.rs`, `objects.rs`, `disk.rs` and `disk_extents.rs`; `serve/gpu-native/src/checkpoint.rs`, `checkpoint_copy.rs` and `commit.rs`; the checkpoint and state files in `serve/offload/` (`checkpoint-*`, `state-*`, `prepare.py`); `tools/offload`; `serve/platform/restore.c` |
| `flash` (E) | `eval/replay/`; `os/engine/policy/` (the C mechanism and the Rust hooks); `eval/workers/`; `bench/`; the test framework (`tests/test_framework.py`, `tests/owner.py`); the READMEs; `docs/` except the coordinator's files (`docs/design.md`, `docs/osdi/story.md`, `docs/todo.md`, `docs/user-instruction.md`); removing superseded trees |

A file not in the table belongs to the lane whose piece it serves. The lane that takes one says so in COORDINATION.md.

Why this split, from the last two hours of commits:
- `serve/offload/model.c` was changed by all four lanes (nine commits), `kernel/role/build-runtime.sh` by all four, and `serve/build.py` by three.
- At 09:23 flash's full-image build failed on uncommitted edits in `serve/image/strata_data.py` (line 201, `with payload.open('rb') as source`, shadows the dict built at line 187). Flash then reported that its build "has to wait for NativeA's refactor to land". Sixteen files in the one tree were uncommitted.
- The GPU is a small wait while no speed tests run: three jobs between 08:00 and 09:40, each under five minutes.

How the shared spots work:
- **`dma` restructures `model.c` and `engine.c`.** Other lanes change them as their pieces need and say so in COORDINATION.md.
- **The build is `codex`'s.** Since `cd5441fa` it finds each module and its tests by directory, so most moves need no build-script edit.
- **`mod` lines in a crate's `lib.rs`** are one-line entries any lane adds for its own module.
- **Every lane builds whatever is in the one tree, including the other lanes' uncommitted edits.** So each step is committed and pushed as soon as it builds (the standing rule "commit and push every step"), and no lane ends a turn or starts a long step with edits in the tree that break the build.
- **No lane waits on another.** If your piece needs a change in another lane's part, make the smallest change yourself, say so in COORDINATION.md, and carry on; the owner reviews it at its next turn. If a lane's edits break your build, write the exact file and line to that lane's `resume-msg.md`, then work on the parts of your piece that need no full build.


**Relaxations kept after quotes 287 and 288** (the operator's own words are never relaxed; another rule is relaxed only when it blocked work):
- The code ownership table is the operator's suggestion ("建议", quote 271), so `model.c`, `engine.c` and the build are open to every lane. The stricter version blocked work: on 11-14 at 14:08 `flash` found the Flash decode fault in `model.c` and only reported it, "Both files are DMA's" (`6b649a33`).
- `AGENTS.md` lets code, documents and scripts be deleted (quote 265: "旧的不合理的删掉"), and allows one Image disk per model (`docs/design.md`; the three-model smoke needs them).
- `docs/engineering.md` has no counting tool for bad practice (operator, 11-13: no fixed linters).
- The sections removed on 11-14 at 12:10 were stale orders from before the landing; they are in git history.
All other rules relaxed in `a185e636` are restored.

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

## Scenes on large GPUs such as B300 (01:30 UTC on 11-15, quotes 307 and 308)
The operator asked, "对于什么场景有用现在? 对于大的模型on b300 呢", and, after the coordinator's answer, "几个场景也得记录一下". Recorded here as scenes for work after the landing. They change neither the story nor the paper.

On one B300 GPU (288 GB HBM; eight per host, linked by NVLink) a large model usually fits whole in device memory. So the offload gain measured on the 32 GB RTX 5090 shrinks, and the steady decode of one large model is expected to be level with the strongest engines, since the kernels are the same production kernels. Three scenes keep the OS's advantage, and it grows with the size of the GPU and the model:
1. **Many models on one large GPU.** Many mid-size models share one 288 GB GPU through one VRAM budget, with fast parking and activation. This is the headline scene, models per GPU at the same SLO; a larger GPU holds more models.
2. **Long context and agent load.** Here the KV cache is the bottleneck. It moves in tiers across device memory, host memory and NVMe, and the OS owns the placement and the copy engines.
3. **Cold start and activation of hundreds of GB of weights.** Loading takes a larger share of the time. The OS lays the Image out directly in memory and streams from NVMe to the GPU peer to peer, so the gain grows with the model.

Needed first: several GPUs (feature item 9: one owner per device and Steps across devices), and a fresh capture of the GPU bring-up and the kernels on B300, a data-centre Blackwell part (feature item 8). One ModelOS guest per GPU through passthrough works as it does now.

## After the landing: at most ten key numbers, from standard experiments (quote 276)
The operator: "先把设计实现做好", then "做好之后, 我们只需要 10 个以内的 kill 数字, 但是誓言要规范" (voice input: "killer 数字", "实验要规范").

Nothing here starts before the design is implemented.

The ten numbers below are the measurement list. The paper's story and claims stay as the frozen story states them (quotes 190 and 191); nothing is put to the operator as a question (quotes 297 and 298). Each comes from one scene against its strongest baseline:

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

## Architecture first (07:30 UTC on 11-14, quote 261: "我们是不是把这个架构做好更好? 不然优化太慢了. 这周看起来没进展")
This week went into tuning and re-measuring on a structure that departs from `docs/design.md` in the places listed in the next section. From now on every lane builds one piece of the design's architecture.


| Piece | Governing design sentence | Done when | Lane |
|---|---|---|---|
| **A. Models bound at activation** | "An Image is what a model starts from … An Instance is a running model"; "Activating a model is itself a Step of disk and DMA Ops" | One build serves Qwen3-0.6B, Qwen3-8B and Flash. In one boot, each is activated from its own Image disk and parked again, with no rebuild | `codex` |
| **B. A device-driven Flash Step** | "Inside a Step everything dynamic is data … which rules out posting work per layer from the owner"; Join `resident`: "no host rendezvous, decided on the device"; "semaphores at rendezvous"; "Rows are data, so any mix of Requests … runs on one Program" | Prompt and decode passes run as Programs with patch points. The device decides hits and the split, with no per-layer host wait in the pass. Several requests share one Program | `flash` (from `dma`, 19:10 UTC on 11-14) |
| **C. Versioned state and tiers** | "A Step writes shadow state and `Commit(n_keep)` … prompt checkpoints and parking all use it"; "Tiers are VRAM, pinned RAM and disk … `Move` is a batched Op overlapping compute, published at its fence" | A request that shares a prefix with an earlier one skips that prefix. Checkpoints move between VRAM, RAM and NVMe and come back. Experts stream from NVMe under a RAM limit | `codex` (from `kv`, 01:00 UTC on 11-15) |
| **D. Any shape** | M6: "Qwen served with kernels launched for any batch size and prompt length" | 8B and 0.6B serve any prompt length and batch through native composition | `codex`, after A |
| **E. Step replay and policy tables** | "Step replay: … a recorded event log replays on a null GPU with a cost table; scheduling, batching and placement changes are then evaluated in CPU minutes"; "Policies produce tables. Hooks `fill`, `observe`, `plan`, `route`, `batch`" | A recorded Flash or 8B run replays on the CPU and predicts its first token and per-token time, close enough to rank policy changes. `route` and `batch` are wired and read by the mechanisms | `flash` (omp), with designs reviewed by a Codex lane |

E is what makes later optimization fast: a change is ranked in CPU minutes before it costs a GPU run.


## Shared resources: the lanes settle them among themselves
The lane sections from before the landing (priorities of 06:00 and the old per-lane lists) were removed at 12:10 UTC on 11-14 (quote 284); git history keeps them.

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

## All lanes
Stop processes by their exact pid: a broad `pgrep | kill` once stopped another lane's guest (omp Turn 346).

## Coordinator (advisor)
- Every hour: read the lanes' `cont.md`, their results and the coordination file; adjust goals and lists here; message a lane only to steer it.
- Draft the paper sections that need no results: background, design, implementation and related work. They come from `docs/design.md` and `docs/osdi/plan.md`, and go to the operator in batches (quote 243). Result sections wait for the final pass.
- The final standard pass: every paper table once, after the lanes' items land.
