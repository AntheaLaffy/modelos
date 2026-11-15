# todo parts superseded on 2026-11-15

Moved out of `docs/todo.md` at 17:15 UTC on 11-15 (quote 304). They hold the 21 UTC, 00 UTC and 06 UTC architecture reviews, the 21:00 code count and the 22 UTC inventory. The 12 UTC review and the sections above them in the todo replace them. Kept for reference only.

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


**Workspace inventory, 22 UTC on 11-14** (`/workspaces/.agent-state/lanes/REVIEW/inventory-2026-11-14.md`; quote 290: "不新建 worktree, 不能 clone, 不能有多个编译产物"). The coordinator deleted the paths the inventory found safe, about 2 GB. Each deletion is listed in `/workspaces/modelos/evidence/cleanup-2026-11-14/deleted.tsv`, and their small files were kept there. The large copies come from the build and the job framework, so they are fixed at the source:
- **`codex`: no second copy of a model's data.** `core/mtp-build/model-disks/flash.raw` (83 GB on disk) is a second physical copy of the Strata pack with two small parts appended (`serve/build.py:148`). Attach the pack read-only and the parts as their own small disk, then delete the copy.
- **`codex`: one place for compiled output.** The ignored cargo targets inside the tree (`serve/{gpu-native,core,hw/runtime,net}/target`, 1.3 GB) duplicate the build directory's targets; build into `/workspaces/core/mtp-build` only.
- **`codex`: one Image per model, one boot base.** The older Images (`modelos/assets/qwen3-8b-native-image-vllm032-r1`, `qwen3-0.6b-native-image-upstream-r2`, `uefi/qwen3-8b-image-r2`; 32.7 GB) and the older boot bases (`modelos/assets/native-capacity-boot-r2`, `core/native-capacity-boot`) go. First move `tests/test_native_descriptor.py` onto the current Images; the coordinator then keeps their small metadata in the evidence area and deletes them.
- **`flash`: no copies per submission or per run.** When the inventory began, `/var/tmp/modelos-timing` held 198 GB, from copies taken per submission, and the g485 root disk reached 93%; kubelet evicts near 90%. It also holds a copy of the repository with its own `.git`.
  - Keep one local copy of the inputs the timed jobs read, and copy no repository into it.
  - Remove the per-submission snapshots.
  - New job directories record the build number and commit of the kernel and inputs, instead of a copy of `bzImage`, init and objects. Existing job directories stay as they are, since they are raw data.
- **Coordinator, after a closer look:** unit-build directories that hold unique result files (`m6/unit-native-*`, `core/unit-*`), the second kernel builds (`core/producer3`, `kexec/build-state-cost-linux-2`) and the older text components (`core/text-models-r1`, `serve/text-build`). For each, keep its small files in the evidence area, then delete the build output. Raw evidence (`logs/audit/…`, `modelos/assets/offload-original-worker-r2`, `uefi/lifecycle-checkpoint-r1.raw`) stays.

