# ModelOS todo

The coordinator acts as the lanes' advisor. It sets each lane's goal and ordered todo here, and it is the only one who edits this file. The operator's words (quote 244): "尽可能不需要向你申请和协调, 你要给他们准备好 todo … 你作为 advisor, 去 steer 和管理他们, 给他们设置目标和 todo … 多个的话让他们自己想办法协商".

- Lanes work down their list without asking the coordinator.
- When a lane finishes an item, it takes the next one and says so in its `cont.md`.
- The rules are only the operator's own: `AGENTS.md`, `docs/user-instruction.md`, and the shared Workspace rules. The shared rules sit in `/workspaces/.agent-state/codex/AGENTS.md`, which links to `workspace-rules.md`.
- Among the shared rules, "Batch, then confirm once" (quote 243) means:
  - finish every piece, checking each one only on what it touches;
  - run the full measurement once at the end;
  - dry-run every job before you submit it.

## Shared resources: the lanes settle them among themselves
- **The GPU.** There is one, held through `flock /workspaces/gpu.lock`, which `./modelos bench run` and `./modelos test` take.
- **The build.** Builds go through `flock /workspaces/core/mtp-build.lock`.
- **Coordination file:** `/workspaces/.agent-state/lanes/ws/COORDINATION.md`. A lane that needs something from another lane writes it there with its lane name and the time, and the other lane answers there. That covers a change in a file the other lane works on, a long hold on the GPU, or an interface. Agree among yourselves.
- **Who works where** (since 05:25 UTC on 11-13, quote 247):
  - `dma`: `serve/offload`, `tools/offload`, `serve/hw/` and `serve/gpu-native/src/dma.rs`;
  - `codex`: `serve/gpu-native`, except `dma.rs`;
  - `flash`: `bench/` and `serve/eval/`.
  Lanes may change this split by agreement in the coordination file.
- **Model weights stay outside the boot image.** Each model is its own model Image on its own disk, loaded at activation (`docs/design.md` lines 23 and 553).

Since 05:25 UTC on 11-13 the high-priority work runs on the two Codex lanes, as the operator asked (quote 247: "高优的让 codex 来"):
- `dma` takes the Flash prompt path;
- `codex` keeps Qwen3-8B;
- `flash` (omp) takes the supporting items.

## dma (Codex, gpt-6.1-sol): Flash first token at Strata's level, through the CPU share, the compute and the copies
The single-model floor table now reads 681.67 ms for ModelOS against 186.47 ms for Strata on `flash-sharegpt-1client`. `serve/offload` and `tools/offload` are now this lane's, together with `serve/hw/` and `serve/gpu-native/src/dma.rs`.

Done:
- the copy-engine overlap probe: the pair took 20.00 ms against 31.97 ms run separately, one sample per arm (`b2d22215`);
- the persistent copy-engine transfer (`1889b53f`);
- native residency moves through the copy engine (`5d04e9c3`).

The fifteenth audit (`audits/detour-2026-11-13T03.md`) is the starting evidence.

0. **First, compare the code and architecture of the two prompt paths** (operator quote 249: "是不是 flash 这个要多去分析一下代码和架构差异?"). Read Strata 0.1.45.3's prompt path and ModelOS's side by side, from the HTTP request to the first token: Strata's `src/prefill/prefill.cpp`, `src/core/expert_cache.cpp`, `kernels/` and `serve/server.py`, against our `serve/offload/prefill.c`, `serve/offload/model.c` and `serve/gpu-native/src/dma.rs`. Write `experiments/flash-path/strata-vs-modelos.md`. It holds one table row per difference, each naming the file and line on both sides, what each side does, and the measured or estimated cost. Cover at least these:
   - chunking and the layer loop;
   - the number of runs, launches and sync points per prompt;
   - how routing is read back;
   - the Expert cache and residency policy;
   - the CPU share;
   - how copies are issued, ordered and overlapped;
   - PLE and the per-request reset;
   - what Strata does before the first token that we do later, or the other way round.
   Items 1 to 3 below are examples of such differences. The table may reorder them or add others; take them in the order of their cost. Use the existing captures and logs, and run no new job unless a row needs one number.
1. **Make the CPU share follow Strata's `prefill.cpp` lines 219 to 262, line by line.**
   - **Split.** Code gives the CPU c/(c+g): `prefill.c` line 557, `ratio8 = 8*c/(c+gn)`. Strata gives it g/(c+g). With c = 47.9 us and g = 159 us, that is 0.77 where we take 0.23.
   - **When the share is on.** Code compares per-layer sums and shares only when the GPU is cheaper (line 552). Strata compares per-Expert means and shares only when the CPU is cheaper (c < g).
   - **What g is.** g is GPU time per Expert, counting GPU wait only. Today it is total run wait divided by copies, about 2.2 copies per Expert, with the CPU's own time inside the window.
   - **Concurrency.** The CPU and GPU must run at the same time. The `PF_SEM_X` acquire belongs only before the combine that reads the CPU output, not before every Expert copy in the run. The deadlock of `cab5aa95` came from that dependency, and `ead8e880` reverted it.
   - **Check.** Strata's own share changes the output bytes compared with share-off, and a split that adapts can differ from run to run. So identical tokens across runs is not the test. Check correctness the way the standard scenes do, and make sure `PREFILL_TIME` is printed.
   - **Baseline.** The shipped share is now a fixed 450 per mille (`3ef196e3`): 648 against 738 ms median for share-off, a 12.2% gain, with 5 of 5 prompts identical across runs. It came from the reversed formula. Run the 3+3 A/B of Strata's split against it.
2. **Find where the roughly 270 ms of prompt compute goes, and cut it.**
   - A regression of `gpu_wait` on copies over 270 share-off prompts gives an intercept of 274 ms and 0.105 ms per copy. g70 with no copies gave 261 to 271 ms.
   - With the `PF_MEASURE=2` timestamps, total it by kernel class: 49 runs, about 6,000 launches, and PLE.
   - Compare that against the kernel time in Strata's prompt window from `bench-strata-capture-1794515318174973043`.
3. **The prompt copy rate.** The copy engine reads real Expert sources at 48.8 GB/s (`4b9b550f`), but inside a prompt, copies run at about 13 GB/s. Warm blocks reach 42 to 47 GB/s on the same build (`ROLE_FLASH_COPY_BENCH`), and Strata's median is 48.4 GB/s. The ordered transfers named at `prefill.c` line 167 are the first candidate.
4. Use the copy engine for model activation and weight streaming, agreeing with `codex`.
5. At the end, run `flash-sharegpt-1client` and `flash-sharegpt-4clients` in full, once.

## codex (Codex, gpt-6.1-sol): Qwen3-8B at the level of vLLM and SGLang
**First ModelOS 8B numbers, 06:16 UTC on 11-13** (`95c5900c`, `core-qwen8b-codex-native-vllm032-r6`; 5 repeats per shape, 80 requests at B16). Against stock vLLM (`core-qwen8b-codex-vllm-reference-r1`):

| Shape | Time to first token, ModelOS / vLLM | Time per token, ModelOS / vLLM |
|---|---|---|
| 128/128 B1 | 19.15 / 17.76 ms | 11.55 / 10.16 ms (0.88x) |
| 2048/128 B1 | 150.13 / 153.65 ms | 11.68 / 10.28 ms |
| 128/128 B16 | 275.65 / 151.92 ms | 12.88 / 11.12 ms |

Items 1 to 3 are done or superseded by these runs. Next, take the per-token overhead that is not kernel work: the frame upload (`b946d925`) and the bank validation (`2ac1a455`). Then the B16 first token, then item 4.
1. Close the semaphores with the one r3 A/B, `core-flash-qwen-codex-semaphore-r3-spin`, once the share deadlock is gone.
2. **Get the first ModelOS 8B number.** As soon as the external model-disk loader works, run one 128/128 B1 on 8B from the production entries.
   - Before it, do only the identity and ABI work that the no-SHA rule forces (quote 140).
   - Do the remaining cleanups after the number.
3. Run the clean `qwen3-8b-modelos` baseline once.
4. Compare kernel by kernel against vLLM with the fixed native clock. Then fix the slowest kernels, checking each fix only on the shapes it touches.
5. Then Qwen3-0.6B at large batch.
6. At the end, run `qwen3-8b-modelos`, `qwen3-8b-vllm` and `qwen3-8b-sglang` in full, once.

## flash (omp, local-large): supporting items
This lane keeps `bench/` and `serve/eval/`. `serve/offload` and `tools/offload` passed to `dma` at 05:25 UTC on 11-13. Let any chain already running finish, and record it as a diagnostic.
1. **Correct the "copies are 100% of the wait" reading** in `experiments/flash-path/README.md` and `docs/osdi/single-model-floor.md`. The 0.159 ms per copy is 592 / 3717 multiplied back, so it proves nothing. The two parts are about 270 ms of compute and about 0.1 ms per copy. Withdraw the 714 against 816 ms result as well: it was measured while the CPU read stale input.
2. **Make a running job keep its build.** Build into a new directory and switch a link, so that a rebuild cannot remove files under a job that is running.
3. **Fix the 57 ms reset zero-fill** on the data side. The bounded count under-cleared and was reverted (`b2ed2151`): the zero spans are not the QSA banks, and no quotient recovers their stride.
   - Read Strata's state layout and make `serve/image/strata_data.py` emit, for each zero span, its region, cells and stride.
   - Then agree the `prefill.c` side with `dma` in COORDINATION.md.
3a. **Put the 8B rows in the floor table** from Codex's receipts (`core-qwen8b-codex-native-vllm032-r6` against `core-qwen8b-codex-vllm-reference-r1`). Do the same for the SGLang 8B row once its reference run exists. Check that `./modelos bench report single-model-floor` renders them.
4. Keep the bench framework working for the other lanes: `./modelos bench` and its dry-run, the tables, `ARTIFACT.md`.
5. The final standard pass, when the coordinator starts it: every paper table once.

## Coordinator (advisor)
- Every hour: read the lanes' `cont.md`, their results and the coordination file; adjust goals and lists here; message a lane only to steer it.
- Draft the paper sections that need no results: background, design, implementation and related work. They come from `docs/design.md` and `docs/osdi/plan.md`, and go to the operator in batches (quote 243). Result sections wait for the final pass.
- Storage: the expansion of the `/workspaces` volume waits for the operator's word.
- The final standard pass: every paper table once, after the lanes' items land.
