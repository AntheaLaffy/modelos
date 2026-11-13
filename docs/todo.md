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
- **Who works where:**
  - `flash`: `serve/offload`, `tools/offload`, `bench/` and `serve/eval/`;
  - `codex`: `serve/gpu-native`, except `dma.rs`;
  - `dma`: `serve/hw/` and `serve/gpu-native/src/dma.rs`.
  Lanes may change this split by agreement in the coordination file.
- **Model weights stay outside the boot image.** Each model is its own model Image on its own disk, loaded at activation (`docs/design.md` lines 23 and 553).

## flash (omp, local-large): Flash first token at Strata's level
The single-model floor table now reads 681.67 ms for ModelOS against 186.47 ms for Strata on `flash-sharegpt-1client`.

Done:
- the `--dry-run` option (`ddd278dc`);
- CPU-only jobs no longer hold the GPU lock (`d3847f38`);
- the share deadlock was reverted (`ead8e880`), and the share is off by default (`855f4ef3`).

The 714 against 816 ms result is withdrawn. It was measured while the CPU read the previous layer's input, and only 41.2% of tokens matched the share-off output.

The fifteenth audit (`audits/detour-2026-11-13T03.md`) checked `serve/offload/prefill.c` at 05:02 against Strata. Two parts of the share are the reverse of Strata's:
- the split, at line 557;
- the on/off condition, at line 552.

1. **Make the CPU share follow Strata's `prefill.cpp` lines 219 to 262, line by line.**
   - **Split.** Code gives the CPU c/(c+g): `ratio8 = 8*c/(c+gn)`. Strata gives it g/(c+g). With c = 47.9 us and g = 159 us, that is 0.77 where we take 0.23.
   - **When the share is on.** Code compares per-layer sums and shares only when the GPU is cheaper (`share_gpu_ns < share_cpu_ns`). Strata compares per-Expert means and shares only when the CPU is cheaper (c < g).
   - **What g is.** g is GPU time per Expert, counting GPU wait only. Today it is total run wait divided by copies, about 2.2 copies per Expert, with the CPU's own time inside the window.
   - **Concurrency.** The CPU and GPU must run at the same time. The `PF_SEM_X` acquire belongs only before the combine that reads the CPU output, not before every Expert copy in the run.
   - **Check.** Run one prompt in auto mode twice: the outputs must match token for token, and `PREFILL_TIME` must be printed. That takes seconds of guest time. Then run the 3+3 A/B, auto against off.
   - Fixed shares such as 450 per mille are not Strata's method. Run none.
2. **Find where the roughly 270 ms of prompt compute goes.**
   - A regression of `gpu_wait` on copies over 270 share-off prompts gives an intercept of 274 ms and 0.105 ms per copy. g70 with no copies gave 261 to 271 ms. That is already more than Strata's whole first token.
   - With the existing `PF_MEASURE=2` timestamps, total it by kernel class: the 49 runs, about 6,000 launches, and PLE.
   - Compare that against the kernel time in Strata's prompt window from `bench-strata-capture-1794515318174973043`.
3. **Correct the "copies are 100% of the wait" reading** in `experiments/flash-path/README.md` and `docs/osdi/single-model-floor.md`. The 0.159 ms per copy is 592 / 3717 multiplied back, so it proves nothing. The two parts are about 270 ms of compute and about 0.1 ms per copy.
4. Fix the 57 ms reset zero-fill. It needs the cell count per zero span from the producer of `family/data.json`. Agree with that file's owner in COORDINATION.md.
5. Make a running job keep its build: build into a new directory and switch a link.
6. At the end, run `flash-sharegpt-1client` and `flash-sharegpt-4clients` in full, once.

## codex (Codex, gpt-6.1-sol): Qwen3-8B at the level of vLLM and SGLang
The stock vLLM references are done (`core-qwen8b-codex-vllm-reference-r1`, 17 cases). There is still no ModelOS 8B number: the last one, r12, was withdrawn on 11-12 at 15:41.
1. Close the semaphores with the one r3 A/B, `core-flash-qwen-codex-semaphore-r3-spin`, once the share deadlock is gone.
2. **Get the first ModelOS 8B number.** As soon as the external model-disk loader works, run one 128/128 B1 on 8B from the production entries.
   - Before it, do only the identity and ABI work that the no-SHA rule forces (quote 140).
   - Do the remaining cleanups after the number.
3. Run the clean `qwen3-8b-modelos` baseline once.
4. Compare kernel by kernel against vLLM with the fixed native clock. Then fix the slowest kernels, checking each fix only on the shapes it touches.
5. Then Qwen3-0.6B at large batch.
6. At the end, run `qwen3-8b-modelos`, `qwen3-8b-vllm` and `qwen3-8b-sglang` in full, once.

## dma (Codex, gpt-6.1-sol): faster copies, then copies at the same time as compute
Done:
- the copy-engine overlap probe: the pair took 20.00 ms against 31.97 ms run separately, one sample per arm (`b2d22215`);
- the persistent copy-engine transfer (`1889b53f`);
- native residency moves through the copy engine (`5d04e9c3`).
1. **The prompt copy rate.**
   - Inside a Flash prompt, copies run at about 13 GB/s. On the same build, warm blocks copy at 42 to 47 GB/s (`ROLE_FLASH_COPY_BENCH`), and Strata's copies have a median of 48.4 GB/s.
   - Find what costs the difference. The ordered transfers named in the comment at `prefill.c` line 167 are the first candidate; `PF_MEASURE=3` and `5` compare ordered against pipelined.
   - The fix is in the copy mechanism. Any change it needs in `prefill.c`, agree with `flash`.
2. Measure the copy engine from the real Expert source, not a RAM-staged one.
3. Use the copy engine for model activation and weight streaming, agreeing with `codex`.

## Coordinator (advisor)
- Every hour: read the lanes' `cont.md`, their results and the coordination file; adjust goals and lists here; message a lane only to steer it.
- Draft the paper sections that need no results: background, design, implementation and related work. They come from `docs/design.md` and `docs/osdi/plan.md`, and go to the operator in batches (quote 243). Result sections wait for the final pass.
- Storage: the expansion of the `/workspaces` volume waits for the operator's word.
- The final standard pass: every paper table once, after the lanes' items land.
