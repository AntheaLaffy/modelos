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
1. Port Strata's automatic CPU share (`baselines/strata/src/prefill/prefill.cpp` lines 219 to 262). Check each step on the 8-minute diagnostic scenes (`flash-sharegpt-c1-cpu-share-*`).
   - Status 03:30 UTC on 11-13: the share is in. Its race fix is `cab5aa95`. 714 against 816 ms was measured before that fix, so it is provisional.
   - Next: on the fixed build, check that the outputs match the share-off path token for token. Then rerun the A/B.
2. Fix the 57 ms reset zero-fill.
3. Done: `./modelos bench run --dry-run` (`ddd278dc`).
4. Done: CPU-only jobs no longer take the GPU lock, and each can cap its own memory (`d3847f38`).
4a. Make a running job keep its build. Build into a new directory and switch a link, so that a rebuild cannot remove files under a job that is running. At 03:1x on 11-13, a rebuild by the dma lane broke flash's A/B runs with `FileNotFoundError`.
5. When the dma lane's copy path lands, call it from `prefill.c`.
6. At the end, run `flash-sharegpt-1client` and `flash-sharegpt-4clients` in full, once.

## codex (Codex, gpt-6.1-sol): Qwen3-8B at the level of vLLM and SGLang
The stock vLLM reference run `core-qwen8b-codex-vllm-reference-r1` finished at 02:28 on 11-13.
1. Record the semaphore A/B that is running and close the item.
2. Make Qwen3-8B its own model Image on its own disk, from the existing files `/workspaces/models/qwen3-8b-hf` or `/workspaces/uefi/qwen3-8b-image-r2/image.bin`. If the loader needs work for this, do that work.
   - In progress. The external model-disk loader compiles (`41884958`). The original program bank holds 22 entries in 60.9 MB. The BF16 rotary producer job is running.
3. Run the clean `qwen3-8b-modelos` baseline once.
4. Compare kernel by kernel against vLLM with the fixed native clock. Then fix the slowest kernels, checking each fix only on the shapes it touches.
5. Then Qwen3-0.6B at large batch.
6. At the end, run `qwen3-8b-modelos`, `qwen3-8b-vllm` and `qwen3-8b-sglang` in full, once.

## dma (Codex, gpt-6.1-sol): copies at the same time as compute
1. Answer from reading, in `cont.md`: which copy engines exist, how a channel binds to a copy engine's runlist, and what ModelOS must allocate.
2. Run one probe: omp's g89 test with the copy on a copy engine's own runlist. If the two overlap, the 5.3 ms drops to about 4.0 ms.
   - Done, 04:15 UTC on 11-13 (`b2d22215`). The pair took 20.00 ms against 31.97 ms for the two run separately, so they overlap. That is one sample per arm, after one warm-up. The copy engine reached 3.4 GB/s from a RAM-staged source.
3. Since they overlap, build the copy path. Agree with `flash` on how `prefill.c` calls it, and with `codex` on weight streaming.
   - In progress. The persistent copy-engine transfer is `1889b53f`. Native residency moves now go through the copy engine (`5d04e9c3`), with the file split agreed with `codex` in COORDINATION.md.
   - Next, measure how fast the copy engine runs from the real Expert source.
4. Then use the same mechanism for model activation.

## Coordinator (advisor)
- Every hour: read the lanes' `cont.md`, their results and the coordination file; adjust goals and lists here; message a lane only to steer it.
- Draft the paper sections that need no results: background, design, implementation and related work. They come from `docs/design.md` and `docs/osdi/plan.md`, and go to the operator in batches (quote 243). Result sections wait for the final pass.
- Storage: the expansion of the `/workspaces` volume waits for the operator's word.
- The final standard pass: every paper table once, after the lanes' items land.
