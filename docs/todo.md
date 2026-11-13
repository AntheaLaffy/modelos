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

Since 06:50 UTC on 11-13, every lane holds at least a day of work as one large task. The operator: "能不能派一些比较大的任务", "确保至少一天的任务, 你去看看, 让它自由开发并且和 codex 讨论", "3个 research 都是这样的" (quotes 251 to 253).

Each lane chooses its own way through its task. A lane that needs another lane's files, or wants a second opinion on a design, discusses it with the Codex lanes in COORDINATION.md. The steps below are the evidence and a suggested order, not a script.

## dma (Codex, gpt-6.1-sol): Flash at Strata's level, end to end
**Goal.** Two numbers on the standard scenes:
- `flash-sharegpt-1client`: first token at or under Strata's 186.47 ms (ModelOS is at 668 ms today, with the shipped fixed 450 per mille share).
- `flash-sharegpt-4clients`: aggregate throughput at or above Strata's 147.70 tok/s.

This lane owns `serve/offload`, `tools/offload`, `serve/hw/` and `serve/gpu-native/src/dma.rs`.

What is known:
- The fifteenth audit (`audits/detour-2026-11-13T03.md`).
- About 270 ms of prompt compute remains with no copies at all: the intercept is 274 ms, and g70 measured 261 to 271 ms.
- Copies inside a prompt run at about 13 GB/s, against 48.8 GB/s for the copy engine from real Expert sources (`4b9b550f`).
- Copies on the copy engine overlap compute: the pair took 20.00 ms against 31.97 ms run separately (`b2d22215`).
- The corrected automatic share is in `2b4f45f8`, and its A/B chain `share-r1` was submitted.

Suggested order:
1. The side-by-side comparison `experiments/flash-path/strata-vs-modelos.md`: one row per difference, with file and line on both sides and the cost of each (quote 249).
2. Then the rows in order of cost:
   - the CPU share as Strata does it;
   - the compute floor, meaning runs, launches, syncs, PLE and the reset;
   - the prompt copy rate;
   - copies on the copy engine overlapping compute.
3. At the end, run the two full scenes once.

## codex (Codex, gpt-6.1-sol): Qwen3-8B at or above vLLM and SGLang on every standard shape, then Qwen3-0.6B at large batch
**Goal.** Every row below at or above vLLM, then the same against SGLang. Then Qwen3-0.6B at batch 128 at or above vLLM; it is at 0.935x today.

This lane owns `serve/gpu-native`, except `dma.rs`.

First ModelOS 8B numbers, 06:16 UTC on 11-13 (`core-qwen8b-codex-native-vllm032-r6` against `core-qwen8b-codex-vllm-reference-r1`):

| Shape | Time to first token, ModelOS / vLLM | Time per token, ModelOS / vLLM |
|---|---|---|
| 128/128 B1 | 19.15 / 17.76 ms | 11.55 / 10.16 ms (0.88x) |
| 2048/128 B1 | 150.13 / 153.65 ms | 11.68 / 10.28 ms |
| 128/128 B16 | 275.65 / 151.92 ms | 12.88 / 11.12 ms |

Suggested order:
1. The per-token overhead that is not kernel work: frame upload (`b946d925`) and bank validation (`2ac1a455`).
2. The B16 first token.
3. A kernel-by-kernel comparison with the fixed native clock, then the slowest kernels.
4. The stock SGLang 8B reference run.
5. Qwen3-0.6B at large batch.
6. At the end, run `qwen3-8b-modelos`, `qwen3-8b-vllm` and `qwen3-8b-sglang` in full, once.

## flash (omp, local-large): the many-model GPU host, ModelOS side; free development
**Goal.** The many-model host experiment (`docs/design.md`, quotes 225 and 233): one GPU serves many models under bursty traffic from real traces, and the result is how many models it hosts at the same SLO. The experiment is planned in the paper; it is not a headline.
- The baseline rows exist in `headline-real`: vLLM sleep mode 1, for example 4 Qwen models with 178 requests and a first-token p99 of 38.48 ms.
- The comparisons are CRIU restore and a one-process multi-model engine.
- What is missing is the whole ModelOS side.

This lane owns `bench/` and `serve/eval/`. Design and build the ModelOS side yourself. The pieces it needs are already features in `docs/osdi/plan.md`:
- models as model Images on their own disks, loaded at activation (Codex's 8B loader shows how);
- parking and activation as Steps (feature 3; activation measures 0.30 s to ready);
- one control interface to load, park, activate, drain and read statistics (feature 10);
- the owner sleeping while it is idle (feature 4).

Before any large change, write the design in COORDINATION.md and ask the Codex lanes to look at it. Changes in their files are agreed there. At the end, run the `headline-real` table once, with the ModelOS rows rendered.

Two small items stay with this lane:
- the producer side of the zero-fill: `serve/image/strata_data.py` emits the region, cells and stride of each zero span;
- the 8B rows in the floor table, from Codex's receipts.

## Coordinator (advisor)
- Every hour: read the lanes' `cont.md`, their results and the coordination file; adjust goals and lists here; message a lane only to steer it.
- Draft the paper sections that need no results: background, design, implementation and related work. They come from `docs/design.md` and `docs/osdi/plan.md`, and go to the operator in batches (quote 243). Result sections wait for the final pass.
- Storage: the expansion of the `/workspaces` volume waits for the operator's word.
- The final standard pass: every paper table once, after the lanes' items land.
