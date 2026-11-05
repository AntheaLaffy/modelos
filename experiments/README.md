# Retired experiments

These are historical controls, not supported ModelOS entry points. The current
build/run interface is [`./modelos`](../modelos); see
[getting started](../docs/getting-started.md). No experiment was rerun during
archival. Historical compatibility symlinks are being removed during the one-system merge;
archived code is evidence, not another supported service.

| Experiment | What it tried | How it ended |
|---|---|---|
| [DPS / megakernel](megakernel/RETIRED.md) | Qualified whole-request persistent execution, then tuning and batching | Plan v2 drops it as a serving engine. Narrow exact-token results and broad-corpus failures are both retained; no 2x or causal OS gain. |
| [L2](gpu-l2/RETIRED.md) | Replace RM through GSP/MMIO replay | Partial RM reductions; independent RM-free bootstrap remains unqualified. Plan has no further L2 work. |
| [kexec](gpu-kexec/RETIRED.md) | RAM reconstruction and live selected-DPS continuation across kernel replacement | Bounded positive and negative results; no reusable general device recovery. Kernel replacement is dropped by plan v2. |
| [OMP helper](omp/RETIRED.md) | Recompute four historical headline claims | Read-only old-setup spot check, not part of current acceptance or CI. |

AlpinDale controls and composed-provider sources remain in `serve/` because
active/frozen code imports them. [Freeze migration](../tools/freeze_moves.py)
lists their destinations; [directory inventory](../docs/maintenance/directories.md)
records consumers. Retired does not mean uncited or safe to delete.

[Pre-one-system implementations](pre-one-system/README.md) preserve the cited
separate kernel profiles/builders and old core/adapter documentation. Their
replacement is the one role image built by `./modelos build`; they do not
continue in parallel. Stock-Linux baseline harnesses retain their original
setup and tuning.
