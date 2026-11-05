# Retired experiments

These are historical controls, not supported ModelOS entry points. The current
build/run interface is [`modelos`](../serve/kernels/modelos); see
[getting started](../docs/getting-started.md). No experiment was rerun during
archival. Old paths remain directory symlinks for checked-out scripts and jobs.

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
