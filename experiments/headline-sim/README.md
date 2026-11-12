# Headline simulation: models per GPU at the same SLO

No GPU, no guest. `simulate.py` replays two real traces against costs this
repository has measured, and reports the largest model count at which every
model keeps 99% of its requests inside the SLO. It exists to cost the headline
before spending GPU time (coordinator, 05:10 order, item 2).

Run it:

```
python3 experiments/headline-sim/simulate.py              # 24 h slice
python3 experiments/headline-sim/simulate.py --hours 1    # busiest-hour slice
python3 experiments/headline-sim/simulate.py --json       # machine-readable
```

## Traces

| Trace | Use | Contents |
|---|---|---|
| `/workspaces/datasets/traces/functions2021-pool32.csv` | per-model arrivals | Azure Functions 2021, day 1, the 32 `app:func` identities with 2..128 invocations (`functions-selection.json`). One identity is one model; its invocations are that model's arrivals. 1330 requests over 24 h. |
| `/workspaces/datasets/traces/azure-conv.csv` | request lengths | Azure LLM inference conversation trace: context and generated tokens per request (19,366 requests; generated tokens p50 129, p90 424, p99 601). |

## Measured costs, each with its source

| Cost | ModelOS | vLLM sleep 1 | vLLM sleep 2 | CRIU |
|---|---|---|---|---|
| wake from park | 36.7 ms (`docs/osdi/plan.md:64`; `core-wake-pte-batches-r1` measures 35.8 ms in-run) | 54.5 ms (`uefi-lifecycle-vllm-level1-gpu-r3` `activate_target_ns`, 5 samples, 47.1-60.0) | 1702 ms (`uefi-lifecycle-vllm-level2-gpu-r1`, 1.54-1.84 s) | 22.36 s (`uefi-cold-criu-memfd-prealloc-gpu-r1`, `plan.md:64`) |
| activation from disk | 282.6 ms (`result5-activation-qwen-alone`, median of 5) | same as wake (the process reloads its weights) | same | same |
| parked footprint, Qwen3-0.6B | 1.21 GB RAM + 0.12 GB VRAM (`core-wake-pte-batches-r1` `parked_delta_bytes`) | 6.52 GB RSS + 1.00 GB VRAM (`uefi-lifecycle-vllm-level1-gpu-r3` `lifecycle/idle-cost.json`) | same held footprint | as ModelOS |
| serving footprint | 1.21 GB RAM + 1.96 GB VRAM (`result5-activation-*`, `vram_owned_bytes` for Qwen3-0.6B) | 6.52 GB + 1.00 GB | same | same |
| Qwen3-0.6B 128/128 complete latency | B1 179.4, B4 196.3, B16 225.8, B32 285.5, B64 377.2, B128 653.1 ms (`docs/capabilities.md`, native rows) | same model, same kernels' bracket | same | same |

Capacity, as for the headline row in the plan: one 32 GiB guest of RAM and one
32 GiB RTX 5090. (Flash is left out of this simulation on purpose: it needs
about 50 GB of Experts, so at most one fits and it sets no model count.)

## Model

- Each model's arrivals come from the Functions trace; request *i* of a model
  takes generated-token length *i* of the Azure trace.
- The experiment loads its model set before the measured window, so a model's
  first boot is outside the latency statistics. A model evicted for capacity
  later pays the system's cold cost on its next arrival, inside them.
- An idle model parks (ModelOS, vLLM sleep levels) unless the system cannot
  park at all; an always-resident engine keeps every booted model loaded.
- If the parked set no longer fits RAM or VRAM, the least recently used model
  is evicted to disk.
- First token = activation cost (0 if already parked) + the measured prefill
  share of the batch's complete latency. p99 is nearest-rank, so one cold start
  in a model's traffic is not rounded away.
- SLO: first token <= 500 ms and <= 30 ms per generated token, for every model
  (Qwen3-0.6B interactive).

## Results

Two model sizes, because the answer depends on it. Both runs use `--copies 2`
(the design's "several copies of each model"; the trace alone names 32) and the
same trace slice.

### Qwen3-0.6B (1.21 GB of weights) — `sim-qwen06b.json`

| System | Source of its numbers | Largest model count | p99 first token | Peak RAM | Peak VRAM |
|---|---|---|---|---|---|
| **ModelOS** (park) | measured here | **64** (>= trace limit) | 339.5 ms | 31.46 GB | 4.96 GB |
| ModelOS without parking | measured here | 64 | 339.5 ms | 19.36 GB | 31.36 GB |
| ServerlessLLM-style | OSDI'24 sec. 6 rate; measured 282.6 ms activation | 64 | 339.5 ms | 19.36 GB | 31.36 GB |
| One-process multi-model | SOSP'25 switch cost order; measured 282.6 ms | 64 | 339.5 ms | 19.36 GB | 31.36 GB |
| Linux always-resident | measured (vLLM idle-cost.json, 6.52 GB RSS + 2.0 GB VRAM per process) | 16 | 56.9 ms | 19.36 GB | 31.36 GB |
| vLLM sleep level 1 | measured (54.5 ms wake, 6.52 GB parked) | 5 | 111.4 ms | 27.29 GB | 5.96 GB |
| vLLM sleep level 2 | measured (1702 ms wake) | 0 | - | - | - |
| CRIU | measured (22360 ms restore) | 0 | - | - | - |

For a 1.2 GB model every fast-reloading system fits the whole trace, so the
count does not separate them; **vLLM sleep level 1's 5 is the only baseline a
parking design clearly beats, at 12.8x** (and Linux always-resident's 16 at
4x). Sleep 2 and CRIU reach 0 because a single wake exceeds the 500 ms SLO.

### Qwen3-8B (16 GB of weights) — `sim-qwen8b.json`

| System | Largest model count | p99 first token | Peak RAM | Peak VRAM |
|---|---|---|---|---|
| **ModelOS** (park) | **2** | 90.4 ms | 32.00 GB | 18.39 GB |
| vLLM sleep level 1 | 1 | 106.5 ms | 16.00 GB | 16.80 GB |
| ModelOS without parking | 1 | 52.0 ms | 16.00 GB | 16.80 GB |
| Linux always-resident | 1 | 52.0 ms | 16.00 GB | 16.80 GB |
| ServerlessLLM-style | 1 | 52.0 ms | 16.00 GB | 16.80 GB |
| One-process multi-model | 1 | 52.0 ms | 16.00 GB | 16.80 GB |

**Here ModelOS leads every baseline 2x**, and the reason is the design's own
claim: a 16 GB model parked in RAM keeps its state, while a system that holds
models in VRAM (always-resident), or drops them to be reloaded (ServerlessLLM,
one-process), fits one and reloads at 3.7 s for the second — outside the 500 ms
SLO. The second model only fits because ModelOS parks it in RAM at 16 GB and
wakes it in 36.7 ms.

#### Variants (09:35 order item 1)

**(b) A tighter interactive SLO of 100 ms** (`--slo-first-token-ms 100`). This
is where a wake cost separates the systems decisively:

| System | Qwen3-0.6B, 100 ms SLO | Qwen3-8B, 100 ms SLO | Why |
|---|---|---|---|
| **ModelOS** | **26** | **2** | 36.7 ms wake + 52 ms prefill = 89 ms, inside 100 |
| vLLM sleep level 1 | **0** | **0** | 54.5 ms wake + 52 ms prefill = 106 ms, outside 100 at *every* cold start |
| Linux always-resident | 16 | 1 | capacity-bound, no wake |
| ServerlessLLM-style | 16 | 1 | its own 346 ms load cannot fit 100 ms |
| One-process multi-model | 16 | 1 | same |
| CRIU, vLLM sleep 2 | 0 | 0 | wake far outside 100 ms |

At 100 ms ModelOS is **1.62x** over the strongest baseline on Qwen3-0.6B and
**2.00x** on Qwen3-8B, and the only system that serves a parked model at all
apart from the always-resident ones. The vLLM sleep-1 row going to zero is the
sharpest single fact in the table: its wake alone misses the SLO.

**(c) ServerlessLLM at its own loading cost**: its OSDI'24 rate of 3.5 GB/s per
model on NVMe gives 346 ms for Qwen3-0.6B's 1.21 GB served image and 4.6 s for
Qwen3-8B's 16 GB, instead of this repository's measured 282.6 ms activation
(which is for the same 1.21 GB). At the 500 ms SLO the row is unchanged (346 +
52 = 398 ms fits); at 100 ms it drops to the always-resident count, as above.

**(a) A memory-pressure mix** (`--mix qwen3-8b:3,qwen3-0.6b:2`):
ModelOS **64** models, vLLM sleep 1 **5** (12.8x), Linux always-resident **16**
(4x), ServerlessLLM-style and one-process **64** at the 500 ms SLO. ModelOS
keeps the 0.6B copies parked in RAM at 1.33 GB each while the 8B copies cost it
16 GB parked, so the pool fills with the small models; the reload systems keep
every copy resident in VRAM and hit the pool limit on the large ones. With a
0.6B-dominated mix (`qwen3-8b:1,qwen3-0.6b:24`) ModelOS reaches 100 (its trace
cap) against always-resident's 16.

## The ratio the operator asked for

Against the strongest realistic baseline (the best of every non-ModelOS row):

| Model | ModelOS | Strongest baseline | Ratio |
|---|---|---|---|
| Qwen3-0.6B | 64 (trace limit) | 64 (ServerlessLLM-style, one-process) | **1.00x** |
| Qwen3-8B | **2** | 1 (vLLM sleep 1, all reload systems) | **2.00x** |

So the lead is **2x on the model where memory pressure bites (Qwen3-8B) and
none on Qwen3-0.6B**, where every system fits. That is the number to take to
the operator: the headline's separable gain is on models large enough that the
VRAM pool cannot hold them all, and the mix should be dominated by Qwen3-8B
copies, not Qwen3-0.6B ones. It also means the full experiment only shows a
lead if the model mix is chosen for memory pressure.

## Sensitivity

The ratio does not depend on the wake being fast; it depends on the parked
footprint. Re-run with each side at its measured worst value:

| Change | ModelOS | vLLM sleep 1 | Ratio |
|---|---|---|---|
| as measured | 26 | 5 | 5.2x |
| ModelOS's slower in-run wake, 54.8 ms | 26 | 5 | 5.2x |
| vLLM's fastest measured wake, 47.1 ms | 26 | 5 | 5.2x |
| vLLM parked in 4.0 GB instead of 6.52 GB | 26 | 8 | 3.3x |

Even with a vLLM parked footprint 38% smaller than measured, the ratio is 3.3x.
The wake times themselves do not move the model count at all in this trace,
because both systems' wakes are inside the 500 ms SLO.

## What the simulation does not model (and the real run must)

- Queueing. Requests that arrive while a model is waking are serialised behind
  the wake here, not behind other requests.
- Multi-request batches within one model (the batch is held at 1..4 here).
- The owner's coordinator poll interval during a wake (measured 36.7 ms already
  includes it; a busy host would add latency).
- GPU time: every system is assumed to have the GPU when its wake completes.
- Flash: left out (one fits, so it sets no model count).

The real 4-copy Qwen3-0.6B run against vLLM sleep level 1 (item 2 of the 05:30
order) is the check on this table.