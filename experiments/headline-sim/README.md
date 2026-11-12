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

24 h slice (`sim-24h.json`):

| System | Policy | Largest model count | p99 first token | Wakes | Evictions | Peak RAM | Peak VRAM |
|---|---|---|---|---|---|---|---|
| **ModelOS** | park | **26** | 93.6 ms | 1211 | 0 | 31.46 GB | 4.96 GB |
| ModelOS | stay | 16 | 93.6 ms | 16 | 0 | 19.36 GB | 31.36 GB |
| vLLM sleep 1 | park | 5 | 111.4 ms | 250 | 0 | 27.29 GB | 5.96 GB |
| vLLM sleep 1 | stay | 5 | 111.4 ms | 5 | 0 | 27.29 GB | 9.80 GB |
| vLLM sleep 2 | park | 0 | - | - | - | - | - |
| CRIU | park | 0 | - | - | - | - | - |
| always resident | stay | 16 | 56.9 ms | 0 | 0 | 19.36 GB | 31.36 GB |

Busiest-hour slice (`sim-1h.json`): ModelOS 11 with 13.31 GB and 3.16 GB;
vLLM sleep 1 still 5; always resident 11.

**Ratio to the strongest baseline: 5.2x over vLLM sleep level 1 (26 against 5)
and 1.6x over always-resident (26 against 16).** vLLM sleep levels 1 and 2 and
CRIU reach 0 because one wake already exceeds the 500 ms first-token SLO: sleep
2 at 1702 ms, CRIU at 22.36 s. They are wake-time-bound, not capacity-bound;
sleep 1 is capacity-bound at 5 (6.52 GB parked per model in a 32 GiB guest).

Where the ratio comes from, stated plainly: it is the parked footprint
difference (1.33 GB against 7.52 GB per model) times the guest's capacity, plus
ModelOS's wake being fast enough to stay inside the SLO. It is not a claim
about GPU time; the waking model runs the same kernels.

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