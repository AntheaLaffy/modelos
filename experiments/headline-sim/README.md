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
32 GiB RTX 5090. A set containing Flash uses the Flash guest's own budget,
which is smaller than a Qwen-only guest's, from `core-flash-mtp-g187`:
`ROLE_FLASH_RAM_BUDGET` free 24.07 GiB with `experts=23.89 GiB`, and
`ROLE_FLASH_VRAM_POOL` 22.04 GiB of slots.

**Flash is in the model table, and it cannot separate the systems.** Its Expert
bank is resident across both tiers from activation, 23.89 GiB in RAM and 22.04
GiB in VRAM, so it nearly fills both pools on its own: one Flash fits and a
second does not, and parking it changes nothing because a resident bank is what
"parked" means for it. Two honest consequences, both of which the default 500 ms
SLO hides:

- A Flash **wake** is a 46 GiB move. At the measured 50 GB/s that is 973 ms, so
  every arrival after a park misses a 500 ms SLO and ModelOS scores 0 while the
  resident systems keep the model. At a 1200 ms SLO the same scene ties at 1:
  the wake is no longer the binding constraint.
- A Flash **warm first token is 556 to 693 ms** measured
  (`docs/capabilities.md` row 2), already above 500 ms. So a 500 ms SLO is
  unreachable for Flash whatever the system does, and a scene that reports 0
  there is reporting Flash's own latency, not a scheduling loss.

Use `--model flash` and `--mix ... ,flash:1`; report the SLO beside the count.
The earlier note that Flash "sets no model count" is still right, for the
narrower reason that a model which needs 46 GiB sets the count at 1 by itself.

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

## Results (corrected per the 12th audit, 11-12 10:45)

Three modelling errors the audit found are fixed, and they change the answer:
1. **Wake scales with size.** The measured wake is a weight copy: 23.96 ms for
   1.1309 GiB = 50.7 GB/s (`core-wake-pte-batches-r1/parking.json`). Qwen3-8B's
   16 GB therefore wakes in ~340 ms, not 36.7 ms.
2. **Capacity is measured, not assumed.** Free RAM/VRAM with the Image loaded:
   26.89 GiB RAM and 29.50 GiB VRAM for a Qwen-only guest
   (`claude-b-activation-qwen-alone-r2/activation.json`), 24.07 GiB RAM and
   22.04 GiB VRAM for the Flash guest (`core-flash-mtp-g187` budget lines).
3. **Baseline costs are built from their parts.** vLLM's parked cost is the
   fixed part (5.31 GB RSS of context and Python, 1.00 GB VRAM) plus the
   model's own weights, not the measured 6.52 GB multiplied by size. The
   one-process multi-model engine parks weights in host RAM and switches by a
   PCIe copy at the same 50.7 GB/s plus a 20 ms context switch (Aegaeon,
   SOSP'25, reports switches in tens of ms), not a 282.6 ms disk read.

### Qwen3-0.6B (1.21 GB), 500 ms SLO, `--copies 2`

| System | Models | p99 first token | Peak RAM | Peak VRAM |
|---|---|---|---|---|
| **ModelOS** (park) | **64** (trace limit) | 339.5 ms | 26.62 GB | 4.48 GB |
| one-process multi-model | 64 | 339.5 ms | 26.62 GB | 4.48 GB |
| ServerlessLLM-style | 64 | 475.2 ms | 18.15 GB | 29.40 GB |
| Linux always-resident | 15 | 56.9 ms | 18.15 GB | 29.40 GB |
| vLLM sleep level 1 | **4** | 111.4 ms | 20.77 GB | 8.59 GB |
| vLLM sleep 2, CRIU | 0 | - | - | - |

### Qwen3-8B (16 GB), 500 ms SLO

| System | Models | p99 first token |
|---|---|---|
| **ModelOS** (park) | **1** | 391.1 ms |
| vLLM sleep level 1 | 1 | 106.5 ms |
| Linux always-resident | 1 | 52.0 ms |
| ServerlessLLM-style | 1 | 52.0 ms |
| one-process multi-model | 1 | 411.1 ms |

### The ratio, corrected

| Model | ModelOS | Strongest realistic baseline | Ratio |
|---|---|---|---|
| Qwen3-0.6B, 500 ms SLO | 64 (trace limit) | 64 (one-process multi-model, and ServerlessLLM-style) | **1.00x** |
| Qwen3-8B, 500 ms SLO | 1 | 1 (vLLM sleep 1, and every other row) | **1.00x** |
| Qwen3-0.6B, **100 ms** SLO | **22** | 15 (Linux always-resident, ServerlessLLM-style) | **1.47x** |
| Qwen3-8B, **100 ms** SLO | 0 | 1 (Linux always-resident, ServerlessLLM-style) | **0.00x** |

**So on the corrected model the lead over the strongest realistic baseline
collapses to 1.00x at the 500 ms interactive SLO for both models.** The earlier
2.00x on Qwen3-8B came from giving ModelOS a 36.7 ms wake that does not scale:
a 16 GB wake is ~340 ms, which plus prefill still fits 500 ms but only just, and
the baseline rows fit their single model too, so no system's count is
wake-bound there. The only place a lead survives is the **100 ms SLO on
Qwen3-0.6B (1.47x)**, where a wake above ~48 ms misses the SLO and only ModelOS
and the resident systems have a wake that fast; on Qwen3-8B at 100 ms nothing
with a wake can fit, so the resident systems keep 1 and every waking system
keeps 0.

### Variants

- **100 ms SLO** (`--slo-first-token-ms 100`): the table above.
- **ServerlessLLM at its own loading cost**: 3.5 GB/s (OSDI'24) gives 346 ms for
  0.6B and 4.6 s for 8B. At 500 ms it reaches the same count as ModelOS on 0.6B
  (it fits the trace) and 1 on 8B; at 100 ms it drops to the resident count.
- **Memory mixes** (`--mix`): with `qwen3-8b:3,qwen3-0.6b:2` ModelOS reaches 64
  (trace limit) against vLLM sleep 1's 4; the reload systems also reach 64
  because they keep every copy resident in VRAM and the mix's 0.6B copies are
  small enough. A mix does not separate the systems at 500 ms.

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