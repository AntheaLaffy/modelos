#!/usr/bin/env python3
"""Headline simulation: how many models one GPU host keeps inside the SLO.

No GPU, no guest. It replays two real traces against costs this repository has
already measured, and the capacity that decides the answer is the parked
footprint of a model.

Traces
  arrivals  /workspaces/datasets/traces/functions2021-pool32.csv
            Azure Functions 2021, day 1, the 32 app:func identities with 2..128
            invocations (functions-selection.json). One identity is one model;
            its invocations are that model's arrivals.
  lengths   /workspaces/datasets/traces/azure-conv.csv
            Azure LLM inference conversation trace: context and generated
            tokens per request. Request i of a model uses length i of this file.

Measured costs (each names its source)
  ModelOS  wake from RAM 36.7 ms      docs/osdi/plan.md:64; core-wake-pte-batches-r1
                                            measures 35.8 ms median in-run
           activation    282.6 ms     result5-activation-qwen-alone, median of 5
           cold start    6.83 s       uefi-cold-native-gpu-r17, plan.md:64
           parked model  1.21 GB RAM + 0.12 GB VRAM
                                            core-wake-pte-batches-r1 parked_delta_bytes
  vLLM     sleep 1 wake 54.5 ms       uefi-lifecycle-vllm-level1-gpu-r3 activate_target_ns
           sleep 2 wake 1.70 s        uefi-lifecycle-vllm-level2-gpu-r1 activate_target_ns
           parked model  6.52 GB RSS + 1.00 GB VRAM
                                            uefi-lifecycle-vllm-level1-gpu-r3 idle-cost.json
  CRIU     restore 22.36 s            uefi-cold-criu-memfd-prealloc-gpu-r1, plan.md:64
  Resident the engine is always loaded: its RAM and VRAM are the serving footprint.

Capacity (this host, as for the headline row in the plan)
  one 32 GiB guest of RAM, one RTX 5090 of 32 GiB VRAM.

SLO: first token <= 500 ms, and <= 30 ms per generated token (Qwen3-0.6B
interactive, coordinator's 05:10 order).

A model is parked when idle and woken by its next arrival. If the parked set no
longer fits, the least recently used model is evicted to disk and its next
arrival pays the system's cold cost. The reported number is the largest model
count at which every model keeps 99% of its requests inside the SLO.
"""

import argparse
import csv
import json
import math
from pathlib import Path

TRACES = Path("/workspaces/datasets/traces")
SLO_FIRST_TOKEN_MS = 500.0
SLO_PER_TOKEN_MS = 30.0

# Measured capacity, not assumed. The guest is 32 GiB, but the owner's Image
# and objects already hold part of it, so the pool a model set can use is what
# the running system reports free:
#   Qwen-only guest, Image loaded: ram 28,872,003,356 B, vram 31,680,487,424 B
#     (claude-b-activation-qwen-alone-r2/activation.json free_bytes)
#   Flash guest: RAM budget 25,843,204,096 B, VRAM pool 23,670,554,624 B
#     (core-flash-mtp-g187 guest log ROLE_FLASH_RAM_BUDGET / VRAM_POOL)
GUEST_RAM_GIB = 28872003356 / 2**30     # 26.89 GiB free
GUEST_VRAM_GIB = 31680487424 / 2**30    # 29.50 GiB free
# Per-model sizes (GB). Qwen3-0.6B BF16 is 1.21 GB of weights; Qwen3-8B BF16
# is 16 GB. A serving copy also holds its KV pool, an activation arena and a
# CUDA context (about 0.75 GB for Qwen3-0.6B at 128/128), which the measured
# 1.96 GB VRAM includes.
MODEL_GIB = {
    "qwen3-0.6b": dict(weights=1.21, serving_ram=1.21, serving_vram=1.96),
    "qwen3-8b": dict(weights=16.0, serving_ram=16.0, serving_vram=16.8),
    # Qwen3.8-Flash-Next IQ3_S: 100 GB on disk, and its Expert bank is resident
    # from activation, split across the two tiers (docs/design.md:75). From the
    # guest's own budget lines (`core-flash-mtp-g187`):
    #   ROLE_FLASH_RAM_BUDGET ... experts=25653632000   -> 23.89 GiB of Experts in RAM
    #   ROLE_FLASH_VRAM_POOL  bytes=23670554624          -> 22.04 GiB of slots in VRAM
    # `weights` is the resident total, 23.89 + 22.04 = 45.93 GiB, which is what
    # a load has to move; the disk Image is 100 GB because the pack carries
    # more than the resident set. Flash nearly fills both pools on its own, so
    # it sets the model count: one fits and a second does not.
    # Values are GiB, like the pools they are compared against.
    "flash": dict(weights=23.89 + 22.04, serving_ram=23.89, serving_vram=22.04,
                  # The bank stays resident, so parked and serving are the same
                  # footprint; that is the whole point of parking it.
                  park_ram=23.89, park_vram=22.04),
}
# A Flash guest reports its own budget, which is smaller than a Qwen-only
# guest's: `core-flash-mtp-g187` ROLE_FLASH_RAM_BUDGET / VRAM_POOL.
FLASH_GUEST_RAM_GIB = 25843204096 / 2**30    # 24.07 GiB
FLASH_GUEST_VRAM_GIB = 23670554624 / 2**30   # 22.04 GiB

def capacity_for(models):
    """The free pools for a model set: a Flash set leaves less than a Qwen one.

    Measured, not assumed: the same 32 GiB guest reports 26.89 GiB RAM and
    29.50 GiB VRAM free with a Qwen Image loaded, and 24.07 / 22.04 GiB with
    Flash's Expert bookkeeping in place (`core-flash-mtp-g187`).
    """
    if any("flash" in str(name) for name in models):
        return FLASH_GUEST_RAM_GIB, FLASH_GUEST_VRAM_GIB
    return GUEST_RAM_GIB, GUEST_VRAM_GIB


SYSTEMS = {
    # park_* is what an idle model costs; wake_ms is parked -> serving.
    # ModelOS: an idle model parks (its state in RAM, 1.21 GB + the 0.12 GB of
    # VRAM it keeps) and wakes in 36.7 ms. Evicted to disk, it activates again
    # in 282.6 ms (result5-activation-qwen-alone, median of 5). 6.83 s is the
    # whole-guest cold start, not a per-model reload.
    # Wake is a weight copy: 23.96 ms for 1.1309 GiB measured
    # (core-wake-pte-batches-r1/parking.json) = about 50 GB/s. A larger model
    # therefore wakes proportionally longer: 16 GB of Qwen3-8B is ~340 ms.
    # wake_per_gb_ms is the rate; wake_ms is the Qwen3-0.6B value it yields.
    "modelos": dict(park_ram=1.21, park_vram=0.12, wake_ms=36.7, cold_ms=282.6,
                    wake_per_gb_ms=23.964/1.1309),
    # vLLM sleep level 1 parks the weights and keeps the process: 6.52 GB RSS
    # measured for Qwen3-0.6B (uefi-lifecycle-vllm-level1-gpu-r3 idle-cost.json).
    # Of that, the CUDA context and Python RSS are fixed and the rest is the
    # model's own bytes, so a bigger model adds to the fixed part rather than
    # multiplying it: park_ram_fixed + weights, park_vram_fixed + weights.
    # The measured 6.52 GB less the 1.21 GB of weights leaves 5.31 GB fixed;
    # the parked 1.00 GB of VRAM is the context, so it stays fixed.
    "vllm-sleep1": dict(park_ram=6.52, park_vram=1.00, wake_ms=54.5, cold_ms=1702.0,
                         park_ram_fixed=6.52-1.21, park_vram_fixed=1.00),
    "vllm-sleep2": dict(park_ram=6.52, park_vram=1.00, wake_ms=1702.0, cold_ms=1702.0,
                         park_ram_fixed=6.52-1.21, park_vram_fixed=1.00),
    "criu": dict(park_ram=1.21, park_vram=0.12, wake_ms=22360.0, cold_ms=22360.0),
    # ModelOS WITHOUT parking (the coordinator's 07:40 correction): every
    # booted model keeps ModelOS's own serving footprint. This is not a Linux
    # system; the Linux always-resident row is below.
    "modelos-no-park": dict(park_ram=1.21, park_vram=1.96, wake_ms=282.6, cold_ms=282.6,
                            always_active=True),
    # Linux with always-resident vLLM processes: each process holds its own
    # CUDA context, RSS and KV pool for as long as it is loaded. Parked and
    # serving are therefore the same 6.52 GB RSS + 2.0 GB VRAM (1.00 GB of
    # weights/context observed parked in uefi-lifecycle-vllm-level1-gpu-r3's
    # idle-cost.json, 2.0 GB while serving a 128/128 request), and a model
    # that does not fit is started fresh (1702 ms, sleep level 2's measured
    # reload, the same work as a fresh process without its Python import).
    "linux-resident": dict(park_ram=6.52, park_vram=2.00, wake_ms=1702.0, cold_ms=1702.0,
                           always_active=True),
    # ServerlessLLM (OSDI'24 section 6): a running engine loads a model on
    # demand from host RAM or NVMe with parallel I/O at about 3.5 GB/s; its
    # reported per-model footprint is close to the weights, so the parked
    # number is the model's own. The loading rate is the paper's, cited;
    # the measured disk activation of this repository (282.6 ms for
    # Qwen3-0.6B's 1.2 GB served image, result5-activation-qwen-alone) is
    # the same order and is used so the row is not better than measured here.
    # Its own rate: ServerlessLLM (OSDI'24) reports 3.5 GB/s per model on
    # NVMe with parallel I/O, and a Qwen3-0.6B served image is 1.21 GB, so its
    # own cost is 1.21/3.5 = 346 ms, not ModelOS's measured 282.6 ms. Larger
    # models scale with their bytes (a 16 GB Qwen3-8B is 4.6 s).
    "serverlessllm": dict(park_ram=1.21, park_vram=1.96, wake_ms=345.7, cold_ms=345.7,
                          reload_per_gb_ms=345.7, always_active=True),
    # Aegaeon-like one-process multi-model engine (SOSP'25): one CUDA
    # context serves every model, so the resident state per model is close to
    # the weights (1.21 GB RAM + 1.96 GB VRAM), and a model that was evicted
    # is loaded from host storage. Aegaeon reports a model switch in hundreds
    # of milliseconds; the row uses this repository's measured 282.6 ms disk
    # activation as the switch, so it is not better than measured here.
    # One shared CUDA context (Aegaeon, SOSP'25): a parked model's weights sit
    # in host RAM and a switch copies them over PCIe, exactly as ModelOS's wake
    # does, plus the paper's context-switch cost (tens of ms; 20 ms used here
    # as the conservative end). Parked VRAM is the model's KV allocation only.
    "one-process": dict(park_ram=1.21, park_vram=0.12, wake_ms=20.0, cold_ms=282.6,
                        wake_per_gb_ms=23.964/1.1309, wake_fixed_ms=20.0),
}

# Qwen3-0.6B 128/128 complete latency by batch (docs/capabilities.md, native rows):
# B1 179.4, B4 196.3, B16 225.8, B32 285.5, B64 377.2, B128 653.1 ms.
BATCH_LATENCY_MS = [(1, 179.4), (4, 196.3), (16, 225.8), (32, 285.5), (64, 377.2), (128, 653.1)]
FIRST_TOKEN_SHARE = 0.29     # the prefill share of that complete latency


def measured_complete_ms(batch):
    for (b0, t0), (b1, t1) in zip(BATCH_LATENCY_MS, BATCH_LATENCY_MS[1:]):
        if batch <= b1:
            share = (batch - b0) / (b1 - b0) if b1 > b0 else 0.0
            return t0 + share * (t1 - t0)
    return BATCH_LATENCY_MS[-1][1]


def serving_ms(generated_tokens, batch):
    """(first token ms, per generated token ms) for one request at `batch`."""
    complete = measured_complete_ms(batch)
    prefill = complete * FIRST_TOKEN_SHARE
    decode = (complete - prefill) / 128.0
    # A request whose answer is longer than 128 tokens stays at the measured
    # per-token rate; shorter ones cost only their own tokens.
    return prefill, decode, prefill + decode * generated_tokens


def arrivals(hours=None, scale=1.0, copies=1):
    """`scale` compresses the timeline (16 = 16x the arrival rate).

    `copies` replicates the trace's identities: the design's headline is
    "several copies of each model", and the trace alone names only 32 models.
    Copy k of identity i keeps identity i's arrivals.
    """
    rows = list(csv.DictReader((TRACES / "functions2021-pool32.csv").open()))
    by_model = {}
    for row in rows:
        by_model.setdefault((row["app"], row["func"]), []).append(float(row["end_timestamp"]))
    start = min(min(v) for v in by_model.values())
    trace = {}
    for n, (key, times) in enumerate(sorted(by_model.items(), key=lambda kv: min(kv[1]))):
        times = sorted(t - start for t in times)
        if hours is not None:
            times = [t for t in times if t < hours * 3600.0]
        if scale != 1.0:
            times = [t / scale for t in times]
        if times:
            for c in range(copies):
                trace[f"model-{n:02d}-copy{c}" if copies > 1 else f"model-{n:02d}"] = times
    return trace


def lengths():
    rows = list(csv.DictReader((TRACES / "azure-conv.csv").open()))
    return [int(r["GeneratedTokens"]) for r in rows]


def simulate(system, model_count, trace, generated, *, park_when_idle, model="qwen3-0.6b",
             sizes=None):
    """Replay `model_count` models of the trace.

    Returns the worst model's p99 first token and per-token times, plus the
    activation count and the peak footprint. A model that is not active pays
    wake (from park) or cold (from disk) before serving.
    """
    spec = dict(SYSTEMS[system])
    # `sizes` gives a per-model size for a heterogeneous pool; otherwise every
    # model is `model`'s size.
    size = MODEL_GIB[model]
    # A reload cost scales with the bytes read; the measured 282.6 ms is for
    # Qwen3-0.6B's 1.2 GB served image, so the same rate applies to any model.
    per_gb = spec.pop("reload_per_gb_ms", None)
    base_cold, base_wake = spec.get("cold_ms", 0.0), spec.get("wake_ms", 0.0)
    def reload_for(name):
        """A reload scales with the bytes read; 282.6 ms is Qwen3-0.6B's 1.2 GB."""
        w = (sizes or {}).get(name, MODEL_GIB[model])["weights"]
        return per_gb * w if per_gb else base_cold * w / MODEL_GIB["qwen3-0.6b"]["weights"]
    # Wake (parked -> serving) keeps the measured value unless it is itself a
    # load (a system with no parked state), in which case it scales too.
    wake_per_gb = spec.pop("wake_per_gb_ms", None)
    wake_fixed = spec.pop("wake_fixed_ms", 0.0)
    def wake_for(name):
        """A wake that is a weight copy scales with the bytes, at the measured rate."""
        if wake_per_gb is None:
            return spec["wake_ms"]
        w = (sizes or {}).get(name, MODEL_GIB[model])["weights"]
        return wake_fixed + wake_per_gb * w
    wake_scales = spec.get("always_active") and base_wake > 100
    # A set containing Flash runs in the Flash guest, whose Image and Expert
    # bookkeeping leave less free than a Qwen-only one. A mix names its models
    # in `sizes`; a single-model run names it in `model`.
    capacity_ram, capacity_vram = capacity_for(sizes if sizes is not None else [model])
    names = sorted(trace)[:model_count]
    # Warm start: the experiment loads its model set before the measured window
    # (an operator brings the host up with N models), so the first boot of each
    # model is outside the latency statistics. A model evicted for capacity
    # later pays its system's cold cost on the next arrival, inside them.
    state = {n: dict(state="packed", last=-1e9) for n in names}
    booted = set(names)
    events = sorted((t, n) for n in names for t in trace[n])
    first_tokens, per_tokens = [], []
    activations = cold = 0
    peak_ram = peak_vram = 0.0
    served = {n: 0 for n in names}
    worst = {n: dict(ttft=[], tpot=[]) for n in names}

    def footprint():
        """The pool this system holds for its model set.

        A parked model costs the system's parked footprint; an always-resident
        engine has no parked state, so every model it has booted holds the
        serving footprint.
        """
        ram = vram = 0.0
        for name, s in state.items():
            size = (sizes or {}).get(name, MODEL_GIB[model])
            if s["state"] == "disk":
                continue
            if spec.get("always_active") or spec.get("memoryless") or s["state"] == "active":
                ram += size["serving_ram"]
                vram += size["serving_vram"]
            else:
                # A parked model keeps its state where the system puts it. A
                # system with a fixed per-process cost adds the model's own
                # bytes to it; one without scales the whole footprint.
                if "park_ram_fixed" in spec:
                    ram += spec["park_ram_fixed"] + size["weights"]
                    vram += (spec.get("park_vram_fixed") or 0) + size["weights"]
                elif "park_ram" in size:
                    # A model with a measured parked split keeps it; scaling
                    # Qwen's numbers would assume the two tiers divide the
                    # weights like Qwen's do, which Flash's Expert bank does not.
                    ram += size["park_ram"]
                    vram += size["park_vram"]
                else:
                    scale = size["weights"] / MODEL_GIB["qwen3-0.6b"]["weights"]
                    ram += spec["park_ram"] * scale
                    vram += spec["park_vram"] * scale
        return ram, vram

    for t, name in events:
        st = state[name]
        latency = 0.0
        if st["state"] == "disk":
            # Loaded from disk and ready to serve: one cost, not load plus wake.
            latency += reload_for(name)
            booted.add(name)
            cold += 1
        elif st["state"] == "packed" and not spec.get("always_active"):
            latency += reload_for(name) if wake_scales else wake_for(name)
            activations += 1
        st["state"] = "active"
        # Keep the pool inside its capacities: evict least recently used
        # models to disk, never the one serving now.
        while True:
            ram, vram = footprint()
            if ram <= capacity_ram and vram <= capacity_vram:
                break
            victims = [n for n in names if state[n]["state"] in ("packed", "active") and n != name]
            if not victims:
                break
            victim = min(victims, key=lambda n: state[n]["last"])
            state[victim]["state"] = "disk"
        ram, vram = footprint()
        peak_ram, peak_vram = max(peak_ram, ram), max(peak_vram, vram)
        # A resident engine is always active, so its pool is the parked set too.
        if spec.get("always_active"):
            for n in names:
                if state[n]["state"] == "disk" and n != name:
                    pass
        st["last"] = t
        st["state"] = "disk" if spec.get("memoryless") else ("packed" if park_when_idle else "active")
        _prefill, decode, _complete = serving_ms(generated[served[name] % len(generated)],
                                                 max(1, min(4, len(names))))
        served[name] += 1
        first_tokens.append(latency + _prefill)
        per_tokens.append(decode)
        worst[name]["ttft"].append(latency + _prefill)
        worst[name]["tpot"].append(decode)

    def p99(values):
        """Nearest-rank p99: with few samples it is the worst one, so a single
        cold start in a model's traffic is not hidden by rounding."""
        values = sorted(values)
        if not values:
            return 0.0
        rank = math.ceil(0.99 * len(values))
        return values[min(len(values), max(1, rank)) - 1]

    model_ttft = max((p99(v["ttft"]) for v in worst.values()), default=0.0)
    model_tpot = max((p99(v["tpot"]) for v in worst.values()), default=0.0)
    return dict(ttft_ms=model_ttft, tpot_ms=model_tpot, activations=activations,
                cold=cold, peak_ram=peak_ram, peak_vram=peak_vram)


ACTIVE_RAM_GIB = 1.21        # Qwen3-0.6B weights an active engine holds in RAM
ACTIVE_VRAM_GIB = 1.96       # and in VRAM (result5-activation rows)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--json", action="store_true")
    p.add_argument("--max-models", type=int, default=32)
    p.add_argument("--hours", type=float, default=24.0, help="trace slice, in hours")
    p.add_argument("--scale", type=float, default=1.0,
                   help="arrival-rate multiplier: compresses the trace timeline")
    p.add_argument("--model", default="qwen3-0.6b", choices=sorted(MODEL_GIB),
                   help="model size to simulate (a reload scales with the weights)")
    p.add_argument("--mix", default=None,
                   help="comma-separated model counts, e.g. qwen3-8b:3,qwen3-0.6b:2; "
                        "overrides --copies and mixes the sizes in one pool")
    p.add_argument("--slo-first-token-ms", type=float, default=SLO_FIRST_TOKEN_MS,
                   help="first-token SLO in ms (the 09:35 order asks for 100 ms too)")
    p.add_argument("--slo-per-token-ms", type=float, default=SLO_PER_TOKEN_MS)
    p.add_argument("--copies", type=int, default=1,
                   help="copies of each traced model (the design's 'several copies of each model')")
    p.add_argument("--no-park", action="store_true",
                   help="each activated model stays active (no parking)")
    a = p.parse_args()

    trace = arrivals(a.hours, a.scale, a.copies)
    sizes = None
    if a.mix:
        # A heterogeneous pool: "qwen3-8b:3,qwen3-0.6b:2" gives three copies of
        # the 8B and two of the 0.6B, all sharing the same RAM and VRAM budget.
        counts = {}
        for item in a.mix.split(","):
            name, count = item.split(":")
            counts[name.strip()] = int(count)
        base = arrivals(a.hours, a.scale, 1)
        names = sorted(base)
        trace, sizes = {}, {}
        for model, count in counts.items():
            for k in range(count):
                for n in names:
                    key = f"{model}-{n}-copy{k}"
                    trace[key] = base[n]
                    sizes[key] = MODEL_GIB[model]
    generated = lengths()
    def largest_for(system, park):
        largest, detail = 0, None
        for n in range(1, min(a.max_models, len(trace)) + 1):
            r = simulate(system, n, trace, generated, park_when_idle=park, model=a.model, sizes=sizes)
            if r["ttft_ms"] <= a.slo_first_token_ms and r["tpot_ms"] <= a.slo_per_token_ms:
                largest, detail = n, r
            else:
                break
        return largest, detail

    rows = []
    for system in SYSTEMS:
        policies = [("stay", False)] if SYSTEMS[system].get("always_active") else [("park", True), ("stay", False)]
        results = []
        for name, park in policies:
            largest, detail = largest_for(system, park)
            results.append(dict(policy=name, largest_models=largest, detail=detail))
        best = max(results, key=lambda r: r["largest_models"])
        others = [r for r in results if r is not best and r["largest_models"]]
        for r in results:
            d = r["detail"]
            rows.append(dict(system=system, policy=r["policy"], largest_models=r["largest_models"],
                             **(dict(p99_first_token_ms=round(d["ttft_ms"], 1),
                                     p99_per_token_ms=round(d["tpot_ms"], 2),
                                     activations=d["activations"], cold=d["cold"],
                                     peak_ram_gb=round(d["peak_ram"], 2),
                                     peak_vram_gb=round(d["peak_vram"], 2)) if d else {})))
    out = dict(rows=rows, slo=dict(first_token_ms=a.slo_first_token_ms, per_token_ms=a.slo_per_token_ms),
               trace_models=len(trace), hours=a.hours, scale=a.scale, copies=a.copies,
               park_when_idle=not a.no_park,
               # The pools the run actually used: a Flash set leaves less free.
               capacity=dict(zip(("ram_gib", "vram_gib"),
                                 capacity_for(sizes if sizes is not None else [a.model]))))
    if a.json:
        print(json.dumps(out, indent=1))
        return
    print(f"model: {a.model} ({MODEL_GIB[a.model]['weights']:.2f} GB of weights)\n"
          f"SLO: first token <= {SLO_FIRST_TOKEN_MS:.0f} ms and <= {SLO_PER_TOKEN_MS:.0f} ms per token, every model")
    rate = sum(len(v) for v in trace.values()) / (a.hours * 3600.0) * a.scale
    print(f"trace: {len(trace)} models, {sum(len(v) for v in trace.values())} arrivals over {a.hours:.0f} h "
          f"({rate*60:.1f} requests/min at this scale); "
          f"capacity {GUEST_RAM_GIB:.0f} GiB RAM and {GUEST_VRAM_GIB:.0f} GiB VRAM\n")
    print(f"{'system':13s} {'policy':5s} {'models':>6s} {'p99 ttft':>9s} {'p99/tok':>8s} {'wakes':>7s} {'cold':>5s} {'peak RAM':>9s} {'peak VRAM':>10s}")
    for r in rows:
        print(f"{r['system']:13s} {r['policy']:5s} {r['largest_models']:6d} {r.get('p99_first_token_ms',0):8.1f}ms "
              f"{r.get('p99_per_token_ms',0):7.2f}ms {r.get('activations',0):7d} {r.get('cold',0):5d} "
              f"{r.get('peak_ram_gb',0):8.2f}G {r.get('peak_vram_gb',0):9.2f}G")
    best_of = {}
    for r in rows:
        if r["largest_models"] > best_of.get(r["system"], {}).get("largest_models", -1):
            best_of[r["system"]] = r
    mine = best_of["modelos"]
    # The parking baselines are the ones a wake cost decides; ServerlessLLM-style
    # loading and always-resident are reported separately because they trade a
    # parked footprint for a reload instead.
    # The order (07:40 item 3) wants the ratio against the STRONGEST row of
    # every baseline, not only the parking ones.
    strongest = max((r for k, r in best_of.items() if k != "modelos"),
                    key=lambda r: r["largest_models"])
    capped = [k for k, r in best_of.items() if r["largest_models"] >= len(trace)]
    if capped:
        print(f"note: {', '.join(capped)} reached the trace's own limit of {len(trace)} models, "
              f"so those rows are not capacity-bound and their true count is at least this")
    print(f"\nModelOS {mine['largest_models']} against the STRONGEST baseline "
          f"({strongest['system']} {strongest['largest_models']}): "
          f"{mine['largest_models'] / max(1, strongest['largest_models']):.2f}x")
    for name, label in (("vllm-sleep1", "vLLM sleep 1"), ("linux-resident", "Linux always-resident"),
                        ("modelos-no-park", "ModelOS without parking"),
                        ("serverlessllm", "ServerlessLLM-style"), ("one-process", "one-process multi-model"),
                        ("criu", "CRIU"), ("vllm-sleep2", "vLLM sleep 2")):
        r = best_of.get(name)
        if r:
            print(f"  vs {label:26s} {r['largest_models']:3d}  "
                  f"{mine['largest_models'] / max(1, r['largest_models']):.2f}x")


if __name__ == "__main__":
    main()