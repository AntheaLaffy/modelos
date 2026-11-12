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

GUEST_RAM_GIB = 32.0
GUEST_VRAM_GIB = 32.0
MODEL_GIB = {"qwen3-0.6b": dict(serving_ram=1.21, serving_vram=1.96)}

SYSTEMS = {
    # park_* is what an idle model costs; wake_ms is parked -> serving.
    "modelos": dict(park_ram=1.21, park_vram=0.12, wake_ms=36.7, cold_ms=6830.0),
    "vllm-sleep1": dict(park_ram=6.52, park_vram=1.00, wake_ms=54.5, cold_ms=1702.0),
    "vllm-sleep2": dict(park_ram=6.52, park_vram=1.00, wake_ms=1702.0, cold_ms=1702.0),
    "criu": dict(park_ram=1.21, park_vram=0.12, wake_ms=22360.0, cold_ms=22360.0),
    # An always-resident engine cannot park anything: idle costs the full copy.
    # An always-resident engine keeps every booted model loaded, so its
    # footprint is the serving one and nothing is ever parked or woken.
    "resident": dict(park_ram=1.21, park_vram=1.96, wake_ms=6830.0, cold_ms=6830.0,
                     always_active=True),
    # ServerlessLLM-style fast loading: a loaded model stays loaded (there is
    # no park/wake state), and eviction means reloading from disk. Its published
    # loading rate is 3.5 GB/s per model on NVMe with parallel I/O
    # (ServerlessLLM, OSDI'24, section 6); the measured disk activation of this
    # repository (282.6 ms, result5-activation-qwen-alone) is the same order and
    # is the number used here.
    "serverlessllm": dict(park_ram=1.21, park_vram=1.96, wake_ms=282.6, cold_ms=282.6,
                          always_active=True),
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


def arrivals(hours=None, scale=1.0):
    """`scale` compresses the timeline: 16 means 16x the arrival rate."""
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
            trace[f"model-{n:02d}"] = times
    return trace


def lengths():
    rows = list(csv.DictReader((TRACES / "azure-conv.csv").open()))
    return [int(r["GeneratedTokens"]) for r in rows]


def simulate(system, model_count, trace, generated, *, park_when_idle):
    """Replay `model_count` models of the trace.

    Returns the worst model's p99 first token and per-token times, plus the
    activation count and the peak footprint. A model that is not active pays
    wake (from park) or cold (from disk) before serving.
    """
    spec = SYSTEMS[system]
    capacity_ram = GUEST_RAM_GIB
    capacity_vram = GUEST_VRAM_GIB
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
        for s in state.values():
            if s["state"] == "disk":
                continue
            if spec.get("always_active") or spec.get("memoryless") or s["state"] == "active":
                ram += ACTIVE_RAM_GIB
                vram += ACTIVE_VRAM_GIB
            else:
                ram += spec["park_ram"]
                vram += spec["park_vram"]
        return ram, vram

    for t, name in events:
        st = state[name]
        latency = 0.0
        if st["state"] == "disk":
            # Loaded from disk and ready to serve: one cost, not load plus wake.
            latency += spec["cold_ms"]
            booted.add(name)
            cold += 1
        elif st["state"] == "packed" and not spec.get("always_active"):
            latency += spec["wake_ms"]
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
    p.add_argument("--no-park", action="store_true",
                   help="each activated model stays active (no parking)")
    a = p.parse_args()

    trace = arrivals(a.hours, a.scale)
    generated = lengths()
    def largest_for(system, park):
        largest, detail = 0, None
        for n in range(1, min(a.max_models, len(trace)) + 1):
            r = simulate(system, n, trace, generated, park_when_idle=park)
            if r["ttft_ms"] <= SLO_FIRST_TOKEN_MS and r["tpot_ms"] <= SLO_PER_TOKEN_MS:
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
    out = dict(rows=rows, slo=dict(first_token_ms=SLO_FIRST_TOKEN_MS, per_token_ms=SLO_PER_TOKEN_MS),
               trace_models=len(trace), hours=a.hours, scale=a.scale, park_when_idle=not a.no_park,
               capacity=dict(ram_gib=GUEST_RAM_GIB, vram_gib=GUEST_VRAM_GIB))
    if a.json:
        print(json.dumps(out, indent=1))
        return
    print(f"SLO: first token <= {SLO_FIRST_TOKEN_MS:.0f} ms and <= {SLO_PER_TOKEN_MS:.0f} ms per token, every model")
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
    parked = [r for k, r in best_of.items() if k not in ("modelos", "resident", "serverlessllm")]
    best = max(parked, key=lambda r: r["largest_models"])
    srv = best_of.get("serverlessllm")
    if srv:
        print(f"ServerlessLLM-style loading reaches {srv['largest_models']} "
              f"(p99 {srv.get('p99_first_token_ms',0):.1f} ms): the strongest baseline for this trace")
    print(f"\nModelOS {mine['largest_models']} against the strongest parking baseline "
          f"({best['system']} {best['largest_models']}): "
          f"{mine['largest_models'] / max(1, best['largest_models']):.2f}x")
    resident = best_of["resident"]
    print(f"against always-resident ({resident['largest_models']}): "
          f"{mine['largest_models'] / max(1, resident['largest_models']):.2f}x")


if __name__ == "__main__":
    main()