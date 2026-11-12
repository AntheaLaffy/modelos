# ARTIFACT: ModelOS benchmarks

Every number in `docs/design.md` and `docs/osdi/plan.md` comes from one
framework here. This file is the artifact-review entry point: hardware, setup,
a claim-to-experiment table, runtimes, expected results with tolerances, and the
one command for each table.

## The one entry point

```
./modelos bench list                      every experiment and the claim it backs
./modelos bench run <experiment> [--wait] build if needed, run, write a results line
./modelos bench report <table>            regenerate a paper table from results/index.jsonl
```

`bench run` freezes the scene into `bench/scenes/<experiment>.json` and records
that repository path in the results line, so every number traces back to the
file that produced it. No scene, corpus or wrapper stays outside Git.

## Hardware

| | |
|---|---|
| GPU | RTX 5090, 32 GB VRAM, Resizable BAR, Gen5 x16 |
| CPU | Intel Core Ultra 9 285K: 8 P-cores (5.5-5.7 GHz), 16 E-cores |
| RAM | 64 GB DDR5-6000, dual channel |
| Disk | Crucial T710 2 TB NVMe, Gen5 x4 |
| Hypervisor | QEMU 10.2.1, KVM, GPU passed through with VFIO |
| Host kernel | 7.3.0-rc3 |
| Guest | Linux 6.12.113, NVIDIA 615.78.08 |

Guests are pinned: the small-model guest gets 8 vCPUs on P-cores 0-7 and 32 GiB;
the offload guest gets 20 vCPUs on CPUs 0-19 and 32 GiB; CPUs 20-23 hold QEMU
I/O and the load generator. All systems share one launcher
(`serve/eval/guest.py`), one timing disk (`format=raw,cache=none,aio=io_uring`),
and one load generator (`serve/eval/loadgen`). Baselines are the release builds
the plan freezes: vLLM 0.32.0, SGLang 0.5.23, TensorRT-LLM 1.2.1, Strata
0.1.45.3.

## Layout

| Path | Contents |
|---|---|
| `bench/experiments/<claim>/<scene>.json` | one scene per number behind a claim |
| `bench/corpora/` | small corpora, in Git |
| `bench/data.toml` | every large input (models, packs, traces, environments), once, with source, revision and size |
| `bench/manifest.toml` | experiments to claim, kind, results-line case, runtime, tolerance |
| `bench/tables/<table>.toml` | paper table to the results lines that fill it |
| `bench/scenes/` | the frozen scene each run used (written by `bench run`) |
| `results/index.jsonl` | every results line, one per run |

A scene names data by `bench/data.toml` key (`{data:qwen3-0_6b_hf}`), never by
absolute path.

## Claims and their experiments

| Claim (design line, plan line) | Experiment | System | Runtime | Expected (tolerance) |
|---|---|---|---|---|
| Models per GPU at the same SLO (design "Headline: a many-model GPU host", plan line 57) | `qwen4-vllm-sleep1` | vLLM 0.32.0, sleep level 1, four copies | ~20 min | four copies fit in one 32 GiB guest with 0.20 VRAM each; absolute tok/s within 15% of the results line |
| Models per GPU, ModelOS side | (pending: needs more than one Qwen Image per guest) | ModelOS | - | - |
| Single-model floor (plan line 58) | see `docs/osdi/single-model-floor.md` | vLLM, SGLang, Strata | - | - |

The simulation behind the headline's expected counts is
`experiments/headline-sim/` (no GPU, seconds); it is a costing tool, not a
replacement for the real runs.

## Tables and their one command

| Table | Command | Lines it reads |
|---|---|---|
| Headline: models per GPU at the same SLO | `./modelos bench report headline` | `sim-headline-*` (simulation), to be joined by `bench-headline-*` real runs |

## Badges (ACM artifact review)

- **Available**: everything needed is in this repository plus the inputs listed
  in `bench/data.toml`; no config or wrapper lives outside Git.
- **Functional**: `./modelos bench run <experiment> --wait` runs end to end on
  the hardware above; `./modelos bench report headline` regenerates the table.
- **Replicated**: a re-run must land inside each experiment's tolerance in
  `bench/manifest.toml`; counts of models that fit must match exactly.

## Rules from now on

1. Every job runs through `./modelos bench run`.
2. Every results line names its `bench/` scene.
3. No new loose script: run logic becomes a `bench` subcommand or moves to
   `experiments/archive/`.
4. Nothing is deleted during migration; old configs move, they do not vanish.