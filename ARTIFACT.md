# ARTIFACT: ModelOS benchmarks

Every number in `docs/design.md` and `docs/osdi/plan.md` comes from one
framework here. This file is the artifact-review entry point: hardware, setup,
a claim-to-experiment table, runtimes, expected results with tolerances, and the
one command for each table.

## The one entry point

```
./modelos bench list [--claim C]          every experiment and the claim it backs
./modelos bench fetch [--strict]          check every large input in bench/data.toml, with its source
./modelos bench run <experiment> [--wait] one experiment: build if needed, run, write a results line
./modelos bench run <experiment> --dry-run  freeze and check the scene, then stop: no guest, no GPU lock (0.03 s)
./modelos bench run --claim <claim> --dry-run every experiment behind one table, checked without booting
./modelos bench index                     append a results row for every finished job that has none
./modelos bench run --claim <claim>       every experiment behind one paper table, in order
./modelos bench run --all                 the whole standard pass (each engine in its one configuration)
./modelos bench report <table>            regenerate a paper table from results/index.jsonl
```

`--dry-run` does everything a run does before a guest boots -- the manifest entry, the scene and its substitutions,
the model and closed-reference checks, the frozen copy under `eval/bench/scenes` -- and stops. It takes about 0.03 s per
scene and needs no GPU lock, so a lane can check a scene on the seconds a check costs. `bench index` recovers rows
for jobs that finished but whose line is absent (the index is a working-tree file, so a checkout or a rebase can
lose one; the job directory, which is raw data, still holds the measurement).

`bench run --claim` is the standard pass: no parameter changes, each engine in
the one configuration its scene names. Every experiment runs this way; no
config lives outside `eval/bench/`.

`bench run` freezes the scene into `eval/bench/scenes/<experiment>.json` and records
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
(`eval/guest.py`), one timing disk (`format=raw,cache=none,aio=io_uring`),
and one load generator (`eval/loadgen`). Baselines are the release builds
the plan freezes: vLLM 0.32.0, SGLang 0.5.23, TensorRT-LLM 1.2.1, Strata
0.1.45.3.

## Layout

| Path | Contents |
|---|---|
| `eval/bench/experiments/<claim>/<scene>.json` | one scene per number behind a claim |
| `eval/bench/corpora/` | small corpora, in Git |
| `eval/bench/data.toml` | every large input (models, packs, traces, environments), once, with source, revision and size |
| `eval/bench/manifest.toml` | experiments to claim, kind, results-line case, runtime, tolerance |
| `eval/bench/tables/<table>.toml` | paper table to the results lines that fill it |
| `eval/bench/scenes/` | the frozen scene each run used (written by `bench run`) |
| `results/index.jsonl` | every results line, one per run |

A scene names data by `bench/data.toml` key (`{data:qwen3-0_6b_hf}`), never by
absolute path.

## Claims and their experiments

| Claim | Experiments (one command: `bench run --claim <claim>`) | Table |
|---|---|---|
| Single-model floor (plan line 58) | `qwen3-8b-vllm`, `qwen3-8b-sglang`, `flash-sharegpt-1client`, `flash-sharegpt-4clients`, `strata-sharegpt-1client`, `strata-sharegpt-4clients`, `q1-192-modelos`, `q1-192-vllm` | `docs/osdi/single-model-floor.md` |
| Result 1: two models on one GPU | `flash-qwen-strata`, `flash-qwen-lru`, `result1-linux` | plan result 1 |
| Result 3: concurrency at SLO rates | `q1-rates-modelos` (plus the q1 baseline rows) | plan result 3 |
| Cold start | `cold-start-modelos`, `cold-start-criu`, `cold-start-sglang` | plan line 64 |
| Activation and idle cost | `activation-modelos-qwen`, `activation-vllm-sleep1`, `activation-strata-fresh` | plan lines 40, 79 |
| Faster lifecycle | `vllm-sleep1`, `vllm-sleep2`, `sglang-level1` | plan line 64 |
| Why an OS: short requests | `trtllm-short`, `short-requests-modelos`, `short-requests-sglang` | `bench report why-an-os` |
| Many-model host | `qwen4-vllm-sleep1` (vLLM control) and `headline-qwen4-modelos` (ModelOS, 178/178 complete) | `bench report headline-real` |
| Many-model host, per model | `headline-qwen4-modelos` -- one row per logical model: requests, complete, fraction, due->first p50/p99, due->end p99 | `bench report many-model-slo` |
| Many-model host, retained park/wake | `headline-qwen4-parkwake` -- park->retained, retained->ready, object-tier deltas per sample, guest-clock phase intervals | `bench report headline-real`; receipts in `parking.json` |
| Diagnostic: Flash placement controls | `flash-place-*` | engineering only |
| Diagnostic: Flash prefill controls | `flash-prefill-*` | engineering only |
| Diagnostic: production schedule capture, serving correctness | `qwen3-8b-vllm-capture`, `flash-qwen-idle`, `qwen-multi-image-smoke`, … | engineering only |

The simulation behind the headline's expected counts is
`experiments/headline-sim/` (no GPU, seconds); it is a costing tool, not a
replacement for the real runs.

## Tables and their one command

| Table | Command |
|---|---|
| Single-model floor | `./modelos bench report single-model-floor` |
| Result 1: two models on one GPU | `./modelos bench report result1` |
| Result 3: concurrency at SLO rates | `./modelos bench report result3` |
| Cold start | `./modelos bench report cold-start` |
| Activation and idle cost | `./modelos bench report why-an-os-activation` |
| Why an OS: short requests | `./modelos bench report why-an-os` |
| Many-model host (simulation, corrected) | `./modelos bench report headline` |
| Many-model host (real run) | `./modelos bench report headline-real` |

## Badges (ACM artifact review)

- **Available**: everything needed is in this repository plus the inputs listed
  in `eval/bench/data.toml`; no config or wrapper lives outside Git.
- **Functional**: `./modelos bench run <experiment> --wait` runs end to end on
  the hardware above; `./modelos bench report headline` regenerates the table.
- **Replicated**: a re-run must land inside each experiment's tolerance in
  `eval/bench/manifest.toml`; counts of models that fit must match exactly.

## Rules from now on

1. Every job runs through `./modelos bench run` (one experiment, `--claim` for a table, or `--all` for the standard pass).
2. Every results line names its `bench/` scene.
3. No new loose script: run logic becomes a `bench` subcommand or moves to
   `experiments/archive/`.
4. Nothing is deleted during migration; old configs move, they do not vanish.