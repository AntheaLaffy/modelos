# Baselines once: frozen-plan coverage, 2026-12-04

Source: `docs/osdi/experiments.md` (quotes 429/470/565/660), the committed `results/bench/*.json` suite reports, and `results/index.jsonl`. Source revision: `dc69dafda`. No device or baseline was run for this inventory. Existing records are retained, including unsuccessful attempts. “已有记录” means a run record exists; the numeric column states what it actually supplies. “缺” means the required observation is absent, not that an existing record is discarded.

Final state: **4 never-run existing scenes scheduled automatically; several figure fields and unsupported controls remain missing. The complete frozen baseline matrix is not yet measured.** Existing attempts are not run again.

## Required figures

| Figure | Required baseline/control | Existing / missing and action |
| --- | --- | --- |
| RQ1 (a), (b), (c): model count, rate, SLO | kvcached; ServerlessLLM; vLLM sleep 1/2; resident fixed shares/time slicing; MPS; Aegaeon | All seven have count-2 records below. kvcached has 600/600, SLO attainment 1.0. Six other records contain failure/termination outcomes. Existing count-2 results are reused, as quote 565 allows one count per never-run baseline; they do not supply unmeasured rate/SLO/large-mix points. No repeated run or extrapolation. |
| RQ2 (a): activation/park/wake | vLLM sleep 1/2; ServerlessLLM loading; CRIU restore | 0.6B vLLM sleep-1 and fresh Strata activation: existing 5-sample records. 27B short/long sleep-1/2: existing attempts, missing latency values. ServerlessLLM activation and matched 27B/Flash CRIU have no frozen scene. Reuse records; missing fields stay listed. |
| RQ2 (b): cold start | CRIU, fresh SGLang, ServerlessLLM; frozen additional vLLM/llama.cpp controls | Existing 0.6B CRIU/SGLang, 27B SGLang/vLLM/llama.cpp, Flash llama.cpp records. 27B llama.cpp is **36.241377345 s, n=1, efe643a4c**. ServerlessLLM and matched large-model CRIU have no corresponding frozen cold-start scene. |
| RQ2 (c): concurrent Flash sessions | Strata at N=1 | `agentx-flash-strata-sessions20` already attempted in run 47201908763; reused. Its missing metrics do not trigger a repeated attempt. Native N=1/2/4 scenes and settings are unchanged. |
| RQ3: global budget | Fixed-share off/on twins from RQ1 | Existing system ablation remains in normal rotation; no extra vendor baseline. |
| RQ3: priority/preemption | XSched, LithOS, MPS priority, time slicing | XSched native function failure record exists; LithOS has released-library function evidence, no inference scene. Matched MPS-priority/time-slicing chat-agent scenes are absent. RQ1 controls are not relabelled as these experiments. |
| RQ3: copy engines, counters, faults, pages | The same system with each mechanism off/on | Existing 27B/Flash ablations stay unchanged. This task adds no control kind or hardware experiment. |
| RQ4 W1: per-step TTFT/TPOT and job throughput | 27B vLLM MTP, SGLang MTP, SGLang HiCache; Flash Strata, KTransformers, llama.cpp | Existing sample20 records retained. Whole-session controls exist for six engines/scenes; **four never-run sessions20 scenes are scheduled once**, listed below. KTransformers pinned support evidence contains no Flash qwen4exp server/scene. |
| RQ4 W2: concurrency and SLO against rate | Same frozen engines on chat traffic | Existing Strata 1/4-client and 27B vLLM/SGLang MTP floor receipts are now explicitly reused. They retain original shapes/corpora; they are not substituted for missing per-rate, 2x-length, HiCache or llama.cpp points. No matching frozen scene is added. |
| RQ5: per-token/CPU/threads/interrupts/kernel text | The same model Image on Linux/vendor stack | Both same-Image Linux scenes have existing attempts; reused once. Earlier vLLM/Strata RQ5 engine records are also retained; they are not relabelled as identical-Image observations. Missing serving/counter fields remain missing. |
| M1 startup stages accompanying RQ2/RQ5 | vLLM, SGLang, Strata | All three stage scenes have existing attempts. Engine-log load components, first-token observations and measured vLLM stages are exported; unmeasured fields do not schedule another capture. |

## Per-scene receipts

`n` below is exported sample count by metric; `0` means no numeric metric was exported by the suite summary, not proof that every original receipt field is absent. Original closed-loop data and boundaries remain in the linked index records. Historical jobs without a GitHub run id keep `run_id: null` and their original job id; no id is invented.

| RQ | Scene | State | Numbers / n | Commit | Run / receipt |
| --- | --- | --- | --- | --- | --- |
| RQ1 | `rq1-count-2-kvcached` | 已有记录 | ttft_ms=69.575822; n=600<br>tpot_ms=6.850676666666666; n=600<br>slo_attainment=1.0; n=600 | `ea3bf6a5e` | `/workspaces/modelos/jobs/bench-rq1-count-2-kvcached-1795863550465501413` |
| RQ1 | `rq1-count-2-sleep1` | 已有记录 | existing record; exported n=0 | `9025f0e3e` | `bench-rq1-count-2-sleep1-1795867547222721558` |
| RQ1 | `rq1-count-2-sleep2` | 已有记录 | existing record; exported n=0 | `65360390a` | `bench-rq1-count-2-sleep2-1796303467775251731` |
| RQ1 | `rq1-count-2-sllm-native` | 已有记录 | existing record; exported n=0 | `65360390a` | `bench-rq1-count-2-sllm-native-1796303551880188477` |
| RQ1 | `rq1-count-2-mps` | 已有记录 | existing record; exported n=0 | `65360390a` | `bench-rq1-count-2-mps-1796303635734029075` |
| RQ1 | `rq1-count-2-resident-timeslice` | 已有记录 | existing record; exported n=0 | `65360390a` | `bench-rq1-count-2-resident-timeslice-1796303719945583564` |
| RQ1 | `rq1-count-2-aegaeon` | 已有记录 | existing record; exported n=0 | `65360390a` | `bench-rq1-count-2-aegaeon-1796303804550111276` |
| RQ4 | `agentx-27b-vllm-mtp-sample20` | 已有记录 | existing record; exported n=0 | `d2c20bce5` | `bench-agentx-27b-vllm-mtp-sample20-1795859913560685499` |
| RQ4 | `agentx-27b-sglang-mtp-sample20` | 已有记录 | ttft_ms=265.820763; n=5<br>tpot_ms=3.6767746521739126; n=5 | `52bbeb3fe` | `/workspaces/modelos/jobs/bench-agentx-27b-sglang-mtp-sample20-1795873796692119683` |
| RQ4 | `agentx-27b-sglang-mtp-hicache-sample20` | 已有记录 | ttft_ms=269.893468; n=5<br>tpot_ms=151.684327; n=5 | `4b53dbfb0` | `/workspaces/modelos/jobs/bench-agentx-27b-sglang-mtp-hicache-sample20-1795868761886399158` |
| RQ4 | `agentx-flash-strata-sample20` | 已有记录 | ttft_ms=19052.06768; n=5<br>tpot_ms=8.001619058252427; n=5 | `a51c9c973` | `/workspaces/modelos/jobs/bench-agentx-flash-strata-sample20-1795872335198779068` |
| RQ4 | `agentx-flash-llamacpp-sample20` | 已有记录 | tpot_ms=106.75830782608696; n=5 | `a007fcd3d` | `/workspaces/modelos/jobs/bench-agentx-flash-llamacpp-sample20-1795881214002555539` |
| RQ4 | `strata-sharegpt-1client` | 已有记录 | existing record; exported n=0 | `eacc74fad` | `bench-strata-sharegpt-1client-1794508298223340298` |
| RQ4 | `strata-sharegpt-4clients` | 已有记录 | existing record; exported n=0 | `eacc74fad` | `bench-strata-sharegpt-4clients-1794508388794707979` |
| RQ4 | `qwen38-27b-nvfp4-vllm-mtp` | 已有记录 | existing record; exported n=0 | `12b2fb63d` | `bench-qwen38-27b-nvfp4-vllm-mtp-standard-r1` |
| RQ4 | `qwen38-27b-nvfp4-sglang-mtp` | 已有记录 | existing record; exported n=0 | `6e81f2946` | `bench-qwen38-27b-nvfp4-sglang-mtp-standard-r1` |
| RQ4 | `agentx-flash-strata-sessions20` | 已有记录 | existing record; exported n=0 | `4c6c2747e` | `bench-agentx-flash-strata-sessions20-1796332336376320328` |
| RQ4 | `agentx-27b-llamacpp-sessions20` | 已有记录 | tpot_ms=0.0; n=8 | `4d1dc8eb0` | `/workspaces/modelos/jobs/bench-agentx-27b-llamacpp-sessions20-1795903175282688747` |
| RQ2 | `cold-start-criu` | 已有记录 | qemu_to_first_s=28.539123161; n=5 | `4fcf6e317` | `/workspaces/modelos/jobs/bench-cold-start-criu-1794495212022526566` |
| RQ2 | `cold-start-sglang` | 已有记录 | qemu_to_first_s=87.935956781; n=5 | `8db1a6639` | `/workspaces/modelos/jobs/bench-cold-start-sglang-1794492312450605268` |
| RQ2 | `cold-start-27b-sglang-sample20` | 已有记录 | existing record; exported n=0 | `bafe78419` | `bench-cold-start-27b-sglang-sample20-1795859329754407984` |
| RQ2 | `cold-start-27b-vllm-sample20` | 已有记录 | existing record; exported n=0 | `2c2e408b4` | `bench-cold-start-27b-vllm-sample20-1796289508261868391` |
| RQ2 | `cold-start-27b-llamacpp-sample20` | 已有记录 | qemu_to_first_s=36.241377345; n=1 | `efe643a4c` | `/workspaces/modelos/jobs/bench-cold-start-27b-llamacpp-sample20-1795902999743515111` |
| RQ2 | `cold-start-flash-llamacpp-sample20` | 已有记录 | qemu_to_first_s=50.713741506; n=1 | `82047f3d8` | `/workspaces/modelos/jobs/bench-cold-start-flash-llamacpp-sample20-1795904296590405891` |
| RQ2 | `activation-27b-vllm-sleep1-sample20` | 已有记录 | existing record; exported n=0 | `6852f2115` | `bench-activation-27b-vllm-sleep1-sample20-1795872552592009252` |
| RQ2 | `activation-27b-vllm-sleep2-sample20` | 已有记录 | existing record; exported n=0 | `2c2e408b4` | `bench-activation-27b-vllm-sleep2-sample20-1796289508639882214` |
| RQ2 | `activation-27b-vllm-sleep1-long-sample20` | 已有记录 | existing record; exported n=0 | `4c6c2747e` | `bench-activation-27b-vllm-sleep1-long-sample20-1796332254331956510` |
| RQ2 | `activation-27b-vllm-sleep2-long-sample20` | 已有记录 | existing record; exported n=0 | `4c6c2747e` | `bench-activation-27b-vllm-sleep2-long-sample20-1796332293662468471` |
| RQ2 | `activation-vllm-sleep1` | 已有记录 | activate_to_first_token_s=1.615871289; n=5 | `1842c14fd` | `/workspaces/modelos/jobs/bench-activation-vllm-sleep1-1794497825108927189` |
| RQ2 | `activation-strata-fresh` | 已有记录 | activate_to_first_token_s=31.947716757; n=5 | `b3e72e54d` | `/workspaces/modelos/jobs/bench-activation-strata-fresh-1794496804120245274` |
| RQ3 | `XSched` | 已有记录 | existing record; exported n=0 | `not recor` | `/workspaces/modelos/jobs/base-xsched-function-r3` |
| RQ5-M1 | `rq5-27b-linux-image-sample20` | 已有记录 | existing record; exported n=0 | `94cf51ea0` | `bench-rq5-27b-linux-image-sample20-1796340612067124379` |
| RQ5-M1 | `rq5-flash-linux-image-sample20` | 已有记录 | existing record; exported n=0 | `eace7d1f2` | `bench-rq5-flash-linux-image-sample20-1796339225979422292` |
| RQ5-M1 | `rq5-27b-vllm-sample20` | 已有记录 | existing record; exported n=0 | `82d1954a4` | `bench-rq5-27b-vllm-sample20-1795859579977228175` |
| RQ5-M1 | `rq5-flash-strata-sample20` | 已有记录 | ttft_ms=19438.970837; n=5<br>tpot_ms=6.830380127118644; n=5 | `c5a59a48d` | `/workspaces/modelos/jobs/bench-rq5-flash-strata-sample20-1795862822792142784` |
| RQ5-M1 | `m1-27b-vllm-stages-sample20` | 已有记录 | pinned_staging_s=0.055615427; n=1 | `76c026e3c` | `47157255796` |
| RQ5-M1 | `m1-27b-sglang-stages-sample20` | 已有记录 | first_token_s=0.9253695719999999; n=1 | `6c5d62bb8` | `47091605869` |
| RQ5-M1 | `m1-flash-strata-stages-sample20` | 已有记录 | first_token_s=1.647833957; n=1<br>pinned_staging_s=10.0; n=1 | `6c5d62bb8` | `47091605869` |
| RQ3 | `LithOS` | 已有记录 | existing record; exported n=0 | `not recor` | `eval/bench/evidence/libsmctrl-function-r2.json` |
| RQ4 | `KTransformers` | 已有记录 | existing record; exported n=0 | `not recor` | `eval/bench/evidence/ktransformers-v0.7.2-architecture.json` |
| RQ4 | `agentx-27b-sglang-mtp-sessions20` | 缺；已接原时钟轮转 | n=null；尚未运行 | — | 下一次及后续 g485 RQ4 时段各取一项 |
| RQ4 | `agentx-27b-sglang-mtp-hicache-sessions20` | 缺；已接原时钟轮转 | n=null；尚未运行 | — | 下一次及后续 g485 RQ4 时段各取一项 |
| RQ4 | `agentx-27b-vllm-mtp-sessions20` | 缺；已接原时钟轮转 | n=null；尚未运行 | — | 下一次及后续 g485 RQ4 时段各取一项 |
| RQ4 | `agentx-flash-llamacpp-sessions20` | 缺；已接原时钟轮转 | n=null；尚未运行 | — | 下一次及后续 g485 RQ4 时段各取一项 |

## Once-only behavior and verification

- The existing dispatcher remains g485 :00 / lab :30, at most one device workflow per GPU per hour. No workflow is manually dispatched here. g485 owns baseline attempts; lab keeps its original system selection.
- The runner chooses one missing frozen baseline in its existing RQ part. It uses the original scene and 1200-second sessions20 allowance. Subsequent scheduled RQ4 batches advance without coordinator action; regular system points resume when no baseline is pending.
- Any indexed receipt, committed suite job, or durable pre-launch marker suppresses another attempt, including errors and interrupted publication. Marker files live under `/workspaces/modelos/evidence/baseline-once/` and are never removed as build artifacts.
- The result `baselines` field keeps samples, original commit, run id when recorded, and raw source. The current inventory is `results/bench/baselines-once-20261204.json`. New run results use the existing workflow publication step.
- Verification: 28 focused existing Python tests passed; simulation preserved 32 native scene configurations, advanced the four missing frozen session scenes once, prevented lab duplication, and skipped a repeated attempt after a simulated failure. No simulated result is written to repository results.
- Dry-run resolved the first missing RQ4 baseline without starting a guest. No new baseline number is claimed.

Outstanding: four scheduled device observations, the previously attempted records with missing figure fields, and the frozen-plan controls with no runnable scene. Resolving unavailable engine support or adding new configurations is outside this task; existing records are not rerun.
