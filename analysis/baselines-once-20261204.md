# Baselines once: remaining coverage, 2026-12-04

Quote 667: “baselin 都得有, 只能有一次.” Reviewed the inventory introduced by `99732a2ff` against the unchanged `docs/osdi/experiments.md`. Original numeric observations, commits and raw receipt links below are retained. No baseline, guest or device test was started by this change.

Current inventory: **已通过 12 / 排队一次跑 43 / 当前不可运行 15**. Counts are inventory entries: one runnable scene (a W2 scene has 18 windows), or one named unavailable model/workload control. They are not counts of engine brands. The optional MIG hardware control is listed separately and is not added to the frozen plan. This task completes wiring and component classification; pending device numbers remain unmeasured.

## What changes in the original rotation

- `device-bench.yml` keeps g485 :00 / lab :30 and the existing per-device serialization. g485 owns supplemental baselines except `cold-start-27b-sglang-sample20`, whose sole owner is lab. There is no manual dispatch or second device schedule.
- `baseline_part` in the existing manifest is the single baseline queue. A complete passed receipt suppresses rerunning its scene. Failed, censored and missing-field historical receipts and legacy pre-launch markers are retained but do not satisfy completion. The kvcached count-2 600/600 record and llama.cpp 27B cold-start **36.241377345 s, n=1, efe643a4c** are skipped.
- The `remaining-20261204` campaign consumes at most one supplemental launch per pending scene. The ten RQ2 scenes repaired below use its `rq2-wiring-20261204` subdirectory; their successful historical receipts still suppress all launches. Its durable marker under `/workspaces/modelos/evidence/baseline-once/remaining-20261204/` only prevents duplicate launches/retries in this campaign; it is never imported as a passed receipt. A failed supplemental run stays failed, with its own original commit and logs, and the next hour advances to the next scene.
- One pending baseline owns its original RQ slot. Its whole-run cap is retained (normally 1200 seconds plus 60 seconds suite margin; RQ3 controls 840 seconds), except the five W2 supplemental controls now use 1740 seconds plus 60 seconds margin as detailed below. The old 60–90 second baseline caps could terminate before the original readiness budget; they no longer suppress a missing measurement. Regular native jobs, configurations and limits resume unchanged after the supplemental queue for that part is consumed.
- W2 uses one fresh guest per engine for 18 labelled windows: 1x/in2x/out2x at .125/.25/.5/1/2/4 rps. Every window has the same two-second source prefix, exact texts/input/output lengths, arrival scaling and SLO as the existing native hourly suite. Each keeps its own config, raw observations and summary. The boot/cache state is shared as for native consecutive windows. This needs five starts, rather than 90.
- The two remaining legacy mixed baseline callers now use the same recorded-arrival client; the redundant async replay implementation is removed. No ModelOS scene is edited.

## Frozen-plan gap review

| Figure | Disposition |
| --- | --- |
| RQ1 | Reuse kvcached count-2; queue sleep1/sleep2/sllm-native/MPS/resident-timeslice/Aegaeon, whose old count-2 receipts do not pass. Quote 565 allows one count per baseline. No extra count/rate/SLO numbers are invented from that point. |
| RQ2 activation | Queue the four original 27B short/long sleep1/2 scenes and native ServerlessLLM 0.6B activation. Reuse the original 0.6B vLLM and Flash fresh-Strata activation samples. Large-model ServerlessLLM/CRIU and Flash vLLM components are itemized below. |
| RQ2 cold | Queue the original 27B SGLang/vLLM failures, new Flash Strata and native ServerlessLLM 0.6B cold scenes. Reuse both passing llama.cpp cold records and the original 0.6B CRIU/SGLang samples. |
| RQ2 Flash sessions | One owner for original Strata sessions20 (RQ2 N=1); its failed receipt does not suppress the supplement. Native N=1/2/4 scenes stay unchanged. |
| RQ3 | Add MPS-priority and ordinary time-slicing on both the original XSched 0.6B/27B workload and the exact native sample20 27B/Flash role assignments. The latter retain model roles, corpora, lengths, SLO and pacing. Concurrent 32 GB fit and mechanism engagement remain device observations; refusal is retained. XSched/LithOS exact-stack limits are below. Native mechanism ablations stay unchanged. |
| RQ4 W1 | Queue original sample20/session scenes without complete passes, including the former four never-run sessions and previous failed session attempts. Passing Strata/floor controls remain separate and are reused. KTransformers limits are below. |
| RQ4 W2 | Five new real-traffic controls, three 27B MTP/HiCache variants and two Flash engines, cover the 18 native rate/length windows. Their session, fixed-shape and W1 observations are not substituted for W2. |
| RQ5 / M1 | Same-Image Linux controls and incomplete stage captures remain queued. Existing successful engine-only Strata timing is retained as that engine control; it is not called a same-Image or complete CPU-counter comparison. No native RQ5 configuration changes. |

## Current scene queue

| RQ | Scene | Status | Passed receipt / old attempts |
| --- | --- | --- | --- |
| RQ4 | `strata-sharegpt-1client` | 已通过 | `bench-strata-sharegpt-1client-1794505583082734856; bench-strata-sharegpt-1client-1794506812885986421; bench-strata-sharegpt-1client-1794506922438780963; bench-strata-sharegpt-1client-1794507244346307270; bench-strata-sharegpt-1client-1794508298223340298; bench-strata-sharegpt-1client-1794505583082734856; bench-strata-sharegpt-1client-1794506812885986421; bench-strata-sharegpt-1client-1794506922438780963; bench-strata-sharegpt-1client-1794507244346307270; bench-strata-sharegpt-1client-1794508298223340298; bench-strata-sharegpt-1client-1794505583082734856; bench-strata-sharegpt-1client-1794506812885986421; bench-strata-sharegpt-1client-1794506922438780963; bench-strata-sharegpt-1client-1794507244346307270; bench-strata-sharegpt-1client-1794508298223340298; bench-strata-sharegpt-1client-1794505583082734856; bench-strata-sharegpt-1client-1794506812885986421; bench-strata-sharegpt-1client-1794506922438780963; bench-strata-sharegpt-1client-1794507244346307270; bench-strata-sharegpt-1client-1794508298223340298; bench-strata-sharegpt-1client-1794505583082734856; bench-strata-sharegpt-1client-1794506812885986421; bench-strata-sharegpt-1client-1794506922438780963; bench-strata-sharegpt-1client-1794507244346307270; bench-strata-sharegpt-1client-1794508298223340298; bench-strata-sharegpt-1client-1794505583082734856; bench-strata-sharegpt-1client-1794506812885986421; bench-strata-sharegpt-1client-1794506922438780963; bench-strata-sharegpt-1client-1794507244346307270; bench-strata-sharegpt-1client-1794508298223340298; bench-strata-sharegpt-1client-1794505583082734856; bench-strata-sharegpt-1client-1794506812885986421; bench-strata-sharegpt-1client-1794506922438780963; bench-strata-sharegpt-1client-1794507244346307270; bench-strata-sharegpt-1client-1794508298223340298; bench-strata-sharegpt-1client-1794505583082734856; bench-strata-sharegpt-1client-1794506812885986421; bench-strata-sharegpt-1client-1794506922438780963; bench-strata-sharegpt-1client-1794507244346307270; bench-strata-sharegpt-1client-1794508298223340298; bench-strata-sharegpt-1client-1794505583082734856; bench-strata-sharegpt-1client-1794506812885986421; bench-strata-sharegpt-1client-1794506922438780963; bench-strata-sharegpt-1client-1794507244346307270; bench-strata-sharegpt-1client-1794508298223340298; bench-strata-sharegpt-1client-1794505583082734856; bench-strata-sharegpt-1client-1794506812885986421; bench-strata-sharegpt-1client-1794506922438780963; bench-strata-sharegpt-1client-1794507244346307270; bench-strata-sharegpt-1client-1794508298223340298; bench-strata-sharegpt-1client-1794505583082734856; bench-strata-sharegpt-1client-1794506812885986421; bench-strata-sharegpt-1client-1794506922438780963; bench-strata-sharegpt-1client-1794507244346307270; bench-strata-sharegpt-1client-1794508298223340298; bench-strata-sharegpt-1client-1794508298223340298; bench-strata-sharegpt-1client-1794508298223340298` |
| RQ4 | `strata-sharegpt-4clients` | 已通过 | `bench-strata-sharegpt-4clients-1794505584124052193; bench-strata-sharegpt-4clients-1794506830441484958; bench-strata-sharegpt-4clients-1794506923997868172; bench-strata-sharegpt-4clients-1794507411271814752; bench-strata-sharegpt-4clients-1794508388794707979; bench-strata-sharegpt-4clients-1794505584124052193; bench-strata-sharegpt-4clients-1794506830441484958; bench-strata-sharegpt-4clients-1794506923997868172; bench-strata-sharegpt-4clients-1794507411271814752; bench-strata-sharegpt-4clients-1794508388794707979; bench-strata-sharegpt-4clients-1794505584124052193; bench-strata-sharegpt-4clients-1794506830441484958; bench-strata-sharegpt-4clients-1794506923997868172; bench-strata-sharegpt-4clients-1794507411271814752; bench-strata-sharegpt-4clients-1794508388794707979; bench-strata-sharegpt-4clients-1794505584124052193; bench-strata-sharegpt-4clients-1794506830441484958; bench-strata-sharegpt-4clients-1794506923997868172; bench-strata-sharegpt-4clients-1794507411271814752; bench-strata-sharegpt-4clients-1794508388794707979; bench-strata-sharegpt-4clients-1794505584124052193; bench-strata-sharegpt-4clients-1794506830441484958; bench-strata-sharegpt-4clients-1794506923997868172; bench-strata-sharegpt-4clients-1794507411271814752; bench-strata-sharegpt-4clients-1794508388794707979; bench-strata-sharegpt-4clients-1794505584124052193; bench-strata-sharegpt-4clients-1794506830441484958; bench-strata-sharegpt-4clients-1794506923997868172; bench-strata-sharegpt-4clients-1794507411271814752; bench-strata-sharegpt-4clients-1794508388794707979; bench-strata-sharegpt-4clients-1794505584124052193; bench-strata-sharegpt-4clients-1794506830441484958; bench-strata-sharegpt-4clients-1794506923997868172; bench-strata-sharegpt-4clients-1794507411271814752; bench-strata-sharegpt-4clients-1794508388794707979; bench-strata-sharegpt-4clients-1794505584124052193; bench-strata-sharegpt-4clients-1794506830441484958; bench-strata-sharegpt-4clients-1794506923997868172; bench-strata-sharegpt-4clients-1794507411271814752; bench-strata-sharegpt-4clients-1794508388794707979; bench-strata-sharegpt-4clients-1794505584124052193; bench-strata-sharegpt-4clients-1794506830441484958; bench-strata-sharegpt-4clients-1794506923997868172; bench-strata-sharegpt-4clients-1794507411271814752; bench-strata-sharegpt-4clients-1794508388794707979; bench-strata-sharegpt-4clients-1794505584124052193; bench-strata-sharegpt-4clients-1794506830441484958; bench-strata-sharegpt-4clients-1794506923997868172; bench-strata-sharegpt-4clients-1794507411271814752; bench-strata-sharegpt-4clients-1794508388794707979; bench-strata-sharegpt-4clients-1794505584124052193; bench-strata-sharegpt-4clients-1794506830441484958; bench-strata-sharegpt-4clients-1794506923997868172; bench-strata-sharegpt-4clients-1794507411271814752; bench-strata-sharegpt-4clients-1794508388794707979; bench-strata-sharegpt-4clients-1794508388794707979; bench-strata-sharegpt-4clients-1794508388794707979` |
| RQ2 | `cold-start-criu` | 已通过 | `bench-cold-start-criu-1794495212022526566` |
| RQ2 | `cold-start-sglang` | 已通过 | `bench-cold-start-sglang-1794495766669804514` |
| RQ2 | `activation-vllm-sleep1` | 已通过 | `bench-activation-vllm-sleep1-1794497825108927189` |
| RQ2 | `activation-strata-fresh` | 已通过 | `bench-activation-strata-fresh-1794498516703628567` |
| RQ4 | `qwen38-27b-nvfp4-sglang-mtp` | 排队一次跑 | `bench-qwen38-27b-nvfp4-sglang-mtp-standard-r1` |
| RQ4 | `qwen38-27b-nvfp4-vllm-mtp` | 已通过 | `bench-qwen38-27b-nvfp4-vllm-mtp-standard-r1` |
| RQ1 | `rq1-count-2-aegaeon` | 排队一次跑 | `bench-rq1-count-2-aegaeon-1796303804550111276` |
| RQ1 | `rq1-count-2-kvcached` | 已通过 | `bench-rq1-count-2-kvcached-1795863550465501413` |
| RQ1 | `rq1-count-2-resident-timeslice` | 排队一次跑 | `bench-rq1-count-2-resident-timeslice-1796303719945583564` |
| RQ1 | `rq1-count-2-mps` | 排队一次跑 | `bench-rq1-count-2-mps-1796303635734029075` |
| RQ1 | `rq1-count-2-sleep1` | 排队一次跑 | `bench-rq1-count-2-sleep1-1795848194465876906; bench-rq1-count-2-sleep1-1795850094730331021; bench-rq1-count-2-sleep1-1795867547222721558` |
| RQ1 | `rq1-count-2-sleep2` | 排队一次跑 | `bench-rq1-count-2-sleep2-1796303467775251731` |
| RQ1 | `rq1-count-2-sllm-native` | 排队一次跑 | `bench-rq1-count-2-sllm-native-1796303551880188477` |
| RQ4 | `agentx-27b-sglang-mtp-sample20` | 排队一次跑 | `bench-agentx-27b-sglang-mtp-sample20-1795857563862253206; bench-agentx-27b-sglang-mtp-sample20-1795873796692119683` |
| RQ4 | `agentx-27b-vllm-mtp-sample20` | 排队一次跑 | `bench-agentx-27b-vllm-mtp-sample20-1795859913560685499` |
| RQ4 | `agentx-27b-sglang-mtp-hicache-sample20` | 排队一次跑 | `bench-agentx-27b-sglang-mtp-hicache-sample20-1795863016426955209; bench-agentx-27b-sglang-mtp-hicache-sample20-1795868761886399158; bench-agentx-27b-sglang-mtp-hicache-sample20-1795875590977400219` |
| RQ4 | `agentx-flash-strata-sample20` | 已通过 | `bench-agentx-flash-strata-sample20-1795872335198779068` |
| RQ4 | `agentx-flash-llamacpp-sample20` | 排队一次跑 | `bench-agentx-flash-llamacpp-sample20-1795881214002555539` |
| RQ2 | `cold-start-27b-sglang-sample20` | 排队一次跑 | `bench-cold-start-27b-sglang-sample20-1795859329754407984` |
| RQ2 | `cold-start-27b-vllm-sample20` | 排队一次跑 | `bench-cold-start-27b-vllm-sample20-1796289906670356405; bench-cold-start-27b-vllm-sample20-1796289508261868391` |
| RQ2 | `activation-27b-vllm-sleep1-sample20` | 排队一次跑 | `bench-activation-27b-vllm-sleep1-sample20-1795871700857695717; bench-activation-27b-vllm-sleep1-sample20-1795872552592009252` |
| RQ2 | `activation-27b-vllm-sleep1-long-sample20` | 排队一次跑 | `bench-activation-27b-vllm-sleep1-long-sample20-1796332254331956510` |
| RQ2 | `activation-27b-vllm-sleep2-sample20` | 排队一次跑 | `bench-activation-27b-vllm-sleep2-sample20-1796289960576963085; bench-activation-27b-vllm-sleep2-sample20-1796289508639882214` |
| RQ2 | `activation-27b-vllm-sleep2-long-sample20` | 排队一次跑 | `bench-activation-27b-vllm-sleep2-long-sample20-1796332293662468471` |
| RQ5-M1 | `rq5-27b-vllm-sample20` | 排队一次跑 | `bench-rq5-27b-vllm-sample20-1795859579977228175` |
| RQ5-M1 | `rq5-flash-strata-sample20` | 已通过 | `bench-rq5-flash-strata-sample20-1795862822792142784` |
| RQ5-M1 | `m1-27b-vllm-stages-sample20` | 排队一次跑 | `bench-m1-27b-vllm-stages-sample20-1796295616532075036; bench-m1-27b-vllm-stages-sample20-1796317212640499759` |
| RQ5-M1 | `m1-27b-sglang-stages-sample20` | 排队一次跑 | `bench-m1-27b-sglang-stages-sample20-1796295791086378596` |
| RQ5-M1 | `m1-flash-strata-stages-sample20` | 排队一次跑 | `bench-m1-flash-strata-stages-sample20-1796295964949602531` |
| RQ4 | `agentx-27b-sglang-mtp-sessions20` | 排队一次跑 | `none` |
| RQ4 | `agentx-27b-sglang-mtp-hicache-sessions20` | 排队一次跑 | `none` |
| RQ4 | `agentx-27b-vllm-mtp-sessions20` | 排队一次跑 | `none` |
| RQ2 | `agentx-flash-strata-sessions20` | 排队一次跑 | `bench-agentx-flash-strata-sessions20-1796332336376320328` |
| RQ4 | `agentx-flash-llamacpp-sessions20` | 排队一次跑 | `none` |
| RQ4 | `agentx-27b-llamacpp-sessions20` | 排队一次跑 | `bench-agentx-27b-llamacpp-sessions20-1795899814459319935; bench-agentx-27b-llamacpp-sessions20-1795903175282688747` |
| RQ2 | `cold-start-27b-llamacpp-sample20` | 已通过 | `bench-cold-start-27b-llamacpp-sample20-1795902999743515111` |
| RQ2 | `cold-start-flash-llamacpp-sample20` | 已通过 | `bench-cold-start-flash-llamacpp-sample20-1795904296590405891` |
| RQ5-M1 | `rq5-27b-linux-image-sample20` | 排队一次跑 | `bench-rq5-27b-linux-image-sample20-1796295616124384493; bench-rq5-27b-linux-image-sample20-1796297412737420241; bench-rq5-27b-linux-image-sample20-1796338812341180814; bench-rq5-27b-linux-image-sample20-1796340612067124379` |
| RQ5-M1 | `rq5-flash-linux-image-sample20` | 排队一次跑 | `bench-rq5-flash-linux-image-sample20-1796339225979422292` |
| RQ3 | `rq3-mps-priority-chat-agent` | 排队一次跑 | `none` |
| RQ3 | `rq3-resident-timeslice-chat-agent` | 排队一次跑 | `none` |
| RQ2 | `cold-start-flash-strata-sample20` | 排队一次跑 | `none` |
| RQ2 | `activation-sllm-native` | 排队一次跑 | `none` |
| RQ2 | `cold-start-sllm-native` | 排队一次跑 | `none` |
| RQ4 | `w2-27b-vllm-mtp` | 排队一次跑 | `none` |
| RQ4 | `w2-27b-sglang-mtp` | 排队一次跑 | `none` |
| RQ4 | `w2-27b-sglang-mtp-hicache` | 排队一次跑 | `none` |
| RQ4 | `w2-flash-strata` | 排队一次跑 | `none` |
| RQ4 | `w2-flash-llamacpp` | 排队一次跑 | `none` |
| RQ3 | `rq3-mps-priority-27b-sample20` | 排队一次跑 | `none` |
| RQ3 | `rq3-resident-timeslice-27b-sample20` | 排队一次跑 | `none` |
| RQ3 | `rq3-mps-priority-flash-sample20` | 排队一次跑 | `none` |
| RQ3 | `rq3-resident-timeslice-flash-sample20` | 排队一次跑 | `none` |

## Components that cannot run on the current stack

Each entry states the missing component, installation status and an explicitly named alternative. These are current deployment limits, not discarded observations or universal claims about the projects.

**RQ2: activation-27b-sllm-native.** Installed Transformers/ServerlessLLM has no loader + canonical store for the existing ModelOpt MIXED_PRECISION/FP8+NVFP4 checkpoint; quantizer registry lacks modelopt and its NVFP4 quantizer rejects pre-quantized checkpoints.
Installation: ServerlessLLM 0.8 and its store are already installed. Installing kernels alone does not add the missing loader/store representation. Requires compatible upstream mixed-quantization/GGUF support, without dequantizing to a larger checkpoint. Alternative: Use the separately named 27B vLLM cold/sleep controls already queued.
Evidence: `/local-nvme/models/qwen3.8-27b-nvfp4/config.json`, `/workspaces/venvs/sllm312/lib/python3.12/site-packages/transformers/quantizers/auto.py`, `/workspaces/venvs/sllm312/lib/python3.12/site-packages/transformers/quantizers/quantizer_nvfp4.py`, `/workspaces/venvs/sllm312/lib/python3.12/site-packages/sllm_store/transformers.py`.

**RQ2: cold-start-27b-sllm-native.** Installed Transformers/ServerlessLLM has no loader + canonical store for the existing ModelOpt MIXED_PRECISION/FP8+NVFP4 checkpoint; quantizer registry lacks modelopt and its NVFP4 quantizer rejects pre-quantized checkpoints.
Installation: ServerlessLLM 0.8 and its store are already installed. Installing kernels alone does not add the missing loader/store representation. Requires compatible upstream mixed-quantization/GGUF support, without dequantizing to a larger checkpoint. Alternative: Use the separately named 27B vLLM cold/sleep controls already queued.
Evidence: `/local-nvme/models/qwen3.8-27b-nvfp4/config.json`, `/workspaces/venvs/sllm312/lib/python3.12/site-packages/transformers/quantizers/auto.py`, `/workspaces/venvs/sllm312/lib/python3.12/site-packages/transformers/quantizers/quantizer_nvfp4.py`, `/workspaces/venvs/sllm312/lib/python3.12/site-packages/sllm_store/transformers.py`.

**RQ2: activation-flash-sllm-native.** No ServerlessLLM canonical store/loader for the existing split qwen4exp IQ3_S/IQ4_NL GGUF and PLE. Transformers Qwen4Exp model code is present, but that does not load this quantized pack.
Installation: ServerlessLLM 0.8 and its store are already installed. Installing kernels alone does not add the missing loader/store representation. Requires compatible upstream mixed-quantization/GGUF support, without dequantizing to a larger checkpoint. Alternative: Use the existing Flash llama.cpp cold receipt and the queued Strata cold scene; neither is labelled ServerlessLLM.
Evidence: `eval/bench/scripts/sllm_runtime.py`, `eval/bench/scripts/sllm-rq1-server.py`, `eval/bench/data.toml`.

**RQ2: cold-start-flash-sllm-native.** No ServerlessLLM canonical store/loader for the existing split qwen4exp IQ3_S/IQ4_NL GGUF and PLE. Transformers Qwen4Exp model code is present, but that does not load this quantized pack.
Installation: ServerlessLLM 0.8 and its store are already installed. Installing kernels alone does not add the missing loader/store representation. Requires compatible upstream mixed-quantization/GGUF support, without dequantizing to a larger checkpoint. Alternative: Use the existing Flash llama.cpp cold receipt and the queued Strata cold scene; neither is labelled ServerlessLLM.
Evidence: `eval/bench/scripts/sllm_runtime.py`, `eval/bench/scripts/sllm-rq1-server.py`, `eval/bench/data.toml`.

**RQ2: activation-27b-criu.** No matching 27b process/CUDA checkpoint, mount map and stdio capture. The only existing restorable capture is Qwen3-0.6B under /workspaces/multi/criu-activate/checkpoint.
Installation: CRIU 4.1.1 and cuda_plugin.so are installed. A package install cannot create a model-specific capture; the original rotation must first capture the exact engine/model on its passed-through GPU, preserving the 0.6B raw capture. Alternative: Retain 0.6B CRIU 28.539123161 s as 0.6B only. Use separate native engine cold controls for large models until a matched capture exists.
Evidence: `eval/bench/experiments/cold-start/cold-start-criu.json`, `/workspaces/multi/criu-activate/original-worker.json`, `/workspaces/modelos/tools/criu/root/usr/libexec/criu/cuda_plugin.so`.

**RQ2: cold-start-27b-criu.** No matching 27b process/CUDA checkpoint, mount map and stdio capture. The only existing restorable capture is Qwen3-0.6B under /workspaces/multi/criu-activate/checkpoint.
Installation: CRIU 4.1.1 and cuda_plugin.so are installed. A package install cannot create a model-specific capture; the original rotation must first capture the exact engine/model on its passed-through GPU, preserving the 0.6B raw capture. Alternative: Retain 0.6B CRIU 28.539123161 s as 0.6B only. Use separate native engine cold controls for large models until a matched capture exists.
Evidence: `eval/bench/experiments/cold-start/cold-start-criu.json`, `/workspaces/multi/criu-activate/original-worker.json`, `/workspaces/modelos/tools/criu/root/usr/libexec/criu/cuda_plugin.so`.

**RQ2: activation-flash-criu.** No matching flash process/CUDA checkpoint, mount map and stdio capture. The only existing restorable capture is Qwen3-0.6B under /workspaces/multi/criu-activate/checkpoint.
Installation: CRIU 4.1.1 and cuda_plugin.so are installed. A package install cannot create a model-specific capture; the original rotation must first capture the exact engine/model on its passed-through GPU, preserving the 0.6B raw capture. Alternative: Retain 0.6B CRIU 28.539123161 s as 0.6B only. Use separate native engine cold controls for large models until a matched capture exists.
Evidence: `eval/bench/experiments/cold-start/cold-start-criu.json`, `/workspaces/multi/criu-activate/original-worker.json`, `/workspaces/modelos/tools/criu/root/usr/libexec/criu/cuda_plugin.so`.

**RQ2: cold-start-flash-criu.** No matching flash process/CUDA checkpoint, mount map and stdio capture. The only existing restorable capture is Qwen3-0.6B under /workspaces/multi/criu-activate/checkpoint.
Installation: CRIU 4.1.1 and cuda_plugin.so are installed. A package install cannot create a model-specific capture; the original rotation must first capture the exact engine/model on its passed-through GPU, preserving the 0.6B raw capture. Alternative: Retain 0.6B CRIU 28.539123161 s as 0.6B only. Use separate native engine cold controls for large models until a matched capture exists.
Evidence: `eval/bench/experiments/cold-start/cold-start-criu.json`, `/workspaces/multi/criu-activate/original-worker.json`, `/workspaces/modelos/tools/criu/root/usr/libexec/criu/cuda_plugin.so`.

**RQ2: cold-start-flash-sglang.** Stock SGLang has Qwen4Exp model code and generic GGUF support, but installed gguf.MODEL_ARCH_NAMES has no qwen4exp and GGUF_HF_NAME_MAP_BUILDERS has only muse_glimmer. No Flash HF checkpoint/config or qwen4exp split-GGUF/PLE map is installed.
Installation: Installing the existing gguf package again does not supply the missing architecture/name/config map. Requires an upstream compatible split-pack loader, or a separately approved HF checkpoint/precision and offload deployment. Alternative: Flash Strata cold is newly queued; Flash llama.cpp 50.713741506 s is retained. They are not relabelled SGLang.
Evidence: `/workspaces/venvs/perf-sglang/lib/python3.12/site-packages/sglang/srt/models/qwen4_exp.py`, `/workspaces/venvs/perf-sglang/lib/python3.12/site-packages/sglang/srt/model_loader/gguf_name_maps.py`, `/workspaces/venvs/perf-sglang/lib/python3.12/site-packages/sglang/srt/model_loader/loader.py`, `/workspaces/venvs/perf-sglang/lib/python3.12/site-packages/gguf/constants.py`.

**RQ2: activation-flash-vllm-sleep1.** No installed vLLM serving/weight mapping for this same Flash qwen4exp split GGUF/PLE pack, hence no matching process on which to invoke the original sleep APIs.
Installation: vLLM is installed; a newer compatible full-model GGUF/PLE loader is required. Installing the same wheel or renaming the architecture does not supply it. Alternative: Use the existing fresh-Strata Flash activation receipt for its own start/stop mechanism; it is not a vLLM sleep observation.
Evidence: `eval/bench/experiments/activation/activation-strata-fresh.json`, `eval/bench/data.toml`, `/workspaces/venvs/perf-vllm/lib/python3.12/site-packages/vllm/model_executor/models`.

**RQ2: activation-flash-vllm-sleep2.** No installed vLLM serving/weight mapping for this same Flash qwen4exp split GGUF/PLE pack, hence no matching process on which to invoke the original sleep APIs.
Installation: vLLM is installed; a newer compatible full-model GGUF/PLE loader is required. Installing the same wheel or renaming the architecture does not supply it. Alternative: Use the existing fresh-Strata Flash activation receipt for its own start/stop mechanism; it is not a vLLM sleep observation.
Evidence: `eval/bench/experiments/activation/activation-strata-fresh.json`, `eval/bench/data.toml`, `/workspaces/venvs/perf-vllm/lib/python3.12/site-packages/vllm/model_executor/models`.

**RQ3: XSched.** Released XSched 1.2.0 HPF/GLB/Lv1 with vLLM 0.32 reaches weight warmup but segfaults in cuLaunchKernel/CudaQueueLv1 during the first piecewise graph capture on RTX5090 sm_120; no ready inference process.
Installation: The library/server and CUDA alias are already installed. Needs a compatible released fix for this graph path, not another unchanged attempt or disabling graphs. Alternative: Queue native MPS priority and ordinary time-slicing controls on the original 0.6B/27B workload and both native 27B/Flash sample20 role assignments.
Evidence: `eval/bench/evidence/xsched-function-r3.json`.

**RQ3: LithOS.** No full LithOS inference artifact is installed. Its related released libsmctrl function tests report TMD version 0000 and unsupported CUDA 13040 stream masking in this exact stack.
Installation: libsmctrl is already built. Reinstalling it does not resolve the observed descriptor/masking interface or supply the full LithOS system; requires a compatible artifact/runtime. Alternative: Use the separately named MPS/time-slicing controls. The released-library function record remains a function record, not a LithOS serving result.
Evidence: `eval/bench/evidence/libsmctrl-function-r2.json`, `/workspaces/modelos/assets/libsmctrl/source`.

**RQ4: KTransformers Flash W1.** Pinned KTransformers/sglang-kt 0.7.2 and its archived server have no full qwen4exp GGUF model/rule for this pack. Qwen3Next and the generic Transformers fallback do not supply it.
Installation: KTransformers, kt-kernel, sglang-kt and gguf are installed. Requires an upstream full-model implementation and exact GGUF/PLE support; installing the same packages adds neither. Alternative: Keep separate Strata and llama.cpp W1/session controls and new W2 controls. No alternative checkpoint or architecture alias is registered as KTransformers.
Evidence: `eval/bench/evidence/ktransformers-v0.7.2-architecture.json`.

**RQ4: KTransformers Flash W2.** Pinned KTransformers/sglang-kt 0.7.2 and its archived server have no full qwen4exp GGUF model/rule for this pack. Qwen3Next and the generic Transformers fallback do not supply it.
Installation: KTransformers, kt-kernel, sglang-kt and gguf are installed. Requires an upstream full-model implementation and exact GGUF/PLE support; installing the same packages adds neither. Alternative: Keep separate Strata and llama.cpp W1/session controls and new W2 controls. No alternative checkpoint or architecture alias is registered as KTransformers.
Evidence: `eval/bench/evidence/ktransformers-v0.7.2-architecture.json`.

**Additional hardware control: MIG.** RTX5090 is not in the supported product list; a package install cannot supply that GPU capability. A supported GPU product would be needed. Use the separately named MPS/fixed-share/time-slicing controls here. This is outside the mandatory frozen baseline count. [NVIDIA supported MIG GPUs](https://docs.nvidia.com/datacenter/tesla/mig-user-guide/latest/supported-gpus.html).

MPS client priorities use the stock Normal=0 / Below Normal=1 hint; they do not claim guaranteed preemption. [NVIDIA MPS environment variables](https://docs.nvidia.com/deploy/mps/latest/appendix-environment-variables.html#cuda-mps-client-priority).

## Verification

Host-only verification and all selected baseline input/dry-run results are recorded in `/workspaces/.agent-state/coordinator/pod-agents/t-0218-baselines-remaining/`. Shared chat cold/activation requests use raw text, native usage counts and the original auth headers; untimed references follow the first cold request. No numeric result is produced by dry-run or simulation. All 45 queued scenes passed input provisioning and dry-run. The 42 existing focused tests passed; the upstream boundary script passed. CPU HTTP checks covered chat auth, null-role frames, usage-only final frames, first-token observation and the subsequent reference. Simulation covered complete/failed receipt gating, campaign advancement, 11 unchanged native batch plans, all 90 W2 windows, grouped replay and figure export. The os/models host and kernel-feature compile checks, arch release build and real x86_64-unknown-none role build passed. The first models kernel-feature build received SIGKILL while compiling core; the same command passed on retry, with both logs retained. Python production sources decrease by 37 lines; test sources and Rust production sources do not change.

## Per-scene receipts

`n` below is exported sample count by metric; `0` means no numeric metric was exported by the suite summary, not proof that every original receipt field is absent. Original closed-loop data and boundaries remain in the linked index records. Historical jobs without a GitHub run id keep `run_id: null` and their original job id; no id is invented.

| RQ | Scene | State | Numbers / n | Commit | Run / receipt |
| --- | --- | --- | --- | --- | --- |
| RQ1 | `rq1-count-2-kvcached` | 历史记录 | ttft_ms=69.575822; n=600<br>tpot_ms=6.850676666666666; n=600<br>slo_attainment=1.0; n=600 | `ea3bf6a5e` | `/workspaces/modelos/jobs/bench-rq1-count-2-kvcached-1795863550465501413` |
| RQ1 | `rq1-count-2-sleep1` | 历史记录 | existing record; exported n=0 | `9025f0e3e` | `bench-rq1-count-2-sleep1-1795867547222721558` |
| RQ1 | `rq1-count-2-sleep2` | 历史记录 | existing record; exported n=0 | `65360390a` | `bench-rq1-count-2-sleep2-1796303467775251731` |
| RQ1 | `rq1-count-2-sllm-native` | 历史记录 | existing record; exported n=0 | `65360390a` | `bench-rq1-count-2-sllm-native-1796303551880188477` |
| RQ1 | `rq1-count-2-mps` | 历史记录 | existing record; exported n=0 | `65360390a` | `bench-rq1-count-2-mps-1796303635734029075` |
| RQ1 | `rq1-count-2-resident-timeslice` | 历史记录 | existing record; exported n=0 | `65360390a` | `bench-rq1-count-2-resident-timeslice-1796303719945583564` |
| RQ1 | `rq1-count-2-aegaeon` | 历史记录 | existing record; exported n=0 | `65360390a` | `bench-rq1-count-2-aegaeon-1796303804550111276` |
| RQ4 | `agentx-27b-vllm-mtp-sample20` | 历史记录 | existing record; exported n=0 | `d2c20bce5` | `bench-agentx-27b-vllm-mtp-sample20-1795859913560685499` |
| RQ4 | `agentx-27b-sglang-mtp-sample20` | 历史记录 | ttft_ms=265.820763; n=5<br>tpot_ms=3.6767746521739126; n=5 | `52bbeb3fe` | `/workspaces/modelos/jobs/bench-agentx-27b-sglang-mtp-sample20-1795873796692119683` |
| RQ4 | `agentx-27b-sglang-mtp-hicache-sample20` | 历史记录 | ttft_ms=269.893468; n=5<br>tpot_ms=151.684327; n=5 | `4b53dbfb0` | `/workspaces/modelos/jobs/bench-agentx-27b-sglang-mtp-hicache-sample20-1795868761886399158` |
| RQ4 | `agentx-flash-strata-sample20` | 历史记录 | ttft_ms=19052.06768; n=5<br>tpot_ms=8.001619058252427; n=5 | `a51c9c973` | `/workspaces/modelos/jobs/bench-agentx-flash-strata-sample20-1795872335198779068` |
| RQ4 | `agentx-flash-llamacpp-sample20` | 历史记录 | tpot_ms=106.75830782608696; n=5 | `a007fcd3d` | `/workspaces/modelos/jobs/bench-agentx-flash-llamacpp-sample20-1795881214002555539` |
| RQ4 | `strata-sharegpt-1client` | 历史记录 | existing record; exported n=0 | `eacc74fad` | `bench-strata-sharegpt-1client-1794508298223340298` |
| RQ4 | `strata-sharegpt-4clients` | 历史记录 | existing record; exported n=0 | `eacc74fad` | `bench-strata-sharegpt-4clients-1794508388794707979` |
| RQ4 | `qwen38-27b-nvfp4-vllm-mtp` | 历史记录 | existing record; exported n=0 | `12b2fb63d` | `bench-qwen38-27b-nvfp4-vllm-mtp-standard-r1` |
| RQ4 | `qwen38-27b-nvfp4-sglang-mtp` | 历史记录 | existing record; exported n=0 | `6e81f2946` | `bench-qwen38-27b-nvfp4-sglang-mtp-standard-r1` |
| RQ4 | `agentx-flash-strata-sessions20` | 历史记录 | existing record; exported n=0 | `4c6c2747e` | `bench-agentx-flash-strata-sessions20-1796332336376320328` |
| RQ4 | `agentx-27b-llamacpp-sessions20` | 历史记录 | tpot_ms=0.0; n=8 | `4d1dc8eb0` | `/workspaces/modelos/jobs/bench-agentx-27b-llamacpp-sessions20-1795903175282688747` |
| RQ2 | `cold-start-criu` | 历史记录 | qemu_to_first_s=28.539123161; n=5 | `4fcf6e317` | `/workspaces/modelos/jobs/bench-cold-start-criu-1794495212022526566` |
| RQ2 | `cold-start-sglang` | 历史记录 | qemu_to_first_s=87.935956781; n=5 | `8db1a6639` | `/workspaces/modelos/jobs/bench-cold-start-sglang-1794492312450605268` |
| RQ2 | `cold-start-27b-sglang-sample20` | 历史记录 | existing record; exported n=0 | `bafe78419` | `bench-cold-start-27b-sglang-sample20-1795859329754407984` |
| RQ2 | `cold-start-27b-vllm-sample20` | 历史记录 | existing record; exported n=0 | `2c2e408b4` | `bench-cold-start-27b-vllm-sample20-1796289508261868391` |
| RQ2 | `cold-start-27b-llamacpp-sample20` | 历史记录 | qemu_to_first_s=36.241377345; n=1 | `efe643a4c` | `/workspaces/modelos/jobs/bench-cold-start-27b-llamacpp-sample20-1795902999743515111` |
| RQ2 | `cold-start-flash-llamacpp-sample20` | 历史记录 | qemu_to_first_s=50.713741506; n=1 | `82047f3d8` | `/workspaces/modelos/jobs/bench-cold-start-flash-llamacpp-sample20-1795904296590405891` |
| RQ2 | `activation-27b-vllm-sleep1-sample20` | 历史记录 | existing record; exported n=0 | `6852f2115` | `bench-activation-27b-vllm-sleep1-sample20-1795872552592009252` |
| RQ2 | `activation-27b-vllm-sleep2-sample20` | 历史记录 | existing record; exported n=0 | `2c2e408b4` | `bench-activation-27b-vllm-sleep2-sample20-1796289508639882214` |
| RQ2 | `activation-27b-vllm-sleep1-long-sample20` | 历史记录 | existing record; exported n=0 | `4c6c2747e` | `bench-activation-27b-vllm-sleep1-long-sample20-1796332254331956510` |
| RQ2 | `activation-27b-vllm-sleep2-long-sample20` | 历史记录 | existing record; exported n=0 | `4c6c2747e` | `bench-activation-27b-vllm-sleep2-long-sample20-1796332293662468471` |
| RQ2 | `activation-vllm-sleep1` | 历史记录 | activate_to_first_token_s=1.615871289; n=5 | `1842c14fd` | `/workspaces/modelos/jobs/bench-activation-vllm-sleep1-1794497825108927189` |
| RQ2 | `activation-strata-fresh` | 历史记录 | activate_to_first_token_s=31.947716757; n=5 | `b3e72e54d` | `/workspaces/modelos/jobs/bench-activation-strata-fresh-1794496804120245274` |
| RQ3 | `XSched` | 历史记录 | existing record; exported n=0 | `not recor` | `/workspaces/modelos/jobs/base-xsched-function-r3` |
| RQ5-M1 | `rq5-27b-linux-image-sample20` | 历史记录 | existing record; exported n=0 | `94cf51ea0` | `bench-rq5-27b-linux-image-sample20-1796340612067124379` |
| RQ5-M1 | `rq5-flash-linux-image-sample20` | 历史记录 | existing record; exported n=0 | `eace7d1f2` | `bench-rq5-flash-linux-image-sample20-1796339225979422292` |
| RQ5-M1 | `rq5-27b-vllm-sample20` | 历史记录 | existing record; exported n=0 | `82d1954a4` | `bench-rq5-27b-vllm-sample20-1795859579977228175` |
| RQ5-M1 | `rq5-flash-strata-sample20` | 历史记录 | ttft_ms=19438.970837; n=5<br>tpot_ms=6.830380127118644; n=5 | `c5a59a48d` | `/workspaces/modelos/jobs/bench-rq5-flash-strata-sample20-1795862822792142784` |
| RQ5-M1 | `m1-27b-vllm-stages-sample20` | 历史记录 | pinned_staging_s=0.055615427; n=1 | `76c026e3c` | `47157255796` |
| RQ5-M1 | `m1-27b-sglang-stages-sample20` | 历史记录 | first_token_s=0.9253695719999999; n=1 | `6c5d62bb8` | `47091605869` |
| RQ5-M1 | `m1-flash-strata-stages-sample20` | 历史记录 | first_token_s=1.647833957; n=1<br>pinned_staging_s=10.0; n=1 | `6c5d62bb8` | `47091605869` |
| RQ3 | `LithOS` | 历史记录 | existing record; exported n=0 | `not recor` | `eval/bench/evidence/libsmctrl-function-r2.json` |
| RQ4 | `KTransformers` | 历史记录 | existing record; exported n=0 | `not recor` | `eval/bench/evidence/ktransformers-v0.7.2-architecture.json` |
| RQ4 | `agentx-27b-sglang-mtp-sessions20` | 补跑排队一次 | n=null；尚未运行 | — | 见下面的新轮转清单 |
| RQ4 | `agentx-27b-sglang-mtp-hicache-sessions20` | 补跑排队一次 | n=null；尚未运行 | — | 见下面的新轮转清单 |
| RQ4 | `agentx-27b-vllm-mtp-sessions20` | 补跑排队一次 | n=null；尚未运行 | — | 见下面的新轮转清单 |
| RQ4 | `agentx-flash-llamacpp-sessions20` | 补跑排队一次 | n=null；尚未运行 | — | 见下面的新轮转清单 |

## RQ4 launch and export audit, 2026-12-04

Quote 670: “确保这些数据都能跑出来”. Audited source `4850ff527`; no GPU,
engine or guest was started. The frozen plan and all native corpora, lengths,
MTP/HiCache settings, SLOs, request deadlines and 540/900-second native job caps
are unchanged. Configuration readiness below is separate from obtaining a
complete serving receipt in the next scheduled rotation.

Image inputs:

- 27B: `models/qwen3_5/boot.json` selects
  `/local-nvme/model-disks/qwen3.8-27b-nvfp4-image-v2/image.bin`.
  Its first 16 bytes decode as `MOSNAT01`, version **2**, header **4096**;
  the inspected manifest names producer `962d087ed` and directory v11.
- Flash: `kernels/capture/image/inputs-qwen3-0.6b-and-flash.json` selects
  `/local-nvme/model-disks/flash-live8/flash-parts.raw` and the original
  `{data:strata_pack}` weight disk. Its first 16 bytes, read from g485's
  read-only input transfer, decode as `MOSFLC01`, version **2**, header **512**.
  Flash inputs remain on g485; lab's native RQ4 contains only 27B. The two
  Linux Flash engines read their original GGUF pack, not a ModelOS Image.

Repairs:

- Recognize successful `values.strata_baseline.pass_` receipts. Both original
  Strata floor controls are reused, with their original commits and rows;
  they leave the pending queue. This corrects the current inventory to
  **12 passed / 43 queued / 15 unavailable**, while the earlier JSON export
  remains the historical inventory snapshot from its recorded source commit.
- The pending SGLang fixed-shape floor now names the existing repository
  `bench/corpora/eval-corpus/{cases,long-cases}.jsonl`, already declared in
  its artifacts, instead of the absent `/workspaces/serve/eval-corpus-r1/`.
- Preserve baseline `perf-done.json:windows` lists in figure export. The
  previous dictionary-only extraction dropped all 18 W2 window rows.
  Lifecycle windows also write their original point labels to the results
  index. W2 completion reuse reads all its window receipts.
- RQ4 figure export cites existing attempts for every named control, even
  after its once-only launch marker has been consumed. The original RQ2-owned
  Flash Strata sessions20 control is also available to the matching RQ4
  sessions window, with `original_part=RQ2`; it is not scheduled a second time.
- Preserve SSE `usage.prompt_tokens_details.cached_tokens` and SGLang
  `meta_info.cached_tokens` in per-request/raw `cached_input_tokens` and
  figure distributions. A missing server counter stays null. Existing native
  engine `reused_input_bytes` remains a separate byte counter.
- A W2 control retains its 1020-second readiness limit, 18 original
  30-second request deadlines and all scaled arrivals. Their summed budget
  is **1647.913686 seconds before host/setup/teardown overhead**, which exceeds
  the former 1200-second total cap. Each of the five supplemental W2 jobs now
  has **1740 seconds**, plus **60 seconds** suite margin in one **1800-second**
  scheduled slot. This is a bound, not a serving-time prediction. The frozen
  full-suite part budgets and native jobs stay unchanged. Every remaining
  scene still consumes at most one supplemental launch; `deferred_jobs`
  exposes the subsequent queue without treating attempts as passes.

| RQ4 point / control | Configuration and output readiness | Scheduled owner / receipt |
| --- | --- | --- |
| 27B ModelOS W1 sample20 + sessions20 | v2 Image; original five requests + 42-turn/five-session window; TTFT/TPOT P50/P99, jobs/hour, original request accounting | Lab and g485 native RQ4; 540s native cap |
| Flash ModelOS W1 sample20 + sessions20 | v2 parts + original pack; five requests + 76-turn/eight-session window; same metric fields | g485 native RQ4; 900s native cap |
| ModelOS W2, each model | 18 windows: 1x/in2x/out2x at .125/.25/.5/1/2/4 rps; every row and SLO equals the baseline window | Same native boot per model; lab excludes Flash |
| 27B W1 vLLM MTP | `agentx-27b-vllm-mtp-{sample20,sessions20}`; stock perf-vllm server, perf-sglang client; original trained context and MTP | Both queued once on g485; 1200s each |
| 27B W1 SGLang MTP / MTP+HiCache | `agentx-27b-sglang-mtp[-hicache]-{sample20,sessions20}`; perf-sglang; original NEXTN and HiCache flags | Four scenes queued once on g485; 1200s each |
| Flash W1 Strata | Original `agentx-flash-strata-sample20` is reused; sessions20 is shared from RQ2 without another queue owner | Sample receipt `bench-agentx-flash-strata-sample20-1795872335198779068`, `a51c9c973`; sessions queued in RQ2 |
| Flash W1 llama.cpp | `agentx-flash-llamacpp-{sample20,sessions20}`; existing llama-server, original IQ3_S pack and slot settings | Both queued once on g485; 1200s each |
| 27B W2 vLLM / SGLang / SGLang HiCache | `w2-27b-{vllm-mtp,sglang-mtp,sglang-mtp-hicache}`; 18 distinct TTFT/TPOT/SLO rows each, original corpus and cache state retained | Three scenes queued once; 1740s each, 1800s slot |
| Flash W2 Strata / llama.cpp | `w2-flash-{strata,llamacpp}`; same 18 exact native windows, distinct labelled exports | Two scenes queued once; 1740s each, 1800s slot |
| Flash KTransformers W1 / W2 | Current 0.7.2 package lacks the full qwen4exp GGUF/PLE model implementation; there is no runnable scene | Missing component: `archive/ktransformers/server/backend/interfaces/balance_serve.py:90` and installed `sglang/srt/models/qwen3_next.py:1148`; evidence `eval/bench/evidence/ktransformers-v0.7.2-architecture.json` |
| Supplemental fixed-shape floors | Both Strata floors and vLLM MTP reuse their existing successful receipts; SGLang MTP retains its one queued scene with repaired corpus paths | Original receipts retained; no successful baseline is rerun |
| Extra matched 27B llama.cpp sessions | Existing `agentx-27b-llamacpp-sessions20` retains its original config and observations | Queued once in RQ4; 1200s |

Host evidence is under
`/workspaces/modelos/evidence/t-0528-lab-rq4-all-data/`:
`scene-dry-runs.json`, `image-headers.json`, `w2-budget-and-identity.json`,
prepared native scene dry-runs and focused test logs. All 19 manifest RQ4
baseline scenes plus both native sample scenes resolve with `--dry-run`.
Prepared native configurations resolve all 20 windows per model. Lab's actual
suite dry-run starts no GPU and resolves the native 27B job. A g485-named suite
invocation in this lab pod records the absent local Flash pack instead of
claiming it provisioned g485's disk; the pack and Flash parts remain g485 inputs.
The five W2 controls have 90 labelled windows in total, whose complete original
texts, lengths, arrivals and SLOs were compared with prepared native windows.

Remaining observations: the next scheduled owners must produce their actual
complete receipts. No CPU dry-run proves GPU readiness, long-context KV fit,
full-session completion inside the unchanged native caps, or an unreported
prefix counter. KTransformers' missing full-model implementation remains an
explicit component gap; it cannot be filled by renaming another architecture
or by submitting a command that cannot load this pack.

Verification on the audited source plus these script/configuration changes:
21 focused Python tests pass. The four `os`/`models` ordinary/kernel
`cargo test --no-run --lib --tests` checks and the actual trace-enabled
`x86_64-unknown-none` release role build pass. Rust production and test changes
are both zero; the initial `origin/main` production count is **74,503 lines**.
All verification logs and generated dry-run configurations remain in the
host evidence directory above. No baseline performance observation was repeated.


## RQ2 execution and receipt wiring, 2026-12-04

This update implements quote 670 ("确保这些数据都能跑出来") within the existing device rotation. No guest or GPU was started. The frozen plan, model precision, engine arguments, requests, readiness budgets and whole-run limits are unchanged. Every original number and receipt remains, including the 27B llama.cpp cold observation **36.241377345 s, n=1, `efe643a4c`**, which is never queued again.

### Runnable scenes and their sole owners

| Control | Current execution route | Why no complete new receipt was available / repair |
| --- | --- | --- |
| 27B SGLang cold | lab: `cold-start-27b-sglang-sample20` | The old receipt has no exported cold samples. The scene unnecessarily required the Flash raw disk, and lab was excluded from all supplemental baselines. Remove the unrelated disk; use the existing lab SGLang environment and its CUDA 13.4.92 toolkit. The lab copy's eight CUDA executable modes were restored after its earlier transfer had stripped them. `nvcc --version` succeeds without a device. |
| 27B vLLM cold | g485: `cold-start-27b-vllm-sample20` | Previous startup was terminated before its configured readiness budget (source `2c2e408b4`, retained RQ2 failure analysis). The existing supplemental cap retains the full 1200-second scene allowance. Remove its unrelated Flash disk dependency. vLLM is installed on g485; it is not installed on lab. |
| 27B vLLM sleep 1 / 2, short | g485: `activation-27b-vllm-sleep{1,2}-sample20` | Previous jobs recorded termination without activation samples. These really execute the Flash predecessor, so its bundle, disk and original prompt remain required. Remove unused copied 0.6B/serve declarations and route nested scripts through the executing checkout rather than `/workspaces/repository`. Original 73600 context limit, MTP, memory fractions and 128/1 proof remain. |
| 27B vLLM sleep 1 / 2, long | g485: `activation-27b-vllm-sleep{1,2}-long-sample20` | The one-backend replay carried declarations from the Flash-predecessor scene, although it never starts Flash. Remove those declarations and disk. Keep all five original AgentX requests (448/27648/48064/75520/156224 input tokens) and the original context-limit responses. Save the first measured wake and token observation even when a later offered request fails. The due-to-first-token interval and guest activation-call duration are separately labelled; host and guest clocks are never subtracted. |
| Flash Strata cold | g485: `cold-start-flash-strata-sample20` | Previously queued without a receipt. Its lifecycle supervisor now runs the scene's declared Python, removing an unconditional vLLM interpreter dependency. The same original Flash target, raw disk, 128/1 request and cold-page protocol remain. |
| Flash Strata activation | reuse `activation-strata-fresh` | Existing original 128/1 samples remain **31.947716757 s median, n=5, `b3e72e54d`**, with their original jobs. Correct the report's `mixed` classification to `flash`; read embedded lifecycle observations when their runner-local raw files are absent. This is Strata fresh start after a completed predecessor request, not vLLM sleep. |
| Flash Strata sessions, N=1 | g485: `agentx-flash-strata-sessions20` | Previous receipt has no completed replay. Use the same session-tail serialization as native `flash-sessions-1`, preserving every original turn, text, input/output length, tool gap and dependency. Strata's one-slot engine and original full-run cap remain. N=2/4 native results are never matched to this N=1 control. |
| ServerlessLLM native 0.6B activation / cold | g485: `activation-sllm-native`, `cold-start-sllm-native` | Existing queue had no receipts. Keep the installed controller/store/Transformers backend and canonical 0.6B store. The lifecycle interpreter and script-root repairs also apply here. The existing `perf-sllm` environment imports dependencies from `sllm312` through `zz_dependencies.pth`; it is not a standalone package install on lab. These are 0.6B observations only. |

The ten runnable pending scenes are split **g485 9 / lab 1**, with one deterministic owner per scene. The current scheduler advances through pending scenes before native work within its existing 30-minute slot, preserving deferred jobs when the deadline is reached. These RQ2 repairs keep that scheduler and each scene's own allowance; they do not promise ten guest results in one slot. The `rq2-wiring-20261204` marker subdirectory allows one attempt with these named path, dependency, ownership and accounting fixes while preserving all older campaign markers and logs. A complete successful receipt takes precedence over the campaign marker, permanently skipping that scene. No successful llama.cpp or original 0.6B/Flash activation observation is rerun.

### Exact remaining components for 27B and Flash

These limits are separate from runnable queue entries. Installing an unchanged package does not supply a model-specific checkpoint or loader.

| Requested control | Exact missing item in this deployment | Installed evidence / disposition |
| --- | --- | --- |
| 27B ServerlessLLM activation and cold | Canonical native store plus loader for this checkpoint's **ModelOpt MIXED_PRECISION FP8 + NVFP4** tensors | ServerlessLLM/store 0.8 exists in `sllm312`. The installed Transformers quantizer registry lacks `modelopt`; `quantizer_nvfp4.py` rejects pre-quantized checkpoints. Keep the existing precision; no larger dequantized model is substituted. |
| Flash ServerlessLLM activation and cold | Native store and full split **qwen4exp IQ3_S/IQ4_NL GGUF + PLE** loader | Transformers model code and the store package exist; neither supplies this pack conversion. There is no matching Flash native store. |
| 27B and Flash CRIU activation and cold | For each model: a restorable process/CUDA checkpoint, external mount map and inherited stdio capture of the exact serving deployment | CRIU 4.1.1 and `cuda_plugin.so` are installed on g485. The recorded available capture is `/workspaces/multi/criu-activate/checkpoint` for 0.6B, with `original-worker.json`; it cannot stand in for either large model. No new model checkpoint was created by this host-only task. |
| Flash vLLM sleep 1/2 (also its cold process) | Loader and tensor mapping for the same split qwen4exp GGUF/PLE pack | Current vLLM does register `Qwen4ExpForCausalLM` and its MTP model. This is model code, not the required pack loader: the installed model-loader directory contains no GGUF loader, and its installed `gguf` architecture table lacks `qwen4exp`. Retain the original Strata activation and llama.cpp cold receipts under their own engine names. |
| Flash SGLang cold | `qwen4exp` GGUF architecture/name/config mapping and split PLE loader, or the matching approved HF checkpoint at the existing precision | SGLang 0.5.23 has Qwen4Exp model code. Its installed GGUF name-map registry contains only `muse_glimmer`, and `gguf.MODEL_ARCH_NAMES` lacks `qwen4exp`; no corresponding Flash HF deployment is installed. The queued Strata cold scene stays separately named. |

Current installed source was read through the existing read-only g485 input transfer. Small source excerpts and listings are retained under `/workspaces/modelos/evidence/t-0528-lab-rq2-all-data/`: the ModelOpt checkpoint config, Transformers quantizer registry and NVFP4 implementation, vLLM registry/model-loader listing, both GGUF architecture tables and SGLang's name-map/loader source. This confirms that the blockers are precise loader/store/capture gaps, not a missing generic CUDA kernel wheel. Lab currently lacks `perf-vllm`, `perf-sllm`, `sllm312`, CRIU captures and the Flash pack/bundle; the owner split avoids scheduling those dependencies there.

### Figure export and host verification

`strongest_baseline` now matches RQ2 by model and decision family (cold, activation, N=1 sessions). It retains original corpus, timing boundary, source and commit, and emits `same_corpus`; 128/1 lifecycle samples and 448/16 native AgentX activation remain explicitly different workloads. This fills the decision-control comparison without calling their requests identical. Other RQ comparisons retain their existing corpus/rate/SLO matching. Legacy report rows get the target model/corpus identity from their original scene, preserving every numeric observation. Indexed RQ2 observations remain available to later exports even when their full replay failed and their one campaign attempt has been consumed; recording a first wake does not turn that replay into a successful full run.

All ten pending scenes pass real `bench run --dry-run` preparation. The actual lab RQ2 suite dry run resolves its one SGLang baseline with `gpu_started=false`; it reports no newly measured values, as expected. Original focused tests pass **37/37** with the original modules loaded in memory; current focused tests pass **41/41**, including four RQ2 regression checks for permanent successful-receipt reuse, unique ownership, exact N=1 request preservation, failed long replay observation retention and Flash receipt export. Shell syntax checks pass. Rust production and test lines are unchanged. Detailed command outputs, resolved scenes and environment repair records remain in the same evidence directory.
## RQ1 input and collection follow-up, 2026-12-04

The RQ1 queue still contains the original 13 small-model points and their 13 fixed-share twins: count 2/4/6/8/12/16, rate .125/.25/1/2/4 and SLO .5/.3. The large queue contains count 2/4/6/8 sample20 and the two existing large-budget controls. These remain the original six-hour dispatch rotation, with g485 owning Flash and supplemental baselines; lab maps its large slot to the small queue. No frozen scene lengths, arrivals, SLO, shares or plan are changed.

Three additional host-path repairs apply before the next existing RQ1 dispatch:

- The four lab small-model Images had `MOSNAT01` transport version 3; the current publisher and record reader require version 2 plus the common directory. The two g485 Guard Images also reported version 3 when read from the existing input transfer. `--prepare-inputs` now uses the existing directory reader and, when that declaration needs refreshing, the existing in-place publisher before dry admission. The same payload inode and original weight/rotary/program offsets are retained. Already-current inputs are read without rewriting them, so preparation preserves build reuse. All four lab Images have been refreshed in place and admitted by actual scene dry-runs. The g485 Images will be prepared at their sole existing paths by the scheduled suite; no second Image is created.
- Original RQ1 count 4/6/8/12/16 and several rate corpora contain Unicode line separators inside JSON strings. `splitlines()` splits those strings and can raise `JSONDecodeError` during output accounting. Suite JSONL readers now split only on `\n`, as preparation and the recorded client already do. The corpus bytes stay unchanged.
- Every ServerlessLLM RQ1 scene now expands its observer `PYTHONPATH` from `{repository}`, which the guest backend resolves to its own frozen checkout. It no longer imports that observer from the shared checkout. The native policy, checkpoint stores and routes are unchanged.

Every exported RQ1 figure row now also carries the six canonical `measurements` keys: `ttft_p50_ms`, `ttft_p99_ms`, `tpot_p50_ms`, `tpot_p99_ms`, `slo_attainment`, `slo_models_at_90pct`. They are copied directly from the saved replay and its `scaled_slo`. For example, lab `33948531b` count-8 recorded 27/49 completions, 22 requests without a first token, TTFT p50 80.112549 ms, TTFT p99 null and SLO attainment 0.5510204081632653. Its missing first-token percentile stays null; no finite latency is substituted. Original result files and observations are retained.

| Pending baseline | Original startup boundary | Current preparation and collection |
| --- | --- | --- |
| `rq1-count-2-sleep1` | `9025f0e3e`, `bench-rq1-count-2-sleep1-1795867547222721558`: signal 15 before replay output | Original sleep/IPC script and SLO; dedicated 1200 s supplemental cap from `0e95d2975`; recorded client writes `requests.json` and `requests-observed.jsonl`. |
| `rq1-count-2-sleep2` | `65360390a`, `bench-rq1-count-2-sleep2-1796303467775251731`: signal 15; server log ends during the first vLLM model's startup | Same dedicated cap, original sleep level 2 and recorded client outputs. |
| `rq1-count-2-sllm-native` | `65360390a`, `bench-rq1-count-2-sllm-native-1796303551880188477`: signal 15 after Ray startup began | Same dedicated cap, frozen-checkout observer path and recorded client outputs. |
| `rq1-count-2-mps` | `65360390a`, `bench-rq1-count-2-mps-1796303635734029075`: signal 15 during the first vLLM model's startup | Same dedicated cap; original private MPS controller/pipe and recorded client outputs. |
| `rq1-count-2-resident-timeslice` | `65360390a`, `bench-rq1-count-2-resident-timeslice-1796303719945583564`: signal 15 during the first vLLM model's startup | Same dedicated cap; original .20/.70 resident shares and recorded client outputs. |
| `rq1-count-2-aegaeon` | `65360390a`, `bench-rq1-count-2-aegaeon-1796303804550111276`: `KeyError('corpus')` before perf output | Current `freeze_perf` already accepts a model without its own corpus; the original top-level/lifecycle corpus drives replay. Same dedicated cap and recorded client outputs. |

The six scenes remain eligible for their one supplemental attempt. The current plan reuses the existing passed `rq1-count-2-kvcached` receipt and never submits it. Both the current `requests-observed.jsonl` path and the historical `observed.jsonl` path are already consumed by suite accounting/export. Existing historical receipts are not converted into completion records or removed.

For the large queue, `6070c3b2d` / `bench-rq3-budget-large-off-sample20-1796346029309577950` recorded `Scene names model Image device 3 and the guest has [1] after source readiness wait`; its boot log includes `ROLE_IMAGE_REGISTRATION_ERROR code=0`. This occurs before replay collection. The original 27B-plus-Flash input specification still assigns the Flash cold-parts Image to device 3, and the canonical build already refreshes the current Flash graph/State footer in place. Native Image directory preparation is now done before that build's record reader. No Flash Image or guest was downloaded or started on lab. The next existing g485 large slot supplies the device registration and replay observations; host dry-runs alone do not establish those results.

Verification receipts live at `/workspaces/modelos/evidence/t-0528-lab-rq1-all-data/`. Actual per-scene `--dry-run` resolved all 38 pending native/control/baseline configurations, with zero GPU starts. The actual lab `RQ1-small` suite dry-run resolved its selected pair after Image preparation (its exit 1 records the expected absence of new measurements). Focused CPU tests cover every original small-point request prefix/SLO, baseline reuse and caps, Unicode JSONL accounting, all six export keys including null ranks, in-place Image preparation and repeat preparation without rewriting, native lifecycle routes and IPC, loadgen summaries and Aegaeon startup. Original g485 artifacts from runs 47111160501 and 47239942824 are retained locally with the original zip archives. These checks repair host preparation/collection; new GPU completion and SLO numbers remain the scheduled rotation's output.
