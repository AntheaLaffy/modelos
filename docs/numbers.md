# The ten numbers, on Flash and the 27B, with receipts

The operator, 11-22 (quote 388): "确保代码和功能都按照标准的最好的开源项目整理好, 所有数字都测试到, 不需要整天 debug 正确性; strate 之类的算法必须基本上一直. 这些都需要有号 数字 收据 ... 确保所有数字都有, 重点是 flash 和 27b? 性能应该是比最好的框架更好, 要在最好的框架的算法和 ppolicy 基础上改?" With quote 383: "0.6B 和 8B 不需要继续做了. 每一个模型只需要做一种配置和形状, 要跑真实的 agent 流量, 不允许只做普通的input 测试." and quote 387: "确保算法一致之前不允许做性能调优".

Every number has a scene (`./modelos bench run <scene>`), the best framework's scene on the same traffic, and a receipt: the job directory under `/workspaces/modelos/jobs/` that produced it. A number with no receipt says so. The algorithms behind each are compared in `docs/algorithms.md`; no tuning happens before that table reads same.

**Traffic (one configuration and shape a model, quote 383):** recorded SWE-smith agent sessions (MIT), rendered by Strata's own chat template, each turn's prompt the session so far (`eval/traces/agent_swesmith.py`). Flash: 8 sessions, 61 turns, one closed-loop client, Strata's serve defaults. 27B: the same sessions on four closed-loop clients, each engine's prefix cache and documented MTP setting.

| # | Number | Flash: ModelOS | Flash: Strata | 27B: ModelOS | 27B: best of vLLM, SGLang | Status |
|---|---|---|---|---|---|---|
| 1 | Models a GPU holds at the SLO | scene to write: Flash and the 27B on one GPU, agent traffic on both | Strata holds one model a process | (same scene) | vLLM sleep mode, one model awake at a time | no receipt |
| 2 | Cold start to first token | scene to write on the agent corpus | Strata's start (`activation-strata-fresh`) | scene to write | vLLM/SGLang start | no receipt on Flash or 27B (0.6B: 4.16 s, dropped by 383) |
| 3 | Activation (wake) to ready | scene to write | none: Strata has no park | scene to write | vLLM sleep level 1 wake | no receipt on Flash or 27B (0.6B: 624 ms, dropped) |
| 4 | Throughput under many clients | `agent-swesmith-flash-1client` is one client; Strata serves one at a time | `strata-agent-1client` | `agent-swesmith-27b-modelos` (four clients) | `agent-swesmith-27b-sglang-mtp`, `-vllm-mtp` | running / queued |
| 5 | First token and time a token | `agent-swesmith-flash-1client` | `bench-strata-agent-1client-1795332917434832902`: 61 turns, first token p50 585 ms, p99 9.77 s; 4.64 ms a token p50 | `agent-swesmith-27b-modelos` | `agent-swesmith-27b-sglang-mtp`, `-vllm-mtp` | Flash running; 27B queued. Fixed-input receipts before 383: 27B B1 70.1 tok/s, 14.3 ms a token (vLLM MTP 7.44 ms), B16 first token 0.51 to 0.56 s, 747 tok/s (`bench-qwen38-27b-nvfp4-modelos-1795310631820095057`) |
| 6 | Flash first token | `agent-swesmith-flash-1client` | `bench-strata-agent-1client-1795332917434832902`: p50 585 ms, p99 9.77 s | | | running; ShareGPT one client after F4: p50 2.84 s (`bench-flash-sharegpt-1client-1795323243055384228`), Strata 186 ms on its own corpus |
| 7 | Two models on one GPU | scene to write: Flash and the 27B, both on agent traffic | none | (same scene) | none | no receipt for Flash with the 27B (0.6B with Flash: both ready, 10/10, the 0.6B's text degenerate) |
| 8 | Prefix reuse across turns | the turn checkpoint (F9) on `agent-swesmith-flash-1client` | `bench-strata-agent-1client-1795332917434832902`: 81.7% of 286,738 prompt tokens reused | the prefix tier on `agent-swesmith-27b-modelos` | SGLang radix / vLLM prefix caching on the same turns | running / queued |
| 9 | Gain only an OS policy gives | scene to write after 7 | none | (same scene) | none | no receipt |
| 10 | Free VRAM before a model loads | **31.44 GiB** of 31.44 (`ROLE_MEMORY before_models vram_total=vram_free=0x7dc000000`; RAM 29.18 of 31.97 GiB free), `bench-flash-sharegpt-1client-1795323243055384228` | | the 27B boot prints the same line before its model | Linux with vLLM at 0.85 leaves at most 28.85 GiB for weights and KV (`bench-qwen3-8b-vllm-1794505586996242640`); the 27B's vLLM run gives its own | Flash receipt 11-22; the 27B's from its agent run |
