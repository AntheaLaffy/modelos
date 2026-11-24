# How OSDI and SOSP papers evaluate, and where this plan falls short

Written 2026-11-24 for quote 423 ("你要看 osdi/sosp 论文是怎么 eval 的? 我们的 RQ 和
eval plane 和他们的差距?"). The story is unchanged (`docs/osdi/story.md`); this file
is about the evaluation's form. Sources were read on the date above.

## What the closest papers do

| Paper | Closest to | Testbed | Workload | Metric form | Baselines | Breakdown and sensitivity |
|---|---|---|---|---|---|---|
| Aegaeon, SOSP'25 | number 1, many models on GPUs | 16 H800 (2 nodes), models 6B-14B of several families | ShareGPT and two 2x length variants, Poisson per model; production beta of 70 h | SLO attainment (TTFT 10 s, TBT 100 ms) against the number of models at fixed RPS, and against RPS at 40 models; the largest model count at 90% attainment; stricter SLOs at 0.5x, 0.3x, 0.2x | ServerlessLLM, ServerlessLLM with oracle SJF, MuxServe | latency by stage, CDF of scaling time and of KV transfer overhead, memory fragmentation; lower-end GPUs (4 A10), 72B with TP4 |
| LithOS, SOSP'25 | numbers 7 and 9, an OS on the GPU | one A100 | inference stacking and inference with training; Poisson and an Azure LLM trace; MLPerf latency limits | SLO attainment against throughput; per-model P99; goodput per app | time slicing, MPS (with priority and thread limits), stream priority, MIG, REEF, TGS, Orion (reimplemented where needed) | feature ablation (MPS, then TPC scheduling, then atomization), overhead of interposition (4%), predictor accuracy, energy |
| Prism, OSDI'26 | number 1 and "one VRAM budget" | production, 10K+ GPUs | multi-LLM serving | cost and SLO | (per its paper) | kvcached, its memory balloon driver, is open source |
| ServerlessLLM, OSDI'24 | numbers 2 and 3 | GPU servers | real traces | load and startup latency; 10x to 200x | Safetensors and PyTorch loaders, Ray Serve with and without cache | microbenchmarks of loading |
| KTransformers, SOSP'25 | Flash, MoE offload | one GPU and CPUs | prompt lengths | prefill and decode tokens a second | llama.cpp, Fiddler | per phase |
| DistServe, Sarathi-Serve, OSDI'24; vLLM, SOSP'23 | numbers 4 and 5 | GPUs | ShareGPT, code, summarization; Poisson | SLO attainment or normalized latency against rate; capacity at a P99 limit | vLLM, Orca, DeepSpeed-MII | ablation of each technique |
| RSInfer, HKUST and Alibaba tech report 2026 | the 27B (same Qwen3.8-27B), agent traffic, live change | one SM100 for the 27B; four for a 552B MoE | AgentX Claude Code traces (131K validation, 256K blind holdout), official prefill and decode sweeps | output tokens a second per GPU against concurrency; TTFT and TPOT P50, P90, P99; reload latency by change kind | SGLang 0.5.23, vLLM, DeepInfer | reload by rung of its action ladder; TLA+ checked commit and rollback |
| Agent serving: TensorRT-LLM trace replay, TraceLab, Continuum | the agent traffic | GPUs | recorded agent sessions with tool times | job completion time, jobs an hour a user and per GPU, per-step TTFT | vLLM, SGLang, Autellix | prefix reuse, KV retention |

## Gaps in this plan

1. **Point numbers where they draw curves.** Number 1 is one count; Aegaeon and
   DistServe report SLO attainment against model count, against rate and against a
   tightened SLO, with the 90% line marking capacity. Numbers 1, 4 and 7 need those
   three sweeps.
2. **Baselines of the same kind are missing.** For many models on one GPU: Prism's
   kvcached (OSDI'26, open source) and ServerlessLLM (installed here as `sllm`) run,
   not simulated; for sharing one GPU: time slicing, MPS with priority and MIG where
   the card allows, as LithOS does; for Flash: KTransformers (SOSP'25) and llama.cpp
   beside Strata.
3. **No ablation of the OS mechanisms.** Story 3.5 names three differences (more
   actions, cheaper decisions, global scope). Each needs one ablation inside the same
   system, as LithOS's Figure 20: one VRAM budget against static shares, copy-engine
   overlap, runlist priority and preemption, GPU faults and access counters.
   Number 9 has one microbenchmark today (copy engines, 20.00 against 31.97 ms).
4. **No breakdown or overhead distributions.** Switching and activation need CDFs
   under load and a split by stage (as Aegaeon's Figures 14 and 15); the cost of
   the OS itself against Linux (Q6 of `plan.md`) needs its own row, as LithOS's 4%.
5. **One machine, one SLO, one workload.** Sensitivity is missing: SLO scale, a
   chat workload (ShareGPT, which every baseline paper uses) beside the agent
   sessions, model mix and context length; a second GPU class if one is reachable.
6. **The questions are stated twice.** `plan.md` section 5 lists Q1 to Q6 and
   `numbers.md` lists ten numbers. Papers state four or five evaluation questions
   and answer each with a figure. One set, mapped onto story 3.5's three
   differences plus the single-model floor and the OS's own cost, would replace
   both lists; that rewrite of the question list changes no claim of the story.
7. **The single-model floor is behind.** Every receipt so far trails Strata, vLLM
   and SGLang; the papers above all show their system at or above the baselines on
   the base case before the new result.

## Sources

- Y. Xiang et al., "Aegaeon: Effective GPU Pooling for Concurrent LLM Serving on the
  Market", SOSP'25, section 7.
- Coppock et al., "LithOS: An Operating System for Efficient Machine Learning on
  GPUs", SOSP'25, sections 7 and 8.
- "Prism: Cost-Efficient Multi-LLM Serving via GPU Memory Ballooning", OSDI'26.
- Y. Fu et al., "ServerlessLLM", OSDI'24. Chen et al., "KTransformers", SOSP'25.
- Y. Zhong et al., "DistServe", OSDI'24; A. Agrawal et al., "Sarathi-Serve", OSDI'24;
  W. Kwon et al., "vLLM", SOSP'23.
- NVIDIA TensorRT-LLM tech blog 27; K. Zhu et al., "TraceLab", arXiv 2606.30560;
  "Continuum", arXiv 2511.02230.
