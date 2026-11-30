# Experiments and the system they need (plan of 2026-11-24, quote 424)

The operator: "你自己计划一下所有必须要的实验和系统设计, 和我解释" (quote 424). The
story is unchanged (`docs/osdi/story.md`): Linux has control without semantics, LLM
servers have semantics without control, ModelOS has both, so the same policies get
more actions, cheaper decisions and a global scope (story 3.5). Each question below
tests one of those, or the two conditions a reviewer checks first: the single model
is not worse, and the OS costs little. The form follows the OSDI and SOSP papers read
for quote 423 (`docs/osdi/eval-gaps.md`). These questions replace the Q1 to Q6 of `plan.md` section 5
(quote 425: "把这个实验写进去"), and the ten numbers of `docs/numbers.md` are
grouped under them. Quote 425 also sets the order: "先确保符合设计, 能跑出所有数据,
然后在考虑优化; 现在先不做优化". Every figure is produced as the system stands; no
optimization runs before all of them exist.

**Quote 470 (2026-11-28): "所有实验都必须 27b 和 flash offload 都有, 也要有长上下文".** Every experiment below
runs on both the 27B and Flash with its experts offloaded to RAM, with long-context agent sessions (W1,
AgentX), beside its small-model points: M1 the baselines' switch and start costs on the two; RQ1 mixes that
hold the 27B and Flash; RQ2 their activation, park, wake and cold start; RQ3 each ablation on the two; RQ4
as written; RQ5 the OS's cost on the two.

## Machine, models, traffic

- One RTX 5090 (32 GB), g485 (60 GB RAM, local NVMe), KVM guest with the GPU passed
  through; a second GPU class only if one becomes reachable.
- Models: Flash (MoE, IQ3_S, offload), the 27B (NVFP4 hybrid, MTP), Qwen3-8B and
  Qwen3-0.6B with public fine-tunes of each, so that "many models" are distinct weights.
- Traffic: W1 agent sessions, AgentX (quote 431, in place of SWE-smith): the coordinator
  Code traces SemiAnalysis publishes (`cc-traces-weka-062126-256k`, Apache-2.0; 393
  traces, 68,266 requests of up to 256K tokens, 58% inside subagents), prefixes rebuilt
  from real code by their 64-token block hashes as RSInfer prepares them, each turn after
  its recorded gap, job metrics; W2 chat (ShareGPT
  and its 2x-length variants, Poisson, as every baseline paper uses); W3 per-model
  arrivals from LLM traces (Azure LLM inference, BurstGPT; `eval/traces/`).

## Motivation: the problem, measured on the baselines (quotes 446, 447)

The paper's section 2 shows by measurement that the problem exists before the five
questions test the answer: an engine on Linux knows the model and pays for lacking
control, and Linux holds the control and serves the models blind. Each measurement
runs on the baselines alone; none needs a ModelOS number.

- M1. What an engine pays at the process and driver boundary. vLLM (sleep levels 1
  and 2), SGLang and Strata, on the 27B, Flash and Qwen3-0.6B: a model switch, a cold
  start and a new shape, each by stage (CUDA context and driver initialization, weight
  load and pinned staging, graph capture, first token), and the count, time and memory
  of the CUDA graphs each engine captures. Records today: 0.6B only (vLLM sleep level 1
  wake to first token 1.44 to 2.17 s, SGLang cold start 58.67 s, CRIU 28.54 s, pinned
  staging 118 s), with no stage breakdown. Runs with RQ2's baselines. Owner: `base`.
- M2. Static VRAM shares across models sit mostly idle. From W3's per-model arrivals
  (Azure LLM inference, BurstGPT; `eval/traces/`): per model, the fraction of time with
  no request in flight, and the VRAM that fixed shares (always-resident processes, MPS)
  hold for idle models at each model count of RQ1, from the measured footprints of the
  0.6B, 8B, 27B and Flash. CPU only. Owner: coordinator.
- M3. Agent sessions hold large state through long gaps. From W1 (AgentX): the
  distribution of tool gaps between an answer and the session's next request, prefix
  lengths, and each session's KV and state at the 27B's full context (bytes from its
  state layout), against the VRAM left beside the weights. CPU only. Owner: coordinator.
- M4. What the driver keeps from a semantic policy. Copy engines beside compute (20.00
  against 31.97 ms, RQ3's microbenchmark), and on Linux the driver-owned UVM fault path
  against an explicit copy of the same bytes, which an engine can trigger but not
  steer (a microbenchmark). Owner: coordinator.

## RQ1. Global scope: how many models does one GPU serve at the SLO?

- Figure: SLO attainment against (a) the number of models at a fixed per-model rate,
  (b) the per-model rate at a fixed model count, (c) a tightened SLO (0.5x, 0.3x);
  capacity is the count at 90% attainment, as Aegaeon.
- Setup: W3 arrivals over W2 and W1 requests; mixes of 0.6B and 8B fine-tunes, then
  the 27B and Flash; TTFT and time-a-token SLOs per model.
- Baselines: Prism's kvcached (OSDI'26) on vLLM; ServerlessLLM 0.8 (OSDI'24, installed);
  vLLM sleep levels 1 and 2; always-resident processes with fixed memory shares; MPS
  and time slicing; Aegaeon (SOSP'25), token-level model auto-scaling (quote 445).
- Breakdown: queueing, activation, prefill, decode per request; activation CDF.
- System needed: one VRAM budget across Instances as a policy table (marginal value of
  VRAM per model, park and wake by it); SLO-aware admission across models; KV and state
  of parked models in RAM. In place: park and wake under pressure (0.6B and Flash,
  `q27-dense-peer-agent-functional-r4`), per-Instance budgets. Missing: the cross-model
  budget policy. Owner: coordinator (`os/engine/policy*`).

## RQ2. Cheaper decisions: what does a decision cost?

- (a) Activation, park and wake latency, CDF by stage under RQ1's load, against vLLM
  sleep, ServerlessLLM loading and CRIU restore.
- (b) Cold start to the first token over five fresh guests, against CRIU, a fresh
  SGLang process and ServerlessLLM (receipt today: 7.00 s, 28.54 s, 58.67 s, 0.6B).
- (c) Admission freed from shapes: Flash with N agent sessions at once against Strata,
  which serves one (rows are data in 4c's native graph; Strata captures a graph a
  shape): per-step TTFT and jobs an hour against N.
- System needed: 4c's native Flash on the GPU (code done; its first GPU run comes with
  this experiment). Owner: `dev`.

## RQ3. More actions: what does each OS-only mechanism give?

One ablation inside the same system per mechanism of story 3.4, each a bar in one
figure from "off" to "on", as LithOS's feature breakdown:

| Mechanism | Experiment | System state (design-status part 8) | Owner |
|---|---|---|---|
| One VRAM budget across models | RQ1's scene, budget policy against fixed shares | cross-model policy missing | coordinator |
| Runlist priority and compute preemption | a latency-bound chat model beside a batch agent model; P99 TTFT of the first, jobs an hour of the second; against XSched (OSDI'25), LithOS (SOSP'25), MPS priority and time slicing (quote 445) | priority read, preemption unused | coordinator (`os/gpu/runlist.rs`, policy table) |
| Several copy engines | Flash decode with expert fills on COPY4/COPY5 beside compute (microbenchmark today: 20.00 against 31.97 ms) | partly used; `free_copy` read by nothing | `dev` (9b) |
| Access counters | KV hot and cold for long-context agents: which blocks stay in VRAM across tool calls (Continuum's question) | counted, reach no policy table | `q27` (the 27B's KV tier) |
| GPU replayable faults | first-touch placement of KV and n-gram rows | ring up, never booted with a demand range | `q27` |
| 2 MiB pages | weight TLB misses, time a token | 2 MiB leaves in use | coordinator |
| Physical memory owned by the OS | activation without pinned staging | in place | (RQ2) |

## RQ4. The single-model floor on real traffic

- Flash on W1 and W2 against Strata (best Linux engine), KTransformers (SOSP'25) and
  llama.cpp; the 27B on W1 and W2 against vLLM and SGLang with MTP, and SGLang with
  HiCache for long contexts.
- Figure: jobs an hour a user against jobs an hour per GPU (concurrency sweep), per-step
  TTFT and time a token P50 and P99; prefix reuse; for W2, SLO attainment against rate.
- System needed: 9b (Flash decode overlap; today 25.4 ms a token against Strata's
  4.64), F3's activation warm-up, the 27B's MTP and 8192-token steps at full context
  (function checked). Owners: `dev` (9b), `q27` (F3, 27B).

## RQ5. What the OS costs

- The same Image on ModelOS and on Linux with the vendor stack: time a token, CPU
  cycles, threads and interrupts while serving, kernel text by subsystem (plan.md Q6).
- Generality: dense, hybrid and MoE models through one graph composer; lines per model.
- Owner: coordinator.

## Order and GPU time

1. Close step 2 (now): the shared 27B and Flash run, 9b, F3's warm-up.
2. The system pieces above marked missing (cross-model budget, preemption in use,
   access counters to a table, faults with a demand range), each host-tested.
3. One verification run of every piece (`docs/design-status.md` part 12), coherent text.
4. Measurements in the order RQ1 (with RQ3's budget bar), RQ3, RQ2, RQ4, RQ5.
5. Baselines are set up by the coordinator during 1 and 2: kvcached, ServerlessLLM's
   runner, vLLM sleep, MPS and time slicing, KTransformers, llama.cpp, SGLang HiCache,
   and since quote 445 ("这些都确实要测试") XSched, LithOS and Aegaeon. XSched is open
   source; LithOS and Aegaeon publish no code as of 2026-11-25, so how each runs (an
   artifact, or a reimplementation of the paper's policy on the same Linux stack,
   named as such) is settled in `docs/todo.md`.
6. Motivation (quotes 446, 447): M2 and M3 now, on the CPU; M1 with RQ2's baseline
   runs (about 2 GPU-hours more); M4 beside RQ3's copy-engine microbenchmark.

**Quote 565 (2026-11-30): "不应该这么多. 全部实验要确保 2h 内能跑玩".** All of the
experiments above, M1 to RQ5 with the 27B and Flash in each, run as one suite on one
GPU within 2 hours, from the first boot to the last receipt. Minutes per part:

| Part | Minutes | How it fits |
|---|---|---|
| RQ1 | 45 | every count point and its fixed-share twin with short windows; the rate and SLO points as consecutive windows in one boot at eight models; each baseline that never ran, at one count |
| RQ4 | 25 | one boot per model running all its closed-loop shapes; the five stratified AgentX requests on the 27B and on Flash |
| RQ2 | 15 | three fresh guests per model for cold start; park and wake by stage from RQ1's logs; Flash at one, two and four sessions |
| RQ3 | 15 | each mechanism off and on with short windows; the budget bar is RQ1's twins |
| RQ5, M1 | 15 | the OS's counters read during RQ4; Linux sides and baseline stages from existing receipts, never-run ones once |
| Margin | 5 | |

Points and figures stay as above; a part that would not fit shortens its windows and
repeats first. A baseline with a receipt is cited, not run again (quotes 496, 498).
M2 and M3 run on the CPU; M4 has its receipt. One committed script runs the suite,
and each part stops at its minutes and keeps what it measured.

## Risks

- 32 GB holds the 27B's weights (20 GB) and little else, so RQ1's counts come mostly
  from 0.6B and 8B mixes; the 27B and Flash pair shows the large-model end.
- RQ4 decides whether reviewers accept the rest: every receipt so far trails.
- Everything runs in a KVM guest: NVMe peer-to-peer is unavailable there.
