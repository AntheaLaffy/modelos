# Adding model abstractions above Linux and CUDA

Evidence map for quote 84; diagnostic, not a final comparison. The question is
which costs survive a strong implementation above the existing stack. The
existence of processes or a vendor driver does not establish a performance
penalty. An on-top system matching ModelOS bounds the claimed benefit; it is
not excluded for retaining Linux. New measurements use the frozen setup and
complete-request boundary in [the plan](plan.md#2-one-boundary).

| Target capability | Strongest relevant on-top answer | Retained evidence and its boundary | Cost or obstacle to test |
|---|---|---|---|
| Image/Instance lifecycle and parking | [vLLM sleep](https://docs.vllm.ai/en/stable/features/sleep_mode/), [CUDA/CRIU](https://www.criu.org/GPU_Checkpointing); [Prism](https://arxiv.org/html/2505.04021v3) is cited | Qwen level2 reload: median617.008ms, range609.178�619.189ms, n=3; already-booted CRIU: median5631.735ms, range5572.723�6280.734ms, n=3. Legacy diagnostics only; no ModelOS ratio. | Keep process/context, weights and KV costs separate. CRIU preserves host process resources and vendor GPU state; it is a stronger alternative than a fresh engine. Measure20tap samples and5fresh guests before a lifecycle claim. |
| Model-object placement follows load | vLLM sleep; Prism elastic tensors; [Aegaeon](https://ennanzhai.github.io/pub/sosp25-aegaeon.pdf), cited | Legacy level1 allocator backups: Qwen1,266,679,808B. Level2 measured virtio reads1,503,301,632B per Qwen activation. These are backup/logical disk accounting, not PCIe traffic or per-model RSS. | Linux can explicitly move model tensors without page faults. Measure retained RSS, VRAM, contexts and actual capacity; distinguish explicit copies from page-cache residency. No measured capacity bound yet. |
| Step composed each round from Requests and routing | SGLang scheduling; Aegaeon token-level pooling; Prism load-aware placement, cited | No matched scheduling-cost measurement yet. The existing native gates establish arithmetic and fences, not this comparison. | Retaining an engine does not imply a fixed graph. Compare owner/engine scheduling, launch submission and dependency costs under the same admitted load. |
| One owner includes TCP, HTTP and tokenizer | SGLang/vLLM complete-request service; a single Linux event loop is also feasible | No same-boundary syscall/thread/RSS attribution yet. Legacy loopback activation cannot answer this row. | Measure process/thread counts, CPU seconds, syscalls and copies; do not infer an unavoidable multi-thread penalty from a particular Python server. Use the same upstream one_batch_server client. |
| OS programs GPU work and placement | [LithOS](https://www.pdl.cmu.edu/PDL-FTP/BigLearning/lithos_sosp25.pdf), cited | LithOS interposes CUDA Driver APIs and uses MPS. Its published GPU/SLO results are not rerun or divided into g485 timings. | Closed driver interfaces constrain access, but the paper demonstrates substantial scheduling control above the driver. Measure which launch/mapping costs remain; retaining CUDA alone is not evidence that these policies are impossible. |
| CPU Ops on worker cores, sharing placement/routing decisions | Packaged Strata0.1.45.3; SGLang/vLLM CPU offload where applicable | [Q4](../../results/tables/q4-offload.json) now records the real IQ3_S production HTTP diagnostic: throughput medians281.775/255.075tok/s at128/128 C1/C4 and14.555tok/s at2048/16 C4, three repeats, zero expert-file reads. Native-ID observer and timing instrumentation remain enabled; quality is pending. | Measure workers, synchronization, routed expert reads, disk traffic and CPU cost at C1/C4 and4x8Kslots. Separate an unfinished ModelOS offload port from OS overhead. |

The numeric observations above are imported with their exact raw paths and
limitations in [Q3](../../results/tables/q3-lifecycle.json). They are historical
three-sample diagnostics, without a recorded producer revision, and do not
satisfy the20sample protocol. The RAM observations also use65-token loopback
requests. They motivate the matched rerun; they establish no ModelOS speedup.
The legacy fresh-process row is vLLM, not the requested SGLang baseline.

For the canonical rerun, acquire each engine's own untimed original-worker
reference first. Start activation with A serving, include any required A park
and B wake/reload/restore, and end at the first token of a completed exact
128/1 HTTP/SSE request. Measure RAM and cold local-NVMe activation separately;
exclude checkpoint creation. CRIU cold start additionally includes QEMU, with
its boot interval reported separately. Record controller dispatch overhead,
process/thread counts, QEMU RSS, guest process-tree RSS, VRAM and contexts;
never treat process RSS as unique physical memory. Capacity means an observed
number of simultaneously parked models, not division by one model's size.

The decisive question remains empirical: whether the common owner removes
measured costs after these alternatives are tuned. Mechanism availability,
measured cost and inferred architectural obstacles are separate claims.

The first canonical adapter is `serve/eval/lifecycle.py`, selected by
`perf.lifecycle` in the existing perf manifest and executed by the same job
queue and stock guest. Its first draft covered vLLM level1 RAM activation:
20 distinct128/1 prompts per model, engine-own untimed references, A exact
request before parking, then A park+B wake to the first token of a completed
exact HTTP/SSE request. The upstream client remains unchanged; optional SSE
arrival instrumentation supplies the first-token clock. No new launcher or
GPU queue is introduced. Level2 disk, SGLang process restart, CRIU restore,
idle resource/capacity and cold guests are subsequent adapter cells. This
code has not yet supplied a Q3 measurement.

The same adapter is also selected by the `lifecycle` capability of
`./modelos test gpu`, so this lane's GPU work stays in that one queue. Its
model directories and corpora go through the existing declared-input freezer;
no separate runner or mutable broad-directory snapshot is used.

Operator150 fixes the many-model scene to Qwen3-0.6B and
Qwen3.8-Flash-Next. Qwen3.8 uses its actual mixed IQ3_S/IQ4_NL pack and
Strata0.1.45.3, as a fresh process or through CRIU; it is never substituted
by a second small dense model or routed through an unqualified vLLM adapter.
The obsolete pair producer and prepared inputs were removed, and its retry
was cancelled before lifecycle GPU enqueue. The mixed-engine adapter still
requires qualification; there is no accepted canonical activation sample.
The historical CRIU row used the wrong active companion and is excluded
from this scene. Qwen-only historical observations retain their stated scope.

The Q4 adapter now reuses the packaged Strata runtime in the canonical GPU
suite (`serve/eval/strata.py`), with the real Flash-Next IQ3_S disk and
four8K slots. Its first diagnostic matrix has three repeats of128/128 C1,
128/128 C4 and2048/16 C4, an independent B1 original-worker reference,
final HTTP text checks and zero routed-expert file-read checks. It retains
the existing SGLang upstream chat client and native-ID observer. This differs
from the one_batch_server response-ID/per-token-SSE gate, and observer
instrumentation remains enabled; it cannot yet supply a final plan row.
BF16/integer quality is a separate required gate. The first matrix has now completed, as recorded below. This run does not
qualify Q3 activation.

The first canonical Strata diagnostic completed: three-repeat output-throughput
medians281.775,255.075 and14.555tok/s at128/128 C1,C4 and2048/16 C4.
Each cohort matches its independent B1 original-worker native IDs and final
HTTP text; all nine cohorts report zero expert-file-read increment. The
[Q4 rows](../../results/tables/q4-offload.json) retain ranges and raw paths.
These are instrumented production HTTP observations, with no ModelOS ratio.
The active native engine RSS peaks near31.4GB and board VRAM near33.6GB;
these are process RSS and whole-board allocations, not unique physical
memory, parked-model cost, or a bound on how many models can park.
Quality and response-ID/per-token-SSE gates remain pending.

The complete24case Strata quality diagnostic is retained in Q4: integer
accuracy10/12, full BF16-sequence agreement1/12 for QA and5/12 for generation.
Four of24 independent original-worker repeat comparisons fail, keeping the
GPU task FAIL. Fresh prompts remove prefix reuse as the sole explanation;
changing expert-offload counts correlate with the variation, but do not prove
its cause. These narrow scores do not certify general quality or support a
ModelOS performance ratio. No further same-case rerun is needed to retain them.
