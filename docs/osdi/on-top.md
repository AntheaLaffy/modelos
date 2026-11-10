# Adding model abstractions above Linux and CUDA

Evidence map for quote 84; diagnostic, not a final comparison. The question is
which costs survive a strong implementation above the existing stack. The
existence of processes or a vendor driver does not establish a performance
penalty. An on-top system matching ModelOS bounds the claimed benefit; it is
not excluded for retaining Linux. New measurements use the frozen setup and
complete-request boundary in [the plan](plan.md#2-one-boundary).

| Target capability | Strongest relevant on-top answer | Retained evidence and its boundary | Cost or obstacle to test |
|---|---|---|---|
| Image/Instance lifecycle and parking | [vLLM sleep](https://docs.vllm.ai/en/stable/features/sleep_mode/), [CUDA/CRIU](https://www.criu.org/GPU_Checkpointing); [Prism](https://arxiv.org/html/2505.04021v3) is cited | Qwen level2 reload: median617.008ms, range609.178�619.189ms, n=3; already-booted CRIU: median5631.735ms, range5572.723�6280.734ms, n=3. Legacy diagnostics only; no ModelOS ratio. | Keep process/context, weights and KV costs separate. CRIU preserves host process resources and vendor GPU state; it is a stronger alternative than a fresh engine. Measure5 to10activation samples and5fresh guests before a lifecycle claim. |
| Model-object placement follows load | vLLM sleep; Prism elastic tensors; [Aegaeon](https://ennanzhai.github.io/pub/sosp25-aegaeon.pdf), cited | Legacy level1 allocator backups: Qwen1,266,679,808B. Level2 measured virtio reads1,503,301,632B per Qwen activation. These are backup/logical disk accounting, not PCIe traffic or per-model RSS. | Linux can explicitly move model tensors without page faults. Measure retained RSS, VRAM, contexts and actual capacity; distinguish explicit copies from page-cache residency. No measured capacity bound yet. |
| Step composed each round from Requests and routing | SGLang scheduling; Aegaeon token-level pooling; Prism load-aware placement, cited | No matched scheduling-cost measurement yet. The existing native gates establish arithmetic and fences, not this comparison. | Retaining an engine does not imply a fixed graph. Compare owner/engine scheduling, launch submission and dependency costs under the same admitted load. |
| One owner includes TCP, HTTP and tokenizer | SGLang/vLLM complete-request service; a single Linux event loop is also feasible | No same-boundary syscall/thread/RSS attribution yet. Legacy loopback activation cannot answer this row. | Measure process/thread counts, CPU seconds, syscalls and copies; do not infer an unavoidable multi-thread penalty from a particular Python server. Use the same upstream one_batch_server client. |
| OS programs GPU work and placement | [LithOS](https://www.pdl.cmu.edu/PDL-FTP/BigLearning/lithos_sosp25.pdf), cited | LithOS interposes CUDA Driver APIs and uses MPS. Its published GPU/SLO results are not rerun or divided into g485 timings. | Closed driver interfaces constrain access, but the paper demonstrates substantial scheduling control above the driver. Measure which launch/mapping costs remain; retaining CUDA alone is not evidence that these policies are impossible. |
| CPU Ops on worker cores, sharing placement/routing decisions | Packaged Strata0.1.45.3; SGLang/vLLM CPU offload where applicable | [Q4](../../results/tables/q4-offload.json) records production HTTP medians288.045/253.680tok/s at128/128 C1/C4 and14.451tok/s at2048/16 C4, three repeats, zero expert-file-read increment. QA integer accuracy10/12; full BF16-sequence agreement1/12 QA and6/12 generation. These are instrumented diagnostics; mismatch rates remain observations. | Measure workers, synchronization, routed expert reads, disk traffic and CPU cost at C1/C4 and4x8Kslots. Separate an unfinished ModelOS offload port from OS overhead. |

The numeric observations above are imported with their exact raw paths and
limitations in [Q3](../../results/tables/q3-lifecycle.json). They are historical
three-sample diagnostics, without a recorded producer revision, and do not
supply the matched two-model scene. The RAM observations also use65-token loopback
requests. They motivate the matched rerun; they establish no ModelOS speedup.
The legacy fresh-process row is vLLM, not the requested SGLang baseline.

For the canonical rerun, acquire each engine's own untimed original-worker
reference first. Start activation with A serving, include any required A park
and B wake/reload/restore, and end at the first token of a completed
128/1 HTTP/SSE request with its expected output count. Measure RAM and cold local-NVMe activation separately;
report token-ID/text differences without rejection; exclude checkpoint creation. CRIU cold start additionally includes QEMU, with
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

The Q4 adapter reuses packaged Strata0.1.45.3 in the canonical GPU
suite (`serve/eval/strata.py`), with the real Flash-Next mixed IQ3_S/IQ4_NL
pack and four8Kslots. Its complete-request HTTP/SSE measurements retain the
upstream SGLang client, native-ID observer and timing instrumentation. They
are diagnostic measurements; no matched ModelOS ratio is established.

The latest path/runner regression records three-repeat output-throughput
medians288.045,253.680 and14.451tok/s at128/128 C1,C4 and2048/16 C4.
All nine cohorts report zero expert-file-read increment and zero mismatch
against their own original-worker references. These are uncontrolled
regression observations; they do not establish a speedup over earlier runs.
The [Q4 rows](../../results/tables/q4-offload.json) retain ranges, producing
commits and raw paths. Earlier measurements and their historical outcomes
remain in that table. The historical31.4GB process RSS and33.6GB whole-board
VRAM peaks describe an active engine, not unique physical memory or parked
model capacity.

The latest24case quality diagnostic completes all requested outputs. QA
integer accuracy is10/12; full BF16-sequence agreement is1/12 for QA and6/12
for generation. Own original-worker request mismatch rates are1/12 and4/12,
respectively. These numeric observations neither reject completed requests
nor certify general quality. Quality source:
`/workspaces/modelos/jobs/uefi-baseline-tools-quality-gpu-r3/strata-baseline/quality.json`
and its sibling `generation-quality.json`. Timing source:
`/workspaces/modelos/jobs/uefi-baseline-tools-timing-gpu-r3/strata-baseline/http-matrix.json`.
The llama.cpp b12032 CPU-expert comparison and a matched Q3 mixed-engine
activation scene remain pending. New cases use one engine configuration and
5 to10numbers, following quotes163/164; there is no parameter sweep.

The mixed-engine attempt retains a real vLLM level1 parked Qwen target:
7,717,187,584B summed process-tree RSS (shared mappings counted conservatively)
and one NVML compute process reporting1,000,341,504B. The original aggregate
VRAM field is missing because of an adapter error, retained in the raw record.
Flash/Strata then allocates a21.60GiB expert complement and is killed by the
32GiB guest OOM killer before readiness. No activation sample or general
parked-capacity bound follows. The retry reserves3GiB of Strata host headroom:
the observed non-complement Strata RSS is about2.25GiB, plus the existing
half-GiB margin, rounded up. This is correction of an observed admission
failure, with the same models and public engine interface; no parameter sweep.
Raw source: `/workspaces/modelos/jobs/uefi-lifecycle-vllm-level1-gpu-r2/`.

The current mixed-engine sleep-1 case completes five activations with actual Flash-Next requests before each trigger: 1738.516, 1408.148, 1594.362, 1462.832, 1495.117 ms (median 1495.117 ms), with zero token-ID/text differences. This interval includes stopping the Strata process; vLLM wake itself takes47.110 to60.003 ms. The five parked RSS sums are retained in the Q3 table (shared mappings counted conservatively); NVML reports1,000,341,504 bytes and one compute context in each sample. Only one parked model was observed, so this is not a maximum-capacity result or simultaneous-serving SLO. The subsequent native first-object-map-22 suite failure is separate. Source: `/workspaces/modelos/jobs/uefi-lifecycle-vllm-level1-gpu-r3/client-done.json`.

The current sleep-2 case completes all five requests: 2851.591, 2549.140, 3074.299, 2597.270, 2620.654 ms (median 2620.654 ms), including Strata stop and vLLM wake/reload. Token-ID/text differences are zero. Each parked target has104 threads, one NVML compute context and1,000,341,504 reported VRAM bytes; the full RSS series is retained in Q3. The HF weights are read through workspace9p, whereas Flash uses the virtio disk. Host weight pages are evicted before each sample; this does not establish guest-cache eviction or a matched NVMe transport. Source: `/workspaces/modelos/jobs/uefi-lifecycle-vllm-level2-gpu-r1/client-done.json`.

Fresh stock SGLang from guest ext4/virtio completes five activations in 59622.952, 54198.478, 49593.810, 30410.607, 49283.892 ms, median 49593.810 ms, including stopping Flash. Every target request matches its reference; each activation reads1,203,851,264 block bytes. B holds no process/context while parked. CRIU public inherit-fd restore completes one actual activation in10,724.917 ms and reads5,067,366,400 block bytes; its next control response resets, so this remains a one-sample partial diagnostic. All raw rows stay in Q3. The full-pack working copy has been retired after all readers finished.

The separate-checkpoint-disk CRIU case completes five activations: 10926.689, 12317.908, 11935.319, 11232.671, 11000.537 ms (median 11232.671 ms), each with zero token-ID/text differences. Each activation reads5,067,345,920 bytes on vdb; Flash remains on the original readonly vda pack. B retains no live process/context while parked. These are distinct from the earlier partial one-sample case and remain complete in Q3. The host reports a post-measurement guest-exit race, fixed by leaving guest lifetime under the launcher.

CRIU cold start across five fresh guests completes all requests and matches: QEMU-to-first-token median 34758.857 ms, guest-resume median 20095.668 ms. All five rows remain in Q3. Two generated initrds retain192 and128 pages, so this is attempted-cold diagnostic data. After each first request, the restored target has four processes,69 threads, one compute context and9,741,271,040 NVML VRAM bytes; shared RSS is counted conservatively. No full OS allocator/interrupt-cost claim follows from these process measurements.

ModelOS cold start now completes five fresh UEFI/NVMe guests (build94):
QEMU-to-first-token median26174.079ms and guest-resume median15583.770ms,
all128/1 requests complete with zero token-ID/text differences. Image pages
are fully evicted before every boot. Startup phases retain image metadata,
GPU restore, native selftest and text-owner initialization; the9s target
remains unmet. All five phase series and producer commits are in Q3. CPU
and GPU functional suites pass on this image. This is not a matched ratio
to the SGLang/CRIU attempted-cold rows with residual initrd pages.
The Strata fresh-prompt case disables its public prompt cache, measures
distinct requests before their untimed original-worker references, and
reports observed native reuse rather than treating a repeated cached prompt
as fresh prefill. Baseline jobs run independently of ModelOS suites.

The fresh-prompt Strata128/128 C1 case is complete: five outputs per second
observations81.062,169.105,268.090,279.339,287.151; median268.090tok/s.
First-token times449.309,192.152,191.566,178.504,181.064ms have
median191.566ms. Public prompt cache is disabled and the native observer
reports zero reused input tokens in all five requests. Every request finishes
128 outputs and matches its subsequent original-worker reference; every
expert-file-read increment is zero. The slower first sample stays in Q4;
no rerun or sample removal is used. GPU work is this baseline alone, with
no ModelOS functional suites appended. Source:
`/workspaces/modelos/jobs/uefi-strata-fresh-prompts-gpu-r1/strata-baseline/http-matrix.json`.

The first reverse Qwen-to-Flash attempt has one completed sample because its
Flash corpus contained one input despite a requested five. It is retained
as a one-sample diagnostic:124273.872ms total,361.517ms stopping Qwen,
123337.021ms starting Strata, zero output differences,64030601216 guest
virtio read bytes. Target parking leaves no process/context. Guest input
pages were evicted; host backing-page residency was not measured. This
observation is not a five-sample result and will not be extended or merged.
The adapter now reports requested, available and completed counts directly.

Reverse activation now completes five distinct Qwen-to-Flash requests:
118.405,115.847,108.117,109.479,104.372s (median109.479s). Stopping
Qwen has median342.653ms; fresh Strata startup has median108637.501ms.
Each request matches its own reference. Guest block reads are63.14 to64.45GB
per activation; parked Flash has no process/context. All five rows remain
separate from the earlier one-input diagnostic in Q3.

Cold-image startup attribution from the same five retained logs now includes
restore image wait, zero/copy work and tokenizer initialization. The latter
is331.059 to403.195ms; the enclosing text-owner phase has another
4723.767 to6051.926ms before tokenizer initialization. The call is
`modelos_serve_prepare`: `mos_init` and the prefix initializer precede the
text initializer. The engine/Instance loading path is under the coordinator's
current ownership; these observations do not identify its internal cause.
GPU-native fixtures and three boot probes occupy a separate1.682 to2.252s
startup phase. Their ownership effects must be separated before removal;
no initialization is skipped to manufacture a cold-start number.

The retained LoRA scale is16/8. Focused CPU eager BF16 checks over all56
retained adapters preserve both packed and strided scale/add outputs exactly
against the prior scale2 expressions. This checks arithmetic preservation,
not CUDA export, native integration or a training loss curve. Raw receipt:
`/workspaces/uefi/validate-lora-scale-r1.json`.

The focused training job now completes the actual native forward tape and
the stock-CUDA28-layer backbone export. The restored-state native loss is
1.892822316 versus the original worker1.922902465; this is one diagnostic
forward, not an optimizer transition. CUDA exports66 programs and40370176
gradient bytes for1146880 logical trainable parameters. Compared with eager
on the same tape,2467991/20185088 elements differ,863369 exceed the stated
tolerance, and none are nonfinite; these are retained observations. Repeated
compiled execution is exact. Raw data:
`/workspaces/modelos/jobs/uefi-training-backbone-prepare-gpu-r8/`.
Native all-layer execution, persistent optimizer updates and the eight-loss
curve remain pending. The layer collector now supports disjoint fenced
physical extents instead of dropping otherwise completed layer results.

Native full-backbone execution now completes28 layer Gradients,40370176
bytes, matching the retained compiled CUDA output byte for byte. The native
upstream Gradient also matches; compute, readback and MMU retirement are
observed. Eager differences remain exactly the reported12.2268% from the
CUDA export, with no nonfinite values. Source:
`/workspaces/modelos/jobs/uefi-training-native-backbone-gpu-r6/modelos/training-backbone-gradient.json`.
The next stock AdamW update consumes these actual native Gradients, with
logical parameter extents and padding read from the Image/state metadata.
It supplies a reference for native parameter/moment updates; it does not
substitute a host update for native training.

The first actual-gradient AdamW job completes the original stock update for
112 parameters/1146880 elements and writes280 compiled CUDA case triples
plus two program/ABI sets. Its terminal result fails only while constructing
final metadata: the older reference manifest has no `packages` field. Raw
receipt and all outputs remain at
`/workspaces/modelos/jobs/uefi-training-native-gradient-adam-gpu-r1/`;
stock CUDA health passes afterwards. No computation is rerun to repair this
report. Missing package metadata is now optional and each future completed
case is journaled before final metadata assembly.

The retained AdamW report is recovered without a GPU rerun at
`/workspaces/uefi/native-gradient-adam-retained-r2/optimizer.json`. CPU
re-evaluation of all280 retained CUDA/reference output pairs finds every
case within the published tolerance,245 exact, maximum absolute difference
4.656612873077393e-10. The two actual CUDA programs and ABI records are
retained; the original job's metadata failure remains unchanged. The finalizer
uses the original fixed reference input after submission snapshots were
cleaned. The next ABI writes persistent parameter/moment Tensor views directly,
including padded row gaps; these are compiler-authored mutations using the
same AdamW expressions, not another mathematical implementation.

The first direct-mutation export is retained as a failed ABI attempt at
`/workspaces/modelos/jobs/uefi-native-adam-mutation-gpu-r1/`. The wrapper's
stack/unbind creates five compiled programs, including stack/copy work,
before the exporter can publish a native ABI. No native parameter update
or completed mutation cohort is claimed. Shared AdamW value functions now
feed the packed reference adapter and direct Tensor mutations separately,
removing that temporary packing while keeping one mathematical definition.

The direct-mutation CUDA ABI now completes224 stages with six programs;
every written padded parameter/moment/denominator buffer matches the stock
expected update exactly (maximum absolute difference0). Source:
`/workspaces/modelos/jobs/uefi-native-adam-mutation-gpu-r2/training-reference/data/`.
The native linker binds those programs to persistent parameter/moment
objects and live all-layer Gradients. Pure mutations have no fabricated
result Tensor; a single reused denominator workspace serves the update
group. Native state readback will establish the actual transition.


The first native AdamW transition attempt stops during activation, before any
training launch, at a Gradient mapping (`-ENOSPC`, 1441792 bytes). Source:
`/workspaces/modelos/jobs/uefi-native-adam-transition-gpu-r1/` (build97).
The owner has512 mapping records although ObjectMemory has4096 object records;
adding all336 persistent parameter/moment mappings exhausts that separate
serving-sized metadata table. Mapping metadata now follows ObjectMemory's
capacity; physical backing, page tables, VA ownership and fenced retirement
remain independently admitted. Stock CUDA health passes after the failed job,
with vendor0x10de. This attempt establishes no native update or loss curve.


The retry in `/workspaces/modelos/jobs/uefi-native-adam-transition-gpu-r2/`
(build98) stops before ModelImage acquisition, with `-EINVAL`; CUDA health
again passes with vendor0x10de. The enlarged owner constructor has an actual
0x118000-byte stack frame in that build, exceeding the1MiB boot stack and
covering adjacent boot metadata. The owner is now initialized field by field
in its static storage, publishing readiness only after every field is valid.
The focused C-ABI/MMU test initializes it on a1MiB thread stack. Neither
failed transition attempt is counted as native optimizer execution.


The retained stock reference has eight losses (2.8953621387 to0.2412409782).
The same mutation exporter can now compile each of that recipe's optimizer
Steps, checking its bias correction against original `torch.optim.AdamW` on
the retained native Gradient example. Each completed Step keeps its own full
CUDA/reference buffers and journal. This prepares coefficients for continuous
native training; these example-input ABI exports are not an eight-step native
curve. The native transition retry remains the immediate measurement.


The native restored-state transition now completes in build99, source
`/workspaces/modelos/jobs/uefi-native-adam-transition-gpu-r3/`.
All336 persistent parameter/moment Tensors match the retained compiled CUDA
update byte for byte; comparison failures0. All28-layer native Gradients also
match compiled CUDA. The previously reported eager-gradient mismatch rate
12.2268% remains an observation (no nonfinite values). Forward loss from fenced
native logits is1.8928223160 against stock1.9229024649. The actual Step posts
1863 kernels/2181 Ops; no timing comparison with PyTorch is yet available.
The focused actual C-ABI/MMU test passes with owner initialization on a1MiB
stack (`/workspaces/uefi/unit-owner-init-r1/result.json`).

Operator quote187 cancels the eight-loss curve: the deliverable is one correct
forward/backward/optimizer Step and its time against PyTorch at the same model
and batch. The unexecuted recipe-wide optimizer export entry is removed.
Cold startup, parked capacity and Qwen3-8B serving now precede training timing.


The existing five cold ModelOS guests spend QEMU initialization nanoseconds
[10298405900, 11385400520, 12231213344, 11384461142, 13228623081], median11385400520.
The shared launcher now prefaults VFIO guest RAM on its admitted host worker
cores before VFIO pins it, instead of faulting pages serially during mapping.
This uses the same RAM budget and applies equally to baseline guests. QMP
socket, greeting, capability and thread-pinning spans are retained separately
in each cold row. A new five-guest cold measurement will establish its effect;
no startup improvement is inferred from the launcher change alone.


`/workspaces/modelos/jobs/uefi-cold-prefault-gpu-r1/` produces no cold sample:
input freezing fails before boot because the simplified configuration omitted
its artifact declarations. Build100 is retained for the corrected submission.
The unoptimized C-ABI test also overflows its1MiB test-thread stack; it now uses
the existing16MiB mock stack for debug constructors, while optimized tests keep
the actual1MiB production boundary. The completed build99 native transition and
optimized small-stack result remain unchanged; neither failure is a GPU fault.


The input freezer no longer demands a second declaration of every path already
named by the job. It snapshots consumed files/trees by default; optional
producer declarations still select immutable references. The filesystem test
mutates the original corpus, disk, kernel, replay and tokenizer afterwards and
verifies that each frozen input retains its original bytes. The cold retry's
explicit declarations remain valid; no completed cold case is repeated for
this harness cleanup. Debug C-ABI retry now passes at
`/workspaces/uefi/unit-owner-init-r1/debug-result-r2.json`.


Parallel-prefault cold job
`/workspaces/modelos/jobs/uefi-cold-prefault-gpu-r2/` completes all five guests,
with fully evicted disk pages and matching one-token outputs. QEMU-to-first
seconds are[28.0697,40.8968,47.2524,44.1226,25.2668], median40.8968;
QEMU initialization median21.6989s, guest-resume-to-first median17.9102s.
Greeting wait ranges5.9777�29.9441s, while capability negotiation takes
1.0811�1.7166s. These samples establish no improvement over the earlier
26.1741s median, and the prefault policy is removed. All five full raw rows
remain in the Q3 table. In these guests, text-owner startup takes5.3528�7.2823s;
GPU boot/restore takes5.6840�7.1828s. The spans have different boundaries and
are not summed with nested image-wait/copy spans.


The first overlapped-Image boot (build101,
`/workspaces/modelos/jobs/uefi-cold-overlap-gpu-r1/`) reaches GPU bring-up and
completes native affine/attention/WMMA/argmax/DMA fixtures, then times out before
HTTP readiness. There is no completed cold request. Vendor remains0x10de.
The boot-native Move holds the disk/coordinator port before source-program
activation starts polling its own Image. Boot preparation now joins the pending
default-Image fence before those next users borrow the shared port. The failed
attempt is retained separately from all completed five-sample cold rows.


Build102 cold overlap job
`/workspaces/modelos/jobs/uefi-cold-overlap-gpu-r2/` completes all five requests
with matching outputs and fully evicted disk pages. QEMU-to-first seconds:
[30.3806,24.7367,25.3492,22.7524,20.9302], median24.7367. Guest-resume-to-first
median14.3122s; QEMU initialization median9.7709s. Text-owner time is
2.4546�2.4714s; native acceptance3.0377�4.5004s. The native Image is now
1296539648 bytes; its restore takes1.8508�3.1383s. Shared-tree changes also
altered the Image and mapping granules, so these phase differences do not
isolate the early-read patch. All full raw samples remain in the Q3 table.


The first parked-cost scene boots serving successfully but completes no cost
sample: the prepared replay omitted its128/1 shape field and the compiled
client reports `Bad shape`. Receipt:
`/workspaces/modelos/jobs/uefi-parked-cost-gpu-r1/`. Scene-client errors now
retain the actual client log message with its path rather than only a generic
subprocess exception. No parked capacity is inferred from this failed input.


Parked-cost job `/workspaces/modelos/jobs/uefi-parked-cost-gpu-r2/` completes
five park/wake cycles and all five post-wake one-token Requests with matching
outputs. Each parked snapshot exceeds the final unloaded state by1845514240
Tensor RAM bytes and3000737344 Program RAM bytes (4846251584 total). VRAM
deltas are[-8192,0,0,0,0]; retained page-table metadata changes during the first
cycle, so a negative delta is not negative model storage. Park times are
[352.406,410.918,413.619,355.860,359.192]ms; wake-to-ready times
[592.262,394.014,565.755,345.863,380.307]ms, including control polling.
Exactly one parked Instance is observed; this establishes no maximum capacity.

Official Qwen3-8B BF16 input preparation completes at
`/workspaces/uefi/qwen3-8b-inputs/preparation.json`: five weight shards totaling
16381470720 tensor bytes, plus tokenizer/configuration inputs. Its configuration
has36 layers, hidden4096 and an untied output head. This is input preparation,
not an8B ModelOS serving result.


The CPU checkpoint tests pass for the retained0.6B object layout, exact streamed
source bytes, and cross-shard Q/K/V concatenation with an independent untied
head. This verifies input-object construction only, without a GPU or serving
result. Image layout now retains that independent head and reads rotary extent
from the model configuration instead of the0.6B vocabulary/width literals.


Qwen3-8B weight-object packing completes at
`/workspaces/uefi/qwen3-8b-weights-r1/weights.json`:291 objects and16381747200
payload bytes, streamed from the five official shards. The independent output
head is stored as its own Tensor. CPU tests cover cross-shard concatenation and
retained0.6B compatibility; this is not an8B GPU Program or serving result.

Native training timing job
`/workspaces/modelos/jobs/uefi-train-step-native-gpu-r1/` completes five fresh
VM transitions from the same retained state. Step nanoseconds are
[343970233,195358128,195782828,195504639,195908961], median195782828.
Each includes forward, loss, full backward and AdamW through the native compute
fence; binding, reservation, initialization and diagnostic readback are outside.
The graph also includes component-validation derivative Programs. All five
336-Tensor optimizer receipts and full-backbone receipts match retained
compiled CUDA; the previously observed eager-PyTorch differences remain.

The companion PyTorch job
`/workspaces/modelos/jobs/uefi-train-step-torch-gpu-r1/` produces no timing
samples: its guest command discarded the performance configuration and ran the
old eight-step reference recipe. It remains a failed timing attempt despite
exit0. The worker now receives the complete frozen configuration, including
the retained state and requested trial count. There is no timing ratio yet.

The complete-configuration worker regression test and retained-state freezer
test pass after c383cb6f. The Qwen3-8B input path still encounters serving
assumptions beyond checkpoint packing: the native owner uses28-layer/1024-wide
storage and the Image builder's fixed147457 KV slots would require more than
32GiB together with the8B weights. No8B serving sample has completed.
Image input construction now takes rotary dimensions/base from configuration
and keeps the producer's actual kernel entry instead of requiring the
1024-wide norm symbol. This changes input construction, not runtime execution.

The corrected stock PyTorch timing job
`/workspaces/modelos/jobs/uefi-train-step-torch-gpu-r2/` completes five trials
from the same retained state. Step nanoseconds are[14921604256, 45658191, 44226093, 44255609, 44061300], median44255609.
All five losses are1.9229024648666382 and no nonfinite loss is observed.
The first14921.604ms sample remains in the complete result. Each interval
contains original forward/cross-entropy/backward/AdamW through CUDA sync;
state restoration and zero_grad are outside. Native median195.783ms is
4.4239 times the stock median44.256ms in these jobs. Stock repeats within
one guest; native uses five fresh VMs and its graph has additional component
validation derivatives. This is no isolated GPU arithmetic comparison. Native
loss1.8928223160022013 and its eager-gradient differences remain reported.

The rotary geometry/input and retained0.6B layout tests pass after56fca0e9;
the initial rotary test's missing struct import was a test-code failure and
was fixed before this pass. Receipt logs for the actual owner C-ABI test are
`/workspaces/uefi/train-step-owner-test-r1.log` (pass). Timed training progress
now journals the completed timing samples alongside loss after every trial,
so a later failure preserves earlier measurements.

Qwen3-8B now has one catalog entry, `models/catalog/qwen3-8b.toml`, which
selects the initial admitted single-sequence8192-context workload. Geometry
comes from the actual checkpoint configuration. Its resulting block KV
footprint is1208107008 bytes (8193 physical cells across36 layers), beside
16381747200 packed weight bytes. These are input/admission sizes, not measured
serving throughput or maximum model capacity. The native owner now constructs
per-layer tables and scratch from Image geometry; large weight uploads and
relocations split actual copy-engine lengths without dropping bytes.
Serving remains unmeasured pending the matching Rust Forward geometry ABI,
shape-correct Programs and model-name routing in the shared HTTP/text owner.

The retained0.6B Image/layout host test passes after the catalog and geometry
changes. The C Forward contract now carries a layer-count-sized table pointer
and explicit dimensions; its exported calls use the Image interface names,
so an older Rust object cannot silently interpret the new memory layout as
its former fixed28-layer array. Rust implementation/link integration remains
pending; no native GPU or HTTP success is inferred from the host descriptor
test. Demand receipt: `/workspaces/uefi/8b-image-demand-r1.json`.

The first geometry-aware owner host test fails in its prefix-copy mock:
the test still used sizeof-array on the new layer pointer, constructed zero
KV storage, then attempted28 layer copies. Receipt:
`/workspaces/uefi/8b-owner-host-r1.log`. The mock now sizes and initializes
every Image-declared layer. This is a host-test migration failure; no8B GPU
request ran and no serving result is inferred.

The second owner host retry reaches the stream-capacity test, which still
asserted the old512-frame/64KiB serving constants. Its checks now use the
Image-sized capacity and continue exercising complete-stream admission and
overflow before publication. The failed receipt remains
`/workspaces/uefi/8b-owner-host-r2.log`.

After229570e6 removed the three Flash probe calls from boot, their unused
Program/control/graph probe implementations and private test helpers are
deleted from platform/image.c. Flash's real activation/retirement ports stay.
No startup speedup is measured by this deletion; a five-guest measurement of
the rebuilt path is pending the matching native Forward implementation.

The geometry-aware owner host test now passes for both captured-KV and native
configurations after adapting the mocks' capacity constants, copy aliases,
layer-table retirement and native pool selection. Both affected tests pass
in5.314s; receipt `/workspaces/uefi/8b-owner-host-r6.log`. These host mocks
qualify ownership/admission only, without GPU arithmetic.

The default Instance registry now uses the catalog's generated Image key,
instead of always registering key1. The C catalog name/key ports expose the
same selection to the shared HTTP owner. Matching Rust GPU geometry/Program
and HTTP/text model routing remain necessary before an8B serving result.

The catalog-aware Rust/C registry host test passes with the existing key1
fixture (4.626s; `/workspaces/uefi/8b-registry-host-r1.log`). Its fixture is
now switched to nondefault key3 to exercise actual catalog selection instead
of only retaining the old default. This remains host registry behaviour,
not8B arithmetic or HTTP serving.

The nondefault key3 Rust/C registry host test also passes in4.678s:
`/workspaces/uefi/8b-registry-host-r2.log`; no GPU arithmetic is exercised.

Retained cold-overlap-r2 text_owner nanoseconds are
[2454631095,2471375251,2455677000,2455099640,2461431768]; nested tokenizer
initialization is[333126082,336136963,331441961,333067022,334890253].
Thus the observed~2.12s remainder is outside tokenizer initialization; these
old samples do not isolate its cause. Weight activation previously copied
the Image into a second RAM Tensor and promoted it on the first request,
although every serving Step keeps weights on GPU. Activation now uploads
straight to the admitted GPU Tensor. Programs, weight upload and buffer
binding retain separate activation spans. Its five-guest cold effect is
unmeasured until the matching geometry-aware Rust implementation links.

Baseline roots and declared model/runtime directories now use the same
local_timing_copy NVMe mirror as ModelOS timed disks. Guest paths are retained,
including CRIU's external workspace namespace; a separate writable job share
carries control and results. The existing9p protocol/cache flags are retained.
Kernel/initrd and cold-file accounting now name the actual local files after
copying; cold eviction runs before QEMU starts. The focused host test passes
for nested-file refresh, stale-file removal, execution mode and hard-link reuse
of a prior flat disk cache. The first local-NVMe baseline observations are recorded below.

Prepared input trees total about38.29GB before Python/CUDA/JIT-cache inputs;
`/workspaces/uefi/nvme-baseline-size-r1.json` retains each tree's allocated
size. The three new jobs request five observations each: fresh SGLang cold,
CRIU cold and vLLM level1 wake, with the prior server flags unchanged.
Pipeline: `/workspaces/uefi/nvme-baselines-r1.log`.

Local-NVMe vLLM sleep-level1 wake completed all five128/1 requests, with
zero ID/text mismatches. Wake-only times (ms) are63.388,43.565,44.496,
43.128,48.437 (median44.496). Flash-stop plus target wake and first-token
HTTP times (s) are1.730,1.796,1.478,1.516,1.745 (median1.730).
These are separate boundaries; neither is a cold-guest result. Sources:
`/workspaces/modelos/jobs/uefi-vllm-level1-nvme-gpu-r1/done.json` and its
`local-read-inputs.json` retain all paths, five samples and idle observations.

Fresh SGLang NVMe cold completed two guests at85.722821484 and73.176307841s
from QEMU start,54.003201324 and53.586839702s from resume. Each observed
360,431 files with zero pages resident after eviction. The third guest was
terminated when the process tree exceeded its34GiB admitted budget; this is
an incomplete attempt, not a five-guest result. Its full per-file records stay
in `/workspaces/modelos/jobs/uefi-cold-sglang-nvme-gpu-r1/cold-start.json`.
CRIU's first NVMe guest powered off before restore because the local workspace
lacked its checkpoint disk mount directory. No CRIU timing was obtained.
Cold file observations now stream to a per-sample JSONL receipt, preserving
every row without accumulating them in RAM through later guests. Disk mount
points are created in the local export before boot. Both failures are retained
in Q3; only the affected cold jobs will be retried.

The corrected SGLang NVMe cold job completed five fresh guests. QEMU-to-first
HTTP token times (s):69.280691577,65.693868106,64.045913197,68.143069749,
64.889399731; median65.693868106. Resume-to-first times (s):54.282977319,
54.586533237,53.138912600,56.249190014,54.128423191;
median54.282977319. All five outputs are `0`, with zero ID/text mismatches.
Each guest observed360,411 files and zero resident pages after eviction;
all per-file records remain in each `cold-files.jsonl`. The process-tree peak
was36,096,106,496B under its36,507,222,016B budget. Source:
`/workspaces/modelos/jobs/uefi-cold-sglang-nvme-gpu-r2/cold-start.json`.
No extension of that five-guest case is planned.

CRIU retry r2 mounted its disks, then lacked the declared stdio input in the
partial local namespace. It produced no timing observation. Local preparation
now includes all declared auxiliary artifacts along with configured read roots,
and avoids copying a nested input a second time. The failed receipt remains at
`/workspaces/modelos/jobs/uefi-cold-criu-nvme-gpu-r2/done.json`.

CRIU NVMe cold retry r3 completed five fresh guests. QEMU-to-first HTTP token
(s):24.614368420,27.353190680,30.408454981,25.007483124,20.998541725;
median25.007483124. Resume-to-first (s):13.301704695,13.417223314,
12.613437852,14.225166289,12.607222930; median13.301704695.
All five outputs are `0`, with zero ID/text mismatches. Each guest observed
360,416 local files with zero resident pages after eviction. The complete
observations and per-file JSONL paths remain at
`/workspaces/modelos/jobs/uefi-cold-criu-nvme-gpu-r3/cold-start.json`.
This completes the requested NVMe baseline rerun; completed SGLang/vLLM/CRIU
cases will not be extended.

The pure-native NVMe boot change built successfully (build104) and reached
HTTP readiness, but its first request failed at Step post with-28. No cold
first-token number is reported. Retained boot spans (s) include native Image
restore0.1962, programs1.9672, weight upload0.4680, buffer setup0.6683 and
tokenizer0.3378. These spans are nested and must not be added to containing
startup spans. The failed request receipt is
`/workspaces/modelos/jobs/uefi-cold-native-nvme-gpu-r3/done.json`.
Existing failure paths now identify placement versus forward composition and
report the failed Op and its actual stream capacity, to locate the failure
without adding an acceptance gate.

Native cold retry r4 locates the failure at placement: its first128-token
single Request tried to demote the entire16,913,530,880B private KV pool to
RAM and received-28, while total free RAM was30,265,037,788B. Total free
bytes do not establish that the requested allocation/mapping can fit.
No forward had launched, and no first-token timing was obtained. Source:
`/workspaces/modelos/jobs/uefi-cold-native-nvme-gpu-r4/cold-0/guest/eval-boot.log`.
The row-count/batch thresholds no longer demote an active Instance's KV.
Requests retain the GPU KV already reserved by admission; explicit drained
park/wake Steps still move it. The next affected five-guest cold case measures
this change; no speedup is claimed from the failed attempts.

The active-KV fix completed five native NVMe cold guests, all with output `0`
and zero ID/text mismatches. QEMU-to-first HTTP token times (s):19.697978967,
20.214361286,15.784069425,16.422828287,17.494673287;
median17.494673287. Resume-to-first (s):7.385941646,7.397955300,
7.397299003,7.378547622,7.402876422; median7.397299003.
QEMU preboot initialization median is10.091796865s; its capabilities wait
contains most of that time, without an internal QEMU cause established here.
The guest's containing text_owner span is about3.44s, including Program
initialization about1.964s, weights0.468s, buffers0.668s and tokenizer0.337s.
These spans are nested. Source:
`/workspaces/modelos/jobs/uefi-cold-native-nvme-gpu-r5/cold-start.json`.
All five timing disks reported zero pages resident after eviction. This case
also changes boot/transport relative to historical24.737s: no isolated
speedup attribution is made to the KV fix or weight upload alone.

Program setup cleared the largest staging allocation for every ELF, although
the ELF loader already clears its complete image extent. Retained loaded
Program extents total120,537,088B; the repeated maximum-size clears account
for about1,027,604,480B before the loader's own clears. This is static byte
accounting, not elapsed time. Program setup now clears only allocator padding
outside the ELF image, and uses that Program's owned extent as loader capacity.
The loader continues to initialize all live image bytes; no published padding
is left uninitialized. The next five-guest case measures the affected phase.

The Program-clear candidate has no measured performance result yet: owner and
ELF relocation tests passed, but r6's build encountered concurrent Flash
interface changes (`fallthrough` macro expansion and missing generated
`strata_graph_templates`) before any GPU job was submitted. The failed build
log remains `/workspaces/uefi/cold-native-build-r6.log`; Q3 retains the attempt.
The common launcher's existing QEMU initialization record now also samples
process CPU time, RSS, minor/major faults and block I/O before and after its
capabilities wait. Counter failures are reported as observations, never guest
readiness conditions. No host/VFIO or baseline server flags are changed.

Retry r7 stopped before GPU submission because the lane's retained build
inputs still named the old Graph package after11dca497 introduced the
canonical Program family. The failed log remains
`/workspaces/uefi/cold-native-build-r7.log`; no timing was obtained.
Cold and8B build inputs now take the shared Flash source, Program, data and
Graph paths from the same canonical `serve/image/inputs.json`, retaining
their native model/catalog/bootstrap selection. The prepared cold input is
`/workspaces/uefi/cold-native-inputs-r4.json`; its producer/path receipt is
`/workspaces/uefi/cold-input-sync-r1.json`. The pending five-guest case still
measures the Program-clear change and records QEMU startup counters.

Program-clear retry r8 completed five native NVMe guests, all outputs `0` and
zero ID/text mismatches. QEMU-to-first (s):22.357594771,16.780342653,
16.414384684,17.172888001,17.040118990; median17.040118990.
Resume-to-first (s):7.361331259,7.379153429,7.325324186,7.343440901,
7.416622730; median7.361331259. All timing disks had zero pages resident
after eviction. Program-span median is1.921872588s versus1.964074042s
in r5, an observed42.201454ms reduction; shared Flash inputs/runtime commits
also changed between cases, so total-time differences are not isolated effects.
Source: `/workspaces/modelos/jobs/uefi-cold-native-nvme-gpu-r8/cold-start.json`.

QEMU initialization median remains9.623496260s. During its capabilities wait,
system CPU increased by14.42,8.83,8.51,9.22,9.04s; process RSS rose from
about32-41MB to34.414GB, with no increase in block reads or major faults.
This locates the dominant observed cost in CPU-side memory population/pinning,
not image reads. The exact kernel subroutine is not established. Host policy
is THP `madvise`, shared-memory THP `never`, KSM enabled. The next candidate
uses QEMU's supported shared memfd RAM backend, with lazy allocation and no
host policy change, through the same common launcher for all engines. No
parallel-prefault policy or fallback is added. Its affected five-guest case
reuses the passing Image and records the same startup counters. Existing
baseline totals describe the prior memory backend until a retained candidate
is validated and matched baseline cold cases are measured.

The shared-memfd case completed five native cold requests with the same r8
Image, all outputs `0`, zero ID/text mismatches and all timing files fully
evicted. QEMU-to-first (s):15.688755944,15.715548380,15.735325280,
15.691322652,15.781076365; median15.715548380. Resume-to-first (s):
8.110198631,8.147339386,8.160606143,8.116036997,8.179179736;
median8.147339386. QEMU initialization median7.575285655s versus9.623496260s
in r8; total median improved1.324570610s, while resume-to-first regressed
0.786008127s (10.68%). This tradeoff is retained explicitly, not described as
an across-the-board gain. Source:
`/workspaces/modelos/jobs/uefi-cold-native-memfd-gpu-r9/cold-start.json`.
The startup system CPU spans are about7.0s with about8.39 million minor
faults and no additional block reads; shared memfd uses small pages under the
host's existing shared-memory THP policy. This is consistent with cheaper
initial population but does not independently prove the source of the guest
regression. Both old and new cases remain complete. SGLang/CRIU cold totals
will be measured once with the same retained common backend before a matched
end-to-end comparison; vLLM's wake boundary excludes guest boot.

Matched lazy-memfd NVMe cold baselines completed five requests each, all
outputs `0`, zero ID/text mismatches and zero pages resident after eviction.
SGLang QEMU-to-first (s):65.843639593,64.743284989,65.787312354,
65.209737152,65.609531765; median65.609531765. Resume-to-first (s):
57.857777906,57.065075447,58.190822110,57.619191499,58.010207433;
median57.857777906. CRIU QEMU-to-first (s):26.633192176,26.664912014,
27.199628927,26.872258888,26.745810940; median26.745810940.
Resume-to-first (s):19.049500839,19.069046885,19.237003743,19.041595172,
18.968379685; median19.049500839. Full rows and local-path manifests remain
in `/workspaces/modelos/jobs/uefi-cold-{sglang,criu}-memfd-gpu-r1/`.
CRIU's total regressed from the prior anonymous-RAM25.007483124s; SGLang's
total is close to65.693868106s, while both resume intervals grew. The earlier
complete cases remain visible rather than being replaced by the common
backend's less favorable baseline numbers.

The next common-launcher change populates the shared memfd on the existing
four host worker CPUs before VFIO registration, under the full guest memory
reservation. Lazy memfd's approximately8.39million startup minor faults and
about7s kernel CPU motivate this change. The older anonymous-THP parallel
prefault failure remains a separate retained result; this is a different
backing with measured small-page faults. No thread-count/configuration sweep
or host memory-policy change is run. One five-guest native cold case reuses
the same Image before any further baseline timing is scheduled.

Parallel memfd population completed five native NVMe cold guests, all outputs
`0`, zero ID/text mismatches and zero pages resident after file eviction.
QEMU-to-first HTTP token (s):11.693505292,12.063281280,12.249214233,
12.023973512,12.209256453; median12.063281280. Resume-to-first (s):
8.396307827,8.067295239,8.251573033,8.058859575,8.152967433;
median8.152967433. QEMU initialization median3.995986041s, versus7.575285655s
with lazy memfd; total median improved3.652267100s. This uses the same
build107 Image as r9 and changes only host-side guest RAM preparation.
Source: `/workspaces/modelos/jobs/uefi-cold-native-memfd-gpu-r10/cold-start.json`.
The minor faults have moved before the QMP greeting onto the existing host
workers; registration's capabilities wait is about1.14-1.29s. Summed system
CPU remains about9s, so this is elapsed-time overlap, not eliminated memory
work. No host policy or CPU affinity budget changed. Guest-resume cost remains
worse than anonymous RAM, and no steady-state SLO/throughput gain is inferred.
SGLang and CRIU will each get one matched five-guest cold case with this same
common backend before the final end-to-end table is compared.

The final common preallocated-memfd NVMe cold baselines completed five guests
each, all outputs `0`, zero ID/text mismatches and zero pages resident after
eviction. SGLang QEMU-to-first (s):61.100250337,60.972058968,60.393101702,
61.012660005,62.351842185; median61.012660005. Resume-to-first (s):
57.159290062,57.536076831,56.984559736,57.588490759,58.385555508;
median57.536076831. CRIU QEMU-to-first (s):22.362867511,22.361432815,
22.388912138,22.350527834,23.263636646; median22.362867511.
Resume-to-first (s):19.033988305,19.044005327,19.039319195,19.028176053,
19.184730899; median19.039319195. Full rows and actual NVMe input manifests:
`/workspaces/modelos/jobs/uefi-cold-sglang-memfd-prealloc-gpu-r1/` and
`/workspaces/modelos/jobs/uefi-cold-criu-memfd-prealloc-gpu-r1/`.

The measured common configuration is local NVMe timed reads, preallocated
shared-memfd RAM on the same four host worker CPUs, and the existing direct
128/1 HTTP/SSE client. Each row below retains all five raw observations in Q3.

| System | QEMU start to first token median (s) | Resume to first token median (s) | QEMU initialization median (s) |
|---|---:|---:|---:|
| ModelOS native, build107 |12.063281280|8.152967433|3.995986041|
| SGLang fresh process |61.012660005|57.536076831|3.435982137|
| CRIU public CUDA restore |22.362867511|19.039319195|3.328879206|

The table closes this matched cold-start measurement. Prior anonymous and
lazy-memfd cases stay complete. Smaller-page backing's guest-resume regression
remains disclosed; the improvement is in initialization overlap. This result
establishes neither a serving tail SLO nor throughput, and vLLM sleep-level1
wake remains the separate44.495685ms median boundary.

After the matched cold table, the native HTTP text selector now consumes the
Image catalog's native name through one C/Wasm interface. Its return value
selects the default tokenizer binding rather than assuming catalog key1;
the HTTP owner already maps that binding to the actual default Instance.
C declaration, bridge, Wasm export and platform caller change together.
The production text lifetime component test now exercises0.6B,8B and a catalog
name independent of either model, including the existing Flash binding.
This prepares8B request routing; it is not an8B GPU arithmetic or full-HTTP
serving result. Matching geometry-aware attention/helper Programs are still
needed before the two requested8B HTTP measurements.

The catalog-name text change completed its affected build and CPU validation
in `/workspaces/uefi/native-catalog-routing-r1.log` (exit0). The production
C/AOT-Wasm component passed catalog-name selection, terminal ownership,
independent tokenizer retirement and both 128-owner text/input-ID batches.
Its real vocabularies were Qwen3-0.6B and Flash-Next; 8B was a selector name,
not an inference result. The receipt is
`/workspaces/uefi/native-catalog-text-r1.json`.
The CPU protocol fixture in
`/workspaces/modelos/jobs/uefi-native-catalog-cpu-r1/done.json` passed:
eight sequential128/128 requests and280 load-generator requests completed,
with35,840 output tokens in the load-generator run and zero observed ID/text
mismatches. Management/TCP checks also completed. This validates the text ABI
and CPU HTTP/SSE path, not native GPU serving performance or 8B arithmetic.

The same existing production component then completed once with the actual
Qwen3-8B tokenizer at
`/workspaces/uefi/qwen3-8b-inputs/tokenizer.json` and the real Flash vocabulary.
All five multilingual/reference text cases matched the original tokenizer;
both128-owner text/input-ID batches and independent model/decoder lifetimes
passed. Peak host RSS was1,294,897,152bytes. Receipt:
`/workspaces/uefi/native-8b-text-r1.json`; log:
`/workspaces/uefi/native-8b-text-r1.log` (exit0).
This is host component validation using the previously built production
C/AOT-Wasm library; the generality table remains without an8B serving row.
No GPU forward, network8B request, or8B latency was measured.

The remaining8B integration dependency is the native GPU provider's fixed
new-KV stride/offsets and helper Programs, plus the HTTP model listing/stat
name. The Image catalog, owner geometry, real weights, tokenizer selection
and requested128/128 and2048/128 input texts are prepared. Parked capacity
also lacks a public per-Instance create/list/park control path: the current
HTTP controls address the default native and Flash Instances. One-instance
parking bytes cannot establish the number of simultaneously parked models.

8B integration now passes Image geometry through the embedding/logits,
helper, extend/decode-attention and split-metadata factories. The C header,
Rust layouts, C fallback caller and Python component caller change together.
This removes the packed-QKV offsets and query/KV strides from the forward
composer. Existing 0.6B fixtures retain their explicit fixture geometry.
The affected portable ABI tests and compilation follow this push; actual
8B helper/attention compiler images and two full HTTP requests remain pending.

The affected portable GPU-native tests now pass in
`/workspaces/uefi/8b-geometry-host-r2.log`, including source-record argument
comparisons, C/Rust layout checks and full forward composition.
The next offline compiler builds model-shaped norm/QKV Programs and wraps the
installed upstream SGLang attention math in the provider's existing argument
order. Library linears remain shared. Compiler output stays outside source;
compilation and actual8B HTTP execution follow the push, without a GPU context
during preparation.

The first8B offline compile stopped before producing a Program pack because
Triton requires wrapper globals to be constexpr objects. The compiler now
declares the Image dimensions that way and uses the upstream CUDA batch
ordering. This preparation failure launched no GPU request and produced no
serving number. Native launch storage also reserves the greater of an Op's
resource request and its immutable Program compiler requirement.

The8B Program pack compiled successfully without CUDA execution:
`/workspaces/uefi/qwen3-8b-programs-r1/compiler.json`.
Decode-stage1 requires13,312 shared bytes and extend requires65,536;
the Image retains those compiler requirements. Library program payload is
83,467,520bytes. Actual8B serving is still pending.
The build RAM estimate had continued charging a second full RAM weight copy
after direct initial VRAM upload removed that copy. It now covers the highest
fixed input/arena address plus the existing working allowance. Parking must
still allocate from the real RAM pool; this grants it no extra capacity.

The real-Program ABI test caught an offline adapter error before a GPU
submission: the extend wrapper had208 parameter bytes while the native ABI
requires192. Triton appends its two compiler pointers automatically; explicit
wrapper copies duplicated them. Removing those arguments restores the same
192/168/88-byte extend/decode ABI. Failed preparation log:
`/workspaces/uefi/8b-image-build-r1.log`; no8B serving result was produced.

The new upstream extend Program reports1,664 local bytes per thread rather
than the old32. A retained fixed-local-size assertion stopped preparation;
the owner also still allocated only64MiB. Both now use the actual admitted
Program requirement through one C/Rust sizing function. The architecture's
512-slot upper bound stays; no local-memory capacity is borrowed or guessed.
The second failed preparation remains in
`/workspaces/uefi/8b-image-build-r2.log`, before any GPU submission.

The first full8B build failed at kernel link, before any GPU job:
`mos_native_local_requirements` was absent from the runtime's exported-root
list. The C/Rust implementation and actual-Program ABI checks were already
present; the runtime export list now retains the same function. Failed build:
`/workspaces/uefi/8b-build-r3.log`; wrapper
`/workspaces/uefi/8b-http-r1.exit` is1 and no HTTP request ran.
The next build reuses the prepared8B disk rather than copying the Image again.

Build110 completed with the actual8B catalog/Image and45,056MiB guest RAM.
The next job was stopped during QEMU RAM population, before firmware output:
its outer RSS supervisor still budgeted only32,768+2,048MiB, even though the
canonical guest admission used the declared larger RAM. Peak tree RSS was
37,544,701,952bytes against36,507,222,016bytes. This was a budget mismatch,
not a container OOM or an8B inference failure. No requests ran.
Receipt: `/workspaces/modelos/jobs/uefi-qwen3-8b-http-gpu-r2/done.json`.
The supervisor now uses the ModelOS build's declared guest memory plus the
same QEMU/loader allowance; the actual guest reservation remains enforced.
The retry reuses build110 and runs only the two requested HTTP cases.

The44GiB8B guest now boots through OVMF/NVMe within its matching memory
budget. It stopped before loading the8B model: the unconditional old native
component probe passed affine and timed out on its standalone RAM-backed
attention-stage2 kernel (status-110). No8B HTTP request ran. The failed probe
is retained in
`/workspaces/modelos/jobs/uefi-qwen3-8b-http-gpu-r3/guest/eval-boot.log`;
vendor-after remained0x10de. This does not establish an8B arithmetic failure.

The serving boot no longer executes or compiles that independent test fixture.
This follows the engineering rule against test behavior in the runtime;
the two model GPU providers and production Program loading remain. The build
receipt marks those boot fixtures absent. Actual8B HTTP execution is still
required, and the old component timeout remains an unresolved diagnostic
observation rather than being relabeled as passed.

The serving-only build exposed a production dependency left inside the test
fixture: `mos_native_training_receipt`. It now has its sole implementation in
the platform service, preserving the training export ABI without compiling or
running the unrelated GPU boot probes. The failed build is
`/workspaces/uefi/8b-build-r5.log`; no GPU job or8B HTTP request ran.

Under the coordinator's disk instruction, the unused original8B checkpoint
shards and intermediate packed weight payload were retired after checking
that no process held them open. The current prepared Model Image, boot disk,
tokenizer and small provenance/configuration files remain. Retirement receipt:
`/workspaces/uefi/8b-duplicate-retirement-r1.json`. Future Program updates must
reuse the current model payload rather than retaining further weight copies.
