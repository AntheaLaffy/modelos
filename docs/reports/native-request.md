# First native GPU request

`native-model-r10` passed on the canonical `c7f24a28` runtime and Linux
`bd18eebba`. The real guest loaded the selected Qwen3-0.6B Image, bound one
original Instance, admitted the request over HTTP, and completed 128 native
Step fences and canonical readback/Commit publications.

The unchanged case is `sharegpt-4-128-fcbcdcbf395c`, from
`bench/corpora/qwen3-0.6b-smoke-reference.json`: 128 input tokens and 128 output
tokens. All output IDs and final text match that retained reference exactly.
The reference itself contains 128 copies of token 15 and 128 zero characters;
this is one functional exact-match case, not corpus-wide correctness. Its
recorded provenance is vLLM job `core-qwen06b-dev-b128-vllm-r1`, checked
against the original input IDs on 11-14. No reference was regenerated.

Raw evidence remains in `/workspaces/modelos/jobs/native-model-r10/`:
`native-request-inputs.json`, `native-request-body.json`, `native-request.sse`,
`native-request.json`, `done.json`, `kernel-symbols.txt`, serial and memory
logs. The original lane summary and raw scope records remain retained.
No benchmark, paper, story or design setting changed.

The memory supervisor used a 45097156608-byte RSS watchdog, with observed
process-tree peak 34472009728 bytes. `kernel_memory_limit` was false because
cgroup setup returned EBUSY; this is not a memory.max receipt.

The previous 42 owner CPU cases and one automatic Instance case used emulated
device arithmetic/fences. This guest supplies their first real model-request
result. This receipt gives no throughput, latency, 8B, Flash, prefix reuse,
GPU fault/replay, access-counter or BAR peer-to-peer qualification.

The distinct second case, `sharegpt-5-128-89e199092990`, has 48 distinct
reference tokens. `native-model-varied-r2` completed its original 128/128
request on `d696f32b`, with 128 GPU Step fences and publications, but failed
strict comparison: prefix 81, first mismatch at output 82 (reference 323,
observed 892), and 47 positional mismatches in total. Final text differed too.
That attempt did not meet the second-case milestone. Raw input, SSE, comparison,
symbols, serial and memory records remain under that job directory.

The automatic Rust path had substituted a compute-unit budget of one and a
down-projection split limit of one for the original path's live GPU geometry
and bounded eight-way reduction recipe. These alter original kernel selection
and reduction ordering. The correction obtains geometry from the matching
already-posted static-GR control's actual successful GSP reply, retains it
through the original channel handoffs, and restores the original reduction
bound with charged scratch. CPU transcript/command checks passed before physical confirmation. Neither
the reference nor the original request/benchmark parameters changed.

`native-model-varied-r4` now passes that same second case on the sole
`527a9966` artifact: all 128 output IDs and final text equal the unchanged
reference, including its 48 distinct tokens. The real guest reports 170
compute units from the acknowledged GSP geometry, and completes 128 original
Step fences and readback/Commit publications. Together with the first retained
case, this meets the two-case 0.6B functional milestone. It qualifies the
coherent restored batch; the separate numerical effect of each change was
not isolated. The intervening `varied-r3` stopped in bootstrap before any
model POST and supplied no numerical result.

The successful second-case raw evidence is
`/workspaces/modelos/jobs/native-model-varied-r4/`; its actual build receipt
records `527a9966`, which replaced the earlier artifact before this reader
acquired both leases. No retired Image was restored. The retained reference
is `eval/bench/corpora/qwen3-0.6b-smoke-reference.json`, case
`sharegpt-5-128-89e199092990`; all 128 IDs and final text match as recorded above.
The RSS supervisor recorded a 36507222016-byte main budget, an 8589934592-byte
host budget and main process-tree peak 34472587264 bytes;
`kernel_memory_limit` remained false. This is not a memory.max or performance
receipt, and it gives no 8B, Flash, fault/replay, access-counter or peer-I/O
qualification. These results add one real guest start, control HTTP200,
whole-job pass and exact model request to this lane, counted separately.


The shared transformer Op composer is qualified by
`one-qwen-forward-pair-r1-case4` and `one-qwen-forward-pair-r1-case5`, both on
the sole `ed84c8ef` artifact. Each original 128/128 case matches all token IDs
and the complete text, with zero mismatches; the second reference still has
48 distinct tokens. The compiler uses the original kernel factories, matrix
selection rules and reduction ordering. The same batch also includes the
physical disk/GPU module relocation and direct Rust panic-writer call.
These are changed-source functional checks, without isolated attribution to
individual edits. Raw inputs, SSE, comparison, serial, symbols and memory
receipts remain in those two job directories. This adds two guest starts,
two control HTTP200s, two whole-job passes and two exact request executions;
it does not add distinct cases, an 8B result, Flash, parking or performance.


The first Rust 8B attempt, `native-model-8b-r2` on `83bfeb0d`, reached the
original bootstrap, bound the 0.6B Instance through the OS runtime trait, and
completed the 8B weight upload, all 22 original modules, private KV and input
initialization. The 8B Acceptance prepare phase then returned `Capacity` and
retained its owners. No 8B Ready or model POST occurred, and no token comparison
was made. The upper error did not identify which allocator refused admission.
Raw evidence remains in that job, with a separate lane summary.

The existing paged scratch recipe retained each block's temporary tensors for
the whole model: 11,995,620,352 bytes at the unchanged Image envelope. The
corrected serial lifetime retains one temporary region plus two separate
normalized/residual versions, requesting 380,019,712 bytes; all 4,831,838,208
KV bytes remain distinct per layer. The actual-Image CPU fixture checks the
original entry arguments, source/destination version separation, and admission
in an emulated bounded pool beside the prior Image weights. It is neither an
observation of actual guest free VRAM nor a device fence or arithmetic result.
The kernel recipes, dimensions, batch/context envelope, reference and sampling
are unchanged. The subsequent actual request is recorded below.


`native-model-8b-r3` reaches Ready on the sole `34f1076a` artifact and
completes one original 8B request, with 128 prepared and fenced rounds and
canonical Commit/readback. Instance 2, Image 3 uses the unchanged full KV and
380,019,712-byte workspace. The POST completes with HTTP 200, but the strict
ID and text comparison fails: 54/128 positional matches, prefix 53, first
mismatch at zero-based 53 (reference 56116, observed 98674). This is a completed
nonexact inference, not a whole-job pass or parity. The artifact also includes
the shared device-timestamp work; this run does not isolate individual changes.

The retained `dev-8b-split-r3` control, with the same original chunking,
compares vLLM against its own original reference at prefix 46 / agreement 47
for case 4 and prefix 117 / agreement 117 for case 5. The new case-4 split
matches the old native/reference split at 53. The control's gap at 53 was
conditioned on a history already diverged at 46, so it cannot diagnose that
original split. Case 5's earlier split at 11 has a correctly conditioned
top-two gap of 0.0. Per the recorded interpretation, case 4 remains within
that spread; strict comparison remains failed. No new case-5 Rust 8B result
is claimed here, and neither the reference nor sampling is changed.

Raw evidence remains under `/workspaces/modelos/jobs/native-model-8b-r3/`.
The reference is `eval/bench/corpora/qwen3-8b-smoke-reference.json`, case 4;
source `34f1076a` and the original request/comparison remain in that job.
The main RSS watchdog budget is 36,507,222,016 bytes, the host budget
8,589,934,592 bytes and the main tree peak 34,478,419,968 bytes;
`kernel_memory_limit` is false. This is not a memory.max or performance result.
This run adds one guest start and one control HTTP 200, but no whole-job pass
or exact inference. The lane totals are 29 starts, 25 control HTTP 200s,
12 whole-job passes and four exact 0.6B executions over two distinct cases,
plus this one completed nonexact 8B inference.


`model-crate-8b-case5-r1`, on `40b99608`, completes the second original 8B
128/128 case through the new OS factory/context interface and standalone model
crate. Both Native Images bind to their original Instances. The 8B POST ends
with HTTP 200 and 128 output tokens: agreement 20/128, prefix 11,
first divergence at zero-based 11 (reference 66051, observed 74300).
The original same-chunk vLLM self-control for this case has agreement 117 and
prefix 117; the correctly conditioned original split at 11 has a top-two gap
of 0.0. This is a numerical record, without a parity or performance claim.

The old runner returned 1 solely because comparison was still a gate. Quote
157, now recorded in AGENTS.md and the 03 UTC audit direction, removes that
gate: completion determines functional success and mismatches are reported
beside it. Neither original raw result is rewritten and no healthy request is
repeated. Across this lane there are now 30 guest starts, 26 control HTTP 200s,
12 whole-job passes in the historical runner fields, and 14 whole-job passes
under the completion criterion (including both completed 8B requests). Inference
counts are four exact 0.6B executions over two cases and two completed nonexact
8B executions. No new 0.6B inference or broader shape is claimed.

Raw evidence stays in `/workspaces/modelos/jobs/model-crate-8b-case5-r1/`.
The memory watchdog records a 36,507,222,016-byte main budget, 8,589,934,592-byte
host budget and 34,479,452,160-byte main tree peak, with
`kernel_memory_limit: false`. There is no profile or new timing result.
The factory and context implementations are in the actual artifact; retired
embedded model and runtime-enum namespaces are absent.


The 8B tie question has two separate boundaries. The current paged tail casts
the original BF16 head logits to float and calls the original PyTorch
`ArgMaxOps<float>` reduction (`module-203-32.cubin`), with a zero index base.
The retained upstream `SharedReduceOps.h`, lines 437–446, defines equality as
`idx_a < idx_b`; this is the same lower-token-id rule as vLLM's greedy argmax.
There is no authored sampler or alternative tie rule to replace. The completed
`model-crate-8b-case5-r1` retained output IDs but not its step-11 logits, so its
actual top-two values and gap are unobserved. The reference gap of 0.0 does
not establish that our head produced a tie. A focused observation of that
existing operand is still needed; it does not block lifecycle work and no
sampling or reference setting is changed on that inference.

`native-image-cycle-r1` built and ran actual `bd86e1e7`, including the recorded
working graph-factory interface hunk. Its first original varied 0.6B request
completed with HTTP200 and 128/128 matching IDs and text. The following park
command returned `State` before an Image retirement began; there was no second
request or physical park qualification. The production drain omitted the
separate terminal Request release after the owner acknowledged its token
publication. The CPU model fixture had manually performed both calls. The
forward fix connects release to the actual server drain after successful
transport flush; a failed flush or release retains the same handle, without
repeating the frame. Both model adapter CPU cases now use that real serving
seam rather than the fixture's extra direct acknowledgement. Cancellation
already releases in the owner's cancellation acknowledgement and is not
released twice.

Raw records remain in `/workspaces/modelos/jobs/native-image-cycle-r1/`,
including the exact first stream under `before-park/` and the refused command.
This adds one guest start, one control HTTP200 and one exact 0.6B execution,
with no whole-job pass. Totals are 31 starts, 27 control HTTP200s, 14 completion
whole-job passes (12 in the historical runner fields), five exact 0.6B
executions over two cases, and two completed nonexact 8B requests. The main RSS
watchdog budget was 36,507,222,016 bytes, host budget 8,589,934,592 bytes and main
tree peak 34,477,002,752 bytes; `kernel_memory_limit` was false. There is no
memory.max or performance claim.

The coordinator identified an external g485 host OOM at 05:28:30 UTC, caused
by CI VM packing. The earlier killed CPU native test log ends at 05:28:33;
that failure is recorded as the external kill, with no model-code fix for it.
The affected native and paged owner subsets have since been rerun successfully.
The lifecycle guest started at 06:13 and ended normally at 06:16, so its
Request-release refusal is independent of that infrastructure event.


`native-image-cycle-r2`, built from clean `3ff99c98`, also completes its first
original 0.6B request with 128/128 matching IDs and text, then refuses park with
`State`. It reaches neither resource retirement nor the second request. The
terminal release now exists, but the actual admission did not retain its
resolved registry Instance ID in the connection, so release addressed ID 0.
The prior fixture manually supplied an already-streaming connection's ID and
missed this second production seam.

Admission now accepts the resolved ID paired with the Instance and carries
that ID through the same connection into release. The native and paged model
fixtures both enter through actual body admission, starting with connection
ID 0 and a registry identity different from their Image keys. They then run the
original owner, terminal drain, release and pending park/detach. Fifty server
cases, the direct owner-loop admission case, the two actual model adapter
cases and two host lifecycle cases pass: 55 distinct scoped CPU cases. They
emulate device arithmetic/fences, not physical park. The freestanding role
check also passes. Management records the actual current state and live count,
including on refusal, and the lifecycle client retains a pre-command snapshot.
No comparison becomes a gate.

Raw r2 evidence remains under `/workspaces/modelos/jobs/native-image-cycle-r2/`.
The main RSS watchdog peak is 34,477,944,832 bytes at the unchanged
36,507,222,016-byte main and 8,589,934,592-byte host budgets; the kernel memory
limit remains false and there is no profile/performance result. Counts become
32 guest starts, 28 control HTTP200s, 14 completion whole-job passes (12 in
historical raw fields), six exact 0.6B executions over two cases, and two
completed nonexact 8B requests. Actual Image park/reactivation remains pending.


`native-image-cycle-r3` built clean `3a9b7149`, reached 0.6B Ready and obtained
the initial control HTTP200. Its model request failed in TCP establishment
with `EHOSTUNREACH` (`No route to host`), before sending any POST bytes. There
are no generated tokens, management commands, physical retirements or second
request in this receipt. The ending CPU snapshot resolves to `calloc`, while
the serial log has begun the second Image/tokenizer activation. That snapshot
does not establish the cause of the network failure; no runtime or math change
is inferred from it.

The client now explicitly connects before starting its sole logical POST.
Only connection establishment may retry, under the unchanged boot deadline,
with each outcome and host timestamp retained. After POST starts, even a send
error is recorded as an attempted request and is never retried. Seven scoped
HTTP/reference-selection/lifecycle CPU cases pass, covering pre-POST refusal,
uncertain send, the existing deadline and report-only reference differences.
The retired digest assertion in that same affected test is deleted. The next
failed-boundary guest can use the existing canonical artifact; these host
client changes require no kernel rebuild.

Raw evidence remains under `/workspaces/modelos/jobs/native-image-cycle-r3/`.
The RSS watchdog peak is 34,478,526,464 bytes, with the same main/host budgets
and `kernel_memory_limit: false`. There is no profile or performance result.
Counts become 33 guest starts and 29 control HTTP200s. Whole-job passes remain
14 by completion (12 in the historical raw fields); inference counts remain
six exact 0.6B executions over two cases and two completed nonexact 8B requests.
Neither the runtime identity fix nor physical Image parking gains a new
qualification from a connection failure.


`native-image-cycle-r4` completes the first real original-Image park/reload cycle
on the unchanged canonical `3a9b7149` kernel. The host framework is `2c0e0d74`;
its recorded working runtime changes were not in that older artifact. There
was no kernel rebuild. Instance 1 completes the original varied 0.6B request,
reports Ready with zero live Requests, accepts park as Parking, and reaches
Retained (state 5) after the Image's actual unmap/MMU/backing retirement.
The original reader and Channel remain retained with that same Instance.
Activation uses the original Image disk and the same body/upload/code/state/
binding pipeline, reaches Ready (state 1), and completes the second original
request. Both 128-token outputs and full texts equal the unchanged reference;
there are zero mismatches before and after, over the same 48 distinct reference
tokens. Both client connections succeeded on their first attempt in this run.

Serial records retain `park_begin`, `parked`, `activate_begin` and `activated`
for Instance 1. The next-Step counter moves from `0x81` to `0xb3` during
retirement. Global free VRAM is `0x7263f8000` before park, `0x7dbff8000` while
parked and `0x7263f8000` after activation. Global free RAM likewise returns
from `0x308899d3c`, through `0x362e20354` while parked, to `0x308899d3c` after
activation. These are global ledger observations, not isolated per-model
occupancy or latency measurements. The 194 management responses, including
exactly two state-changing POSTs, remain in the raw lifecycle record.

This qualifies one drained immutable Native 0.6B Instance physically releasing
and reconstructing its resources from its original Image, then serving again.
It does not qualify snapshot restoration, training mutations, live KV parking,
Flash, 8B placement, prefix caching, fault/replay, peer I/O or performance.
Raw evidence is `/workspaces/modelos/jobs/native-image-cycle-r4/`, including
both request streams, actual kernel/framework identities and the full state
sequence. No new CPU cases are counted from reading this receipt.

The run adds one guest start, one boot-control HTTP200, one whole-job pass and
two exact request executions. Totals are 34 starts, 30 boot-control HTTP200s,
15 completion whole-job passes (13 in historical raw fields), eight exact
0.6B executions over two cases, and two completed nonexact 8B requests. The
RSS watchdog peak is 34,477,690,880 bytes at the same main/host budgets;
`kernel_memory_limit` remains false. There is no profile or performance result.


`8b-logits-step11-r1` stopped during Rust compilation on clean `51dc76ac`,
before creating a GPU job or guest. The kernel-only round-log branch retained
`step.id()` after the whole-Step port changed its argument to `DrainedStep`,
whose method is `step_id()`. Only that stale logging call is corrected; the
concrete-Step KV call remains valid and unchanged. The actual freestanding
role check, with the same DWARF/release flags, passes in 2.91 seconds. This is
compilation only, with no new CPU cases, guest, output or top-two observation.
The raw failed build log and runtime receipt remain in the lane directory;
all guest/inference counts remain those of the preceding successful cycle.


`8b-logits-step11-r2` completes the original 8B case5 request on clean
`9e317766`, with DWARF in the sole canonical kernel and unchanged release
optimization. All 128 output tokens complete; agreement is 20/128, prefix 11,
and the first divergence is output index 11 (reference 66051, actual 74300).
The comparison is a measurement, not the job outcome.

At that exact index, a debugger reads the original head and cast operands
after original Step 12 retires. The preceding history matches the reference.
Our largest two float logits are token 74300 at 16.625 and token 66051 at
16.5: gap 0.125, so our result is not a tie. The original sampler returns
74300. The reference's corresponding two log probabilities tie at
-2.2986114 (gap 0.0), and its same-chunk self-control agrees 117/128.
The retained original PyTorch ArgMax comparator selects the lower token ID
on equal values; no sampler change is supported by this observation.

The read uses the actual retained workspace Object (namespace 1, slot 261,
generation 1), its fenced Mapping and page tables, and the existing PRAMIN
aperture. The selector is restored and the debugger detaches successfully.
Raw BF16 head, float logits, page words and debugger output remain under
`/workspaces/modelos/jobs/8b-logits-step11-r2/logits-observation/`. No runtime
export, injected math, replacement sampler, model/reference change or
performance measurement was added.

This adds one guest start, one boot-control HTTP200, one completion whole-job
pass and one completed nonexact 8B inference. Totals are 35 starts,
31 boot-control HTTP200s, 16 completion whole-job passes (14 historical raw
fields), eight exact 0.6B executions over two cases and three completed
nonexact 8B requests. RSS watchdog peak is 34,546,155,520 bytes at the
unchanged 36,507,222,016-byte main and 8,589,934,592-byte host budgets;
`kernel_memory_limit` is false. No new CPU test is counted from this receipt.


The first shared-native-path preparation is `qwen-native-8b-program-r1`.
The existing offline compiler instantiates unchanged upstream elementwise and
attention templates at the 8B Image dimensions, producing 30 original entries
and a 168,041,248-byte Program bank. The source receipt records peer test WIP;
this is not a clean-tree or kernel-build claim. Peak process-tree RSS is
969,879,552 bytes under the existing 12,884,901,888-byte reservation/watchdog
and 8,589,934,592-byte host address-space bound. It starts no guest or GPU.

The kept native forward path already serves both 0.6B cases. Its 8B binding
will preserve learned tensor bytes and original benchmark/reference settings,
while explicitly naming its own compiled kernel policy beside the untouched
reference numerical metadata. A read-only plan checks the original sole Image
and every learned tensor interval before replacing only that same Image's
rotary/Program/directory tail. Two selected metadata cases pass, and the
original 0.6B factory/owner CPU fixture still passes. None of these establish
8B inference on the kept path; the old paged path remains until it runs.


`native-shared-8b-r1` stops in the input writer, before the 8B CPU fixture,
canonical build or any guest. A serialized source path reached `copy_input`,
which expects `Path`. The rotary tail was written and the old magic was
intentionally invalidated; no write targeted a learned tensor interval. The
fix converts that path before copying. An explicit resume accepts only this
producer's invalidated header with every remaining header byte matching the
original typed manifest; it does not restore or admit the old version.

Two inert host metadata cases now exercise the real file writer, including
the serialized path, same inode, unchanged learned bytes, complete new
header/directory, injected failure and refusal of a changed interrupted
header. They pass in 0.032 seconds. The original r1 raw failure remains.
No GPU job directory was created, and all guest/inference totals stay at
35 starts, 31 boot-control HTTP200s, 16 completion whole-job passes, eight
exact 0.6B executions and three completed nonexact 8B requests.


`native-shared-8b-r2` finishes that same sole Image in place. The original
five-shard checkpoint is streamed through the original tensor packer: all
291 learned objects, 16,381,470,720 tensor bytes and 276,480 padding bytes
match (16,381,747,200 total). Both selected model directories re-encode.
The new 8B Image is 16,570,793,984 bytes; its reference numerical record and
serving catalogue remain unchanged. This is input equality, not inference.

The same 8B factory CPU case compiles its 401-kernel prefill and completes
its simulated native release and canonical Commit, then fails while compiling
decode. Debugger evidence confirms retirement succeeds and the failure
precedes the next device post. Its original newly compiled attention entry
declares 13,312 dynamic shared bytes; the earlier factory's 21,504-byte recipe
was being treated as an upper-bound violation. Native compilation now reads
the selected Image's declared requirement when present, retaining the older
recipe for records that omit it. Argument ABI and actual ELF/hardware
validation remain in the same encoder. No model-size branch or device math
is introduced.

Both original 0.6B and newly bound 8B factory/owner CPU cases now pass in
7.91 seconds, including simulated prefill, Commit, decode, transport release
and drained placement. These are two CPU cases, not physical arithmetic or
8B park qualification. r2 ran no kernel build or guest, so the real totals
remain 35 starts, 31 boot-control HTTP200s, 16 completion whole-job passes,
eight exact 0.6B executions and three completed nonexact 8B requests. The
next continuation needs only the still-pending canonical build and GPU cases.


`native-shared-8b-r3` builds clean `4e6108aa` once and serves both original
8B cases through the kept native forward, from actual Image activation and
the common Instance/Step/Channel owner. Case4 completes with 128/128 equal
IDs and equal text. Case5 completes with 14/128 equal IDs, prefix 11, and
first divergence 66051 versus 74300 at index 11. Both whole jobs pass by
completion, independently of these comparisons. Each serial log records
128 native round fences. No reference or original-worker rerun occurred.

The earlier vLLM self-control remains prefix 46/agreement 47 for case4 and
prefix/agreement 117 for case5. The earlier observed 0.125 logit gap belongs
to the old paged artifact, not this native run; equal first-divergence IDs
do not establish equal logits on the new implementation. The new native
execution policy and F32 rotary provenance stay distinct from the unchanged
reference numerical record. No parity or performance claim is made.

These add two real guest starts, two boot-control HTTP200s, two completion
whole-job passes and two completed 8B inferences, one exact and one nonexact.
Totals are 37 starts, 33 boot-control HTTP200s, 18 completion whole-job passes
(16 historical raw fields), eight exact 0.6B executions over two cases and
five completed 8B requests (one exact, four nonexact). RSS watchdog peaks are
34,478,280,704 and 34,478,256,128 bytes at the unchanged main/host budgets;
`kernel_memory_limit` is false. These function checks do not measure speed.

Both model sizes now execute the native path. The next cleanup removes the
old paged composer, activation variants and their producers rather than
retaining an uncalled second implementation. Raw old jobs and references stay.


After those actual 8B executions, the retired paged Rust forward, argument
serializer, workspace/round providers and kernel factories are removed. Qwen
activation has no Qwen3Paged variant, and execution Plan is one native
argument record. The unused paged compiler API and its obsolete execution
tests disappear with the implementation; raw captures and job receipts stay.
The shared registry validation and native GEMV/forward remain. Both actual
Image factory/owner CPU cases pass after deletion, together with the actual
Image mapping case and 58 retained native argument cases: 61 CPU cases.
This deletion has no new guest count or numerical claim.


The retired paged Python Image/Program/BF16-coefficient producers and their
direct queue mode are also removed. One native Image serializer and the
existing generic original-worker reference tool remain. Ten affected producer,
writer and job-port CPU cases pass; the selected bootstrap and both real model
directories re-encode without writing another Image. Original captures,
reference files and historical result directories are untouched.


The optional debugger follows the single native round's original logits
operands after the paged type deletion. Host DWARF inspection reaches both
original prefill/decode retirements and the same retained Mapping/Object;
four decoder tests pass. This is one host inspection of an existing fixture,
not another physical logits observation or another GPU inference count.


The first post-deletion confirmation, `one-qwen-function-r1`, builds
`04b88de2` with its recorded Graph-activation working diff. Both Qwen
Instances reach bound/work-data-ready. The third, Graph Image reaches a
new metadata completion branch while the old boot caller still unwraps a
native directory; the guest logs `ROLE_PANIC` before any model round. The
0.6B request times out, and the second 8B job is not started. This is a
Graph handoff failure, not a measured Qwen numerical failure.

The run adds one start and one boot-control HTTP200. Totals are 38 starts,
34 boot-control HTTP200s, 18 completion whole-job passes, eight exact 0.6B
executions and five completed 8B requests. The complete source diff, serial
log, registers and failed request stay in the original job. No new inference
or post-deletion numerical qualification follows from Ready metadata.


`one-qwen-function-r2` completes both varied cases on the same clean
`f12cec7e` canonical build after the retired-path, Program, typed-error,
module and transport cleanup. The 0.6B output is exact: 128/128 IDs and text.
The 8B output completes128, with14 matching IDs, prefix11 and the same first
split66051 versus74300 as before cleanup. Comparisons are report-only.
The original same-chunk vLLM self-control is117/128 for this8B case. No new
logits observation follows; the old gap0.125 belongs to its earlier artifact.

These add two guest starts, two boot-controlHTTP200s, two completion whole-job
passes and two completed model requests. Totals are40 starts,36 boot-control
HTTP200s,20 completion whole-job passes, nine exact0.6B executions across two
cases, and six completed8B requests (one exact, five nonexact). RSS peaks are
34477502464B and34477244416B, under the original36507222016B main and
8589934592B host budgets; kernel_memory_limit is false. These are functional
receipts, not performance measurements. Raw jobs retain serial/request/memory
outputs. Graph Image metadata registration still says graph_body_pending;
this run establishes no Flash activation/forward, snapshot, fault or peer DMA.

For the scoped wait-adapter deletion, the actual CPU count is three stride
cases plus one original Image wire-layout case. The f12cec7e commit prose
incorrectly says five command cases; the retained raw test logs are3+1.


Engine-owned Image lifecycle continuation (`engine-image-cycle-r1`)

The canonical build passed on31f7e004 with its recorded Graph Body working
changes. This guest started and answered the boot-control HTTP request, but
its first original varied0.6B model request timed out without response headers.
No park or reactivation was attempted. Both native Instances reached
work_data_ready. The last activation record is Graph Body prepare_code0,
site0xb, weight_loads0x391; this is an observation, not attribution of the
request failure. Raw request, serial and memory records remain in the job.
RSS peak was34470379520 bytes under the unchanged36507222016-byte main and
8589934592-byte host budgets; kernel_memory_limit=false.

Totals are41 guest starts,37 boot-control HTTP200s,20 completion whole-job
passes,nine exact0.6B executions andsix completed8B requests. This failed job
adds no model inference, new numerical comparison or lifecycle qualification.

The following disk change is CPU-qualified only: physical virtio rings allow
up to128 descriptors/42 read commands, with4MiB slices. DiskDevice uses the
transport's declared concurrency and retains one Move until every accepted
DMA fences, including after a failed slice. Single-buffer adapters and
ordered write/flush retain depth one. Forty-one disk CPU cases and the
freestanding role check pass; no guest throughput number follows.


The next physical continuation, `activation-interleave-r1`, completes both
original varied0.6B requests exactly (128/128 IDs and text) around Instance1's
real park and disk reactivation. Actual build isca6dc366 with the recorded
Graph Body working changes. It adds one start, one control HTTP200, one
completion whole-job pass and two model inferences. Totals:42 starts,
38 control HTTP200s,21 completion whole-job passes,eleven exact0.6B executions
and six completed8B requests. RSS peak34471813120 bytes remains under the
original main/host budgets; kernel_memory_limit=false.

This does **not** resolve the initial activation stall: POST-to-headers was
1.75ms, but the first SSE arrived122.39s after headers. Subsequent SSE event
gaps before park peaked39.37ms; after reactivation the first SSE arrived
5.58ms after headers and subsequent gaps peaked4.20ms. The other native
Instance registered but had no work_data_ready record before this job ended.
Serial byte positions and all129 event records per response are retained;
they are observations, not a concurrency or performance qualification.
The changed disk/owner path and Engine-owned lifecycle now have physical
first-use evidence; the stalled first response still needs an actual owner
execution sample rather than attribution from the last serial line.


RAM retention and the initial-response execution samples (`ram-park-owner-r1`)

The clean2b89312e artifact completes both original varied0.6B requests exactly
(128/128 IDs and text). Park, activate_begin and activated all retain the same
five Body RAM Objects and1384120320 charged bytes; the actual resume path
validates their original Object generations. GPU mappings and VRAM retire and
are rebuilt. No pressure eviction was observed, so that branch is unqualified.
Totals are43 guest starts,39 boot-control HTTP200s,22 completion whole-job
passes,thirteen exact0.6B executions andsix completed8B requests. RSS peak is
34476789760 bytes with the original budgets; kernel_memory_limit=false.

The first SSE still arrives122.777837907s after headers. Of122 read-only BSP
samples,120 resolve against this job's actual ELF to `free`, with different
pointers and return stacks. Serial remains at byte3521, before the second
model's text-ready record. The production `free` forwards to the one heap's
address-ordered free-list insertion; the tokenizer initializer cold-parses its
JSON again for every binding. These locate the observed wait in CPU text
initialization; they do not measure disk throughput or prove that all other
activation stages are asynchronous. The post-reactivation first SSE is
5.094394ms after headers. These are diagnostic observations, not timing claims.

The focused correction shares byte-identical immutable input within the
existing tokenizer binding table and preserves independent Request decoder
ownership. Three text ownership/entropy CPU cases,41 disk CPU cases and the
freestanding role check pass. The next physical receipt must show whether
Ready0.6B streams while the other model's transport has actually accepted
reads; a second registered Instance alone is insufficient evidence.


The same-archive host and physical continuation (`text-binding-serving-r1`)

Canonical build37acaf36 is clean. The real freestanding Qwen tokenizer census
completes with the original512MiB diagnostic heap: init and the second
identical-input binding return0, the second binding adds one allocation,
encode_count=4 and decode is `Hello, world!`. Peak live usable payload is
118634768 bytes; final live payload39123744 includes the now-owned JSON input.
The original64MiB run refuses allocation and exits70; that is retained as a
separate capacity boundary. Neither allocation count nor elapsed time gates
reference agreement or a job.

The GPU guest starts and returns boot-control HTTP200, then refuses bootstrap
with shared Device error4. It submits no model request and produces no SSE.
The original mechanism error was lost by the Device conversion, so this
receipt cannot attribute the refusal to firmware timeout, byte mismatch,
transport, tokenizer sharing or GPU arithmetic. It adds one start and one
control HTTP200 only:44 starts,40 control HTTP200s,22 completion whole-job
passes,thirteen exact0.6B executions andsix completed8B requests. RSS peak is
34476867584 bytes under the unchanged budgets; kernel_memory_limit=false.

The focused follow-up retains the Executor's first mechanism error and
original tape op/offset/partial progress, with live reply length and first
payload difference when present. It also waits for the original completed
Booted resources (or actual pre-claim GPU absence) before the first synchronous
cold text registration, while metadata disk reads continue. This prevents
that long CPU call from interrupting a live firmware post/reply sequence;
it is an ordering change; the refusal was observed before it and the cause was not isolated.
Eighteen bootstrap/GSP/MMU CPU cases and the freestanding check pass. No tape
expectation, timeout, replay or resource ownership rule is relaxed.


The bootstrap/text ordering continuation (`text-bootstrap-serving-r2`)

The actual6b8b9c2e build includes the recorded Graph Body working changes.
Bootstrap and the original varied0.6B request complete:128/128 IDs and text
match. The first SSE arrives8.096434ms after headers;129 events, including
the terminal event, have a maximum event gap4.470686ms. After Instance2's
original transport accepts its first Body read,128 events arrive. No second
work_data_ready is observed, so this demonstrates Ready0.6B serving beside
another accepted model read, not completed8B activation or concurrent inference.
QMP sampling was enabled; these are diagnostic times, not clean performance
measurements. Distinct-tokenizer cold parsing remains synchronous.

Totals are45 guest starts,41 boot-control HTTP200s,23 completion whole-job
passes,fourteen exact0.6B executions across two cases, andsix completed8B
requests (one exact,five nonexact). No CPU case is added by this guest.
RSS peak34478235648 bytes remains under the original main/host budgets;
kernel_memory_limit=false. Raw done/request/SSE/serial/owner/memory records
remain in the job. No bootstrap refusal was observed. The earlier generic
refusal retains its unknown cause; this successful ordering correction does
not retrospectively supply its missing mechanism detail.


Resident launch metadata implementation (physical first use pending)

NativeAcceptance now charges a separate VRAM descriptor Object in the original
Memory/Space owner. The original coherent source, push/signal and all actual
Mapping identities stay retained. The same Program copies its used CB0/QMD
bytes with CAB5, acquires that release on-device, then executes the original
compute roots; the final Step fence alone authorizes readback, Commit or reuse.
No extra host submission, allocator, kernel or device loop was added.
Per-round compilation still happens; persistent plans and removing the late
sampler-counter split are separate work. Coherent Flash bindings stay on their
original path; their distinct-source admission is explicitly unimplemented.

Five GPU rendezvous/Mapping CPU cases and eight actual0.6B/8B Image compiler/
owner cases pass, with simulated releases rather than arithmetic. The actual
freestanding role check passes. The attempted Flash program test stops earlier
at its Graph load destination offset assertion (2097152 versus0), before the
Sequence compiler; it is retained and reported; it was neither passed nor fixed
in this Qwen change. The first new encoder test had an incorrect expected
window-packet slice; the corrected test verifies the actual14-word packet.
An initial role invocation omitted RUSTC_BOOTSTRAP; the corrected original
freestanding command succeeds. Raw failures remain. No new guest is claimed.


One dependent inference root (physical first use pending)

The original ReduceConfig and sampler argument factory now prepare their
dedicated counters before compute. No earlier forward operation consumes
those counters. Contiguous final normalized rows are an existing head-input
view, including every decode batch; strided prefill selections retain their
ordered gather. This removes the unnecessary compute/CE/compute split for
decode without changing a kernel, parameter ABI or arithmetic recipe.
The VRAM descriptor prefix, optional counter preparation and dependent
forward remain one channel submission with one original final release.

Forty-one original parameter/composition cases and eight actual0.6B/8B
Image compiler/owner cases pass. The same automatic owner path still covers
prefill128 followed by decode1; actual contiguous Programs assert one root.
The role target check passes2.21s. An initial fixture incorrectly required
a missing-copy-operands refusal when decode5 now needs no gather and its
original ReduceConfig needs no counters; the corrected case preserves
operand refusal for actual copies. The failed output is retained separately.
CPU cases emulate arithmetic/fences; GPU qualification is pending. Plans
still rebuild and upload each round, causal input metadata is still coherent
RAM, and final retirement/readback remains mandatory. No latency gain or
complete persistent-plan architecture follows from these CPU counts.


Resident descriptors and one compute root, physical continuation

`resident-root-function-r1` is terminal0. The same8ede38ad canonical artifact
(with recorded Graph Body working changes) completes both original varied
requests. `resident-root-06b-r1` matches128/128 IDs and text;
`resident-root-8b-r1` matches14/128 IDs, prefix11, first reference66051 versus
observed74300. This is unchanged from the kept native path; vLLM's own same-
chunk reference comparison is117/128. No new native step11 logits observation
was made, and the older paged-path gap is not transferred to this artifact.
Both functional jobs pass independently of those numerical observations.

Actual prefill and the first decode record one compute root and two CE copies
(descriptor publication plus required counter preparation) for both Images.
The8B upload extents are0xbad80 and0xaff80 bytes. The0.6B prefill extent is
0x90180; its decode record is cut after the copy count, so no decode byte count
is inferred. Each128-token request completes through the original final
fence, readback and Commit. This qualifies the changed descriptor/ordering
path; it does not qualify persistent plans or entirely VRAM-resident inputs.

First SSE after headers:8.334068ms and16.042625ms; maximum event gaps:
4.777220ms and264.744594ms. Medians are2.846221ms and12.024779ms, over
128 event intervals including the terminal event. These include activation
and serving work; they are observations rather than a performance comparison.
RSS peaks34478034944 and34478567424 bytes use the original budgets;
kernel_memory_limit=false in both. Raw requests, serial, memory and worker
receipts remain under the two job directories.

Totals:47 guest starts,43 boot-control HTTP200s,25 completion whole-job passes,
fifteen exact0.6B executions across two cases,seven completed8B requests
(one exact,six nonexact). No CPU case is added by these physical jobs.


Stable decode metadata addresses (CPU boundary)

The same transient serializer now places context indices after the fixed
row/request fields and dedicated counter source. Growing a decode context
therefore changes index contents/used bytes, rather than moving the sampler
source and query-prefix addresses. The same current Work/KV reservations and
original kernel pointer ABI consume all arrays; no Image or reference changes.
Five metadata cases (including growing contexts) and eight actual Image owner
cases pass. Counter assertions now cover the dedicated4096-byte zero region,
rather than assuming everything after it is zero. Physical first use is pending.


Drained decode encoding reuse (CPU boundary)

The existing compiler now keeps its last eligible encoding beside the same
command storage. Direct complete config equality and the original Model,
Registry and Mapping identities select reuse; a different phase/shape drops
it. The shared validator still checks current Work, row order, geometry and
model tensor addresses. Fresh causal payload, KV assignments/writers, Step
key and immutable Work are prepared every round. No prior Work or Version is
held in the encoding. Only whole-Step drainage and cleared device preparation
return an encoding to idle; uncertain ownership cannot do so.

Reuse skips kernel selection/CB0/QMD reconstruction, but preserves the same
CE upload on every submission. Only separate CPU-source bindings qualify:
the device can mutate its VRAM QMD, and the original source restores it.
No hardware descriptor-immutability claim or second cache/allocator follows.
The existing ProgramInfo and first three deferred round lines report reuse;
there is no new runtime entry or observer loop.

Eight actual Image compiler/owner cases pass8.92s, including one matching
decode reuse after cancellation and malformed-output drainage, with fresh
tickets and canonical KV checks. Forty-one parameter and five metadata cases
pass,137 Engine cases pass, and the role target check passes2.22s. Arithmetic
and fences in those CPU fixtures are emulated. Physical first use of stable
metadata plus reuse is pending; the earlier resident-root jobs do not qualify
this changed compiler. Causal inputs remain coherent RAM and descriptor
upload/final readback still occur each Step.


Stable metadata and encoding reuse, physical continuation

`decode-encoding-function-r1` completes both original requests on the same
c00c9722 artifact with recorded disk extents working changes. 0.6B remains
128/128 IDs/text exact. 8B remains14/128 with prefix11, reference66051 versus
observed74300; the same-chunk vLLM self comparison is117/128. Both functional
jobs pass independently of the comparison. The first prefill records one
root/two copies. Both serial logs cut off in the next prepared line, before
the first eligible reuse record; no physical reuse hit is observed or inferred
from that absence. CPU owner tests separately cover the matching branch.

First SSE:2.479216ms/16.172055ms; median event interval:2.721209ms/11.468729ms.
The maxima are6.130154ms at interval0 and267.478371ms at interval31. The latter
is inside the stream, not its terminal interval; no cause is assigned from
these arrival records. These are observations including concurrent activation,
not a clean performance comparison. RSS peaks34471804928/34470797312 bytes
retain the original budgets, kernel_memory_limit=false. Raw worker/request/
SSE/serial/memory evidence stays in the two decode-encoding job directories.

Totals:49 starts,45 control HTTP200s,27 completion whole-job passes,sixteen
exact0.6B executions across two cases,eight completed8B (one exact,seven
nonexact). No native step11 logits observation or CPU case is added here.


VRAM causal operands (CPU boundary, physical first use pending)

The model's metadata initialization port now receives the coherent source and
its separately mapped destination. Native Resources charges that destination
in the same Memory/Space owner; both Mapping generations stay retained. The
original serializer writes current Work/KV data once, and the same Program
copies only its used extent before compute. Kernel pointers name VRAM.
A reusable CopySlot updates the original CAB5 command's operands/length while
preserving its release/acquire edge, so growing context does not rebuild the
matching decode kernels. Descriptor publication and the final Step fence remain.
This is transient operand initialization, not a second allocator, tier cache
or transport; mapping alone never publishes initialized input data.

Six GPU command/Mapping cases, eight actual Image compiler/owner cases,
forty-one parameter and five metadata cases pass. The new slot case verifies
that refresh preserves compute descriptors/root/final dependency and refuses
invalid updates without changing commands. Actual Image cases use the VRAM
operand destination and refuse a different VA alias of the same physical
source or an undersized target. Device math/releases remain emulated. The role
check passes2.27s. The prior GPU jobs do not qualify this changed operand path.


Review cleanup: the unused TensorGemm/Kind wrapper and its fixed0.6B dimensions
are deleted. Production already uses TensorMatrix with Image/live M/N/K, so
no operator choice or kernel changes. The original parameter-record/ELF test
now calls that same generic Matrix factory with dimensions from each retained
call record; all112 original linears and four65-row module admissions remain
covered. The legacy wrapper-only geometry test is removed. Forty current Qwen
parameter cases pass0.09s; the count drops by one because that API is gone.
The retained schedule is actually present; this is not a missing-record skip.
No GPU request is rerun for this deletion alone.


The existing optional native logits observer also reads prepared Program
fields through the actual artifact's DWARF at the original retire entry.
It records encoding reuse, root/copy counts and the current CE metadata
publication's source/destination/length and retained dependency. It still
reads original GPU head/cast operands after retirement; no kernel function
is injected or runtime diagnostic entry added. Six host decoder/error cases
pass; missing debug fields remain observations rather than request gates.
The next changed8B path can include the already requested step11 observation
without a separate healthy inference run. Timings of that debugger run are
explicitly diagnostic. No new physical observation is claimed yet.


`nvme-overlap-06b-r3` starts one real guest on canonical `a6868c03`, with
framework `88f10a3b`, and answers the control HTTP request. Both Native
activations reach `work_data_ready`, but no model request is submitted before
the third Image's header read fails. This is not an inference or whole-job pass.
The cumulative lane counts become 50 guest starts, 46 control HTTP 200 and
27 completion whole-job passes; model execution counts are unchanged.

The original four negotiated queues report 168 independent chains, each up to
4 MiB, DMA directly into final pinned RAM. Body records give:

| Body | Logical transfer bytes | Accepted-to-fenced owner interval | Logical GB/s | Host measured / drive rated GB/s |
|---|---:|---:|---:|---:|
| 0.6B | 1,381,435,392 | 158,838,449 ns | 8.697 | 9.3 / 14.5 |
| 8B | 16,570,760,192 | 1,853,723,548 ns | 8.939 | 9.3 / 14.5 |

These windows include owner polling and preparation and exclude the earlier
cold tokenizer parse and later module work; logical bytes include caller
sector padding. They reach 93.5% and 96.1% of the host's recorded rate. CE
uploads respectively fence 1,213,401,088 bytes in 217,572,593 ns and
16,402,718,720 bytes in 1,780,694,704 ns. At one and 32 CE posts a disk Move
is still outstanding. Those ownership intervals overlap; this does not
measure simultaneous hardware busy time, prefix-cache I/O or model performance.

QEMU reports invalid available indices 16832 and 49921 at the third disk's
startup. The shared split-ring binder had reset software cursors without
initializing its device-visible RAM. The fix initializes the exact ring before
queue enable, without touching its neighbour; the nonzero reused-RAM wire
case verifies this. The readiness reader also rejected hexadecimal timestamp
prefixes containing a-f, hiding both completed Native bindings. Both narrow
readers now accept the existing timestamp prefix. Six transport, 46 disk and
five native-request CPU cases pass; changed-path inference still needs its
own physical continuation. Raw failed guest and driver records remain.


`nvme-overlap-function-r4` passes both original varied requests on clean
`b394bdd4`:0.6B128/128 IDs/text exact;8B14/128,prefix11 unchanged. Cumulative
counts are52 guest starts,48 control HTTP200,29 completion whole-job passes,
17 exact0.6B executions over two cases and nine completed8B requests.
The actual8B step11 head/cast values are74300=16.625 and66051=16.5,
gap0.125,with matching earlier token history and no NaNs. This is not a tie;
the original sampler and its lower-index tie policy are unchanged. The actual
DWARF observation confirms reused encoding,438 kernels,one root,three copies
and5304 bytes of causal-operand publication to the retained destination.

Body windows give8.729GB/s for0.6B and8.928GB/s for8B,beside host9.3 and
rated14.5. In the0.6B job all129 SSE events arrive after the second Body's
actual disk acceptance,while that Body remains unfinished at teardown. The
independent8B job completes its full activation and request. These records
qualify Ready serving during another activation,but no prefix-cache bandwidth.
The0.6B event median is1.773ms. The8B observation includes QMP/GDB: its median
is11.113ms and its256ms maximum is at the explicit step11 debugger stop,where
QMP sees identical retire RIP/stack. Intervals28..36 are11.018..11.149ms.
The old265ms gap at32..34 is not reproduced; its old cause remains unproven.
These are diagnostic times,not a frozen performance comparison.


`program-timestamp-function-r1` completes both original varied requests on the
clean `6b611ea2` artifact. The 0.6B output IDs and text are exact (128/128);
8B remains 14/128, shared prefix 11, with 114 mismatches and the same first
66051/74300 difference. The retained vLLM self-comparison is 117/128.
Comparisons remain observations and do not decide functional completion.
Cumulative counts are 54 guest starts, 50 control HTTP 200 responses and
31 completion whole-job passes, separately from 18 exact 0.6B executions
(two distinct cases) and ten completed 8B requests (one exact, nine nonexact).
The two RSS peaks are 34,478,288,896 and 34,478,792,704 bytes, within the
unchanged 36,507,222,016-byte watchdog; `kernel_memory_limit` remains false.

Both guests physically write and fence the new CAB5 timestamp reports. The
retained prefill intervals are 2,240,480 ns and 15,250,336 ns. The owner reads
them only after the original final SYS release. Initial descriptor/operand
copies are outside this interval; mid-Program dependencies are included.
This is device elapsed time, not SM-active cycles. Serial teardown preserves
only the first fenced report in each job, so no decode distribution is inferred.
The whole 128-token requests nevertheless complete with the timed encoding.
Body windows record 8.535 GB/s for 0.6B and 8.790 GB/s for 8B, beside the
host's 9.3 and drive's rated 14.5 GB/s. The 0.6B job again serves all 129 SSE
events (terminal included) while the second Body is pending.

With no GDB or breakpoint, the 8B request has a 275,876,227 ns arrival gap
between events 5 and 6. Its median interval is 11,118,302.5 ns. The 0.6B
median is 1,779,350.5 ns, with a maximum of 7,983,941 ns at interval 63.
Read-only QMP samples in the 8B gap locate two samples in the third disk's
full PCI enumeration, then eight in `memset` called by `GraphBody::prepare`
(at that artifact's line 382). The caller return address resolves against
the same held canonical ELF. Serial bytes 7998 through 8815 identify Graph
Instance 3 and its third disk. This directly identifies background activation
blocking the owner in this request; the old interval-31 jobs lacked stacks,
so their exact causes remain unproven. These are diagnostic records, not a
frozen performance comparison or a claim that the stall is already fixed.

The disk fix stops PCI discovery when the selected ordinal is found, preserving
multifunction, class and enumeration order. It deletes the fixed eight-function
list and avoids scanning later unrelated buses on the admitted-device path;
a genuinely missing ordinal still needs a complete walk. Graph's bulk zero
initialization remains separately owned work and must preserve initializer
ordering before dependent reads. Raw requests, serial, memory, owner samples,
actual symbol resolutions and both terminal receipts remain in the jobs and
lane's `program-timestamp-function-r1` evidence directory.


`activation-discovery-function-r1` passes the actual none-target compiler
preflight and canonical build, then starts one guest and answers control HTTP
200. The artifact names `848dcf24` and retains the concurrent heap rewrite as
WIP; it is not a clean-commit artifact. Before any model POST, exception 13 at
`0xffffffff810a936d` stops the owner. The same held ELF resolves that instruction
to `Heap::release`, a dereference of the header named by a previous footer.
It is not a GPU fault or an inference mismatch. No request, SSE output or
whole-job pass is added. Counts become 55 starts, 51 control HTTP 200 and
31 completion whole-job passes; all model execution counts stay unchanged.
Peak RSS is 34,478,198,784 bytes under the original watchdog, with no cgroup
memory-limit receipt. The first disk negotiates its four queues, but the
third-disk discovery path has not run in this failed boot.

The built heap's allocation path derived a selected free block's available
space from its entire region's end. Reusing an interior free block could then
create a free tail over subsequent live allocations and corrupt the footers
read by a later release. The heap owner changed this to the selected block's own
remaining capacity before the new host regressions ran. Two regressions now
pass through the actual public `Heap` API: splitting an interior free block
and allocating again preserves both live neighbours; growing into a free
neighbour stops before the next live block and preserves its payload. They
are CPU checks against the corrected shared WIP, not a measured reproduction
against the old artifact or a replacement for a new guest receipt. The raw
exception, actual symbols/disassembly, failed job and original WIP build
record remain retained.

The deferred disk subset now compiles against the updated shared heap:
15 virtio-block/discovery CPU cases pass. The first kernel-target attempt
then encounters a transient duplicate `grow` name in the concurrent text
allocator adapter; that failed log is retained rather than counted as a pass.
After that adapter names the in-place operation separately, the actual
`x86_64-unknown-none` role check passes in 2.26 s. This remains a compile
check of the corrected shared WIP, not its next physical boot.


`activation-discovery-function-r2` completes the original 128-token 8B request
on `82ad2563` plus the retained heap/text-allocator WIP. It is not a clean
artifact. Output remains 14/128 with shared prefix 11 and the same first
66051/74300 difference. One start, control HTTP 200 and completion whole-job
pass are added: cumulative 56 starts, 52 control HTTP 200, 32 completion passes,
18 exact 0.6B executions and eleven completed 8B requests (one exact, ten
nonexact). The earlier heap exception does not recur. RSS peaks at
34,473,361,408 bytes under the unchanged watchdog; no cgroup limit is claimed.
All four actual model-source functions bind their four negotiated queues.

The retained device-clock records now include prefill (15,249,440 ns) and the
first decode (10,676,192 ns). No later decode distribution survives serial
teardown. The 129 SSE events include the terminal event; their median interval
is 11,112,888.5 ns and maximum is 236,888,809 ns at interval 4. Nine QMP samples
fall in that maximum: one in boot logging, eight in `memset` called by
`GraphBody::prepare` (same-artifact return `0xffffffff8105f422`). No full PCI
walk is sampled there. The disk discovery change has run through the later
controllers; bulk Graph initialization still blocks serving and remains open.
A sample's absence cannot prove a zero cost, and this is not a frozen timing run.

The cold tokenizer record gives 282,797,178 ns for 11,422,654 bytes, 1,552,694
allocations and 1,248,294 releases, with 503,316,480 backing bytes retained.
The two later shared-codec binds take 1,388,731 and 1,332,024 ns. These actual
guest records replace no benchmark setting or baseline number. Body windows
are 8.583 GB/s for 0.6B and 8.877 GB/s for 8B, beside host 9.3 and rated
14.5 GB/s. Raw request, comparison, memory, owner stacks, actual symbol
resolutions and allocator census remain in `activation-discovery-8b-r2` and
its lane evidence directory. No healthy 0.6B request was repeated.


The first concurrent native request job, `d-native-8b-cohort-r1`, started one
real guest on clean `df67c130`, returned the control HTTP 200 and submitted
16 independent original requests. None finished. Two raw streams each retain
one token (5005); the old timeout result omitted these partial streams, so its
aggregate zero is not a count of observed GPU output. Other streams have no
retained token. The BSP continued making owner/network passes; the serial
records report engine errors Quarantined then State. No deferred prepare/fence
records survived, so no dispatched batch width is inferred from 16 clients.
The original memory limits stayed in force, with peak tree RSS 34,708,815,872
bytes and no kernel memory-limit event. This is a functional failure, separate
from reference differences. All failed-job evidence remains.

A CPU reproduction using the actual 8B Image and automatic owner now admits
15 Requests, posts their original Program, admits the sixteenth while that
Step is in flight, and drives the successor through canonical publication and
transport release. Before the fix, the successor returned Quarantined. The
owner gathered a prompt before decode rows, while native causal metadata
requires leading decode rows. The old mock mixed test sorted away this order.
The correction gathers decode rows first within the same Image batch bound,
leaves space for a prompt when prefill is selected, and shares the Image row
budget across all selected Requests. It changes no kernel math, reference,
Image data, sampling policy or benchmark setting. Failed prepare records now
flush on the failure path, which cannot reach normal Request retirement.

Two mixed-order/capacity CPU cases, two row-budget cases, the objects subset,
and five actual-Image owner/Program cases pass. The latter include the failing
late-admission sequence, both model sizes' single-request factory path and
8B manual B16 prefill/decode. Device math, MMU visibility and release words
are emulated there; they do not qualify a physical mixed Step. The failed
physical job adds one start and one control HTTP 200, but no completed model
request or whole-job pass: cumulative counts are 57 starts, 53 control HTTP
200, 32 completion-qualified whole-job passes, 18 exact 0.6B executions over
two cases, and 11 completed historical B1 8B requests (one exact, ten different).

The objects subset contains 45 cases (including the two mixed cases); adding
two row-budget and five actual-Image cases gives 52 scoped CPU cases. The
actual freestanding role target passes in 0.74 s after marking the failure-only
flush's serialized unsafe boundary. Nine host request cases pass, including
retention of a one-token prefix and arrival times after a timeout; functional
completion stays false. These are CPU/compiler results, with no new guest.
The unchanged Image directories declare batch/row bounds of 128/8192 for
0.6B and 16/2048 for 8B; 128 rows in the earlier manual test was a selected
shape, not the 8B Image's total row bound.


`d-native-8b-cohort-r2` starts one guest, returns the control HTTP 200 and
finishes 13 of 16 original requests, each with 128 tokens. Three clients
(requests 3, 7 and 9) never receive response headers. The whole job therefore
fails its requested scope, while the 13 completed inferences remain recorded.
No engine error is reported. Matching retained records show a mixed Step with
13 Requests and 1537 logical rows (one decode, twelve 128-row prompts), followed
by fenced B13 decode. A 16-client submission does not qualify B16. Early
prefill/first-decode device intervals are retained; later logs are truncated by
the finite ring. The B1 reference comparisons are report-only: seven case-4
requests have 83 mismatches and shared prefix 40, one has three mismatches
and prefix 125; five case-5 requests have 114 mismatches and prefix 11. No
same-chunk reference control is asserted for this mixed/batched execution.

The actual build is `8c016839` with recorded `graph_body.rs` and
`boot_stages.rs` working changes, not a clean artifact. The original memory
limits remain in force; peak tree RSS is 34,671,902,720 bytes, with no kernel
memory-limit event. The original job, all child streams and QMP records stay.
Counts become 58 guest starts, 54 control HTTP 200, 32 completion-qualified
whole-job passes and 24 completed 8B Requests (11 historical B1 and 13 from
this cohort). The 18 exact 0.6B executions over two cases are unchanged.

CPU transport regressions reproduce two further serving defects. Fragmented,
unequal bodies overwrite one shared input buffer, and accept order replaces
the transport's socket identity. A connection now retains a disjoint head/body
span, and the accepted socket index selects its connection and response. The
boot charges one 4,718,592-byte pinned RAM Object for the 32 existing socket
spans; the stage borrows it rather than putting that arena on its stack.
Reusing a drained socket starts a fresh session. Fifty-two server CPU cases
and the empty-registry owner-pass case pass; the actual freestanding role
target passes in 2.29 s. These checks qualify the serving mechanism, not a new
guest, B16 execution or numerical agreement. No math, reference, Image data,
original case, memory budget or benchmark setting changes.

Because r2 exposed input ownership corruption, its comparisons are against
the original sent prompts; exact server-consumed JSON is not retained there.
They cannot isolate a batching arithmetic effect. The 13 completed streams
and fenced shapes are real protocol/device observations, while input-faithful
cohort execution awaits the serving correction's physical use.


`d-native-cohort-function-r3` stops at the role compiler preflight, before any
canonical build, guest or model job. The shared Graph edit at that instant
has duplicate `bank` definitions, a typed error mismatch and a stale `loads`
field. The source subsequently removes those lines; no Graph source is changed
by this lane for that compiler result. All guest/model counts remain unchanged
at 58 starts, 54 control HTTP 200, 32 whole-job completions and 24 completed 8B
Requests. The failed preflight remains raw evidence, not a failed GPU run.

D's generic owner port now passes ready Request demand to the Instance's Image
bounds, replacing the fixed batch of 16. A CPU regression observes 128/79
reaching the budget instead of 16/16. Publication packing no longer clips at
32 or copies through a fixed stack array: the same stable ordering works in
the caller's full slice. A regression retains and orders all 129 publications
in a sparse 260-slot arena. Forty-six owner cases pass.

The actual 0.6B Image's automatic-owner fixture admits 127 two-token prompts,
posts its real Program, then admits the 128th Request while the first Step is
in flight. It records one subsequent 128-event publication, canonical sequence
and terminal acknowledgement for every Request, and a drained Instance. Its
metadata buffer uses the original Image/private-pool capacity calculation,
covering changing successor shapes. The actual 8B 16-request late-admission
fixture also passes on this port. Kernel execution, release and MMU visibility
remain emulated; no numerical or guest B128 claim follows. The boot profile
still provides 32 sockets and 32 publication slots. Expanding that retained
runtime storage from Image demand remains part of D; these CPU checks do not
silently claim it has been done. No Image, math, reference or original request
settings are changed.


`d-native-8b-cohort-r4` completes the original 16 independent streams: each
returns HTTP 200 and 128 tokens, for 2048 tokens and one whole-job completion.
Matching retained records qualify a mixed B16 Step with 1921 logical rows
(one decode plus fifteen 128-row prompts), then B16 decode. The first decode
has one compute root and two original copies. The actual build is `91e5d005`
with recorded `boot_stages.rs` and `models/examples/` working changes, not a
clean artifact. Original memory limits hold; peak tree RSS is 34,495,725,568
bytes and no kernel memory-limit event occurs. All input/body/stream/results
and actual-artifact QMP symbols remain in the job and its lane directory.

Numerical differences remain observations against the original B1 references.
Seven case-4 streams have 74 mismatches and shared prefix 53; the remaining
case-4 stream has 84 mismatches and prefix 40. All eight case-5 streams have
97 mismatches and prefix 30. No same-chunk batch reference control is claimed.
These differences did not gate completion or subsequent work. The job adds
one guest start, one control HTTP 200, one whole-job completion and sixteen
completed 8B Requests: cumulative counts are 59 / 55 / 33 / 40 respectively.
The 18 exact 0.6B executions over two cases are unchanged. This qualifies the
changed HTTP/owner B16 path; the healthy cohort need not be repeated while
D proceeds to Image-sized runtime storage and 0.6B shapes.


Runtime serving storage now grows from registered Image demand. Connection
capacity is one active and one waiting cohort plus the control port, over the
sum of Image batch widths; publication capacity covers their event widths.
The bootstrap floor remains available before models register. A CPU case
combines widths 128 and 16 into 289 connections and 144 event slots, retaining
a partial body, session, pending terminal release and prior publication.
A refused transport growth leaves logical sizes and those states intact.

The same smoltcp interface grows its socket table by moving existing Socket
owners and updating handles. Owned RX/TX buffers retain their allocations,
unread bytes and queued output. The upstream-client fixture exercises queued
response delivery, unread data, later data on the same established socket,
and twelve new connections beyond the old capacity. It retains the original
full-listener/backpressure checks too. The fixed-layout NIC RAM arena is
deleted; all these Vec buffers use the already existing GlobalAlloc backed
by original ObjectMemory/pinned RAM regions. Boot reserves that same heap's
original initial region before the first IO allocation. No second allocator,
interface, transport or model-data copy is introduced. Heap retained-byte
census now includes IO storage; the per-parse allocation delta keeps its
original interval.

Validation is 53 server cases, 46 owner cases and one real TCP-client fixture
on the CPU; the freestanding role target passes in 4.11 s with Rust alloc in
the standard-library build. These are 100 scoped CPU cases and a compiler
check, with no added guest or B128 GPU qualification. The next canonical build
replaces the sole system image. The already completed healthy B16 cohort is
not repeated for this storage change. D's remaining physical shape coverage
and actual KV/admission capacity remain separate from these storage checks.


`d-runtime-capacity-build-r1` completes its role preflight, canonical archive
and full link. Its actual source is `318a3a2b` plus recorded Graph/model working
changes; it is not a clean-commit artifact. There is no guest or model job,
so the previous 59 starts, 55 control HTTP 200, 33 whole-job completions,
40 completed 8B Requests and 18 exact 0.6B executions remain unchanged.

The same native-request host path accepts explicit functional request files
with per-request input IDs and output budgets. It retains the original case
and reference path unchanged by default. Functional shapes have no qualified
reference, so comparison is null; observed output length still determines
functional completion. Twelve host cases pass, including original references,
unequal budgets, one-POST semantics, partial timeout evidence and unavailable
comparisons for functional files. An actual 0.6B Image CPU fixture passes
128 unequal prompts with a 32-token budget, a full-cohort publication and
canonical retirement; math, release and MMU remain emulated.

The first physical functional cohort selects 128 requests with prompt lengths
1, 2, 3, 7, 17, 31 and 32, cycling prefixes of retained known input IDs, and
32 output tokens each. These are separate functional inputs, not edited smoke
cases or a new reference: 1677 known tokens plus 4096 output reservations,
5773 total, fit the currently observed 8192-token private pool. The original
128/128 B128 reservation would require 32768; runtime table growth alone does
not supply that KV capacity. No numerical, original-workload B128 or timing
claim follows from the short-shape functional scope.


`d-functional-06b128-r1` starts one real guest and receives control HTTP 200,
then the host cannot start a client thread. Its 112 child receipts all have
zero submitted POSTs and zero completed Requests: 111 broken barriers and
one connection deadline. There is no observed GPU batch shape. The actual
sole artifact is `7add8516`, clean in its own runtime receipt, rather than
the planned `318a3a2b`: it changed before the reader acquired its leases.
All raw child and boot records stay. Counts are 60 guest starts, 56 control
HTTP 200, 33 completion-qualified whole-job passes, 40 completed 8B Requests,
18 exact original 0.6B executions and zero functional 0.6B completions.

A CPU reproduction under the unchanged 8 GiB address-space limit fails at
116 threads with default glibc arenas: 8,380,884 KiB virtual, 30,492 KiB RSS.
Sharing one arena starts 128 threads at 1,089,980 KiB virtual, 31,788 KiB RSS.
Bounded workers now default to one arena and record the selected setting;
explicit caller settings are retained. Guest, host and RSS budgets stay as
before. Thread-launch failure aborts the cohort barrier immediately and
records every requested client, including those never started, without
retrying a POST or dropping receipts from started clients.

Thirteen scoped host protocol cases pass. A separate actual bounded worker
runs the same client/parser with CPU HTTP stand-ins: 128 submitted POSTs,
128 complete streams, 384 output tokens and unavailable numerical comparison.
Its original 8,589,934,592-byte AS limit stays in force; peak sampled RSS is
29,904,896 bytes. These are host controls, not 128 guest model executions.
The physical short-shape cohort remains unfinished and is retried on the
same sole completed artifact; no healthy B16/model arithmetic run is repeated.


`d-functional-06b128-r2` completes all 128 independent functional requests:
128 POSTs, 128 HTTP 200 streams and 4096 output tokens. The actual runtime
remains the clean `7add8516` archive; host code is `e9bbd2b1`. The deferred
records show the same owner growing to 257 then 289 connections, with 128
then 144 publication slots. The largest retained matching prepared/fenced
GPU batch has 32 Requests; missing intermediate ring records do not establish
a larger width. This qualifies the short-shape cohort, not a GPU B128 dispatch,
original 128/128 B128 workload, numerical equality or a performance claim.
The functional input has no qualified reference. Original budgets remain
36,507,222,016 bytes overall and 8,589,934,592 bytes host; sampled peak tree
RSS is 34,466,660,352 bytes, without a kernel memory-limit claim.

Counters are 61 real guest starts, 57 control HTTP 200 responses, 34
completion-qualified whole-job passes, 40 completed 8B Requests, 18 exact
original 0.6B executions over two cases, and separately 128 completed
functional 0.6B Requests. The 128 stream HTTP 200 responses are not 128
control responses or 128 guest starts. Next is KV capacity and admission
backpressure for the original 128/128 workload; the current private pool
holds 8192 tokens while that full cohort reserves 32768. Healthy B16 and
this completed short-shape cohort are not repeated merely for more logs.


The next D change fixes a CPU-reproduced loss of an admitted POST's input:
with a full Instance, `admit_body` restarted the connection and discarded the
buffered body. The regression fails before the fix. It now retains the
once-encoded wire and decoder slot in the already charged per-socket span,
then retries reservation on later owner passes without another HTTP POST or
JSON/tokenizer pass. Scratch reuse cannot replace a waiting wire. The same
Instance, session and input span survive refusal; the existing engine reserve
and terminal release remain the only KV ownership operations. The existing
multi-row primitive still reports its admitted prefix; this functional cohort
uses one Request per HTTP body.

Validation is 55 scoped server CPU cases, one existing owner-admission case
and one actual-Image pressure case: 57 CPU cases, not guest checks. The actual
Image case uses its original 8192-token initial pool for the Image's 128-client
cohort, each with 128-token input and 128-token output budget (32768 reserved
tokens over the full cohort). All 128 Requests finish, producing 16384 events
and releasing every reservation; the widest publication has 32 Requests.
Math, MMU and device releases are emulated. Its first fixture draft tried to
compile all 16384 initial prefill rows as one manual shape, outside the
Image's 8192-row bound; that fixture Invalid failure stays raw. The corrected
fixture initializes a valid 32-request template and the real automatic owner
chooses all subsequent shapes. It passes in 10.63 seconds. This proves
backpressure and reuse, not a physically expanded pool or GPU B128. The
freestanding role target passes in 2.50 seconds. Guest counters remain at
61 starts / 57 control HTTP 200 / 34 completion whole-job passes until a new
physical receipt. A canonical build and the new original-length 128-client
pressure scope follow; the healthy short-shape cohort is not repeated.


`d-admission-06b128-r1` completes all 128 original 0.6B Requests, 64 of each
unchanged 128/128 case, with 128 HTTP 200 streams and 16384 output tokens.
The actual canonical artifact is `e36c6798` plus recorded boot-stage working
changes. The largest retained matching prepared/fenced GPU width remains 32:
32768 tokens of full-cohort reservations pass through the original 8192-token
pool in waves. This is physical admission backpressure and KV reuse, not a
physically expanded pool or GPU B128 dispatch. No POST is resubmitted.

All 64 Case4 streams match the original B1 reference IDs and text exactly.
Of the 64 Case5 streams, 62 differ at 47 token positions with first divergence
at index 81 (reference 323, actual 892), and two differ at 121 positions with
first divergence at index 2 (3210 versus 3019). These are observations against
the original B1 reference, without a same-chunk/batch control or a comparison
gate. Case4's reference repeats one token. No numerical parity or performance
claim follows for the varied case. Original budgets remain 36,507,222,016 bytes
overall and 8,589,934,592 bytes host; sampled peak tree RSS is 34,484,191,232
bytes, without a kernel memory-limit claim. Raw child receipts, SSE and boot
records remain under the same job.

Counters are 62 real guest starts, 58 control HTTP 200 responses and 35
completion-qualified whole-job passes. This adds 128 completed original
0.6B Requests and 64 exact original executions, bringing the exact count to
82 over the same two cases. The separate completed functional 0.6B count
stays 128; completed 8B stays 40. Next is a physically budgeted KV capacity
above one sequence. Reserving the Image's entire maximum at first activation
would consume about 16.9 GB for 0.6B KV and starve later model activation on
the 32 GiB GPU; removing the single-sequence clamp alone is not such a policy.
Growth needs owner-controlled mapping retirement and publication. The GPU
mapping layer therefore hands Unmap Ops to its caller's Step before that
capacity change, as required by cleanup item 6.


The budgeted-capacity prerequisite removes retirement Steps and Image
allocation slots from GPU Space. The existing Image retirement owner now
holds the original Mapping/VA capabilities and its caller-built Step, routes
the exact MMU completion, then returns the VA and backing in the same order.
`Space::with_unmap_device` lends the original Memory/PageTables/MMU Device
for one owner pass. `Unmap::op` lets a caller choose the Step dependency,
device and operation index; the device no longer requires operation zero.
The original pin remains held until the actual MMU fence. `Status` is one
shared resource value, re-exported by the engine and read by model traits.

Snapshot preparation now receives the caller-computed backend `FrameLayout`.
Memory retains its opaque layout, schema, Version and original lease, without
calling a GPU encoder. GPU frame sizing reports typed Invalid/Bounds errors;
Version validation, exact ticket matching and delayed release stay unchanged.
This is no prefix-serving or disk load/store qualification.

Fifteen scoped CPU cases pass: three actual-table/MMIO MMU cases, seven
owner Step cases and five original-schema snapshot cases. The MMU fixture
places Unmap after a predecessor at operation index one and retains the pin
before its emulated MMU release. Snapshot cases preserve original schema and
Version failures; the fifth checks typed frame validation/overflow errors.
The freestanding role target passes in 2.32 seconds. These add no guest,
model inference, physical KV capacity or new park-cycle qualification. The
canonical full link follows once, with actual source/working changes recorded.


`d-kv-lifecycle-link-r1` completes the canonical archive/full link on clean
`15774430`. It starts no guest and changes no model-request counters.

D growth now uses the original lifecycle and allocator. The serving pass
reports once-counted demand from waiting encoded wires. The Image owner reads
already-owned Request demand from the Instance ledger, without aliasing the
model's exclusive pool source. If more capacity is needed, the model supplies
a bounded layout and ObjectMemory charges a larger, initially unused backing
from actually free VRAM. NoSpace leaves the old pool and every other Object
untouched. Success quiesces this Instance, drains its Request/output references,
then runs the existing park/reactivation Steps with the selected capacity.
There is one active logical pool; the reserved next backing grants no mapping
or initialization. Handoff creates that same pool without another allocation.
The selected capacity survives a later manual park/reactivation. This is free
allocator budget with an Image ceiling, not a new fair-share or preemption claim.

Validation is 111 scoped Rust CPU cases: nine KV reservation/backing cases,
45 Instance cases, 56 server cases and one actual-Image enlarged-capacity case.
The enlarged case uses a pre-reserved 32768-token backing for 128 Requests
with 128-token prompts and 128-token budgets, completes 16384 output events,
and observes a full 128-Request publication. Its initial template obeys the
Image's row bound and the same automatic owner chunks subsequent prefills.
Math, MMU and device releases remain emulated. The case passes in 10.21 s;
repeated runs of that case are not added to the distinct count. A temporary
compiler failure after adding the fenced-peak observation omitted that field
from detach recovery; it was fixed before the role check or a guest. Raw
failure and corrected logs stay. The freestanding role target passes in 2.34 s.
Three host placement cases also pass, including an owner growth transition
before explicit park, without repeating a logical Request. These add no guest
or physical capacity qualification.

A deferred release record retains the largest successfully committed/published
native Step's width, rows and serial across finite ring drops. It records an
actual fenced observation, not client concurrency, and performs no per-token
UART flush. The following physical first-use scope uses one existing
native-placement guest: a 128-client pressure cohort, then explicit park and
a second 128-client cohort on the retained selected capacity. All cases,
references, sampling and memory budgets remain original. Width, growth bytes,
times and reference differences remain report-only.


The physical `d-state-capacity-06b128-r1` run is terminal 0 on the clean
`5418d3a5` artifact. Both original 128-client cohorts finish: 256 HTTP 200
streams, 32768 output tokens, with a real park/reactivate of the same Instance
between them. All 256 child receipts remain, and the before-park outputs were
moved into their own phase directory. There are 128 exact ID-and-text results
against the original B1 references; other differences remain recorded without
a same-batch reference or numerical gate. The largest fenced/published width
is still 32, and both lifecycle records retain 8192 state tokens. No growth
reservation occurs. This is a lifecycle/function pass, **not physical KV growth
or a GPU B128 dispatch**. Original budgets hold; peak process-tree RSS is
34531094528 bytes. Cumulative counts are 63 guest starts, 59 initial control
HTTP 200 responses, 36 completion whole-job passes (34 historical raw whole
fields), 210 exact original 0.6B executions, separately 128 completed functional
0.6B Requests and 40 completed 8B Requests. Management HTTP controls are not
added to the initial-control count.

Inspection finds the missing demand upstream of the KV owner: registering a
text binding creates only 32 decoder slots. Growing the network/connection
tables never grows these slots, and `admit_body` checks their availability
before tokenization. Later JSON bodies therefore remain in Body rather than
in the encoded Adopt state whose demand the owner reads. The fix reserves
decoder capacity with the same serving-table growth, from the original text
heap, before admitting more wires. It preserves live decoder IDs, once-only
encoding and the existing KV reservation/lifecycle path. The earlier CPU KV
and enlarged-Image cases did not exercise this transport-to-text capacity
seam; their emulated B128 observations do not qualify the real guest.


Decoder-credit wiring now reserves the production text table with the serving
connection/input/event and network tables. `mos_text_http_reserve` uses the
same charged text heap, preserves every live decoder ID and tokenizer, refuses
allocation without publishing new logical credit, and never shrinks on a
smaller request. It is called by the real `pass_once` growth path and retained
by the canonical runtime linker. The initial binding uses the same reservation
function; the initial floor remains 32. No model setting, new fixed cohort
limit, allocator, runner, or numerical gate is introduced. Transient text
credit/allocation refusal maps to retryable Core Capacity rather than Invalid.

The actual production text crate's four CPU cases pass in 0.01 s (21.85 s
incremental compilation). The new case holds the first 32 actual upstream
WordLevel decoders, reserves the serving table's 289 slots, then prepares and
adopts all 128 bodies with 128 input tokens and a 128-token budget: the wires
expose 32768 tokens of demand. Old IDs still decode with their original
tokenizer; smaller reservations retain all slots and invalid reservations
change none. This is a text/adoption witness, not GPU arithmetic. The existing
serving-table case now covers decoder refusal, network refusal, successful
same-size reservations and retained socket/event/input state. All 56 server
cases pass; a separate new refusal-mapping case passes. These are 61 distinct
scoped CPU cases, not added to the previous KV-fixture population. The actual
freestanding target passes in 2.86 s. An earlier check command lacked the
canonical `RUSTC_BOOTSTRAP=1` environment and failed before compilation; both
logs remain. Build-driver syntax parsing passes. None of these checks starts
a guest or qualifies physical expansion. The changed path next receives one
canonical build and the same unqualified pressure/retained-capacity scope.


The decoder-credit fix receives its first physical confirmation in
`d-state-capacity-06b128-r2`, terminal 0 on the clean `2b5386d9` runtime. The
original owner reserves and grows KV from 8192 to 16384, then 32768 tokens,
through two drain/park/reactivation cycles. Charged reserved backings are
1881145344 and 3760193536 bytes. Each becomes usable only after its original
mapping, zero/copy and binding Steps. A later explicit park/reactivation of the
same Instance retains 32768 tokens. The native release receipt records an
actual successfully fenced/published 128-Request Step. This qualifies physical
growth and GPU B128 for this 0.6B scope; it does not qualify arbitrary models,
KV disk I/O, prefix reuse or a quality claim for batched arithmetic.

Both original 128-client cohorts complete with HTTP 200: 256 Requests and
32768 output tokens, with all 256 child receipts retained. Before explicit
park there are 112 exact ID-and-text outputs; the other 16 Case5 outputs have
47 mismatches and first divergence 81. After park there are 98 exact outputs;
29 Case5 outputs have 121 mismatches/first divergence 2 and one has
47 mismatches/first divergence 81. Both phases' 64 Case4 outputs are exact.
Comparisons use the original B1 references, without a same-batch control, and
never gate completion.

Using `received_monotonic_ns` and POST timestamps in the same host clock, the
first phase includes growth and completes 16384 tokens in 3.742690 s from its
first POST (4377.6 tok/s); median first token is 1242.23 ms. After explicit
park/reactivation, the retained-capacity cohort completes 16384 tokens in
0.970097 s (16889.0 tok/s, 131.95 req/s); median first token is 96.87 ms and
median per-token arrival gap 4.61 ms. These are one closed-cohort diagnostic
records, not open-loop SLO goodput or kernel times. Relative `host_ns` values
are used only for within-stream gaps, never subtracted from absolute POST
clock values. Original memory budgets hold; peak tree RSS is 34530799616 bytes.

Cumulative evidence is 64 guest starts, 60 initial control HTTP 200 responses,
37 completion whole-job passes (35 historical raw whole fields), 420 exact
original 0.6B executions, separately 128 completed functional 0.6B Requests and
40 completed 8B Requests. The new run contributes 256 completed original
Requests and 210 exact comparisons; lifecycle-management HTTP calls stay
separate. There is no timeout or remaining own frontend to stop. D's required
physical B128-capacity edge is now qualified; C's prefix load/store is next.


C begins with model-owned native checkpoint projection. Qwen now supplies an
address-independent schema, exact frozen Version and K/V ranges for its real
Memory reservation and initialized Mapping. The existing Runtime/Engine Rust
ports expose metadata only; a live execution Step, pending writer, foreign
Mapping, aliasing layer range or short output buffer cannot become a snapshot.
RESTORE selects a fresh target's own slots and retains the saved input history;
physical copy and consumed-Version publication remain separate existing
operations. Models without this codec report no checkpoint layout. No kernel,
cache, allocator, runtime test mode or C diagnostic export is introduced.

Two CPU cases use actual ObjectMemory, KvPool, original PageTables and
CopyPlan/Snapshot. Emulated CAB5 copy records save a 128-input prefix to a RAM
frame, then restore it into another private reservation; all 2048 bytes agree.
Wrong ticket and pending/foreign/alias/short-buffer failures preserve ownership
and publication. A separate actual 0.6B Image binding case reaches the new
port through the same Runtime and Engine after simulated Step drainage: 56
regions, 16171008 bytes at consumed position 141 (the fixture's emulated
13-input restored prefix plus 128 new rows). Short output storage changes
nothing; metadata projection leaves its canonical Version unchanged. The
first fixture draft assumed the manual queue's no-queued-round refusal even
though this binding uses automatic composition; that assertion was corrected,
with its failure retained. Two earlier DmaCopy fixture compile errors used
nonexistent Default/Clone traits and were fixed without changing production
DMA. These are three distinct CPU cases, not GPU state or prefix qualification.
The producing KV bytes and MMU/copy completions are emulated.

This is C's projection/ownership prerequisite. The production provider still
returns Miss/Skipped, and asynchronous cache load/store, radix publication and
NVMe serving remain unfinished. No healthy B128 request is repeated for these
metadata changes; guest counts remain 64/60/37, with 420 exact original 0.6B,
128 separate functional 0.6B and 40 completed 8B executions.


Cleanup 13 replaces the named disk/NVMe/virtio and Flash-decision path
attributes with ordinary submodules. Controller, controller tests, NVMe tests,
virtio discovery/tests and decision rows/tests move to their matching module
directories, without compatibility copies or numerical/driver changes. The
existing 46 disk CPU cases pass (6.36 s), including the actual configured
weight-table reader; four Flash decision cases pass (0.31 s). The first Flash
command incorrectly enabled the kernel feature in a host unit build and
failed with duplicate panic handlers; the corrected existing host feature set
passes, without changing production panic code. These 50 scoped CPU cases
are separate from C's three projection cases and provide no guest/device
qualification. Module comments, public names and ownership are unchanged.


Cleanup 12's optional shipped-weight-table test takes its artifact from
`MODELOS_GRAPH_PARTS`, supplied from the selected Image's parts manifest. The
transport no longer compiles a Workspace artifact path. The configured actual
catalogue case passes; a missing optional fixture remains optional. The stale
private `models/examples/pk.rs` is already absent. Twenty-eight ignored Python
bytecode-cache directories are removed; only caches, no evidence or sources.
The scoped receipt lists them. Future Python tools may recreate bytecode;
this is no fixed linter or action gate.


The canonical checkpoint/submodule build is terminal 0 on clean `25a2c857`,
with no guest or inference. C's RAM provider is now wired in source: Image
Completed lends its original Space and mappings, Engine retains a producing
Flight or restoring admission, and the same native GPU Device executes an
empty-batch CAB5 CopyPlan Step. Memory Snapshot retains the original frame
Object pin and exact ticket. A successful SAVE publishes into the existing
radix only after copy completion and the unchanged producing Version; a
successful RESTORE publishes private Version and Core hit counters after
that transfer's actual Step. Cached frames retain the logical Instance owner
across park/rebinding; old compiler Mapping borrows are removed before park.

Qwen supplies model-proved committed append selections, leaving a real suffix
for normal sampling. The saved prefix Version and full frozen producer are
separate. Host storage is charged before subsequent admission; provider
selection halves its proposed prefix only to fit the available byte budget,
independently of output/reference/timing. Unposted allocation refusal skips
caching. Accepted uncertain ownership remains retained. Cache invalidation
hides the existing radix value while old reader leases remain, preventing a
new lookup from borrowing an invalidated frame or replacing its key early.

Validation comprises 58 scoped distinct CPU cases: 47 Instance cases,
two Store/radix ownership cases, three Qwen byte/projection cases, five Memory
snapshot cases and one actual-Image bound-runtime case. Five of these cases
are new; the others overlap earlier populations and are not added as fresh
independent samples. Two Store tests caught an incorrect RAM tier array index,
which was fixed using the typed Tier index. Freestanding compilation caught a
kernel-only byte-string cast spacing error; host model builds caught missing
feature guards around the Image/Space backend. Initial host compilation also
caught error-class conversions and an overlapping Rust borrow, all fixed
before any guest. Failure logs remain. The real none-target check passes in
2.48 s; CPU tests emulate MMU/device completions, and no passing test here
proves a physical prefix hit.

The next first-use scope is one existing native-placement guest with one
original varied 0.6B 128/128 Request before park and one after same-Instance
reactivation. It records actual SAVE/RESTORE/radix/normalized rows and both
original-reference comparisons without a numerical or hit gate. This is no
healthy B128 repeat. Disk-tier cache load/store remains unfinished and
separate from this RAM first use. Guest counts remain 64 starts, 60 initial
control HTTP 200 responses, 37 completion whole passes (raw 35), 420 exact
original 0.6B, 128 functional 0.6B and 40 completed 8B until its receipt.

The prefix capability is enabled at the actual fenced binding handoff, before
the first server admission. Moving stage handles into Completed on the next
owner turn cannot make that first Request silently uncacheable. This flag
allocates nothing; Frame mapping/copy remains serviced by the retained Image
owner. The first-use dry-run selects one original varied 128/128 case twice
through native-placement. Role RAM remains 32768 MiB and host allowance
8192 MiB; the current official preview reports a combined 43008 MiB job
budget. The actual memory receipt, rather than an older aggregate, is recorded.


The first physical RAM scope `c-native-prefix-ram-r1` is terminal 1. The first
original varied 128/128 Request completes all 128 tokens exactly against its
original reference. The real SAVE record names 63 consumed inputs and
7225344 payload bytes in RAM. The explicit same-Instance placement passes
Ready/Parking/Retained/Restoring/Ready. The second Request gets HTTP 200 but
emits no tokens before timeout. Its generic harness error names placement;
the retained state receipts show placement itself completed. No restore/cache
hit is qualified. The runtime is `1b8af1e5` with an untracked examples directory
recorded as WIP; peak RSS is 34467590144 bytes under the 36507222016-byte guest
budget and separate 8589934592-byte host allowance. No timeout marker or
remaining frontend requires intervention.

QMP samples show a live owner loop. Source inspection finds the missing edge:
`owner_loop::pass` polled only `Instance::in_flight`, which names compute Flight.
A prefix restore belongs to admission before that Flight exists. Two new CPU
regressions through the actual owner pass reproduce both the unconsumed
restore ticket and cancellation that cannot drain. Earlier prefix cases called
`poll_step` directly and therefore bypassed this wiring. The fix adds a
separate `needs_poll` service predicate, including restoring admissions and
pending cancellation. Compute occupancy, row scheduling, model math, physical
copy planning and numerical comparisons are unchanged. The model still
normalizes the Core prompt-end count to the remaining suffix rows.

All 49 Instance and 46 owner-loop CPU cases now pass (95 scoped distinct cases,
only two new). The red and corrected fixture logs stay; an intermediate test
assertion confused the Core prompt-end field with normalized row count and was
corrected in the fixture. The freestanding target passes in 2.54 s. These
checks establish owner progress only, not a physical restore. The ring flushes
at Request release, so a missing restore line in the timed-out run cannot by
itself establish whether the device copy completed.

The partial original inference is counted once despite whole-job failure:
65 starts, 61 initial control HTTP 200 responses, 37 completion whole passes
(raw 35), 421 exact original 0.6B, 128 separate functional 0.6B and 40 completed
8B. Disk tier remains pending. The next scope repeats only the failed RAM
restore/owner boundary with the same two original Requests and real placement,
after one canonical build; no healthy B128/8B/Expert scope is repeated.


RAM prefix restoration in the real guest (2026-11-16, c-native-prefix-ram-r2)

The changed owner service boundary passes in the actual native-placement
guest. Both original varied Case5 Requests complete128 output tokens, before
and after explicit same-Instance park/reactivation. Both IDs and texts are
exact against their unchanged reference. Functional completion depends on the
two streams and lifecycle; reference equality and cache reuse are observations.
The original copy Step saves63 consumed inputs /7225344 payload bytes to RAM,
and a real restore Step publishes that same private canonical Version after
reactivation. Matching prepare/fence records show the initial128-row prefill
and the warm65-row suffix: the model consumes the remaining inputs normally.
This establishes RAM state reuse through the entry, original radix and owner;
it does not establish disk-tier reuse or agent-trace performance.

The runtime names commit4a39840e and records peer WIP in GPU cubin/entry/program
loading and Image graph/modules, plus os/examples. This is not a clean-source
build claim. Peak RSS34453954560 bytes is below the original36507222016-byte
guest allowance; host allowance remains8589934592 bytes. Host POST-to-first
arrival is 5.113 ms before and 3.845 ms after; the token-gap medians are1.777 and
1.769 ms. These are single-request host diagnostics with QMP/other activation,
not kernel-only, SLO, NVMe or broad performance results.

Counters now separate66 guest starts,62 initial control HTTP200,38 completion
whole passes (historical raw36),423 exact original0.6B executions,128 separate
functional0.6B executions and40 completed8B. This job contributes one start,
one initial control response,one whole completion andtwo original inferences.
Management controls and generate-response headers are not additional starts
or initial control responses. Raw before/root receipts and all prior failures
remain. The next C component hands the original frame pin atomically to the
existing ObjectMove/CacheQueue, before disk-store/readback integration.


C disk-tier ownership prerequisite (CPU only)

The existing RamBuffer now consumes into its exact original lease, and can
recover from that same lease after refusal without allocating or pinning
again. ObjectMove exchanges it atomically for a namespace-confined Move in
ObjectMemory; it does not unpin and then attempt a separate reservation.
Extra GPU/mapping pins and NoSpace preserve the source. Transport admission
failure rolls back only its unposted destination and restores the source pin.
Accepted disk writes keep both extents through their queued flush; unknown
flush retains the same Step and plan. Original ObjectId survives readback at
a different RAM address while placement version advances normally.

Eight movement, five platform Object and fourteen Memory CPU cases pass (27
scoped distinct, four new). The existing queue fixture emulates payload DMA;
it verifies exact bytes after write/flush/readback and pressure reuse of the
old RAM extent. This is not a new disk-cache hit, guest or physical NVMe
qualification. Serving still uses the qualified RAM path; C disk/radix and
boot namespace integration remain the next component.


The next component joins the sole radix MoveOp and ObjectMove in a pinned
Engine prefix migration leaf. Readers exclude relocation; moving entries admit
no new hits. The physical Object and both tier charges remain owned until the
same write/flush Step publishes. Fenced cancellation or admission refusal
restores the old ledger, while unknown flush leaves the entry hidden and both
extents retained. Readback into different RAM preserves the Snapshot's ObjectId,
model Version and opaque schema; the original Snapshot accepts the same logical
owner again and rejects a foreign one.

Eleven movement CPU cases pass, including three new joined-ledger scenarios;
the original eight overlap the previous handoff population. Initial test
fixtures omitted the declared region bytes and queried a prefix without a
remaining input; both were corrected to the actual existing contracts without
changing production admission, payload math or references. Those raw failures
stay. Payload and flush are emulated in the existing queue fixture. This leaf
still needs actual writable boot cache admission, Store policy, MMU retirement
and re-map wiring before it can supply a disk prefix hit.


Writable virtio transport prerequisite (CPU only)

The existing virtio queue initializer now supports an explicitly selected
writable cache with offered FLUSH authority. Image reads keep their original
read-only contract. TYPE_OUT descriptors reference the original RAM addresses;
all negotiated queues fill, and the two-descriptor, payload-free TYPE_FLUSH
follows every data completion across all rings. A foreign head retains every
accepted buffer and stops later write/flush admission. Physical slices retain
the4MiB bound; neither a null RAM address nor a VRAM offset becomes disk DMA.

All18 virtio CPU cases pass (three new; the physical-size case gained write
assertions and passed separately). These are emulated wire observations. The
joined-ledger11 movement cases overlap the earlier8; across this turn there
are48 scoped distinct CPU cases,10 new, including the5 platform and14 Memory
cases. The actual freestanding role target passes2.44s. Its first command
omitted the canonical build-std flags, failed before target compilation and
remains as raw evidence; the successful command reuses tools.build.commands
and canonical flags, without installing targets or creating another build.

All new disk components are source/CPU-qualified only. The serving Store still
uses the real qualified RAM path; explicit boot cache admission, its tier
policy, original MMU retirement/re-map and real disk cache store/readback
remain to be connected. No new GPU request or healthy B128 scope was repeated.
The audit's grown-KV Case5 token2 observation remains required before the next
physical C lifecycle run. The current exact B1 RAM receipt uses8192 tokens;
it cannot alone settle the32768-token after-park batching observation.
