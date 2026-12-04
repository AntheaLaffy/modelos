# RQ3 paired large-model scenes

These are component ablations, not additional external baselines. Run each name
through `./modelos bench run <scene> --dry-run`; the coordinator owns GPU execution
and must enforce the operator's 1200-second end-to-end bound, including boot.
The shared runner's previously reviewed timeout loop is not itself proof of that
bound. Keep timeout and refusal receipts; preparation does not establish completion.

`eval/traces/rq3_sample20.py` writes the copy, scheduling and budget scenes and
two immutable mixed corpora. Page scenes are direct copies of the committed
single-model floor scenes with only the builder option and boundary description
added.
Existing traffic, limits and corpora are unchanged. Each pair differs only in `build_options`
or `scene.vram_shares`. A shared default serves the priority and preemption bars.
The existing official builder switches are printed by dry-run, and actual
`cargo_features` live in the runtime build receipt. Default scenes select an empty
option list and invoke the builder too, so they do not inherit the previous
ablated binary. No build, model compilation or guest runs in dry-run.

The copy pairs reuse five independent AgentX requests per model, seed473 and
conditional recorded output<=128, preserving input/output lengths and all long
contexts. Flash exercises expert fills; the 27B companion exercises its existing
data/KV moves, not expert routing. New copy/mixed scenes use equal160s per-request
caps on both sides and300s readiness; the budget pair retains the original RQ1
timeouts. The external1200s cap can censor activation or requests.

The mixed workloads retain the XSched scene's five ShareGPT texts,128 output
tokens and arrivals0/10/20/30/40s beside the same five AgentX requests. Actual
native-boot codec counts are written to the new corpus, with old chat counts
retained as metadata. Models and classes are identical across each off/on pair.
Native0.6B and27B tokenizers cannot share one compiled text model
(`kernels/capture/image/model_disk.py::text_inputs` compares literal bytes).
Accordingly, the27B agent uses compatible27B+Flash inputs, with Flash as latency
chat and a newly created27B batch Instance. The original27B boot Instance is
traffic-free bootstrap state, may park under pressure and is part of the cost.
The Flash agent uses the existing0.6B latency chat plus a newFlash batch Instance.
This is not an external numeric twin of the original0.6B/27B XSched deployment.

Class is passed to the original copies route before activation. Changing an
already bound Instance's class would not migrate it
(`os/engine/owner/mod.rs::set_instance_class`). `instance-classes.json` retains
actual owner class/channel replies. The coordinator must inspect actual runnable
overlap, resident Images and mechanism receipts before interpreting hardware
scheduling deltas; preparation or class labels do not establish engagement.
Only five chat requests are available: empiricalP99 is not a stable population
tail. Agent requests/hour here is not complete AgentX sessions/jobs/hour.

The budget pair runs in RQ3 and uses exactly `rq1-large-count-2-modelos-sample20`'s traffic and
the small-model fixed twin's equal-share rule:33755758592/2=16877879296bytes.
This is native placement intent for later activation/growth. Existing placement
does not retroactively migrate (`os/engine/owner/mod.rs::set_instance_vram_share`),
so it is not a hard partition from boot. A share smaller than the27B footprint
may fail; retain that observation and do not count an infeasible control as a win.

The `rq3-faults-27b-{off,on}-sample20` pair retains the page pair's original
single-model traffic. `--disable-demand-paging` selects eager state backing
and owner-driven growth; the default uses first touch. Both arms invoke the
same builder and record their actual features. The 27B state declares its fixed
convolution/recurrent/history/hidden prefix before attention and MTP planes.
The prefix and startup rows stay backed and initialized, while absent tail
extents go through the existing fault owner, MMU fences and replay. The Image's
envelope fixes all plane addresses on the demand arm; eager growth retains its
original token-sized geometry. No checkpoint, reset or transfer owner is added.
Inspect `ROLE_GPU_FAULT placed`, state bytes and original request receipts in
the coordinator's hourly batch before recording device engagement.

The `rq3-pages-{27b,flash}-{off,on}-sample20` pairs use the original single-model
floor scenes unchanged except for `build_options`. `--disable-large-pages` selects
4 KiB leaves in both ordinary and first-touch managed mappings; the default uses
aligned 2 MiB bodies with 4 KiB tails. Small-page table pages share charged slabs
so model-sized mappings fit the existing Object record budget. Allocation
alignment, transfer chunks, physical data and inherited firmware/bootstrap PTEs
are unchanged. Each arm builds through the same builder and its feature-aware
reuse receipt. Compare original per-request time/token and completion records;
inspect actual serving-weight PTEs before reporting page engagement. The suite's
`page_observations` retains the original summary and request-level
`tpot_ms` from `window-0-observed.jsonl` and the aggregate from `window-0.json`:
first-to-last HTTP token interval divided by observed output tokens minus one
for complete requests (zero when at most one token was observed). Partial
requests retain null times and their completion state. `weight_tlb_misses` is explicitly null;
`eval/bench/evidence/rq3-tlb-public-sources.json` records the checked public
selectors, profiler interfaces and papers. None supplies a GB100/GB20x TLB-miss
event with a guest programming/readout sequence. Faults, access notifications,
cache misses and page-table invalidations are not substituted for TLB misses.
The four committed page scenes are the runner inputs; no additional generator
or configuration layer is needed.

Dry-run and focused adapter checks are setup evidence only. Frozen experiment
claims, paper prose and the coordinator runner remain untouched.

The `rq3-counters-{27b,flash}-{off,on}-sample20` pairs keep their original
single-model source requests, context lengths, order, repeats and timeouts.
Both arms use sparse demand backing; only `--disable-counter-placement`
differs. The common owner ranks independent tail Objects by C365 heat within
the Instance VRAM share, drains old work, then completes COPY, same-VA remap and
temporary-alias retirement before publishing a new tier. Pool heads and Request
pins remain live. Original counter samples and `ROLE_KV_BLOCK moved` records
(Object, tiers, bytes and heat) show engagement; zero moves record zero. These
corpora have independent requests and no tool gaps, so the points do not measure
complete agent sessions. With independent copy engines disabled, the same
Move/Step borrows the drained compute device.

Flash declares fixed recurrent/history/index heads around append-owned state
inside its original bank layout. Its fault-on arm maps those heads and places
append blocks on GPU first touch. The PLE n-gram input uses the producer's
retained coherent source and faults at its original read dependency. Snapshot
restore backs the declared destination regions before its ordinary COPY. The
`rq3-faults-flash-{off,on}-sample20` pair changes only demand paging. Hardware
TLB miss collection still requires the device observer described above.

The hourly RQ3 batch uses a two-second source-arrival prefix, with one repeat
and unchanged input/output lengths, request timeouts and builder switches.
All five AgentX sample rows arrive at zero; their responses drain through the
ordinary closed-client path within the existing per-point end-to-end cap.
The source-arrival prefix does not terminate an in-flight response. Each point
still has its own fresh guest; an external interruption remains partial.

Lab allocates its 840-second point budget after filtering Flash-dependent
inputs: its eight single-model 27B points retain 105 seconds each. g485 keeps
hardware off/on pairs and scheduling triples together, admits whole groups
within 840 seconds, and puts deferred groups first in its next scheduled RQ3
batch. The native RQ3 allocation remains 840 seconds within its 900-second
envelope; main's 1800-second outer batch deadline and failure isolation remain.
RQ3 native groups precede pending baselines so Linux setup cannot consume their
whole allocation. Pending controls are admitted only with their full 840-second
cap inside the 1740-second point allocation of the existing 1800-second hourly
batch; the rest remain in `deferred_jobs` for later scheduled batches. Hardware
caps retain 70 seconds (90 for g485 27B copy-off), except Flash copy and budget
arms, which each receive 420 seconds and rotate as whole 840-second pairs.
Each mixed-chat arm gets 240 seconds, covering the
recorded 122.401/130.730-second setup plus original arrivals through 40 seconds.
A group that does not fit defers the rest, so smaller hardware groups cannot
repeatedly displace the scheduling triples. No per-request timeout, input/output
length, mechanism switch or point is removed. TERM retains ten seconds for cleanup.
Mixed chat keeps all five chat arrivals and all five agent requests; the two-second
source-arrival prefix applies only to the independent single-model hardware arms.

Matched Linux controls use the same roles: Flash chat beside a 27B agent, or
0.6B chat beside a Flash agent. They use the vLLM client environment; Strata's
server still uses its declared environment. Each MPS control starts one daemon
before either backend connects, with a shared pipe and priorities 0/1. The
Strata pack is attached once through data_disks; unused inherited artifacts
and the duplicate top-level disk are removed.

Figure extraction retains chat P99 TTFT separately from the mixed aggregate,
and independent agent requests/hour over the raw replay span through the last
answer. It does not turn these requests into complete-session jobs. Off arms
are available as controls only for the matching mechanism/model/corpus/SLO;
this includes both `no-priority` and `no-preemption` scheduling arms. The original
full-trace MPS/time-slice controls export the same fields from their original
`rq3-chat-06b` and `rq3-agent-27b` role IDs, retaining their distinct corpus.
Current budget measurements keep their own commit instead of acquiring an older
RQ1 budget row with the same point name. Historical RQ1 budget receipts remain
available when the current batch does not run that pair.
Matched Linux scheduling controls retain their own original boundaries.
Interrupted workers can still supply their retained window summaries, labelled
with their original partial state, exit code, censoring and missing outputs.

The 16:00/16:30 failures and every point's elapsed time are recorded in
`analysis/rq3-failures-20261203.md`. The allocation repair does not establish
that g485 startup fits: two historical mixed-chat setup observations were
122.401 and 130.730 seconds, above its 28-second execution slice. The next
scheduled batch must retain lease/build/submit timing and actual observations;
there is no new device measurement from this change. XSched's existing
`xsched-function-r3.json` and job remain cited without another baseline run or
an invented performance number. Mixed chat corpora and manifests remain Git
files with their original bytes.

Interrupted raw observations retain every planned request, including response
tokens and first-response times received before the window closes. Unfinished
completion/dispatch times are null; aggregate summaries retain their original
terminal-request scope and partial verdict.
