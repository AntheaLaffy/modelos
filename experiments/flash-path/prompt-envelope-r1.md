# What existing QMD timing can establish

Advisor order027f9991 asks for ModelOS GPU kernel union from qmd-timing-r1
against Strata's113–118ms. This offline reduction uses existing evidence
only. **The ModelOS trace does not contain that kernel union.** Its140QMD
marks are completion boundaries around Expert phases, not the start/end of
each of6389–6688launches. Reporting their duration as active kernels would
turn copy/dispatch/dependency waits into compute time.

The actual sources make the distinction explicit: prefill-share.h's
prefill_qmd_stamp attaches a FREE secondary completion release;
prefill.c's prefill_share_qmd_mark uses the current chain tail. The three
boundaries are route completion, input quantize completion and final
down/fixup completion. Only phase duration aggregates are logged at PF0;
no per-kernel starts or complete raw timestamp array survives in this job.
The fourth boundary is the ordered CE release after CPU output H2D.
Older diagnostic adjacent-completion deltas also include intervening work,
so they cannot manufacture the missing kernel starts.

## Existing ModelOS envelopes

All values below are milliseconds from the five PF0 prompts in
`/workspaces/modelos/jobs/bench-flash-qmd-timing-r1/guest/eval-boot.log`.
The Expert GPU envelope is the paired G1-G0 sum, including streamed copies
and dependencies before CPU output join. Expert wall covers through the
CPU output join. Residuals are arithmetic boundaries, not kernel categories.

| Rows | Whole prompt | Expert GPU envelope | Expert wall envelope | Prompt minus GPU envelope | Prompt minus wall envelope |
|---:|---:|---:|---:|---:|---:|
|157|419.630|189.142|252.368|230.488|167.262|
|157|395.487|179.717|212.872|215.769|182.614|
|153|395.553|201.203|222.569|194.350|172.984|
|141|370.091|173.579|218.355|196.512|151.736|
|154|378.181|150.505|201.156|227.676|177.024|
|Mean|391.788|178.829|221.464|212.959|170.324|

There are230valid paired Expert samples. The141-row prompt additionally
has14.046528ms of unpaired wall time; its full wall envelope remains in
this table. The actual GPU kernel union is **unavailable**, recorded as null
in retained `dma/prompt-envelope-r1-analysis.json`, not zero or178.829ms.
Neither “GPU waiting” nor “slower kernels” follows from these ends alone.

For context, fullr1 means are408.931790ms prompt,180.886829ms paired GPU
Expert envelope and228.938253ms wall, leaving228.044962/179.993538ms.
Fullr2 means are340.145045,153.842362and188.718054ms, leaving
186.302684/151.426991ms. The remainder includes dense/routing/combine,
owner issue/staging, PLE, draft and waits; it is not pure dense arithmetic.
Different routes/outputs and share decisions remain explicit. These logs
localize substantial cost outside the Expert envelope but do not distinguish
its active kernels from idle gaps without missing start/end observations.

## Existing Strata activity, cold occurrences

The same retained matched-clock-r1 analysis has actual CUPTI start/end pairs.
Using the first occurrence of each prompt (records1,3,5,7,9), rather than its
later timed repeat, yields the following observed union:

| Actual input / conditioned rows | Kernel union ms | Copy union ms | Complete copy bytes |
|---|---:|---:|---:|
|158/157|118.270027|171.205370|8,360,305,352|
|158/157|117.417983|151.507145|7,381,459,656|
|154/153|116.565800|142.088810|6,920,689,256|
|142/141|113.772467|114.649230|5,582,624,072|
|155/154|117.435750|143.161775|6,967,409,280|

These are definite inner measured-clock brackets of engine.generate to
first native token, including final decode, not pure prefill or production
HTTP latency. Instrumentation expands wall time to seconds and serializes
issue; the source activity file has a truncated tail, with its fifth later
repeat absent. They are observed activity unions with the existing capture
limitations in [matched-clock-r1.md](matched-clock-r1.md). Copy bytes include
all kinds in that window, unlike ModelOS's streamed-Expert counter.

The seventeenth audit withdraws47garbled historical jobs, including24.96ms
c4 decode and the old E1 serving rows. They are not a performance target or
a regression to recreate. Cold Strata HTTP is about234ms, not the warm213ms
table; c4 must compare whole-span with whole-span (about138.8tok/s Strata),
or decode with decode (147.7tok/s). Existing raw evidence stays. The next
ordered work is the fixed2K/8K prompt pair and a larger-context original
Image capture alongside the unfinished prefix ownership/tiers. No extra
instrumented GPU job is submitted to fill in an unobserved union.


## Owner rendezvous: measured envelopes and the design gap

The actual short-prompt path posts **49 runs per prompt**. Fourteen textual
wait sites are not fourteen dynamic waits. The retained uninstrumented
counters give these means, in milliseconds:

| Job | Whole prompt | Inside submit | Outside submit | Descriptor bind | Complete wait | CPU share inside submit |
|---|---:|---:|---:|---:|---:|---:|
|full-r1-c1|408.931790|388.563700|20.368091|0.662956|313.803163|74.196895|
|full-r2-c1|340.145045|327.527867|12.617178|0.684087|276.983237|50.147159|

`prefill_submit` starts before publication and includes CPU share, GPU
execution, dependencies and polling. `complete_wait` also includes actual
GPU work; CPU share runs while GPU work is pending. Bind time is contained
in outside-submit time. None of these columns is a pure kernel union, and
neither their difference nor their sum measures 200 ms of owner overhead.
The complete per-request reduction is retained in lane
`owner-wait-boundary-r1.json`, from the original guest logs.

The design's device-decided resident Join remains unimplemented by this
CPU-grouped prompt walk. There is a concrete existing-program path: the
original annotated Strata binary contains GPU count/scan/place, native
activation quantization and fused native Expert entries. These construct
the routing counts, offsets, slot/src and tile list on the GPU, then read
per-Expert blob pointers. The read-only ELF catalogue in lane
`original-fused-kernels-r1.json` finds 22 relevant existing entries; native
Expert parameters occupy 1144 bytes, exceeding this host adapter's current
1024-byte argument buffer. Reuse therefore requires its actual ABI and
backing/placement leases, not a renamed CPU loop or a new device kernel.
This source finding is not a performance result or an activated new path.

The first fixed 2048/1 and 8191/1 attempt built successfully but failed
before starting a guest: an extra top-level `boundary` became a capability
client configuration, which lacked `client_environment`. The real Strata
client environment exists. The corrected retry has only `strata_baseline`
at top level, passes the actual freezer, and reuses the canonical build;
no extra build or five-request c1 scene is required. Raw failed evidence
remains under `bench-flash-long-pair-r1-strata`. No long-prompt number or
CWD performance gain follows from that failed preparation.


The corrected r2 attempt completed Strata's **2048-input / 1-output** cold
cell: HTTP TTFT **1364.437299 ms**, with the untimed reference afterwards
and public prompt cache disabled. This valid individual cell is retained
in `bench-flash-long-pair-r2-strata/strata-baseline/http-matrix.json` even
though the whole job failed on its next cell. It is one sample, not a median
population or a ModelOS comparison.

The 8191-token cell was rejected before inference. The production server
reserves `CTX_SLACK = 8` (`serve/server.py:255`, room calculation at 4640),
so 8192 context permits **8183 input + 1 output + 8 slack**. The next fixed
comparison uses actual 8183 on both sides; it changes no engine admission
rule or context allocation. Only the three still-unmeasured cells are
queued: ModelOS 2048/1, Strata 8183/1 and ModelOS 8183/1, each in its own
engine boot. The completed Strata 2048 cell is not repeated. Their metadata
uses separate long-prompt identifiers so one-output diagnostics cannot
replace the ordinary ShareGPT floor.
