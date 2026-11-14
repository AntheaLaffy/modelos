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
