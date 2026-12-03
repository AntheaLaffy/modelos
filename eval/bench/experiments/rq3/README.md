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

The budget pair uses exactly `rq1-large-count-2-modelos-sample20`'s traffic and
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

The remaining Flash pairs need independent state ownership before a scene can engage them:

- **Flash counter-driven KV blocks.** The 27B's demand tail now supplies
  independent block Objects to a heat-ranked placement table. Its owner uses
  COPY plus original-VA remap while retaining live Requests and the pool heads.
  Flash's fixed bank layout below still supplies no independent tail blocks,
  so it has no counter pair yet.
- **Flash first touch.** `models/src/activation/implementation.rs::state_layout`
  exposes the composed allocation with `kv_stride: 1` and the model uses the
  default `state_layout_for_tokens`. Its actual
  `models/src/flash/state/allocation.rs::StateLayout` has repeated fixed banks,
  each containing GDN, PLE, main Q8/scales/pooling state and optional draft state.
  `StateFrame::reset` also writes every byte of a selected bank before use.
  A demand-range declaration alone would therefore touch the full bank at reset.
  The missing geometry is the original kernel's sparse state regions within
  those fixed banks, together with initialization of fixed/used state rather
  than the whole bank. Original Q8/scales/page tables, recurrent initialization,
  draft state and reset/Commit/snapshot behavior must follow that same view.

The `rq3-counters-27b-{off,on}-sample20` pair keeps the 27B fault-on scene's
traffic and demand backing. Only `--disable-counter-placement` differs. Original
counter samples and `ROLE_KV_BLOCK moved` records (Object, tiers, bytes and heat)
show whether a point engaged placement; a point with zero moves records zero.
The corpus has independent requests and no tool gaps. Full-session tool-call
behavior is not measured by these points. The Flash counter and fault pairs
have no scene yet. The page and 27B-fault
scenes are ready for coordinator execution; hardware TLB misses require the
device observer.

The hourly RQ3 batch uses a five-second source-arrival prefix and a five-second
client observation timer, with one repeat and unchanged input/output lengths.
All five AgentX sample rows arrive at zero, so an arrival prefix alone does not
bound the closed-client replay. The timer retains interrupted snapshots; these
remain partial and do not pass the full-run completion checks. Each of the
eighteen hardware points has a 46-second build/queue/boot/traffic/cleanup cap:
828 seconds under the original 900-second batch bound. The suite divides the
840-second point budget by the scheduled point count. XSched's existing
`xsched-function-r3.json` and job are cited as a function-failure receipt,
without retrying that baseline or supplying a performance number. The point
remains named in the suite's reused receipts. Mixed chat corpora and manifests
are regular Git files so lab uses the original bytes too.

Interrupted raw observations retain every planned request, including response
tokens and first-response times received before the window closes. Unfinished
completion/dispatch times are null; aggregate summaries retain their original
terminal-request scope and partial verdict.
