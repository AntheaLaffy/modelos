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

Faults are currently **not ablatable** on these Images. The27B's fixed recurrent
GDN prefix breaks whole K/V-plane geometry, so `KvTail::from_layouts` in
`os/gpu/page_tables/demand.rs` returnsNone and the KV stays backed whole
(`os/memory/state/layout.rs::KvLayout::within`). Flash's graph and native
bank layouts both set `kv_stride:1` (`models/src/activation.rs`, Flash state_layout),
and it does not override the default `state_layout_for_tokens` in
`os/model/activation.rs`: the query returns the same layout orCapacity. There is
no growing plane stride/tail for `KvTail` to declare. No dummy faults pair is
listed, and no builder/runtime feature plumbing is added for a non-engaged path.
Access-counter-driven block placement still has no off/on scene.

The `rq3-pages-{27b,flash}-{off,on}-sample20` pairs use the original single-model
floor scenes unchanged except for `build_options`. `--disable-large-pages` selects
4 KiB leaves in both ordinary and first-touch managed mappings; the default uses
aligned 2 MiB bodies with 4 KiB tails. Small-page table pages share charged slabs
so model-sized mappings fit the existing Object record budget. Allocation
alignment, transfer chunks, physical data and inherited firmware/bootstrap PTEs
are unchanged. Each arm builds through the same builder and its feature-aware
reuse receipt. Compare original per-request time/token and completion records;
inspect actual serving-weight PTEs before reporting page engagement. The current
client has no hardware TLB-miss observer, so that metric remains absent.
The four committed page scenes are the runner inputs; no additional generator
or configuration layer is needed.

Dry-run and focused adapter checks are setup evidence only. Frozen experiment
claims, paper prose, model/device code and coordinator runner remain untouched.

The remaining four pairs need state ownership work before a scene can engage them:

- **Counter-driven KV blocks, both models.** `os/memory/access.rs::Usage`
  aggregates a whole Object. `StateCounter` aggregates each declared view's
  intersection with an Object; it has no per-counter-granule placement row.
  `os/engine/image_activation/lifecycle.rs::request_room` reads `Heat` only to
  reorder whole idle Instances. `Resources::park_state` in
  `os/image/activation/resources/owner/retained.rs` saves the whole state after
  detach, then unmaps it. It does not move selected blocks while retaining the
  Instance. The missing action is a charged block placement/heat table consumed
  between Steps, with the original COPY completion and MMU remap at the same VA.
  `os/memory/state/kv.rs::Pins::take` currently pins every pool extent for each
  Request; a block move must preserve those Requests and their Commit state
  while ending their physical mapping borrows. `ObjectMemory::begin_move`
  currently requires no pins. An off switch on `coldest_first` would measure
  whole-Instance parking rather than the frozen block-placement experiment.
- **27B first touch.** `models/src/qwen3_5/state.rs::Layout::for_tokens`
  places fixed convolution/recurrent/history/hidden state before attention and
  MTP K/V planes, with final page padding. `StateLayout` in
  `os/model/activation.rs` carries total bytes and one stride, without that
  fixed prefix or explicit plane count. `KvTail::from_layouts` requires whole
  uniform planes at offset zero, so `KvLayout::within` keeps this backing whole.
  The missing geometry must keep the fixed state backed and initialized, and
  retain the Image envelope's plane strides for sparse K/V heads/tails through
  binding, snapshot, park and wake. The existing `Declared`/`Tail`, fault-ring
  routing and replay owner remain the mechanism to use.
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

These four pairs have no new scene here. The four page scenes are ready for
coordinator execution; hardware TLB misses still require the device observer.
