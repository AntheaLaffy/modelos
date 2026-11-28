# RQ3 paired large-model scenes

These are component ablations, not additional external baselines. Run each name
through `./modelos bench run <scene> --dry-run`; the coordinator owns GPU execution
and must enforce the operator's 1200-second end-to-end bound, including boot.
The shared runner's previously reviewed timeout loop is not itself proof of that
bound. Keep timeout and refusal receipts; preparation does not establish completion.

`eval/traces/rq3_sample20.py` writes these scenes and two immutable mixed corpora.
Old corpora and scenes are unchanged. Each pair differs only in `build_options`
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
(`os/image/activation/resources.rs::KvLayout::within`). Flash's graph and native
bank layouts both set `kv_stride:1` (`models/src/activation.rs`, Flash state_layout),
and it does not override the default `state_layout_for_tokens` in
`os/model/activation.rs`: the query returns the same layout orCapacity. There is
no growing plane stride/tail for `KvTail` to declare. No dummy faults pair is
listed, and no builder/runtime feature plumbing is added for a non-engaged path.
Access-counter-driven placement and2MiB pages likewise have no independent
off/on switch yet; neither can honestly supply an ablation bar.

Dry-run and focused adapter checks are setup evidence only. Frozen experiment
claims, paper prose, model/device code and coordinator runner remain untouched.
