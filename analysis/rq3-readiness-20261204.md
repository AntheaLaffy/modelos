# RQ3 script and figure readiness, 2026-12-04

The reviewed failures are `20261204T040010Z-5a23ecb92-modelos-g485.json`
and `20261204T043017Z-962d087ed-modelos-lab.json`. Both retain their original
numbers and conditions. g485's MPS job exited 1 in 2.290 seconds; lab's eight
jobs exited 1 without request summaries. Lab's first guest log records
`Could not open '/dev/vfio/15': Device or resource busy`.
The repairs `0f14fb05f` (client environment) and `875638ef8` (QEMU lifetime)
are present in the reviewed source, `4850ff527`.

This change fixes the other matched controls' client environments, the Flash
control's incorrect Flash/Flash deployment and port collision, its absent MPS
daemon, duplicate pack attachment and unused inherited artifacts. The Flash
control now serves the existing 0.6B chat and Flash agent; the 27B control keeps
Flash chat and the 27B agent. Requests, checkpoints, SLOs and per-request limits
stay as declared. A failed RQ3 baseline whose scene has a later fix gets one
new attempt marker named by that scene's Git revision; the old marker stays.
Complete baseline receipts still use the existing reuse path.

The complete mixed-chat arrival trace is retained, including chat at 0 through
40 seconds. Chat arms have 240-second setup/traffic/cleanup caps, compared with
recorded mixed setup times of 122.401 and 130.730 seconds. Whole hardware pairs
and chat triples rotate through the existing 840-second native allocation;
deferred groups retain their queue order. No point is dropped. After pending
once-only baselines, four config-only dry batches cover all 22 native points
with point-cap sums 740, 420, 720 and 720 seconds. The merged runner preserves
main's 1800-second outer batch deadline and per-point failure isolation; pending
RQ3 native groups precede pending baselines so Linux setup cannot consume their
whole allocation; every remaining baseline retains its queued observation. Lab's eight 27B points keep
105 seconds each, totaling 840 seconds. These bounds do not assert GPU completion.

| Mechanism | Existing scene/source | Script and figure readiness |
|---|---|---|
| Cross-model VRAM budget | `rq3-budget-large-{off,on}-sample20`, RQ1-large | Both dry-run; RQ3 includes retained same-runner RQ1 figures with their original commits. Fixed-share off is its own control. |
| Runlist priority/preemption | `rq3-chat-{27b,flash}-{on,no-priority,no-preemption}-sample20` | Six dry-run; complete chat arrivals retained. Separate `chat_ttft_ms` P99 and `agent_requests_per_hour`; matched MPS/time-slice comparisons. Independent sampled requests remain requests, rather than full-session jobs. |
| Multiple copy engines | `rq3-copy-{27b,flash}-{off,on}-sample20` | Four dry-run; matching copy-off control, original switch and request lengths. |
| Access counters | `rq3-counters-{27b,flash}-{off,on}-sample20` | Four dry-run; matching counters-off control and original placement switch. |
| Replayable faults | `rq3-faults-{27b,flash}-{off,on}-sample20` | Four dry-run; matching faults-off control and original demand-paging switch. |
| 2 MiB pages | `rq3-pages-{27b,flash}-{off,on}-sample20` | Four dry-run; TPOT and original per-request page observations retained. GB100 TLB-miss collection remains the separately recorded missing runtime backend. |
| OS physical memory | `activation-modelos-{27b,flash}`, RQ2 | Both dry-run; RQ3 carries retained same-runner activation figures and matching baseline receipts without a second run or a changed timing boundary. |

Off controls match the mechanism, model, corpus and SLO scale. Scheduling uses
chat P99 and maximizes independent agent throughput. Window summaries survive
an interrupted performance worker with their original partial state, exit code,
censoring and missing-output fields. No missing measurement is filled with zero.

The published 27B payload at `qwen3.8-27b-nvfp4-image-v2/image.bin` has a
`MOSNAT01` version-2 transport header; its retained descriptor passes the current
`read_published` path. The header, native embedded schema and common directory
have different version fields. No Image is rewritten or copied by this task.

Host checks: all four os/models host/kernel-feature compile combinations and
the x86_64-unknown-none release role build pass. Seventy-two focused Python
checks cover submission, identity, replay, lifecycle, disk selection, figure
boundaries, control matching and repaired-baseline markers. Rust production and
test line changes are zero. Lab's unmodified suite dry-run resolves eight points;
its only missing-output notice is that dry-run produces no measurements.

Thirty of 32 direct scene dry-runs resolve on lab: 22 native RQ3 arms, four
matched Linux controls, two budget arms and two activation sources. The two
older full-trace Linux scenes require the existing g485-only
`rq3-xsched-chat-agent.jsonl` input; its symlink target and the vLLM/MPS
installation are absent on lab. g485 scheduling dry-runs bypass only that local
input inventory, retain the missing-path inventory, and start no device.
XSched's existing graph-capture failure and LithOS/libsmctrl's recorded masking
refusal remain explicitly attributed evidence, without performance numbers.

All host logs, inventories, dry configurations and scheduling-fixture receipts
remain under `/workspaces/.agent-state/coordinator/analysis/t-0528-lab-rq3-all-data/`.
The next regular coordinator batches supply GPU observations and mechanism
engagement; this task starts no GPU, guest or extra device workflow.
