# Historical layout snapshot — superseded by the maintenance inventory

# Repository layout, artifact audit and owner handoff

The tree below describes the committed organization. The residual list
separately describes moves that owners still need to apply; it does not claim
those moves happened. No other lane's artifacts were moved or removed by the
repo lane. Link-only repairs and new inventory documents leave their contents
and runtime paths intact.

## Current layout

```text
README.md                    project, status, build/boot/serve/test entrypoints
CONTRIBUTING.md               shared-checkout and evidence rules
AGENTS.md                    repository contract
docs/README.md               one-line index of every Markdown document
docs/user-instruction.md     operator words; governing source
docs/design.md               design entrypoint
docs/proposals/              design draft and review proposals (not governing design)
docs/test-plan.md            acceptance plan and test entrypoints
docs/test-results/<run-id>/  test reports and bounded evidence
docs/perf/                  measured controls, diagnostics and run manifests
docs/audit/                 engineering audits and bounded verification evidence
docs/megakernel/            framework qualification, native port and DPS tuning
docs/kernels/               production-kernel provenance and Linux baseline
docs/kernel-trim/README.md  trim status and reproduction
docs/kernel-trim/trim/      classification and direct-RM explanation
docs/kernel-trim/network.md  TCP specialization, source consumers and validation
docs/kernel-trim/formatting.md  file/dentry and user-VMA formatting source cuts
docs/kernel-trim/events.md  event/Netlink inputs and thermal-management source cuts
docs/kernel-trim/{controls,dispatch,genl,notifications}.md  later source-consumer cuts
docs/kernel-trim/{continuation,controls,dispatch,events,format,forks,genl,inventory,kho,logs,net,notifications,trim}/  checkpoint evidence
docs/minimal-serve/README.md         CPU serving status and reproduction
docs/gpu-serve/README.md     GPU reference and lane status
docs/gpu-serve/{l1,l2,kexec}.md       path-specific reports and adjacent L1 evidence
docs/related-work.md        navigation into the research audit
docs/research/              literature taxonomy, matrices and feasibility
docs/references/            original source material, kept distinct from analysis
kernel/sources.env         tested public-fork revision pins
kernel/configs/             current and reference profile configs
kernel/patches/README.md    canonical source and remaining integration-patch guide
kernel/kho/                 guest-only warm RAM continuity harness
kernel/                     build, boot, measurement and audit tools
serve/                      CPU runtime, client and model preparation
serve/gpu/                  stock Linux GPU reference tools
serve/gpu-l1/               RM recorder, symbolic trace and replay integration
serve/gpu-l1/launch/        recorded graph inputs and graph qualification tools
serve/gpu-l1/throughput/    fast TCP/gateway tools and frozen workload
serve/gpu-l2/               GSP/MMIO recording and replay integration
serve/gpu-kexec/            Linux-to-ModelOS experiments, with retained results/
serve/perf/                 ordinary-Linux benchmark and profiling harness
serve/megakernel/           DPS/framework adapters and qualification tools
serve/kernels/              production-kernel capture tools and licensed source copies
tests/                      test-lane runners and checks
```

`docs/design/` is reserved for Claude and is not currently present; the lane
draft is retained in `docs/proposals/design-draft.md` as provenance for the
coordinator-adopted design. `review-notes.md` is also committed and indexed as a proposal. The research taxonomy is already consolidated
under `docs/research/`, with `docs/related-work.md` as its stable entrypoint.
The original conversation remains at its governing reference path, now
indexed by [`docs/references/README.md`](../references/README.md); moving it would
break the operator record's inbound link.

Linux and NVIDIA source implementations belong in their public forks; this
repository holds pins, integration tools, configuration and bounded evidence.
Keep source checkouts under `/workspaces/src`, builds under
`/workspaces/build`, models under `/workspaces/models`, and large/raw traces
in the owning Workspace's existing trace directory. These are artifact
locations, not additional repositories or new services to create.

## Names and evidence

Use lowercase descriptive names with hyphens for new documents; `README.md`
is a directory's entrypoint. Keep established executable paths stable unless
the owning lane updates all consumers. Name run directories with a UTC
timestamp and purpose, such as `<YYYYMMDDTHHMMSSZ>-<profile-or-path>`;
retain original basenames within a run so hashes and audit trails stay clear.
Preserve existing fragment IDs when renaming linked headings. The fork
publication entry retains its [legacy anchor](../kernel-trim/README.md#public-fork-publication)
so concurrent lane documents and older bookmarks remain valid.

Evidence directories use `README.md` when they lack an entrypoint and
`evidence-index.md` beside an existing lane README/report. Inventories list
artifact bytes, SHA256 and the last content-changing repository commit;
that commit identifies the blob's provenance, not necessarily the experimental
source revision. The linked owner report/manifests retain source pins, exact
commands, environment, verdict and cleanup. Group related logs, measurement JSON,
inventories and config diffs by the run that produced them. Mark historical
failures and superseded trials; avoid treating `final` or `current` filenames
as immutable identifiers. Preserve original bytes and hashes when moving
evidence. Record large artifacts by location and hash instead of committing
their contents. Do not globally ignore `.log`, `.json`, `.tsv` or `.config`
files, since small evidence and resolved configs are intentional inputs.

## Navigation and artifact audit

Snapshot `f645cc7d2308` has 16 committed artifacts at least 1,000,000 bytes: 13 full TCP acceptance JSON records (19,024,462 bytes), the 1,615,121-byte matched-control boot log, 3,803,259-byte production inventory and 2,147,282-byte incomplete replay candidate. They are indexed below and remain owner-led externalization candidates.

The inventory records logical Git blob sizes, not build-directory, packed Git
storage or resident memory sizes; repeated blobs may be deduplicated by Git. Counts and hashes identify the snapshots in the linked indexes. Historical
evidence remains tracked; adding an ignore pattern would not remove it.

Six Kexec compatibility fragment IDs now cover the 21 previously broken
callers, including protected-design links, without editing the protected files.
Inventory rows link their exact Git blob and retain the digest for that content;
new mutable aliases do not silently invalidate old snapshots. The audit owner
has closed A11/A14 after rechecking these changes. The legacy timing fragment
also remains available after the corrected cache-state section was added. Historical external access issues
and verified primary-source alternatives are documented in the
[reference access guide](../references/README.md#access-and-alternate-source-navigation).

| Area | Observed review concern | Inventory / provenance |
| --- | --- | --- |
| L1 generated candidate | `serve/gpu-l1/normalized-candidate.json` is 2,147,282 bytes; deliberately incomplete, not an accepted general replay tape. Keep the accepted bounded workload plan separate. | [GPU evidence and generated-input inventory](../gpu-serve/evidence-index.md) |
| Trim checkpoint output | 55 raw/table artifacts total 2,043,156 bytes; largest is `mm-to-final-bloat.txt`, 574,114 bytes. Full symbol diffs, per-symbol measurements and build logs are owner candidates for external storage plus bounded summaries. | [Trim inventory](../kernel-trim/trim/evidence-index.md) |
| Network trimming output | 51 log/JSON artifacts total 472,191 logical bytes; largest is `serving-measure.json`, 69,539 bytes. Preserve final and pre-removal checkpoints separately; dense per-symbol JSON and full logs remain owner-reviewed externalization candidates. | [Network inventory](../kernel-trim/net/README.md), [source and consumer report](../kernel-trim/network.md) |
| Formatting source-cut output | 47 bounded config/source/log/measurement records total 121,034 logical bytes. Separate the VFS/VMA stages, final public-pin rebuild and compressed/full-ELF accounting; full preprocessing logs and before ELFs stay outside Git. | [Formatting inventory](../kernel-trim/format/README.md), [owner report](../kernel-trim/formatting.md) |
| Event-input source-cut output | 21 bounded source/consumer/log/measurement records total 117,751 logical bytes. Preserve both cuts, full-fork versus source-series sizes and public-pin checks. Full build products remain outside Git; dense JSON/full logs are owner-reviewed externalization candidates. | [Event-input inventory](../kernel-trim/events/README.md), [owner report](../kernel-trim/events.md) |
| Later trim source-cut output | Controls 22 / 125,250 bytes; dispatch 37 / 261,895; Generic Netlink 33 / 202,256. Preserve each source stage and full-fork versus export identity. | [Controls](../kernel-trim/controls/README.md), [dispatch](../kernel-trim/dispatch/README.md), [Generic Netlink](../kernel-trim/genl/README.md) |
| Fast TCP full requests | Snapshot `e99dc7430248`: 10 full acceptance JSON files exceed 1,000,000 bytes, totaling 14,591,444 bytes; the largest is 1,459,417 bytes. Two later fair-phase/persistent-session acceptance blobs also exceed 1 MB each and are indexed at their own content commits (12 at that later checkpoint; current count is above). All filenames, immutable hashes and sources are indexed. These repeat full request/token records; the serve owner should externalize durable raw blobs while retaining bounded metrics, numerical witnesses and manifests. | [GPU inventory](../gpu-serve/evidence-index.md), [public result](../gpu-serve/l1.md#final-clean-public-source-verification) |
| New CPU/retention inventory | Snapshot `4d29d15cb6a5`: retention metadata is 53 files / 5,459,381 bytes. Latest full CPU PASS is 072903Z, still at the exact 23-patch/d6deb5692 inputs. Reclaimed-input receipts, failed infrastructure attempts and suite-only retries remain distinct. Metadata does not contain compiled products. | [Latest suite](../../results/archive/docs/test-results/2026-11-01-072903Z-3482952/summary.md), [retention receipts](../../results/archive/docs/test-results/retention-index.md) |
| Kobject/thermal source-cut output | Snapshot `e0328dd12333`: 44 bounded records / 274,430 logical bytes, preserving three cuts, warm handover, matched fake-sensor controls and public-pin rebuild. C/Rust compressed size unchanged; service now 934,912 bytes. Physical thermal hardware and independent full 26-patch qualification are separate. | [Notification inventory](../kernel-trim/notifications/README.md), [owner report](../kernel-trim/notifications.md) |
| Test build output | Snapshot `d2951a8`: 523 committed non-Markdown artifacts total 5,287,358 logical bytes, including aliases, the recovered ENOSPC attempt and the complete passing retry. Failed and successful runs remain distinct. Preserve partial, failed and passing snapshots; full build/guest logs are owner-reviewed externalization candidates. | [Test navigation](../../results/archive/docs/test-results/README.md), [latest CPU summary](../../results/archive/docs/test-results/2026-11-01-summary.md) |
| Recorded graph inputs | 5 graph/fixture/oracle inputs total 424,565 bytes, including compiler payloads needed by the current image builder and independent expected values. Distinguish these pinned inputs from large raw trace archives; the owner decides any generator/storage migration. | [Graph input inventory](../../serve/gpu-l1/launch/README.md) |
| Minimal KHO receiver | Eight committed config/log/JSON records total 87,274 bytes. This is receive-only warm RAM evidence; later GPU K1/K2 results are recorded separately. | [KHO inventory](../kernel-trim/kho/README.md) |
| Performance outputs | 255 result artifacts total 9,763,440 logical bytes; 73 full server/console logs account for 7,378,486 bytes. Preserve curated metrics/manifests and startup failures; move unbounded logs/raw profiles only through the owner. | [Measured matrix](../perf/results/matrix.md), [aggregate inventory](../perf/results/evidence-index.md) and per-run inventories |
| L2 pruning output | Snapshot `4d29d15cb6a5`: 50 result artifacts / 2,337,489 logical bytes. BIF scalar replay leaves 177/193 messages and 57 opcodes; guards add 152 bytes, leaving 2,724,239 named RM text bytes (17.93% removed). BAR2 observation removes no dependency and keeps current roots/PDE values live. Preserve missing joint2 raw-source limits and historical derived records. Dense inventories remain owner-reviewed externalization candidates. | [Inventory](../../results/archive/experiments/gpu-l2/results/README.md), [current owner scope](../gpu-serve/l2.md#continuation-bar2-page-table-bridge-observation) |
| Framework qualification and tuning | Snapshot `f645cc7d2308`: direct qualification 365,906 bytes; tuning/native gate 152 records / 2,503,959 bytes. Stock TMA tuning 740.884 tok/s and compatible same-cubin 546.170/550.292 OS pair have separate binary/ABI boundaries. Full logs/repeated arrays are owner-reviewed externalization candidates; exact script, cubin and config bindings must survive moves. | [Qualification](../megakernel/evidence-index.md), [tuning/native inventory](../megakernel/optimization/evidence-index.md), [matched gate](../megakernel/optimization/native.md) |
| Production-kernel evidence | Snapshot `f645cc7d2308`: direct source/capture/native records total 4,021,090 bytes; results total 357,051. `docs/kernels/inventory.json` alone is 3,803,259 generated bytes and is an externalization candidate; retain bounded exact module/function bindings and provenance. Native copy passes, attention fails; full Qwen/OS attribution remains unqualified. Copied upstream source/licenses are source inputs. | [Direct inventory](../kernels/evidence-index.md), [results](../../results/archive/docs/kernels/results/README.md), [native limits](../kernels/NATIVE.md) |
| New Kexec experiments | Live functional records 33 / 1,268,616 bytes; DPS 26 / 1,216,565; matched reconstruction 38 / 302,666. Full boot logs/repeated arrays/configs stay owner-reviewed; actual binaries and physical snapshots stay external. | [Live inventory](../../results/archive/experiments/gpu-kexec/runs/resident/evidence-index.md), [DPS](../../results/archive/experiments/gpu-kexec/runs/dps/evidence-index.md), [matched reconstruction](../../results/archive/experiments/gpu-kexec/runs/linux-handoff/results/evidence-index.md) |
| Buddy-free RAM and source-sync output | Buddy experiment: 29 artifacts / 1,301,749 bytes, including five lossless gzip PFN bitmaps (~2 KiB each, 2 MiB decoded each), source configs and full logs. These bounded bitmap snapshots are intentional evidence, distinct from VM disks/builds/raw traces. Official source-sync unit/integration: 11 artifacts / 128,767 bytes; no kernel-suite claim. | [Buddy inventory](../../results/archive/experiments/gpu-kexec/runs/buddy/evidence-index.md), [CPU sync inventory](../gpu-serve/l1-cpu-source-sync/README.md) |
| K1 request-state output | 33 committed config/log/JSON/CSV/text records total 161,059 logical bytes. Full raw archives and 58,786,824-byte physical checkpoints remain on the PVC; bounded samples retain failed-control and timing boundaries. | [Request-state inventory](../../results/archive/experiments/gpu-kexec/runs/request-state/results/evidence-index.md), [owner result](../../results/archive/experiments/gpu-kexec/runs/request-state/results.md) |
| Whole-path golden input | `docs/gpu-serve/l1-throughput-reference.json` is 316,083 bytes of generated CPU references for three shapes, distinct from runtime results. Keep seeds, input IDs and oracle provenance with the protocol; the owner decides any generator/storage migration. | [GPU evidence inventory](../gpu-serve/evidence-index.md), [protocol/control report](../gpu-serve/l1.md#throughput-recovery-whole-path-protocol-and-same-arithmetic-control) |
| Latest selected-backend continuation | 24 records / 1,454,875 bytes, including all six positive and one malformed-cursor guest. Preserve genuinely resumed versus recomputation-control tokens and planned-handoff limits; full logs/arrays remain owner externalization candidates. | [Continuation inventory](../../results/archive/experiments/gpu-kexec/runs/continuation/evidence-index.md), [owner result](../../results/archive/experiments/gpu-kexec/runs/continuation/README.md) |
| Client-visible TCP recovery | 33 records / 3,008,306 bytes: six measured guests, preflight, actual client events and full token/ACK results. Preserve replay/generation checks, Linux comparator and all pause/completion boundaries. Full logs and arrays are owner-reviewed externalization candidates. | [TCP evidence inventory](../../results/archive/experiments/gpu-kexec/runs/tcp/evidence-index.md), [owner result](../../results/archive/experiments/gpu-kexec/runs/tcp/README.md) |
| Reference export | The original conversation is 157,776 bytes of source material, not build output. Preserve its contents and governing link. | [Reference inventory](../references/README.md) |
| Compiler/model/disk/trace outputs | No currently tracked path matches `.gitignore`; no tracked model, VM disk, compiled binary or trace archive was found. The former test wrapper has been removed; no vendored QEMU executable is tracked. | Ignore-rule and tracked-file checks; [GPU inventory](../gpu-serve/evidence-index.md) records raw traces outside Git |

Full compiler logs, dense symbol diffs and unbounded candidate/measurement
dumps should go to the owning Workspace's existing artifact locations, which
are already excluded when placed under the ignored root build/artifact/trace
directories. Owners decide the bounded excerpts needed for review and update
their generators/consumers before migrating. Do not globally hide evidence
JSON/logs or untrack another lane's files. No change to `.gitignore` is needed
to conceal these historical records; this audit reports them explicitly.

## Per-owner residual moves

| Owner | Files now | Move or disposition on the owner's next turn |
| --- | --- | --- |
| Trim | `docs/kernel-trim/trim/*-boot.log`, `*-build.log`, `lifecycle-before-fix.log`, `*-measure.json`, `*-entry.json`, `*-groups.json`, `*.tsv`, `*-bloat.txt` | Move into `docs/kernel-trim/evidence/<checkpoint-or-run>/`, grouped by the recorded source/profile. Add artifact indexes and update the trim report, classification/direct-RM links and root/index links. Keep explanatory `classification.md` and `direct-rm.md` under `trim/`. |
| Trim | `docs/kernel-trim/logs/*`, `inventory/*`, `forks/*`, `continuation/*`, `net/*`, `format/*`, `events/*`, `controls/*`, `dispatch/*`, `genl/*`, `notifications/*` evidence, `measurements.tsv` | Consolidate into the corresponding evidence run or a labeled baseline/publication/NV-test run; preserve TSV-to-log mapping, source equivalence, final/pre-removal distinctions and inventories. Keep `network.md` as the explanatory entrypoint. Review dense per-symbol JSON/full logs for externalization; update measurement and runner consumers before moving paths. |
| Trim | `kernel/configs/modelos-cut-entry*.config`, `modelos-trim-core*.config`, `modelos-trim-final*.config`, `modelos-trim-mm*.config`, `modelos-trim-gpu.config` | Review against still-supported build commands. Retire superseded profiles to Git history or `configs/history/<checkpoint>/`, updating callers and reproduction docs. Keep `baseline.config`, `tiny.config` and current CPU/Rust/NVIDIA configs at active paths; coordinate any shared serving dependency before moving it. |
| Trim | Public fork source and `kernel/patches/README.md` | Source publication, network integration and the stale source-link repairs are complete. Keep tested rebuild pins distinct from later live branch heads; the trim report does not accept untested GPU changes. Do not recreate deleted source copies here. The distinct opt-in `modelos.nv_test=1` hardware PASS still needs serve-owner evidence. |
| Serve / L1 | `kernel/patches/serve-*`, `serve/build.sh`, `serve/sources.env` | The active application now comes from the public fork and source pin; the local serve patches are historical. Retire/archive those paths only after updating historical callers and preserving commit-based reproduction; do not reintroduce a second active source stack. |
| Serve | `docs/minimal-serve/{boot.log,tests.log,host-check.json,reference.json,results.json,config-diff.txt}` | Move to `docs/minimal-serve/evidence/<recorded-run>/` with an index. Update report links and the report-output paths in `serve/prepare_model.py`, `serve/check_host.py`, `serve/client.py` and any test consumers before changing destinations. |
| Serve / L1 | `docs/gpu-serve/reference-*`, `l1-*`, and `serve/gpu-l1/normalized-candidate.json` | Group stock-reference, recording, ablation, probe, replay, TCP and graph and multi-CTA evidence into separate indexed runs. Keep the historical finite-Graph preference scoped to that decoder. Clean-public fast TCP now passes 13,784 outputs with SLO tails; a later fair-turn/persistent-session private candidate passes 304 requests and 13,852 outputs with all observed SLOs met, while its new public d6deb5692 rebuild/CPU gates remain pending. Group the thirteen >1-MB full acceptance JSON blobs separately from curated counters, numerical witnesses and reports before owner-led externalization. Review the 2.15-MB incomplete candidate for externalization while keeping the accepted workload plan reviewable. Resolve A17 by locating exact accepted image/ELF/config bytes and manifests, or freeze a new named acceptance; a later mutable build cannot substitute for the old artifacts. A18 also requires a paged-KV negative oracle that rejects wrong-page selection; executing the current permutation fixture does not close that qualification. A12 also records the missing standalone parallel-generator output directory: the ordered `prepare.sh parallel` recipe succeeds; the owner must document or initialize that standalone prerequisite. Update producer paths and links; raw L1 traces stay under `/workspaces/traces/l1/`. |
| L2 | `serve/gpu-l2/results/`, `docs/gpu-serve/l2.md` and PVC captures | Group independent/composed ownership, firmware, actual dispatch, constrained FIFO replay, crash-buffer removal and observed/unqueried table cuts by exact profile. Latest 17.94% named-text reduction is not whole-driver removal or a proof the rest is required. Preserve the reduced crash-diagnostic capability, failed default-VAS/heartbeat controls and exact section/family definitions (A13). Externalize full inventories only with current binary/source guards and links; raw tapes stay external. RM-free bootstrap and fault recovery remain open. |
| Kexec | `serve/gpu-kexec/results/*`, `experiments/{pat-transfer,request-state,linux-handoff,resident,dps,buddy,continuation,tcp}/`, configs and reports | Keep reconstruction, live instance, source-free RAM capacity, Request continuation and external TCP recovery as separate experiments. The new six-arena continuation passes 1,968 genuinely resumed tokens and malformed-cursor rejection; its console boundary is not the later bounded TCP recovery or a best-tuned Linux live-upgrade comparison. Retain all samples, failed controls, exact cursor/serial rules and 100-ms host-clock limits. The later same-core TCP control validates reconnect, ACK/replay and generation checks on both substrates; verbose boot/retry differences and 2.560/2.860-s completion medians do not establish a 1.3x overall win. Old in-use DMA/control pages remain protected; reusable RM lifecycle, arbitrary-failure/Job recovery and production service acceptance remain open. Move full boot/array/config artifacts only with immutable indexes and updated consumers. |
| Design proposal lane / Claude | `docs/proposals/*`; protected design/operator files | Only Claude reconciles governing decisions by targeted edits. Preserve proposal snapshots and the distinction between selected DPS qualification, broader-input rejection, production BF16 numerical failure, live data-plane versus reusable lifecycle, and matched best-system OS acceptance. The repo lane reports current evidence and does not close design or audit findings. |
| Test | `docs/test-results/*`, dated aliases, `*/evidence/` logs and `*-retention.json` | Full CPU acceptance covers the 23-patch export and d6deb5692 service; the new 26-patch notification/thermal export needs its separate full-suite result. Preserve earlier publication/static failures and later ENOSPC/unit-only scopes. Move duplicate full build logs and compact retention metadata only with stable hashes, source/cleanup receipts and updated consumers. Foreign thermal/source WIP is not qualified by these committed results. |
| Performance | `docs/perf/results/<run>/`, `serve/perf/` and raw profiles | Keep measured Linux baselines, diagnostic profiles and failed numerical/startup runs separate. Reduce full logs/profiles through the harness owner with hashes and durable external storage. Publish corrected actual-submit TTFT, half-open offered windows and clipped interval-union accounting separately from historical data (A07–A09). The fast native TCP SLO matrix and production BF16 baseline have separate engine/numerical contracts; no same-engine/strongest-engine OS advantage follows from comparing them. |
| Audit | `docs/audit/` and bounded evidence | A02 is independently closed at 91236bd by full default CPU reproduction. Root/index/layout now include later exact CPU, protocol and recovery evidence; A10 remains partial until the protected design owner reconciles its part. Preserve A13 section labels, A17 artifact availability, A18 oracle, A19 receiver and A20 script bindings, and A21 capture identity findings until independently resolved. No later inventory or source change alone closes a finding. |
| Megakernel | `docs/megakernel/{results,optimization,native,builds,batching}/`, `serve/megakernel/` | Keep narrow six-case tuning/OS pairs separate from actual 53-input service eligibility: static/parallel DPS 51/53 and FP32-final-logits 50/53 are rejected on that corpus. Preserve complete witnesses and precision controls without inventing a root cause. Batched/long-context references and implementation remain work in progress. Exact script/extension/cubin/config provenance and A19/A20 bindings must survive owner-led externalization of full logs and repeated arrays. |
| Production kernels | `docs/kernels/{results,inventory.json,families.json}`, provenance/native reports and `serve/kernels/upstream/` | Review the 3.8-MB generated inventory for indexed external storage while retaining exact module/function/ABI/resource and license provenance. Copied source/license files remain in the source area. Native small-copy passes; exact attention fails, and unchanged BF16 baseline fails the short FP32 gate. Do not promote single-operator success to Qwen/OS acceptance. A21 closure requires independently verified exact identity or explicit ambiguity. Group capture, baseline, stock runtime-text check and failed native attempts separately; update generators and links together. |
| Repo | Research taxonomy, references and document indexes | Research consolidation is complete; reference contents remain at stable paths with a provenance index. Maintain document/evidence indexes and links as owners land moves; no research/source facts were rewritten by this cleanup. |

The handoff changes organization only. An owner decides how to implement its
move safely; this list does not prescribe its technical investigation,
backend, model division or validation schedule. Keep `docs/user-instruction.md`
under the operator-words rule and never add this plan or lane briefs there.
