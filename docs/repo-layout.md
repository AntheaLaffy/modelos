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
docs/kernel-trim/{controls,dispatch,genl}.md  later source-consumer cuts
docs/kernel-trim/{continuation,controls,dispatch,events,format,forks,genl,inventory,kho,logs,net,trim}/  checkpoint evidence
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
indexed by [`docs/references/README.md`](references/README.md); moving it would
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
publication entry retains its [legacy anchor](kernel-trim/README.md#public-fork-publication)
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
[reference access guide](references/README.md#access-and-alternate-source-navigation).

| Area | Observed review concern | Inventory / provenance |
| --- | --- | --- |
| L1 generated candidate | `serve/gpu-l1/normalized-candidate.json` is 2,147,282 bytes; deliberately incomplete, not an accepted general replay tape. Keep the accepted bounded workload plan separate. | [GPU evidence and generated-input inventory](gpu-serve/evidence-index.md) |
| Trim checkpoint output | 55 raw/table artifacts total 2,043,156 bytes; largest is `mm-to-final-bloat.txt`, 574,114 bytes. Full symbol diffs, per-symbol measurements and build logs are owner candidates for external storage plus bounded summaries. | [Trim inventory](kernel-trim/trim/evidence-index.md) |
| Network trimming output | 51 log/JSON artifacts total 472,191 logical bytes; largest is `serving-measure.json`, 69,539 bytes. Preserve final and pre-removal checkpoints separately; dense per-symbol JSON and full logs remain owner-reviewed externalization candidates. | [Network inventory](kernel-trim/net/README.md), [source and consumer report](kernel-trim/network.md) |
| Formatting source-cut output | 47 bounded config/source/log/measurement records total 121,034 logical bytes. Separate the VFS/VMA stages, final public-pin rebuild and compressed/full-ELF accounting; full preprocessing logs and before ELFs stay outside Git. | [Formatting inventory](kernel-trim/format/README.md), [owner report](kernel-trim/formatting.md) |
| Event-input source-cut output | 21 bounded source/consumer/log/measurement records total 117,751 logical bytes. Preserve both cuts, full-fork versus source-series sizes and public-pin checks. Full build products remain outside Git; dense JSON/full logs are owner-reviewed externalization candidates. | [Event-input inventory](kernel-trim/events/README.md), [owner report](kernel-trim/events.md) |
| Later trim source-cut output | Controls 22 / 125,250 bytes; dispatch 37 / 261,895; Generic Netlink 33 / 202,256. Preserve each source stage and full-fork versus export identity. | [Controls](kernel-trim/controls/README.md), [dispatch](kernel-trim/dispatch/README.md), [Generic Netlink](kernel-trim/genl/README.md) |
| Fast TCP full requests | Snapshot `e99dc7430248`: 10 full acceptance JSON files exceed 1,000,000 bytes, totaling 14,591,444 bytes; the largest is 1,459,417 bytes. Two later fair-phase/persistent-session acceptance blobs also exceed 1 MB each and are indexed at their own content commits (12 total now). All filenames, immutable hashes and sources are indexed. These repeat full request/token records; the serve owner should externalize durable raw blobs while retaining bounded metrics, numerical witnesses and manifests. | [GPU inventory](gpu-serve/evidence-index.md), [public result](gpu-serve/l1.md#final-clean-public-source-verification) |
| New CPU/retention inventory | Snapshot `e99dc7430248`: 996 non-Markdown test artifacts total 13,480,444 logical bytes. Retention metadata alone is 43 files / 3,925,189 bytes; it inventories reclaimed inputs rather than containing them. Failed source-publication runs and passing older inputs are separate. | [Test navigation](test-results/README.md), [retention receipts](test-results/retention-index.md) |
| Test build output | Snapshot `d2951a8`: 523 committed non-Markdown artifacts total 5,287,358 logical bytes, including aliases, the recovered ENOSPC attempt and the complete passing retry. Failed and successful runs remain distinct. Preserve partial, failed and passing snapshots; full build/guest logs are owner-reviewed externalization candidates. | [Test navigation](test-results/README.md), [latest CPU summary](test-results/2026-11-01-summary.md) |
| Recorded graph inputs | 5 graph/fixture/oracle inputs total 424,565 bytes, including compiler payloads needed by the current image builder and independent expected values. Distinguish these pinned inputs from large raw trace archives; the owner decides any generator/storage migration. | [Graph input inventory](../serve/gpu-l1/launch/README.md) |
| Minimal KHO receiver | Eight committed config/log/JSON records total 87,274 bytes. This is receive-only warm RAM evidence; later GPU K1/K2 results are recorded separately. | [KHO inventory](kernel-trim/kho/README.md) |
| Performance outputs | 255 result artifacts total 9,763,440 logical bytes; 73 full server/console logs account for 7,378,486 bytes. Preserve curated metrics/manifests and startup failures; move unbounded logs/raw profiles only through the owner. | [Measured matrix](perf/results/matrix.md), [aggregate inventory](perf/results/evidence-index.md) and per-run inventories |
| L2 pruning output | Snapshot `463281f592aa`: 36 result artifacts total 1,700,264 logical bytes; largest remains `catalog-bloat.txt` at 223,992. Keep composed lifecycle, firmware-profile and actual dispatch records distinct from old independent variants and metadata observations. Dense inventories/full bloat remain owner externalization candidates. | [L2 inventory](../serve/gpu-l2/results/README.md), [owner report](gpu-serve/l2.md) |
| Framework qualification and tuning | Snapshot `e99dc7430248`: direct qualification 256,495 bytes, builds 120,205, native inputs 326,763, run outputs 806,013, tuning 1,321,984. Full logs/configs and repeated numerical arrays are owner-reviewed externalization candidates; exact cubin/config/script binding must survive any move. | [Qualification inventory](megakernel/evidence-index.md), [builds](megakernel/builds/README.md), [native](megakernel/native/README.md), [runs](megakernel/results/README.md), [tuning](megakernel/optimization/evidence-index.md) |
| Production-kernel evidence | Six baseline records total 140,269 bytes; copied upstream implementation files and licenses are source inputs, not generated build output. Preserve version/RECORD/upstream hashes, numerical-gate failures and license attribution. | [Baseline inventory](kernels/results/README.md), [source provenance](kernels/evidence-index.md) |
| New Kexec experiments | Live functional records 33 / 1,268,616 bytes; DPS 26 / 1,216,565; matched reconstruction 38 / 302,666. Full boot logs/repeated arrays/configs stay owner-reviewed; actual binaries and physical snapshots stay external. | [Live inventory](../serve/gpu-kexec/experiments/resident/evidence-index.md), [DPS](../serve/gpu-kexec/experiments/dps/evidence-index.md), [matched reconstruction](../serve/gpu-kexec/experiments/linux-handoff/results/evidence-index.md) |
| Buddy-free RAM and source-sync output | Buddy experiment: 29 artifacts / 1,301,749 bytes, including five lossless gzip PFN bitmaps (~2 KiB each, 2 MiB decoded each), source configs and full logs. These bounded bitmap snapshots are intentional evidence, distinct from VM disks/builds/raw traces. Official source-sync unit/integration: 11 artifacts / 128,767 bytes; no kernel-suite claim. | [Buddy inventory](../serve/gpu-kexec/experiments/buddy/evidence-index.md), [CPU sync inventory](gpu-serve/l1-cpu-source-sync/README.md) |
| K1 request-state output | 33 committed config/log/JSON/CSV/text records total 161,059 logical bytes. Full raw archives and 58,786,824-byte physical checkpoints remain on the PVC; bounded samples retain failed-control and timing boundaries. | [Request-state inventory](../serve/gpu-kexec/experiments/request-state/results/evidence-index.md), [owner result](../serve/gpu-kexec/experiments/request-state/results.md) |
| Whole-path golden input | `docs/gpu-serve/l1-throughput-reference.json` is 316,083 bytes of generated CPU references for three shapes, distinct from runtime results. Keep seeds, input IDs and oracle provenance with the protocol; the owner decides any generator/storage migration. | [GPU evidence inventory](gpu-serve/evidence-index.md), [protocol/control report](gpu-serve/l1.md#throughput-recovery-whole-path-protocol-and-same-arithmetic-control) |
| Reference export | The original conversation is 157,776 bytes of source material, not build output. Preserve its contents and governing link. | [Reference inventory](references/README.md) |
| Compiler/model/disk/trace outputs | No currently tracked path matches `.gitignore`; no tracked model, VM disk, compiled binary or trace archive was found. The former test wrapper has been removed; no vendored QEMU executable is tracked. | Ignore-rule and tracked-file checks; [GPU inventory](gpu-serve/evidence-index.md) records raw traces outside Git |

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
| Trim | `docs/kernel-trim/logs/*`, `inventory/*`, `forks/*`, `continuation/*`, `net/*`, `format/*`, `events/*`, `controls/*`, `dispatch/*`, `genl/*` evidence, `measurements.tsv` | Consolidate into the corresponding evidence run or a labeled baseline/publication/NV-test run; preserve TSV-to-log mapping, source equivalence, final/pre-removal distinctions and inventories. Keep `network.md` as the explanatory entrypoint. Review dense per-symbol JSON/full logs for externalization; update measurement and runner consumers before moving paths. |
| Trim | `kernel/configs/modelos-cut-entry*.config`, `modelos-trim-core*.config`, `modelos-trim-final*.config`, `modelos-trim-mm*.config`, `modelos-trim-gpu.config` | Review against still-supported build commands. Retire superseded profiles to Git history or `configs/history/<checkpoint>/`, updating callers and reproduction docs. Keep `baseline.config`, `tiny.config` and current CPU/Rust/NVIDIA configs at active paths; coordinate any shared serving dependency before moving it. |
| Trim | Public fork source and `kernel/patches/README.md` | Source publication, network integration and the stale source-link repairs are complete. Keep tested rebuild pins distinct from later live branch heads; the trim report does not accept untested GPU changes. Do not recreate deleted source copies here. The distinct opt-in `modelos.nv_test=1` hardware PASS still needs serve-owner evidence. |
| Serve / L1 | `kernel/patches/serve-*`, `serve/build.sh`, `serve/sources.env` | The active application now comes from the public fork and source pin; the local serve patches are historical. Retire/archive those paths only after updating historical callers and preserving commit-based reproduction; do not reintroduce a second active source stack. |
| Serve | `docs/minimal-serve/{boot.log,tests.log,host-check.json,reference.json,results.json,config-diff.txt}` | Move to `docs/minimal-serve/evidence/<recorded-run>/` with an index. Update report links and the report-output paths in `serve/prepare_model.py`, `serve/check_host.py`, `serve/client.py` and any test consumers before changing destinations. |
| Serve / L1 | `docs/gpu-serve/reference-*`, `l1-*`, and `serve/gpu-l1/normalized-candidate.json` | Group stock-reference, recording, ablation, probe, replay, TCP and graph and multi-CTA evidence into separate indexed runs. Keep the historical finite-Graph preference scoped to that decoder. Clean-public fast TCP now passes 13,784 outputs with SLO tails; a later fair-turn/persistent-session private candidate passes 304 requests and 13,852 outputs with all observed SLOs met, while its new public d6deb5692 rebuild/CPU gates remain pending. Group the twelve >1-MB full acceptance JSON blobs separately from curated counters, numerical witnesses and reports before owner-led externalization. Review the 2.15-MB incomplete candidate for externalization while keeping the accepted workload plan reviewable. Resolve A17 by locating exact accepted image/ELF/config bytes and manifests, or freeze a new named acceptance; a later mutable build cannot substitute for the old artifacts. A18 also requires a paged-KV negative oracle that rejects wrong-page selection; executing the current permutation fixture does not close that qualification. A12 also records the missing standalone parallel-generator output directory: the ordered `prepare.sh parallel` recipe succeeds; the owner must document or initialize that standalone prerequisite. Update producer paths and links; raw L1 traces stay under `/workspaces/traces/l1/`. |
| L2 | `serve/gpu-l2/results/`, `docs/gpu-serve/l2.md` and PVC captures | Group bounded results by independent versus composed checkpoint, explicit VA/watchdog ownership, firmware profile and actual dispatch observer. The composition now passes; RM-free bootstrap remains unimplemented. Keep 101/21 ResourceServer counts separate from 62 function-103 allocations and 18 CPU calls/11 pairs; metadata queries are not handler execution. Preserve failed default-VAS/heartbeat controls. A later bounded wire observer qualifies all 21 FIFO pairs; the old 17-line diagnostic cause remains unknown and no FIFO RPC is removed. Keep exact section versus section-family labels distinct (A13), raw tapes external, and producers/consumers synchronized before any moves. |
| Kexec | `serve/gpu-kexec/results/*`, `experiments/{pat-transfer,request-state,linux-handoff,resident,dps,buddy}/`, configs and reports | Group reconstruction and live data-plane evidence separately. Matched Linux reconstruction is now measured; its 1.354x receiver-profile pause ratio is not C1/OS-abstraction attribution and all ModelOS samples miss 5 s. Resident/DPS continuity now passes; a later source-buddy policy reuses source-free RAM and verifies an 8-GiB arena while all in-use DMA/control pages remain protected. This does not establish minimum GPU-only ownership or reusable RM lifecycle. Retain failed controls, exact serial/probe rules, sample clocks and all ranges. Reusable RM lifecycle/reclamation, interrupted Request/Job recovery, gateway and optimized full-C2 acceptance remain open. Preserve legacy fragments and retain full blobs externally with bounded indexes. |
| Design proposal lane / Claude | `docs/proposals/*`; protected design/operator files | Only Claude reconciles governing decisions by targeted edits. Preserve proposal snapshots and the distinction between selected DPS qualification, broader-input rejection, production BF16 numerical failure, live data-plane versus reusable lifecycle, and matched best-system OS acceptance. The repo lane reports current evidence and does not close design or audit findings. |
| Test | `docs/test-results/*`, dated aliases, `*/evidence/` logs and `*-retention.json` | The source-sync fix now has full CPU PASS at its twenty-patch inputs. Keep prior publication failures literal and publish separate 23-patch and d6deb5692 default-source full-suite acceptance before qualifying those newer inputs. Preserve the equality gate, exact trees and no-guest boundary of failed runs. Externalize duplicate/full build logs and compact repeated retention metadata only after preserving hashes and consumers; historical immutable inventories keep their stated snapshots. |
| Performance | `docs/perf/results/<run>/`, `serve/perf/` and raw profiles | Keep measured Linux baselines, diagnostic profiles and failed numerical/startup runs separate. Reduce full logs/profiles through the harness owner with hashes and durable external storage. Publish corrected actual-submit TTFT, half-open offered windows and clipped interval-union accounting separately from historical data (A07–A09). The fast native TCP SLO matrix and production BF16 baseline have separate engine/numerical contracts; no same-engine/strongest-engine OS advantage follows from comparing them. |
| Audit | `docs/audit/` and bounded evidence | Root README/layout now reconcile A10 status without marking the finding closed. A02 has a subsequent source-copy fix and full CPU PASS at recorded twenty-patch inputs; audit owners independently confirm closure. Keep A13 exact-section labels, A17 binary availability, A18 paged-KV oracle, A19 tested receiver binding and A20 script-byte provenance and A21 exact function/module metadata binding explicit until independently resolved. Preserve frozen scans and do not infer closure from later source or inventories alone. |
| Megakernel | `docs/megakernel/{results,optimization,native,builds}/`, `serve/megakernel/` | Group qualified, rejected and diagnostic configurations by run; keep complete ID witnesses, exact source/script/extension/cubin/config hashes and upstream patch attribution. A20 requires retrievable exact script bytes rather than mismatched revision labels; A19 requires exact tested receiver publication. Preserve the broader-input rejection of the pinned native-copy cubin. Full logs and repetitive vectors may move externally only with durable digests and updated generators/consumers. |
| Production kernels | `docs/kernels/results/`, `docs/kernels/{PROVENANCE,BASELINE}.md`, `serve/kernels/upstream/` | Keep copied sources and package-specific license notices in the source area; builders/capture tools remain separate from generated cubins/PTX and archives outside Git. Group exact-flags baseline and operator-capture records separately. The unchanged BF16 baseline fails strict short-stream equality; native fidelity is not numerical qualification. Fix A21 by binding the actual function/module metadata or reporting ambiguity; identical names/signatures do not identify the loaded cubin. Update provenance, capture inputs and result links together before any moves. |
| Repo | Research taxonomy, references and document indexes | Research consolidation is complete; reference contents remain at stable paths with a provenance index. Maintain document/evidence indexes and links as owners land moves; no research/source facts were rewritten by this cleanup. |

The handoff changes organization only. An owner decides how to implement its
move safely; this list does not prescribe its technical investigation,
backend, model division or validation schedule. Keep `docs/user-instruction.md`
under the operator-words rule and never add this plan or lane briefs there.
