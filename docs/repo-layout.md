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
docs/kernel-trim/README.md  trim status and reproduction
docs/kernel-trim/trim/      classification and direct-RM explanation
docs/kernel-trim/network.md  TCP specialization, source consumers and validation
docs/kernel-trim/formatting.md  file/dentry and user-VMA formatting source cuts
docs/kernel-trim/events.md  event/Netlink inputs and thermal-management source cuts
docs/kernel-trim/{continuation,events,format,forks,inventory,kho,logs,net,trim}/  checkpoint evidence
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
serve/gpu-l2/               GSP/MMIO recording and replay integration
serve/gpu-kexec/            Linux-to-ModelOS experiments, with retained results/
serve/perf/                 ordinary-Linux benchmark and profiling harness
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
| Test build output | Snapshot `d2951a8`: 523 committed non-Markdown artifacts total 5,287,358 logical bytes, including aliases, the recovered ENOSPC attempt and the complete passing retry. Failed and successful runs remain distinct. Preserve partial, failed and passing snapshots; full build/guest logs are owner-reviewed externalization candidates. | [Test navigation](test-results/README.md), [latest CPU summary](test-results/2026-11-01-summary.md) |
| Recorded graph inputs | 5 graph/fixture/oracle inputs total 424,565 bytes, including compiler payloads needed by the current image builder and independent expected values. Distinguish these pinned inputs from large raw trace archives; the owner decides any generator/storage migration. | [Graph input inventory](../serve/gpu-l1/launch/README.md) |
| Minimal KHO receiver | Eight committed config/log/JSON records total 87,274 bytes. This is receive-only warm RAM evidence; later GPU K1/K2 results are recorded separately. | [KHO inventory](kernel-trim/kho/README.md) |
| Performance outputs | 255 result artifacts total 9,763,440 logical bytes; 73 full server/console logs account for 7,378,486 bytes. Preserve curated metrics/manifests and startup failures; move unbounded logs/raw profiles only through the owner. | [Measured matrix](perf/results/matrix.md), [aggregate inventory](perf/results/evidence-index.md) and per-run inventories |
| L2 pruning output | 23 result artifacts total 1,074,830 logical bytes; largest is `catalog-bloat.txt` at 223,992 bytes. Preserve per-variant context/watchdog admission and the named-text accounting definition; full symbol diffs/histograms are owner-reviewed externalization candidates. | [L2 inventory](../serve/gpu-l2/results/README.md), [retained scope](gpu-serve/l2.md#what-fraction-of-rm-is-replaced) |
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
| Trim | `docs/kernel-trim/logs/*`, `inventory/*`, `forks/*`, `continuation/*`, `net/*`, `format/*`, `events/*` evidence, `measurements.tsv` | Consolidate into the corresponding evidence run or a labeled baseline/publication/NV-test run; preserve TSV-to-log mapping, source equivalence, final/pre-removal distinctions and inventories. Keep `network.md` as the explanatory entrypoint. Review dense per-symbol JSON/full logs for externalization; update measurement and runner consumers before moving paths. |
| Trim | `kernel/configs/modelos-cut-entry*.config`, `modelos-trim-core*.config`, `modelos-trim-final*.config`, `modelos-trim-mm*.config`, `modelos-trim-gpu.config` | Review against still-supported build commands. Retire superseded profiles to Git history or `configs/history/<checkpoint>/`, updating callers and reproduction docs. Keep `baseline.config`, `tiny.config` and current CPU/Rust/NVIDIA configs at active paths; coordinate any shared serving dependency before moving it. |
| Trim | Public fork source and `kernel/patches/README.md` | Source publication, network integration and the stale source-link repairs are complete. Keep tested rebuild pins distinct from later live branch heads; the trim report does not accept untested GPU changes. Do not recreate deleted source copies here. The distinct opt-in `modelos.nv_test=1` hardware PASS still needs serve-owner evidence. |
| Serve / L1 | `kernel/patches/serve-*`, `serve/build.sh`, `serve/sources.env` | The active application now comes from the public fork and source pin; the local serve patches are historical. Retire/archive those paths only after updating historical callers and preserving commit-based reproduction; do not reintroduce a second active source stack. |
| Serve | `docs/minimal-serve/{boot.log,tests.log,host-check.json,reference.json,results.json,config-diff.txt}` | Move to `docs/minimal-serve/evidence/<recorded-run>/` with an index. Update report links and the report-output paths in `serve/prepare_model.py`, `serve/check_host.py`, `serve/client.py` and any test consumers before changing destinations. |
| Serve / L1 | `docs/gpu-serve/reference-*`, `l1-*`, and `serve/gpu-l1/normalized-candidate.json` | Group stock-reference, recording, ablation, probe, replay, TCP and graph and multi-CTA evidence into separate indexed runs. Keep the measured finite-Graph preference scoped to that decoder; it does not replace TCP acceptance or establish a tuned-Linux win. Review the 2.15-MB incomplete candidate for externalization while keeping the accepted workload plan reviewable. Resolve A17 by locating exact accepted image/ELF/config bytes and manifests, or freeze a new named acceptance; a later mutable build cannot substitute for the old artifacts. A18 also requires a paged-KV negative oracle that rejects wrong-page selection; executing the current permutation fixture does not close that qualification. A12 also records the missing standalone parallel-generator output directory: the ordered `prepare.sh parallel` recipe succeeds; the owner must document or initialize that standalone prerequisite. Update producer paths and links; raw L1 traces stay under `/workspaces/traces/l1/`. |
| L2 | `serve/gpu-l2/results/`, `docs/gpu-serve/l2.md` and PVC captures | Preserve hybrid/direct-GSP, all three CPU graphics-shadow/class-linkage removals, context/catalog pruning and explicit watchdog evidence separately from RM-free bootstrap. Keep the native0 and catalog-only named-text baselines separate from each other and whole-driver size. Preserve the independently accepted direct-BAR0 and explicit-FECS variants; do not infer acceptance of their pending combination and promotion templates separate from dynamic address fields. Keep the automatic-heartbeat timeout and legacy raw-pass/admission mismatch explicit; do not turn missing counters into zero. Review dense histograms and full symbol diffs for externalization. Group bounded result capsules and update their producers/consumers together. Raw tapes stay on the PVC; the [current results inventory](../serve/gpu-l2/results/README.md) links immutable observations. |
| Kexec | `serve/gpu-kexec/results/*`, `experiments/pat-transfer/`, configs and report | Keep superseded timings historical and retain every corrected cache-control sample, hash and failed preflight. Preserve entry timing boundaries and current source/recipe pins when grouping evidence. Keep old fragment IDs. Single-request KV/cursor restoration now passes at its recorded boundary, using new RM/context resources; K2 live-context adoption remains negative. Keep optimized-backend ABI, multi-request/generation/cancellation/exactly-once behavior, gateway delivery and matched-Linux acceptance separate from this mechanism result. The new Linux-handoff comparison has a plan/baseline implementation; do not claim a measured outcome before its owner publishes one. |
| Design proposal lane / Claude | Retained `docs/proposals/design-draft.md`, `review-notes.md`; protected design files | The original draft has been adopted by Claude into the governing design. Proposal authors maintain proposals; only Claude reconciles further changes into `docs/design.md`, `docs/design/` and the operator record. Keep snapshots explicit and reconcile current CPU PASS, native graph-subset acceptance, fixed-position launch controls and corrected K1 controls through that owner, without broadening full C2 or end-to-end performance acceptance. |
| Test | `docs/test-results/*`, dated JSON aliases and `*/evidence/` logs | Latest published CPU retry passes the fifteen-patch export, with exact reconstructed-tree and cleanup proof; the prior thirteen-patch run remains a separate passing snapshot. The preceding ENOSPC attempt remains infrastructure FAIL before integration. Keep both exact source/build boundaries and the recovered partial output/receipt; earlier static failures remain historical. Keep aliases separate from immutable per-run records and digest links. Externalize duplicate/full build logs only after preserving hashes and updating consumers. GPU-owner acceptance and the CPU harness protocols remain separate lanes. |
| Performance | `docs/perf/results/<run>/`, `serve/perf/` and raw profiles | Keep the measured eligible Linux sweep, failed numerics/startup runs and diagnostic profiles distinct. Reduce full server/console logs to indexed excerpts plus external immutable artifacts through the harness owner; retain commands, package pins, metrics and checks. Same-backend ModelOS attribution and graph/persistent/hybrid qualification remain separate from Linux baselines. The current design requires whole-path copy/launch/scheduling/TCP accounting and prefill-heavy/CPU-offload controls; these directions are not measured wins. |
| Audit | `docs/audit/` and bounded evidence | A11/A14 navigation/digest findings are confirmed closed; A16 graph input geometry is owner-closed. A17 exact accepted GPU image/ELF/config availability and A18 paged-KV oracle discrimination remain open. Keep historical scans and distinguish these findings from runtime/performance acceptance. Index new evidence without changing source findings or claiming unperformed reviews. |
| Repo | Research taxonomy, references and document indexes | Research consolidation is complete; reference contents remain at stable paths with a provenance index. Maintain document/evidence indexes and links as owners land moves; no research/source facts were rewritten by this cleanup. |

The handoff changes organization only. An owner decides how to implement its
move safely; this list does not prescribe its technical investigation,
backend, model division or validation schedule. Keep `docs/user-instruction.md`
under the operator-words rule and never add this plan or lane briefs there.
