# Documentation index

Every Markdown document currently in the repository is listed once below.
Lane reports link their raw logs, JSON, TSV and other bounded evidence;
[repo-layout.md](../repo-layout.md) describes the owner-applied evidence indexes
and future moves. Proposed paths are not completed results.

- [Project README](../../README.md) — ModelOS purpose, recorded status, layout, build/boot/serve/test entrypoints and environments.
- [Agent contract](../../AGENTS.md) — governing-source rule and main-only Git workflow.
- [Contributing](../../CONTRIBUTING.md) — ownership, small commits, evidence and operator-words rules.
- [Documentation index](../README.md) — this inventory of Markdown documents and entrypoints.
- [Operator instructions](../user-instruction.md) — governing verbatim operator record; lane briefs are excluded.
- [Design](../design.md) — coordinator-adopted goals, requirements, system model, architecture, claims and evidence-backed milestones.
- [Repository layout](../repo-layout.md) — current tree, committed-artifact audit and concrete per-owner residual moves.
- [Kernel trimming](../kernel-trim/README.md) — Twenty-six-patch kobject/uevent/thermal-interface cuts, per-cut CPU checks and matched fake-sensor control; full-suite qualification pending.
- [Kernel classification](../kernel-trim/trim/classification.md) — removed and retained code, source call chains and current boundaries.
- [Direct RM](../kernel-trim/trim/direct-rm.md) — kernel NVIDIA interface, submission sequence and unperformed hardware acceptance.
- [Minimal CPU serving](../minimal-serve/README.md) — Qwen3-0.6B engine, protocol, token checks, cancellation, reclamation and lifecycle.
- [GPU serving](../gpu-serve/README.md) — stock-driver RTX 5090 reference and navigation to L1, L2 and kexec results.
- [Related work entrypoint](../related-work.md) — navigation to the detailed research audit and its provenance.
- [Research summary](../research/README.md) — source conventions, main findings, design proposals and missing evidence.
- [Competitor matrix](../research/competitors.md) — mechanisms, real author baselines, hardware, scoped numbers and artifacts.
- [Feasibility](../research/feasibility.md) — megakernel ports, driver dependencies, direct submission, Rust, handoff and passthrough.
- [Motivation numbers](../research/motivation-numbers.md) — published decode, interference, memory, startup and isolation evidence with boundaries.
- [Own prior work](../research/prior-work-bpf-gpu-server.md) — bpf-gpu-server implementation, bounded negative results and lessons.
- [Seed taxonomy](../research/related-work.md) — original 2026-10-31 related-work categories and verification labels.
- [Original conversation](../references/chatgpt-2026-10-30-unified-memory-inference.md) — retained source export, separate from audited research conclusions.
- [Canonical fork guide](../../kernel/patches/README.md) — public Linux/NVIDIA source ownership, pins and remaining serve integration patches.

- [GPU evidence inventory](../gpu-serve/evidence-index.md) — Artifact byte sizes, SHA256, content commits and owner-report provenance.

- [Kexec/KHO GPU handover experiment](../gpu-serve/kexec.md) — Reconstruction, live instance/RAM reuse, Request continuation and client-visible TCP recovery with a same-core Linux control.

- [L1: record and replay the RM API](../gpu-serve/l1.md) — Public TCP/SLO acceptance, full serving-corpus DPS rejection and stock AlpinDale FP32 PASS; native mature-backend integration remains pending.

- [L2: GSP RPC and MMIO recording](../gpu-serve/l2.md) — Guarded BIF replay leaves 177/193 messages; BAR2 observation retains live page-table dependency and RM-free bootstrap remains open.

- [Kernel evidence navigation](../kernel-trim/evidence-index.md) — Artifact byte sizes, SHA256, content commits and owner-report provenance.

- [Fork publication and NV-test evidence](../kernel-trim/forks/README.md) — Artifact byte sizes, SHA256, content commits and owner-report provenance.

- [Historical kernel boot and build logs](../kernel-trim/logs/README.md) — Artifact byte sizes, SHA256, content commits and owner-report provenance.

- [Trim checkpoint evidence](../kernel-trim/trim/evidence-index.md) — Artifact byte sizes, SHA256, content commits and owner-report provenance.

- [CPU serving evidence](../minimal-serve/evidence-index.md) — Artifact byte sizes, SHA256, content commits and owner-report provenance.

- [Proposed complete ModelOS design](../proposals/design-draft.md) — Maintained lane design proposal for coordinator reconciliation; preserve its explicit snapshot and adoption boundary.

- [Original reference material](../references/README.md) — Artifact byte sizes, SHA256, content commits and owner-report provenance.

- [ModelOS test plan](../test-plan.md) — Clean-snapshot CPU and owner-run GPU suites, commands, prerequisites and exact acceptance.

- [CPU test evidence: 2026-10-31-000518Z-578011](../../results/archive/docs/test-results/2026-10-31-000518Z-578011/evidence/README.md) — Artifact byte sizes, SHA256, content commits and owner-report provenance.

- [CPU test run 2026-10-31-000518Z-578011](../../results/archive/docs/test-results/2026-10-31-000518Z-578011/summary.md) — Historical test-run report; retain its own source pin and verdict.

- [CPU test evidence: 2026-10-31-0012-runtime](../../results/archive/docs/test-results/2026-10-31-0012-runtime/evidence/README.md) — Artifact byte sizes, SHA256, content commits and owner-report provenance.

- [Integration: FAIL](../../results/archive/docs/test-results/2026-10-31-0012-runtime/summary.md) — Historical test-run report; retain its own source pin and verdict.

- [CPU test evidence: 2026-10-31-235652Z-532171](../../results/archive/docs/test-results/2026-10-31-235652Z-532171/evidence/README.md) — Artifact byte sizes, SHA256, content commits and owner-report provenance.

- [CPU test run 2026-10-31-235652Z-532171](../../results/archive/docs/test-results/2026-10-31-235652Z-532171/summary.md) — Historical test-run report; retain its own source pin and verdict.

- [CPU test run 2026-10-31-235652Z-532171](../../results/archive/docs/test-results/2026-10-31-all.md) — Historical test-run report; retain its own source pin and verdict.

- [Integration: FAIL](../../results/archive/docs/test-results/2026-10-31-integration.md) — Historical test-run report; retain its own source pin and verdict.

- [Serve-lane product failure: retained user-entry/user-MM code](../../results/archive/docs/test-results/2026-10-31-serve-static-failure.md) — Four retained serving-image symbols, disassembly and serve-owner handoff.

- [CPU acceptance: 2026-10-31 (America/Los_Angeles)](../../results/archive/docs/test-results/2026-10-31-summary.md) — Consolidated CPU functional PASS and overall FAIL from the serving-image static audit.

- [Test results and evidence](../../results/archive/docs/test-results/README.md) — Artifact byte sizes, SHA256, content commits and owner-report provenance.

- [Kexec/KHO result inventory](../../results/archive/experiments/gpu-kexec/results/README.md) — Artifact byte sizes, SHA256, content commits and owner-report provenance.

- [L1 generated replay inputs](../../serve/gpu-l1/README.md) — Artifact byte sizes, SHA256, content commits and owner-report provenance.

- [Minimal KHO receiver evidence](../kernel-trim/kho/README.md) — Trimmed receive-only warm RAM continuity, sizes, hashes and control/test provenance; GPU handoff unverified.

- [Design review notes: evidence, decisions and numerical targets](../proposals/review-notes.md) — Evidence review and numerical-target proposals under the performance-first design; only Claude adopts decisions.

- [CPU rerun evidence: 2026-11-01-183106Z-686884](../../results/archive/docs/test-results/2026-11-01-183106Z-686884/evidence/README.md) — Evidence sizes, SHA256 and content-commit provenance for the committed rerun.

- [Owning-lane handoff](../../results/archive/docs/test-results/2026-11-01-183106Z-686884/owner-handoff.md) — Literal product/harness failures and owner diagnostics.

- [CPU test run 2026-11-01-183106Z-686884](../../results/archive/docs/test-results/2026-11-01-183106Z-686884/summary.md) — Recorded test run or protocol; consult its source pin and explicit verdict.

- [isolation: NOT RUN](../../results/archive/docs/test-results/2026-11-01-183106Z-isolation/summary.md) — Protocol only; no measured result or claim acceptance.

- [performance: NOT RUN](../../results/archive/docs/test-results/2026-11-01-183106Z-performance/summary.md) — Protocol only; no measured result or claim acceptance.

- [isolation: NOT RUN](../../results/archive/docs/test-results/2026-11-01-183616Z-isolation/summary.md) — Protocol only; no measured result or claim acceptance.

- [performance: NOT RUN](../../results/archive/docs/test-results/2026-11-01-183616Z-performance/summary.md) — Protocol only; no measured result or claim acceptance.

- [isolation: NOT RUN](../../results/archive/docs/test-results/2026-11-01-isolation.md) — Protocol only; no measured result or claim acceptance.

- [Owning-lane handoff — 2026-11-01](../../results/archive/docs/test-results/2026-11-01-lane-handoff.md) — Current CPU retry acceptance and owner boundaries, with earlier failures retained by run.

- [performance: NOT RUN](../../results/archive/docs/test-results/2026-11-01-performance.md) — Protocol only; no measured result or claim acceptance.

- [ModelOS L1 RM resource trace, version 1](../../serve/gpu-l1/trace-format.md) — Versioned symbolic RM replay contract, inputs, relocation rules and validation boundaries.

- [CPU evidence: 2026-11-01-184337Z-773664](../../results/archive/docs/test-results/2026-11-01-184337Z-773664/evidence/README.md) — Historical 184337Z rerun sizes, SHA256 and content commits; its static FAIL remains explicit.

- [Owning-lane handoff](../../results/archive/docs/test-results/2026-11-01-184337Z-773664/owner-handoff.md) — Historical 184337Z static failure and literal owning-lane diagnostics.

- [CPU test run 2026-11-01-184337Z-773664](../../results/archive/docs/test-results/2026-11-01-184337Z-773664/summary.md) — Completed CPU run report, pinned source and literal suite verdicts.

- [CPU test run 2026-11-01-184337Z-773664](../../results/archive/docs/test-results/2026-11-01-all.md) — Completed CPU run report, pinned source and literal suite verdicts.

- [CPU test summary — 2026-11-01](../../results/archive/docs/test-results/2026-11-01-summary.md) — Latest complete CPU retry PASS, retained ENOSPC/static failures and separately scoped GPU/performance evidence.

- [Design conformance audit — 2026-11-01](../audit/2026-11-01-design-conformance.md) — Engineering audit snapshot, evidence and owner findings; historical failure states remain explicit.

- [Documentation, metrics and hygiene audit — 2026-11-01](../audit/2026-11-01-documentation.md) — Engineering audit snapshot, evidence and owner findings; historical failure states remain explicit.

- [Engineering audit follow-up — 2026-11-01](../audit/2026-11-01-follow-up.md) — Engineering audit snapshot, evidence and owner findings; historical failure states remain explicit.

- [Clean reproduction audit — 2026-11-01](../audit/2026-11-01-reproducibility.md) — Engineering audit snapshot, evidence and owner findings; historical failure states remain explicit.

- [Engineering audit](../audit/README.md) — Independent default CPU reproduction closes A02; remaining engineering findings retain frozen evidence and owner scope.

- [Engineering audit evidence](../../results/archive/docs/audit/evidence/README.md) — Immutable artifact bytes, SHA256, content commits and owner-report provenance; preserve the actual verdict.

- [GPU integration evidence: l1-integration-20261101](../gpu-serve/l1-integration-20261101/evidence/README.md) — Immutable artifact bytes, SHA256, content commits and owner-report provenance; preserve the actual verdict.

- [CPU test run 2026-11-01-200053Z-554805](../gpu-serve/l1-integration-20261101/summary.md) — Recorded run, owning-lane result or source provenance; consult its pinned snapshot and literal verdict.

- [Kernel continuation evidence](../kernel-trim/continuation/README.md) — Immutable artifact bytes, SHA256, content commits and owner-report provenance; preserve the actual verdict.

- [Applying the deletion series to the serving kernel](../kernel-trim/serving-rebase.md) — Recorded run, owning-lane result or source provenance; consult its pinned snapshot and literal verdict.

- [ModelOS performance lane](../perf/README.md) — Measured Linux baselines, controls, diagnostics or reproduction; matched ModelOS advantage remains unqualified.

- [Baseline matrix](../perf/baselines.md) — Measured Linux baselines, controls, diagnostics or reproduction; matched ModelOS advantage remains unqualified.

- [Where each token step goes](../perf/breakdown.md) — Measured Linux baselines, controls, diagnostics or reproduction; matched ModelOS advantage remains unqualified.

- [Persistent kernels, CUDA Graph and their combination](../perf/graph-controls.md) — Measured Linux baselines, controls, diagnostics or reproduction; matched ModelOS advantage remains unqualified.

- [Mechanism proposals for Claude](../perf/mechanisms.md) — Measured Linux baselines, controls, diagnostics or reproduction; matched ModelOS advantage remains unqualified.

- [Reproduce the performance suite](../perf/reproduce.md) — Measured Linux baselines, controls, diagnostics or reproduction; matched ModelOS advantage remains unqualified.

- [Performance run evidence: 20261101T185222Z-vllm](../perf/results/20261101T185222Z-vllm/README.md) — Immutable artifact bytes, SHA256, content commits and owner-report provenance; preserve the actual verdict.

- [Performance run evidence: 20261101T185548Z-l1](../perf/results/20261101T185548Z-l1/README.md) — Immutable artifact bytes, SHA256, content commits and owner-report provenance; preserve the actual verdict.

- [Performance run evidence: 20261101T185700Z-eager](../perf/results/20261101T185700Z-eager/README.md) — Immutable artifact bytes, SHA256, content commits and owner-report provenance; preserve the actual verdict.

- [Performance run evidence: 20261101T185902Z-sglang](../perf/results/20261101T185902Z-sglang/README.md) — Immutable artifact bytes, SHA256, content commits and owner-report provenance; preserve the actual verdict.

- [Performance run evidence: 20261101T190054Z-vllm](../perf/results/20261101T190054Z-vllm/README.md) — Immutable artifact bytes, SHA256, content commits and owner-report provenance; preserve the actual verdict.

- [Performance run evidence: 20261101T190445Z-profile](../perf/results/20261101T190445Z-profile/README.md) — Immutable artifact bytes, SHA256, content commits and owner-report provenance; preserve the actual verdict.

- [Performance run evidence: 20261101T190532Z-sglang](../perf/results/20261101T190532Z-sglang/README.md) — Immutable artifact bytes, SHA256, content commits and owner-report provenance; preserve the actual verdict.

- [Performance run evidence: 20261101T190642Z-vllm](../perf/results/20261101T190642Z-vllm/README.md) — Immutable artifact bytes, SHA256, content commits and owner-report provenance; preserve the actual verdict.

- [Performance run evidence: 20261101T191019Z-megakernel](../perf/results/20261101T191019Z-megakernel/README.md) — Immutable artifact bytes, SHA256, content commits and owner-report provenance; preserve the actual verdict.

- [Performance run evidence: 20261101T191043Z-vllm](../perf/results/20261101T191043Z-vllm/README.md) — Immutable artifact bytes, SHA256, content commits and owner-report provenance; preserve the actual verdict.

- [Performance run evidence: 20261101T191213Z-sglang](../perf/results/20261101T191213Z-sglang/README.md) — Immutable artifact bytes, SHA256, content commits and owner-report provenance; preserve the actual verdict.

- [Performance run evidence: 20261101T191359Z-megakernel](../perf/results/20261101T191359Z-megakernel/README.md) — Immutable artifact bytes, SHA256, content commits and owner-report provenance; preserve the actual verdict.

- [Performance run evidence: 20261101T191732Z-vllm](../perf/results/20261101T191732Z-vllm/README.md) — Immutable artifact bytes, SHA256, content commits and owner-report provenance; preserve the actual verdict.

- [Performance run evidence: 20261101T192119Z-vllm](../perf/results/20261101T192119Z-vllm/README.md) — Immutable artifact bytes, SHA256, content commits and owner-report provenance; preserve the actual verdict.

- [Performance run evidence: 20261101T192431Z-sglang](../perf/results/20261101T192431Z-sglang/README.md) — Immutable artifact bytes, SHA256, content commits and owner-report provenance; preserve the actual verdict.

- [Performance run evidence: 20261101T192856Z-eager](../perf/results/20261101T192856Z-eager/README.md) — Immutable artifact bytes, SHA256, content commits and owner-report provenance; preserve the actual verdict.

- [Performance run evidence: 20261101T193025Z-vllm](../perf/results/20261101T193025Z-vllm/README.md) — Immutable artifact bytes, SHA256, content commits and owner-report provenance; preserve the actual verdict.

- [Performance run evidence: 20261101T193353Z-sglang](../perf/results/20261101T193353Z-sglang/README.md) — Immutable artifact bytes, SHA256, content commits and owner-report provenance; preserve the actual verdict.

- [Performance run evidence: 20261101T193737Z-megakernel](../perf/results/20261101T193737Z-megakernel/README.md) — Immutable artifact bytes, SHA256, content commits and owner-report provenance; preserve the actual verdict.

- [Performance run evidence: 20261101T193826Z-sglang](../perf/results/20261101T193826Z-sglang/README.md) — Immutable artifact bytes, SHA256, content commits and owner-report provenance; preserve the actual verdict.

- [Performance run evidence: 20261101T194359Z-vllm](../perf/results/20261101T194359Z-vllm/README.md) — Immutable artifact bytes, SHA256, content commits and owner-report provenance; preserve the actual verdict.

- [Performance run evidence: 20261101T194608Z-sglang](../perf/results/20261101T194608Z-sglang/README.md) — Immutable artifact bytes, SHA256, content commits and owner-report provenance; preserve the actual verdict.

- [Performance run evidence: 20261101T194959Z-sglang](../perf/results/20261101T194959Z-sglang/README.md) — Immutable artifact bytes, SHA256, content commits and owner-report provenance; preserve the actual verdict.

- [Performance run evidence: 20261101T195307Z-vllm](../perf/results/20261101T195307Z-vllm/README.md) — Immutable artifact bytes, SHA256, content commits and owner-report provenance; preserve the actual verdict.

- [Performance run evidence: 20261101T200049Z-sglang](../perf/results/20261101T200049Z-sglang/README.md) — Immutable artifact bytes, SHA256, content commits and owner-report provenance; preserve the actual verdict.

- [Performance run evidence: 20261101T200411Z-trtllm](../perf/results/20261101T200411Z-trtllm/README.md) — Immutable artifact bytes, SHA256, content commits and owner-report provenance; preserve the actual verdict.

- [Performance run evidence: 20261101T201239Z-trtllm](../perf/results/20261101T201239Z-trtllm/README.md) — Immutable artifact bytes, SHA256, content commits and owner-report provenance; preserve the actual verdict.

- [Performance run evidence: 20261101T201705Z-trtllm](../perf/results/20261101T201705Z-trtllm/README.md) — Immutable artifact bytes, SHA256, content commits and owner-report provenance; preserve the actual verdict.

- [Performance run evidence: 20261101T203224Z-trtllm](../perf/results/20261101T203224Z-trtllm/README.md) — Immutable artifact bytes, SHA256, content commits and owner-report provenance; preserve the actual verdict.

- [Performance run evidence: 20261101T203503Z-trtllm](../perf/results/20261101T203503Z-trtllm/README.md) — Immutable artifact bytes, SHA256, content commits and owner-report provenance; preserve the actual verdict.

- [Performance run evidence: 20261101T203728Z-trtllm](../perf/results/20261101T203728Z-trtllm/README.md) — Immutable artifact bytes, SHA256, content commits and owner-report provenance; preserve the actual verdict.

- [Recorded runs](../perf/results/README.md) — Measured Linux baselines, controls, diagnostics or reproduction; matched ModelOS advantage remains unqualified.

- [Performance run evidence: results](../perf/results/evidence-index.md) — Immutable artifact bytes, SHA256, content commits and owner-report provenance; preserve the actual verdict.

- [Full measured matrix](../perf/results/matrix.md) — Measured Linux baselines, controls, diagnostics or reproduction; matched ModelOS advantage remains unqualified.

- [Review of the adopted decisions](../proposals/decisions-review.md) — Coordinator-facing engine, numerical-contract and whole-service decisions; historical snapshots retain their own evidence.

- [ModelOS paper outline](../proposals/paper-outline.md) — Lane proposal or paper framing for coordinator review; not a new governing instruction.

- [CPU run evidence: 2026-11-01-190439Z-951996](../../results/archive/docs/test-results/2026-11-01-190439Z-951996/evidence/README.md) — Immutable artifact bytes, SHA256, content commits and owner-report provenance; preserve the actual verdict.

- [Owning-lane handoff](../../results/archive/docs/test-results/2026-11-01-190439Z-951996/owner-handoff.md) — Recorded run, owning-lane result or source provenance; consult its pinned snapshot and literal verdict.

- [CPU test run 2026-11-01-190439Z-951996](../../results/archive/docs/test-results/2026-11-01-190439Z-951996/summary.md) — Recorded run, owning-lane result or source provenance; consult its pinned snapshot and literal verdict.

- [isolation: NOT RUN](../../results/archive/docs/test-results/2026-11-01-190439Z-isolation/summary.md) — Recorded run, owning-lane result or source provenance; consult its pinned snapshot and literal verdict.

- [performance: NOT RUN](../../results/archive/docs/test-results/2026-11-01-190439Z-performance/summary.md) — Recorded run, owning-lane result or source provenance; consult its pinned snapshot and literal verdict.

- [CPU run evidence: 2026-11-01-192422Z-canonical-kernel](../../results/archive/docs/test-results/2026-11-01-192422Z-canonical-kernel/evidence/README.md) — Immutable artifact bytes, SHA256, content commits and owner-report provenance; preserve the actual verdict.

- [Canonical source-only kernel: pass](../../results/archive/docs/test-results/2026-11-01-192422Z-canonical-kernel/summary.md) — Recorded run, owning-lane result or source provenance; consult its pinned snapshot and literal verdict.

- [CPU run evidence: 2026-11-01-193449Z-1049989](../../results/archive/docs/test-results/2026-11-01-193449Z-1049989/evidence/README.md) — Immutable artifact bytes, SHA256, content commits and owner-report provenance; preserve the actual verdict.

- [Owning-lane handoff](../../results/archive/docs/test-results/2026-11-01-193449Z-1049989/owner-handoff.md) — Recorded run, owning-lane result or source provenance; consult its pinned snapshot and literal verdict.

- [CPU test run 2026-11-01-193449Z-1049989](../../results/archive/docs/test-results/2026-11-01-193449Z-1049989/summary.md) — Recorded run, owning-lane result or source provenance; consult its pinned snapshot and literal verdict.

- [CPU run evidence: 2026-11-01-195649Z-1104926](../../results/archive/docs/test-results/2026-11-01-195649Z-1104926/evidence/README.md) — Immutable artifact bytes, SHA256, content commits and owner-report provenance; preserve the actual verdict.

- [Owning-lane handoff](../../results/archive/docs/test-results/2026-11-01-195649Z-1104926/owner-handoff.md) — Recorded run, owning-lane result or source provenance; consult its pinned snapshot and literal verdict.

- [CPU test run 2026-11-01-195649Z-1104926](../../results/archive/docs/test-results/2026-11-01-195649Z-1104926/summary.md) — Recorded run, owning-lane result or source provenance; consult its pinned snapshot and literal verdict.

- [isolation: NOT RUN](../../results/archive/docs/test-results/2026-11-01-195919Z-isolation/summary.md) — Recorded run, owning-lane result or source provenance; consult its pinned snapshot and literal verdict.

- [performance: NOT RUN](../../results/archive/docs/test-results/2026-11-01-195919Z-performance/summary.md) — Recorded run, owning-lane result or source provenance; consult its pinned snapshot and literal verdict.

- [CPU run evidence: 2026-11-01-200835Z-1265041](../../results/archive/docs/test-results/2026-11-01-200835Z-1265041/evidence/README.md) — Immutable artifact bytes, SHA256, content commits and owner-report provenance; preserve the actual verdict.

- [Owning-lane handoff](../../results/archive/docs/test-results/2026-11-01-200835Z-1265041/owner-handoff.md) — Recorded run, owning-lane result or source provenance; consult its pinned snapshot and literal verdict.

- [CPU test run 2026-11-01-200835Z-1265041](../../results/archive/docs/test-results/2026-11-01-200835Z-1265041/summary.md) — Recorded run, owning-lane result or source provenance; consult its pinned snapshot and literal verdict.

- [isolation: NOT RUN](../../results/archive/docs/test-results/2026-11-01-201017Z-isolation/summary.md) — Recorded run, owning-lane result or source provenance; consult its pinned snapshot and literal verdict.

- [performance: NOT RUN](../../results/archive/docs/test-results/2026-11-01-201017Z-performance/summary.md) — Recorded run, owning-lane result or source provenance; consult its pinned snapshot and literal verdict.

- [CPU run evidence: 2026-11-01-202048Z-1348371](../../results/archive/docs/test-results/2026-11-01-202048Z-1348371/evidence/README.md) — Immutable artifact bytes, SHA256, content commits and owner-report provenance; preserve the actual verdict.

- [Owning-lane handoff](../../results/archive/docs/test-results/2026-11-01-202048Z-1348371/owner-handoff.md) — Recorded run, owning-lane result or source provenance; consult its pinned snapshot and literal verdict.

- [CPU test run 2026-11-01-202048Z-1348371](../../results/archive/docs/test-results/2026-11-01-202048Z-1348371/summary.md) — Recorded run, owning-lane result or source provenance; consult its pinned snapshot and literal verdict.

- [Kexec reproduction configuration inventory](../../experiments/gpu-kexec/configs/README.md) — Immutable artifact bytes, SHA256, content commits and owner-report provenance; preserve the actual verdict.

- [Named-RAM GPU handover acceptance, 2026-11-01](../../results/archive/experiments/gpu-kexec/results/named-ram-gpu-20261101/README.md) — Recorded run, owning-lane result or source provenance; consult its pinned snapshot and literal verdict.

- [L2 diagnostic and hybrid replay evidence](../../results/archive/experiments/gpu-l2/results/README.md) — Immutable artifact bytes, SHA256, content commits and owner-report provenance; preserve the actual verdict.

- [Serving and performance audit — 2026-11-01](../audit/2026-11-01-serving-performance.md) — New serving/performance audit, closures and remaining owner findings.

- [Completed CPU rerun: 2026-11-01-204646Z-1420134](../../results/archive/docs/test-results/2026-11-01-204646Z-1420134/evidence/README.md) — Immutable bytes, SHA256 and source/content provenance; qualification remains scoped to the owner result.

- [Owning-lane handoff](../../results/archive/docs/test-results/2026-11-01-204646Z-1420134/owner-handoff.md) — Published CPU rerun or protocol report; preserve exact source and literal verdict.

- [CPU test run 2026-11-01-204646Z-1420134](../../results/archive/docs/test-results/2026-11-01-204646Z-1420134/summary.md) — Published CPU rerun or protocol report; preserve exact source and literal verdict.

- [performance: NOT RUN](../../results/archive/docs/test-results/2026-11-01-204932Z-performance/summary.md) — Published CPU rerun or protocol report; preserve exact source and literal verdict.

- [isolation: NOT RUN](../../results/archive/docs/test-results/2026-11-01-204933Z-isolation/summary.md) — Published CPU rerun or protocol report; preserve exact source and literal verdict.

- [C2 supporting experiment: remove inherited-cache-state confounding](../../results/archive/experiments/gpu-kexec/runs/pat-transfer/plan.md) — Cache-state control experiment plan/results/review; retains failed preflights, all samples and timing limits.

- [Result review](../../results/archive/experiments/gpu-kexec/runs/pat-transfer/result-review.md) — Cache-state control experiment plan/results/review; retains failed preflights, all samples and timing limits.

- [Cache-state attribution: measured result](../../results/archive/experiments/gpu-kexec/runs/pat-transfer/results.md) — Cache-state control experiment plan/results/review; retains failed preflights, all samples and timing limits.

- [PAT transfer evidence](../../results/archive/experiments/gpu-kexec/runs/pat-transfer/results/README.md) — Cache-state control experiment plan/results/review; retains failed preflights, all samples and timing limits.

- [Recorded CUDA Graph input inventory](../../serve/gpu-l1/launch/README.md) — Immutable bytes, SHA256 and source/content provenance; qualification remains scoped to the owner result.

- [Kernel-only TCP source integration](../kernel-trim/network.md) — Actual socket/iterator consumers, removed user frontends, syscall-unit exclusion and bounded CPU validation.

- [Network trimming evidence](../kernel-trim/net/README.md) — Immutable sizes, SHA256 and content provenance for TCP, source-equivalence and warm-KHO checkpoints.

- [Recovered CPU infrastructure failure](../../results/archive/docs/test-results/2026-11-01-215247Z-1647057/summary.md) — Shared-PVC ENOSPC before integration guest startup; unit/kernel passed, no product-regression verdict.

- [Storage and harness handoff](../../results/archive/docs/test-results/2026-11-01-215247Z-1647057/owner-handoff.md) — Test/infrastructure ownership and recovered failure-receipt boundary.

- [Recovered failure evidence](../../results/archive/docs/test-results/2026-11-01-215247Z-1647057/evidence-index.md) — Immutable sizes, SHA256 and provenance for partial output and recovered records.

- [CUDA Graph and cache-state audit — 2026-11-01](../audit/2026-11-01-graph-pat.md) — Independent Graph/PAT/launch review, owner closures and open accepted-artifact retention finding.

- [isolation: NOT RUN](../../results/archive/docs/test-results/2026-11-01-215655Z-isolation/summary.md) — Published run or protocol; preserve its exact source and literal verdict.

- [performance: NOT RUN](../../results/archive/docs/test-results/2026-11-01-215655Z-performance/summary.md) — Published run or protocol; preserve its exact source and literal verdict.

- [Owning-lane handoff](../../results/archive/docs/test-results/2026-11-01-221341Z-1754356/owner-handoff.md) — Published run or protocol; preserve its exact source and literal verdict.

- [CPU test run 2026-11-01-221341Z-1754356](../../results/archive/docs/test-results/2026-11-01-221341Z-1754356/summary.md) — Published run or protocol; preserve its exact source and literal verdict.

- [Complete CPU retry evidence](../../results/archive/docs/test-results/2026-11-01-221341Z-1754356/evidence-index.md) — Immutable artifact bytes, SHA256 and content/source provenance for the complete CPU retry.

- [Performance protocol: 225604Z](../../results/archive/docs/test-results/2026-11-01-225604Z-performance/summary.md) — Protocol remains NOT RUN; no measured result or claim acceptance.

- [Removing residual file and user-VMA format support](../kernel-trim/formatting.md) — File/dentry and user-VMA printf source cuts, retained physical-memory diagnostics and six-profile validation.

- [C2 request-state handoff: plan and admission](../../results/archive/experiments/gpu-kexec/runs/request-state/plan.md) — K1 request-state experiment: plan, bounded acceptance, source/artifact provenance and timing limits.

- [GPU-generated request state across K1](../../results/archive/experiments/gpu-kexec/runs/request-state/results.md) — K1 request-state experiment: plan, bounded acceptance, source/artifact provenance and timing limits.

- [Evidence index](../../results/archive/experiments/gpu-kexec/runs/request-state/results/README.md) — K1 request-state experiment: plan, bounded acceptance, source/artifact provenance and timing limits.

- [Request-state handoff artifact inventory](../../results/archive/experiments/gpu-kexec/runs/request-state/results/evidence-index.md) — K1 request-state experiment: plan, bounded acceptance, source/artifact provenance and timing limits.

- [Residual-formatting source-cut evidence](../kernel-trim/format/README.md) — Immutable sizes, SHA256 and per-stage provenance for six-profile formatting source cuts.

- [Owning-lane handoff](../../results/archive/docs/test-results/2026-11-01-225448Z-1873256/owner-handoff.md) — Passing CPU checkpoint at project 87b5012; later source/backend changes need separate acceptance.

- [CPU test run 2026-11-01-225448Z-1873256](../../results/archive/docs/test-results/2026-11-01-225448Z-1873256/summary.md) — Passing CPU checkpoint at project 87b5012; later source/backend changes need separate acceptance.

- [CPU checkpoint 225448Z evidence](../../results/archive/docs/test-results/2026-11-01-225448Z-1873256/evidence-index.md) — Passing CPU checkpoint at project 87b5012; later source/backend changes need separate acceptance.

- [Owning-lane handoff](../../results/archive/docs/test-results/2026-11-01-230810Z-1933980/owner-handoff.md) — Latest complete CPU PASS, thirteen-patch source proof and immutable per-run build/runtime evidence.

- [CPU test run 2026-11-01-230810Z-1933980](../../results/archive/docs/test-results/2026-11-01-230810Z-1933980/summary.md) — Latest complete CPU PASS, thirteen-patch source proof and immutable per-run build/runtime evidence.

- [performance: NOT RUN](../../results/archive/docs/test-results/2026-11-01-230955Z-performance/summary.md) — Recorded protocol remains NOT RUN; no measured acceptance is inferred.

- [Thirteen-patch CPU acceptance evidence](../../results/archive/docs/test-results/2026-11-01-230810Z-1933980/evidence-index.md) — Latest complete CPU PASS, thirteen-patch source proof and immutable per-run build/runtime evidence.

- [Ordinary-kernel and CPU/recovery audit](../audit/2026-11-01-optim-cpu.md) — Independent CPU/compiler/retained-state checks; A17 exact binary retention and A18 paged-KV oracle remain open.

- [Matched Linux kernel-handoff plan](../../results/archive/experiments/gpu-kexec/runs/linux-handoff/plan.md) — Same-state Linux-to-Linux versus Linux-to-ModelOS pause comparison; baseline tooling/plan is not a measured result.

- [Owning-lane handoff](../../results/archive/docs/test-results/2026-11-01-232433Z-1978569/owner-handoff.md) — CPU PASS at serving pin 805e7ba2, with source reconstruction, immutable build/runtime evidence and cleanup.

- [CPU test run 2026-11-01-232433Z-1978569](../../results/archive/docs/test-results/2026-11-01-232433Z-1978569/summary.md) — CPU PASS at serving pin 805e7ba2, with source reconstruction, immutable build/runtime evidence and cleanup.

- [Current-serving-pin CPU acceptance evidence](../../results/archive/docs/test-results/2026-11-01-232433Z-1978569/evidence-index.md) — CPU PASS at serving pin 805e7ba2, with source reconstruction, immutable build/runtime evidence and cleanup.

- [Owning-lane handoff](../../results/archive/docs/test-results/2026-11-01-233945Z-2061457/owner-handoff.md) — Complete CPU PASS at project d2951a8, with source reconstruction, immutable evidence and cleanup.

- [CPU test run 2026-11-01-233945Z-2061457](../../results/archive/docs/test-results/2026-11-01-233945Z-2061457/summary.md) — Complete CPU PASS at project d2951a8, with source reconstruction, immutable evidence and cleanup.

- [performance: NOT RUN](../../results/archive/docs/test-results/2026-11-01-234152Z-performance/summary.md) — Protocol remains NOT RUN; no measured result or claim acceptance.

- [Fresh CPU regression evidence](../../results/archive/docs/test-results/2026-11-01-233945Z-2061457/evidence-index.md) — Complete CPU PASS at project d2951a8, with source reconstruction, immutable evidence and cleanup.

- [Multi-CTA execution and native RM audit — 2026-11-01](../audit/2026-11-01-parallel-rm.md) — Independent multi-CTA/current CPU/RM reproduction and control reassembly review; exact-artifact/oracle/section-label findings remain open.

- [Owning-lane handoff](../../results/archive/docs/test-results/2026-11-01-235622Z-2188959/owner-handoff.md) — Complete CPU PASS at project 10ba9b0, with source reconstruction, immutable evidence and cleanup.

- [CPU test run 2026-11-01-235622Z-2188959](../../results/archive/docs/test-results/2026-11-01-235622Z-2188959/summary.md) — Complete CPU PASS at project 10ba9b0, with source reconstruction, immutable evidence and cleanup.

- [Latest CPU regression evidence](../../results/archive/docs/test-results/2026-11-01-235622Z-2188959/evidence-index.md) — Complete CPU PASS at project 10ba9b0, with source reconstruction, immutable evidence and cleanup.

- [Event input and Netlink control removal](../kernel-trim/events.md) — Event/Netlink input and thermal-management cuts, retained internal consumers and six-profile CPU validation.

- [Owning-lane handoff](../../results/archive/docs/test-results/2026-11-01-001401Z-2255050/owner-handoff.md) — Published thirteen-patch CPU PASS at project 258324e; preserve this checkpoint independently of later fifteen-patch acceptance.

- [CPU test run 2026-11-01-001401Z-2255050](../../results/archive/docs/test-results/2026-11-01-001401Z-2255050/summary.md) — Published thirteen-patch CPU PASS at project 258324e; preserve this checkpoint independently of later fifteen-patch acceptance.

- [Event-input and Netlink source-cut evidence](../kernel-trim/events/README.md) — Immutable sizes, SHA256 and content provenance for the two event/Netlink input cuts.

- [Published thirteen-patch CPU checkpoint evidence](../../results/archive/docs/test-results/2026-11-01-001401Z-2255050/evidence-index.md) — Published thirteen-patch CPU PASS at project 258324e; preserve this checkpoint independently of later fifteen-patch acceptance.

- [Owning-lane handoff](../../results/archive/docs/test-results/2026-11-01-002819Z-2312034/owner-handoff.md) — Fifteen-patch CPU PASS at project 5529a4d, with reconstructed-tree, build/runtime and cleanup proof.

- [CPU test run 2026-11-01-002819Z-2312034](../../results/archive/docs/test-results/2026-11-01-002819Z-2312034/summary.md) — Fifteen-patch CPU PASS at project 5529a4d, with reconstructed-tree, build/runtime and cleanup proof.

- [performance: NOT RUN](../../results/archive/docs/test-results/2026-11-01-004308Z-performance/summary.md) — Performance protocol remains NOT RUN; mature/fast-kernel engine eligibility is not measured acceptance.

- [Fifteen-patch CPU acceptance evidence](../../results/archive/docs/test-results/2026-11-01-002819Z-2312034/evidence-index.md) — Fifteen-patch CPU PASS at project 5529a4d, with reconstructed-tree, build/runtime and cleanup proof.

- [CUDA control, protocol provenance and event-input audit — 2026-11-01](../audit/2026-11-01-control-repro.md) — Independent engineering audit with owner findings, reproducibility checks and explicit snapshot limits.

- [Controller cuts, memory owners and backend audit — 2026-11-01](../audit/2026-11-01-controls-backend.md) — Independent engineering audit with owner findings, reproducibility checks and explicit snapshot limits.

- [CPU publication and result audit — 2026-11-01](../audit/2026-11-01-cpu-publication.md) — Independent engineering audit with owner findings, reproducibility checks and explicit snapshot limits.

- [DPS continuity, optimization and source audit — 2026-11-01](../audit/2026-11-01-dps-continuity.md) — Independent engineering audit with owner findings, reproducibility checks and explicit snapshot limits.

- [L2 firmware and CPU publication audit — 2026-11-01](../audit/2026-11-01-l2-firmware.md) — Independent engineering audit with owner findings, reproducibility checks and explicit snapshot limits.

- [Native execution and publication audit — 2026-11-01](../audit/2026-11-01-native-publication.md) — Independent engineering audit with owner findings, reproducibility checks and explicit snapshot limits.

- [Receive lifecycle and matched recovery audit — 2026-11-01](../audit/2026-11-01-receive-recovery.md) — Independent engineering audit with owner findings, reproducibility checks and explicit snapshot limits.

- [Controller and bus/driver sysfs source cuts](../kernel-trim/controls.md) — Source consumer cuts, retained kernel mechanisms and per-stage CPU build/boot/service evidence.

- [Device/class, Generic Netlink and rtnetlink source cuts](../kernel-trim/dispatch.md) — Source consumer cuts, retained kernel mechanisms and per-stage CPU build/boot/service evidence.

- [Removing the remaining Generic Netlink consumers and framework](../kernel-trim/genl.md) — Source consumer cuts, retained kernel mechanisms and per-stage CPU build/boot/service evidence.

- [Exact-flags SGLang baseline and numerical gate](../kernels/BASELINE.md) — Production SGLang kernel provenance and baseline; BF16 fails the strict short-stream FP32 gate.

- [Kernel provenance](../kernels/PROVENANCE.md) — Production SGLang kernel provenance and baseline; BF16 fails the strict short-stream FP32 gate.

- [Production kernel reuse](../kernels/README.md) — Production SGLang kernel provenance and baseline; BF16 fails the strict short-stream FP32 gate.

- [Megakernel qualification and native replay on RTX 5090](../megakernel/README.md) — DPS/framework qualification, native port or tuning; bounded numerics and kernel gains remain separate from OS attribution.

- [DPS whole-request native replay](../megakernel/native.md) — DPS/framework qualification, native port or tuning; bounded numerics and kernel gains remain separate from OS attribution.

- [DPS optimization (operator quote 49)](../megakernel/optimization/README.md) — DPS/framework qualification, native port or tuning; bounded numerics and kernel gains remain separate from OS attribution.

- [Owning-lane handoff](../../results/archive/docs/test-results/2026-11-01-010052Z-2404893/owner-handoff.md) — Recorded CPU run or unrun protocol; preserve the exact pin and literal PASS/FAIL/not_run boundary.

- [CPU test run 2026-11-01-010052Z-2404893](../../results/archive/docs/test-results/2026-11-01-010052Z-2404893/summary.md) — Recorded CPU run or unrun protocol; preserve the exact pin and literal PASS/FAIL/not_run boundary.

- [performance: NOT RUN](../../results/archive/docs/test-results/2026-11-01-010212Z-performance/summary.md) — Recorded CPU run or unrun protocol; preserve the exact pin and literal PASS/FAIL/not_run boundary.

- [Owning-lane handoff](../../results/archive/docs/test-results/2026-11-01-011621Z-2457003/owner-handoff.md) — Recorded CPU run or unrun protocol; preserve the exact pin and literal PASS/FAIL/not_run boundary.

- [CPU test run 2026-11-01-011621Z-2457003](../../results/archive/docs/test-results/2026-11-01-011621Z-2457003/summary.md) — Recorded CPU run or unrun protocol; preserve the exact pin and literal PASS/FAIL/not_run boundary.

- [performance: NOT RUN](../../results/archive/docs/test-results/2026-11-01-011726Z-performance/summary.md) — Recorded CPU run or unrun protocol; preserve the exact pin and literal PASS/FAIL/not_run boundary.

- [Owning-lane handoff](../../results/archive/docs/test-results/2026-11-01-015157Z-2575733/owner-handoff.md) — Recorded CPU run or unrun protocol; preserve the exact pin and literal PASS/FAIL/not_run boundary.

- [CPU test run 2026-11-01-015157Z-2575733](../../results/archive/docs/test-results/2026-11-01-015157Z-2575733/summary.md) — Recorded CPU run or unrun protocol; preserve the exact pin and literal PASS/FAIL/not_run boundary.

- [performance: NOT RUN](../../results/archive/docs/test-results/2026-11-01-015325Z-performance/summary.md) — Recorded CPU run or unrun protocol; preserve the exact pin and literal PASS/FAIL/not_run boundary.

- [Owning-lane handoff](../../results/archive/docs/test-results/2026-11-01-021024Z-2649627/owner-handoff.md) — Recorded CPU run or unrun protocol; preserve the exact pin and literal PASS/FAIL/not_run boundary.

- [CPU test run 2026-11-01-021024Z-2649627](../../results/archive/docs/test-results/2026-11-01-021024Z-2649627/summary.md) — Recorded CPU run or unrun protocol; preserve the exact pin and literal PASS/FAIL/not_run boundary.

- [performance: NOT RUN](../../results/archive/docs/test-results/2026-11-01-021108Z-performance/summary.md) — Recorded CPU run or unrun protocol; preserve the exact pin and literal PASS/FAIL/not_run boundary.

- [Owning-lane handoff](../../results/archive/docs/test-results/2026-11-01-022031Z-2705975/owner-handoff.md) — Recorded CPU run or unrun protocol; preserve the exact pin and literal PASS/FAIL/not_run boundary.

- [CPU test run 2026-11-01-022031Z-2705975](../../results/archive/docs/test-results/2026-11-01-022031Z-2705975/summary.md) — Recorded CPU run or unrun protocol; preserve the exact pin and literal PASS/FAIL/not_run boundary.

- [CPU test run 2026-11-01-030716Z-2750891](../../results/archive/docs/test-results/2026-11-01-030716Z-2750891/owner-handoff.md) — Recorded CPU run or unrun protocol; preserve the exact pin and literal PASS/FAIL/not_run boundary.

- [CPU test run 2026-11-01-030716Z-2750891](../../results/archive/docs/test-results/2026-11-01-030716Z-2750891/summary.md) — Recorded CPU run or unrun protocol; preserve the exact pin and literal PASS/FAIL/not_run boundary.

- [performance: NOT RUN](../../results/archive/docs/test-results/2026-11-01-030838Z-performance/summary.md) — Recorded CPU run or unrun protocol; preserve the exact pin and literal PASS/FAIL/not_run boundary.

- [CPU test run 2026-11-01-034256Z-2845124](../../results/archive/docs/test-results/2026-11-01-034256Z-2845124/owner-handoff.md) — Recorded CPU run or unrun protocol; preserve the exact pin and literal PASS/FAIL/not_run boundary.

- [CPU test run 2026-11-01-034256Z-2845124](../../results/archive/docs/test-results/2026-11-01-034256Z-2845124/summary.md) — Recorded CPU run or unrun protocol; preserve the exact pin and literal PASS/FAIL/not_run boundary.

- [performance: NOT RUN](../../results/archive/docs/test-results/2026-11-01-034522Z-performance/summary.md) — Recorded CPU run or unrun protocol; preserve the exact pin and literal PASS/FAIL/not_run boundary.

- [CPU test run 2026-11-01-041320Z-2905759](../../results/archive/docs/test-results/2026-11-01-041320Z-2905759/owner-handoff.md) — Recorded CPU run or unrun protocol; preserve the exact pin and literal PASS/FAIL/not_run boundary.

- [CPU test run 2026-11-01-041320Z-2905759](../../results/archive/docs/test-results/2026-11-01-041320Z-2905759/summary.md) — Recorded CPU run or unrun protocol; preserve the exact pin and literal PASS/FAIL/not_run boundary.

- [performance: NOT RUN](../../results/archive/docs/test-results/2026-11-01-041548Z-performance/summary.md) — Recorded CPU run or unrun protocol; preserve the exact pin and literal PASS/FAIL/not_run boundary.

- [CPU test run 2026-11-01-043050Z-2950392](../../results/archive/docs/test-results/2026-11-01-043050Z-2950392/owner-handoff.md) — Recorded CPU run or unrun protocol; preserve the exact pin and literal PASS/FAIL/not_run boundary.

- [CPU test run 2026-11-01-043050Z-2950392](../../results/archive/docs/test-results/2026-11-01-043050Z-2950392/summary.md) — Recorded CPU run or unrun protocol; preserve the exact pin and literal PASS/FAIL/not_run boundary.

- [CPU test run 2026-11-01-045632Z-2998474](../../results/archive/docs/test-results/2026-11-01-045632Z-2998474/owner-handoff.md) — Recorded CPU run or unrun protocol; preserve the exact pin and literal PASS/FAIL/not_run boundary.

- [CPU test run 2026-11-01-045632Z-2998474](../../results/archive/docs/test-results/2026-11-01-045632Z-2998474/summary.md) — Recorded CPU run or unrun protocol; preserve the exact pin and literal PASS/FAIL/not_run boundary.

- [CPU test run 2026-11-01-052518Z-3081974](../../results/archive/docs/test-results/2026-11-01-052518Z-3081974/owner-handoff.md) — Recorded CPU run or unrun protocol; preserve the exact pin and literal PASS/FAIL/not_run boundary.

- [CPU test run 2026-11-01-052518Z-3081974](../../results/archive/docs/test-results/2026-11-01-052518Z-3081974/summary.md) — Recorded CPU run or unrun protocol; preserve the exact pin and literal PASS/FAIL/not_run boundary.

- [Selected DPS engine survives kexec with its original TMA helper](../../results/archive/experiments/gpu-kexec/runs/dps/README.md) — Kexec reconstruction or live data-plane experiment; lifecycle, quarantine and timing limits remain explicit.

- [Self-review before full execution](../../results/archive/experiments/gpu-kexec/runs/dps/plan-review.md) — Kexec reconstruction or live data-plane experiment; lifecycle, quarantine and timing limits remain explicit.

- [C2: retain the qualified DPS execution engine through kexec](../../results/archive/experiments/gpu-kexec/runs/dps/plan.md) — Kexec reconstruction or live data-plane experiment; lifecycle, quarantine and timing limits remain explicit.

- [Completed-run self-review](../../results/archive/experiments/gpu-kexec/runs/dps/result-review.md) — Kexec reconstruction or live data-plane experiment; lifecycle, quarantine and timing limits remain explicit.

- [Matched Linux kernel handoff and the root-packaging control](../../results/archive/experiments/gpu-kexec/runs/linux-handoff/results.md) — Kexec reconstruction or live data-plane experiment; lifecycle, quarantine and timing limits remain explicit.

- [Matched kernel-handoff evidence](../../results/archive/experiments/gpu-kexec/runs/linux-handoff/results/README.md) — Kexec reconstruction or live data-plane experiment; lifecycle, quarantine and timing limits remain explicit.

- [Live GPU data-plane continuity through kexec](../../results/archive/experiments/gpu-kexec/runs/resident/README.md) — Kexec reconstruction or live data-plane experiment; lifecycle, quarantine and timing limits remain explicit.

- [Admission: resident GPU work across kexec](../../results/archive/experiments/gpu-kexec/runs/resident/plan.md) — Kexec reconstruction or live data-plane experiment; lifecycle, quarantine and timing limits remain explicit.

- [L1 throughput controls](../../serve/gpu-l1/throughput/README.md) — Lane tools and reproduction guide; use the linked measured reports for acceptance.

- [Qualification harness](../../experiments/megakernel/README.md) — DPS/framework qualification, native port or tuning; bounded numerics and kernel gains remain separate from OS attribution.

- [Uevent/sysfs and controller source cuts evidence](../kernel-trim/controls/README.md) — Immutable artifact sizes, SHA256 and source/content provenance; consult the owner verdict and retained limits.

- [Device/class and Netlink command source cuts evidence](../kernel-trim/dispatch/README.md) — Immutable artifact sizes, SHA256 and source/content provenance; consult the owner verdict and retained limits.

- [Generic Netlink and ACPI event source cuts evidence](../kernel-trim/genl/README.md) — Immutable artifact sizes, SHA256 and source/content provenance; consult the owner verdict and retained limits.

- [Megakernel qualification evidence](../megakernel/evidence-index.md) — Immutable artifact sizes, SHA256 and source/content provenance; consult the owner verdict and retained limits.

- [Megakernel build evidence](../megakernel/builds/README.md) — Immutable artifact sizes, SHA256 and source/content provenance; consult the owner verdict and retained limits.

- [Native DPS inputs and static evidence](../megakernel/native/README.md) — Immutable artifact sizes, SHA256 and source/content provenance; consult the owner verdict and retained limits.

- [Megakernel qualification run evidence](../megakernel/results/README.md) — Immutable artifact sizes, SHA256 and source/content provenance; consult the owner verdict and retained limits.

- [DPS optimization evidence](../megakernel/optimization/evidence-index.md) — Immutable artifact sizes, SHA256 and source/content provenance; consult the owner verdict and retained limits.

- [Production-kernel source provenance](../kernels/evidence-index.md) — Immutable artifact sizes, SHA256 and source/content provenance; consult the owner verdict and retained limits.

- [Production-engine baseline evidence](../../results/archive/docs/kernels/results/README.md) — Immutable artifact sizes, SHA256 and source/content provenance; consult the owner verdict and retained limits.

- [resident handoff evidence inventory](../../results/archive/experiments/gpu-kexec/runs/resident/evidence-index.md) — Immutable artifact sizes, SHA256 and source/content provenance; consult the owner verdict and retained limits.

- [dps handoff evidence inventory](../../results/archive/experiments/gpu-kexec/runs/dps/evidence-index.md) — Immutable artifact sizes, SHA256 and source/content provenance; consult the owner verdict and retained limits.

- [linux-handoff handoff evidence inventory](../../results/archive/experiments/gpu-kexec/runs/linux-handoff/results/evidence-index.md) — Immutable artifact sizes, SHA256 and source/content provenance; consult the owner verdict and retained limits.

- [CPU run 2026-11-01-010052Z-2404893 evidence](../../results/archive/docs/test-results/2026-11-01-010052Z-2404893/evidence-index.md) — Immutable artifact sizes, SHA256 and source/content provenance; consult the owner verdict and retained limits.

- [CPU run 2026-11-01-011621Z-2457003 evidence](../../results/archive/docs/test-results/2026-11-01-011621Z-2457003/evidence-index.md) — Immutable artifact sizes, SHA256 and source/content provenance; consult the owner verdict and retained limits.

- [CPU run 2026-11-01-015157Z-2575733 evidence](../../results/archive/docs/test-results/2026-11-01-015157Z-2575733/evidence-index.md) — Immutable artifact sizes, SHA256 and source/content provenance; consult the owner verdict and retained limits.

- [CPU run 2026-11-01-021024Z-2649627 evidence](../../results/archive/docs/test-results/2026-11-01-021024Z-2649627/evidence-index.md) — Immutable artifact sizes, SHA256 and source/content provenance; consult the owner verdict and retained limits.

- [CPU run 2026-11-01-022031Z-2705975 evidence](../../results/archive/docs/test-results/2026-11-01-022031Z-2705975/evidence-index.md) — Immutable artifact sizes, SHA256 and source/content provenance; consult the owner verdict and retained limits.

- [CPU run 2026-11-01-030716Z-2750891 evidence](../../results/archive/docs/test-results/2026-11-01-030716Z-2750891/evidence-index.md) — Immutable artifact sizes, SHA256 and source/content provenance; consult the owner verdict and retained limits.

- [CPU run 2026-11-01-034256Z-2845124 evidence](../../results/archive/docs/test-results/2026-11-01-034256Z-2845124/evidence-index.md) — Immutable artifact sizes, SHA256 and source/content provenance; consult the owner verdict and retained limits.

- [CPU run 2026-11-01-041320Z-2905759 evidence](../../results/archive/docs/test-results/2026-11-01-041320Z-2905759/evidence-index.md) — Immutable artifact sizes, SHA256 and source/content provenance; consult the owner verdict and retained limits.

- [CPU run 2026-11-01-043050Z-2950392 evidence](../../results/archive/docs/test-results/2026-11-01-043050Z-2950392/evidence-index.md) — Immutable artifact sizes, SHA256 and source/content provenance; consult the owner verdict and retained limits.

- [CPU run 2026-11-01-045632Z-2998474 evidence](../../results/archive/docs/test-results/2026-11-01-045632Z-2998474/evidence-index.md) — Immutable artifact sizes, SHA256 and source/content provenance; consult the owner verdict and retained limits.

- [CPU run 2026-11-01-052518Z-3081974 evidence](../../results/archive/docs/test-results/2026-11-01-052518Z-3081974/evidence-index.md) — Immutable artifact sizes, SHA256 and source/content provenance; consult the owner verdict and retained limits.

- [Test input and build retention receipts](../../results/archive/docs/test-results/retention-index.md) — Immutable artifact sizes, SHA256 and source/content provenance; consult the owner verdict and retained limits.

- [Throughput, numerical gates and production-source audit](../audit/2026-11-01-throughput-numerics.md) — Independent TCP/SLO arrays, DPS/BF16 numerical rejections, missing ELF retention and ambiguous capture metadata finding A21.

- [CPU test run 2026-11-01-053758Z-3115222](../../results/archive/docs/test-results/2026-11-01-053758Z-3115222/owner-handoff.md) — Full unit/kernel/integration PASS after source synchronization at twenty-patch inputs; newer 23-patch qualification remains separate.

- [CPU test run 2026-11-01-053758Z-3115222](../../results/archive/docs/test-results/2026-11-01-053758Z-3115222/summary.md) — Full unit/kernel/integration PASS after source synchronization at twenty-patch inputs; newer 23-patch qualification remains separate.

- [Conservative RAM reuse while the selected DPS instance survives kexec](../../results/archive/experiments/gpu-kexec/runs/buddy/README.md) — Buddy-free RAM capacity, fail-closed controls and DPS continuity; ownership/reclamation and timing limits remain explicit.

- [Preflight self-review](../../results/archive/experiments/gpu-kexec/runs/buddy/plan-review.md) — Buddy-free RAM capacity, fail-closed controls and DPS continuity; ownership/reclamation and timing limits remain explicit.

- [C2 retained-memory cost: return source buddy-free pages](../../results/archive/experiments/gpu-kexec/runs/buddy/plan.md) — Buddy-free RAM capacity, fail-closed controls and DPS continuity; ownership/reclamation and timing limits remain explicit.

- [Result self-review](../../results/archive/experiments/gpu-kexec/runs/buddy/result-review.md) — Buddy-free RAM capacity, fail-closed controls and DPS continuity; ownership/reclamation and timing limits remain explicit.

- [Buddy-free RAM reuse evidence](../../results/archive/experiments/gpu-kexec/runs/buddy/evidence-index.md) — Buddy-free RAM capacity, fail-closed controls and DPS continuity; ownership/reclamation and timing limits remain explicit.

- [Official unit/integration source-sync evidence](../gpu-serve/l1-cpu-source-sync/README.md) — Immutable official unit/integration source-sync records; no full kernel/CPU-suite acceptance is implied.

- [Synchronized-source full CPU acceptance evidence](../../results/archive/docs/test-results/2026-11-01-053758Z-3115222/evidence-index.md) — Immutable bytes, SHA256 and exact source/build/static/runtime proof for the post-fix CPU PASS.

- [Six-layer attribution boundary](../kernels/BREAKDOWN.md) — Exact production-kernel provenance, native copy PASS/attention FAIL and incomplete full-model/OS attribution.

- [Executed production kernels](../kernels/EXTRACTION.md) — Exact production-kernel provenance, native copy PASS/attention FAIL and incomplete full-model/OS attribution.

- [Native reuse: one copied operator passes; attention and serving do not](../kernels/NATIVE.md) — Exact production-kernel provenance, native copy PASS/attention FAIL and incomplete full-model/OS attribution.

- [Optimized DPS native gate (operator 49)](../megakernel/optimization/native.md) — Optimized DPS same-cubin Linux/ModelOS gate; engine improvement and OS attribution remain separate.

- [CPU test run 2026-11-01-055205Z-3165994](../../results/archive/docs/test-results/2026-11-01-055205Z-3165994/owner-handoff.md) — Recorded full/unit-only CPU run or storage failure; preserve the exact suite, pin and literal verdict.

- [CPU test run 2026-11-01-055205Z-3165994](../../results/archive/docs/test-results/2026-11-01-055205Z-3165994/summary.md) — Recorded full/unit-only CPU run or storage failure; preserve the exact suite, pin and literal verdict.

- [CPU test run 2026-11-01-061439Z-3240235](../../results/archive/docs/test-results/2026-11-01-061439Z-3240235/owner-handoff.md) — Recorded full/unit-only CPU run or storage failure; preserve the exact suite, pin and literal verdict.

- [CPU test run 2026-11-01-061439Z-3240235](../../results/archive/docs/test-results/2026-11-01-061439Z-3240235/summary.md) — Recorded full/unit-only CPU run or storage failure; preserve the exact suite, pin and literal verdict.

- [CPU test run 2026-11-01-062722Z-3294813](../../results/archive/docs/test-results/2026-11-01-062722Z-3294813/summary.md) — Recorded full/unit-only CPU run or storage failure; preserve the exact suite, pin and literal verdict.

- [CPU test run 2026-11-01-063132Z-3304086](../../results/archive/docs/test-results/2026-11-01-063132Z-3304086/summary.md) — Recorded full/unit-only CPU run or storage failure; preserve the exact suite, pin and literal verdict.

- [CPU test run 2026-11-01-063256Z-3307718](../../results/archive/docs/test-results/2026-11-01-063256Z-3307718/summary.md) — Recorded full/unit-only CPU run or storage failure; preserve the exact suite, pin and literal verdict.

- [CPU test run 2026-11-01-063256Z-3307718](../../results/archive/docs/test-results/2026-11-01-unit.md) — Recorded full/unit-only CPU run or storage failure; preserve the exact suite, pin and literal verdict.

- [Retained DPS Request KV and cursor across a planned kernel handoff](../../results/archive/experiments/gpu-kexec/runs/continuation/README.md) — Six retained DPS Request arenas and 1,968 genuinely resumed tokens across planned kexec; malformed cursor rejects.

- [Pre-execution self-review](../../results/archive/experiments/gpu-kexec/runs/continuation/plan-review.md) — Selected-DPS six-request KV/cursor continuation, malformed-state rejection and bounded console timing.

- [C2: qualified DPS request continuation across kexec](../../results/archive/experiments/gpu-kexec/runs/continuation/plan.md) — Selected-DPS six-request KV/cursor continuation, malformed-state rejection and bounded console timing.

- [Result self-review](../../results/archive/experiments/gpu-kexec/runs/continuation/result-review.md) — Selected-DPS six-request KV/cursor continuation, malformed-state rejection and bounded console timing.

- [Selected-DPS request continuation evidence](../../results/archive/experiments/gpu-kexec/runs/continuation/evidence-index.md) — Immutable logical sizes, SHA256 and exact content/source provenance; preserve owner verdicts and limits.

- [Clean-public CPU unit/integration evidence](../gpu-serve/l1-cpu-persistent-public/README.md) — Immutable logical sizes, SHA256 and exact content/source provenance; preserve owner verdicts and limits.

- [Retained diagnostic-link failure evidence](../gpu-serve/l1-cpu-persistent-public-diag-failure/README.md) — Immutable logical sizes, SHA256 and exact content/source provenance; preserve owner verdicts and limits.

- [CPU acceptance 2026-11-01-055205Z-3165994 evidence](../../results/archive/docs/test-results/2026-11-01-055205Z-3165994/evidence-index.md) — Immutable logical sizes, SHA256 and exact content/source provenance; preserve owner verdicts and limits.

- [CPU acceptance 2026-11-01-061439Z-3240235 evidence](../../results/archive/docs/test-results/2026-11-01-061439Z-3240235/evidence-index.md) — Immutable logical sizes, SHA256 and exact content/source provenance; preserve owner verdicts and limits.

- [Public CPU closure, buddy reclaim and L2 controls audit — 2026-11-01](../audit/2026-11-01-reclaim-controls.md) — Independent 23-patch/default CPU reproduction closes A02; remaining provenance/lifecycle findings stay scoped.

- [DPS multi-sequence work (operator quote 55)](../megakernel/batching/README.md) — B1/B4/B16 and long-context reference inputs and implementation in progress; no final numerical/throughput gate implied.

- [CPU test run 2026-11-01-065633Z-3417787](../../results/archive/docs/test-results/2026-11-01-065633Z-3417787/owner-handoff.md) — Full CPU acceptance, suite-only result or unrun protocol; retain exact scope, pin and literal verdict.

- [CPU test run 2026-11-01-065633Z-3417787](../../results/archive/docs/test-results/2026-11-01-065633Z-3417787/summary.md) — Full CPU acceptance, suite-only result or unrun protocol; retain exact scope, pin and literal verdict.

- [performance: NOT RUN](../../results/archive/docs/test-results/2026-11-01-065800Z-performance/summary.md) — Full CPU acceptance, suite-only result or unrun protocol; retain exact scope, pin and literal verdict.

- [performance: NOT RUN](../../results/archive/docs/test-results/2026-11-01-071108Z-performance/summary.md) — Full CPU acceptance, suite-only result or unrun protocol; retain exact scope, pin and literal verdict.

- [CPU test run 2026-11-01-072903Z-3482952](../../results/archive/docs/test-results/2026-11-01-072903Z-3482952/owner-handoff.md) — Full CPU acceptance, suite-only result or unrun protocol; retain exact scope, pin and literal verdict.

- [CPU test run 2026-11-01-072903Z-3482952](../../results/archive/docs/test-results/2026-11-01-072903Z-3482952/summary.md) — Full CPU acceptance, suite-only result or unrun protocol; retain exact scope, pin and literal verdict.

- [performance: NOT RUN](../../results/archive/docs/test-results/2026-11-01-073012Z-performance/summary.md) — Full CPU acceptance, suite-only result or unrun protocol; retain exact scope, pin and literal verdict.

- [integration: PASS](../../results/archive/docs/test-results/2026-11-01-integration.md) — Full CPU acceptance, suite-only result or unrun protocol; retain exact scope, pin and literal verdict.

- [kernel: PASS](../../results/archive/docs/test-results/2026-11-01-kernel.md) — Full CPU acceptance, suite-only result or unrun protocol; retain exact scope, pin and literal verdict.

- [Client-visible retained-request recovery over TCP](../../results/archive/experiments/gpu-kexec/runs/tcp/README.md) — Client-visible planned recovery, retransmission/generation checks and same-core Linux control; full lifecycle remains open.

- [Pre-execution self-review](../../results/archive/experiments/gpu-kexec/runs/tcp/plan-review.md) — Client-visible planned recovery, retransmission/generation checks and same-core Linux control; full lifecycle remains open.

- [C2: client-observed reconnect and sequenced request continuation](../../results/archive/experiments/gpu-kexec/runs/tcp/plan.md) — Client-visible planned recovery, retransmission/generation checks and same-core Linux control; full lifecycle remains open.

- [Result self-review](../../results/archive/experiments/gpu-kexec/runs/tcp/result-review.md) — Client-visible planned recovery, retransmission/generation checks and same-core Linux control; full lifecycle remains open.

- [Client-visible retained-request TCP recovery evidence](../../results/archive/experiments/gpu-kexec/runs/tcp/evidence-index.md) — Immutable artifact sizes, SHA256 and source/content provenance; use the owner verdict and limits.

- [CPU full-suite 2026-11-01-065633Z-3417787 evidence](../../results/archive/docs/test-results/2026-11-01-065633Z-3417787/evidence-index.md) — Immutable artifact sizes, SHA256 and source/content provenance; use the owner verdict and limits.

- [CPU full-suite 2026-11-01-072903Z-3482952 evidence](../../results/archive/docs/test-results/2026-11-01-072903Z-3482952/evidence-index.md) — Immutable artifact sizes, SHA256 and source/content provenance; use the owner verdict and limits.

- [Removing kobject and thermal userspace interface roots](../kernel-trim/notifications.md) — 26-cut source/consumer and per-stage evidence; thermal core fixture and hardware/full-suite limits remain distinct.

- [Kobject-event and thermal-interface source-cut evidence](../kernel-trim/notifications/README.md) — 26-cut source/consumer and per-stage evidence; thermal core fixture and hardware/full-suite limits remain distinct.

Only Claude edits the governing operator record and design. Documents in
`docs/proposals/` are proposals; lane reports and manifests establish observed
results. New evidence indexes describe retained blobs without moving them.
