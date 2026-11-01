# Documentation index

Every Markdown document currently in the repository is listed once below.
Lane reports link their raw logs, JSON, TSV and other bounded evidence;
[repo-layout.md](repo-layout.md) describes the owner-applied evidence indexes
and future moves. Proposed paths are not completed results.

- [Project README](../README.md) — ModelOS purpose, recorded status, layout, build/boot/serve/test entrypoints and environments.
- [Agent contract](../AGENTS.md) — governing-source rule and main-only Git workflow.
- [Contributing](../CONTRIBUTING.md) — ownership, small commits, evidence and operator-words rules.
- [Documentation index](README.md) — this inventory of Markdown documents and entrypoints.
- [Operator instructions](user-instruction.md) — governing verbatim operator record; lane briefs are excluded.
- [Design](design.md) — coordinator-adopted goals, requirements, system model, architecture, claims and evidence-backed milestones.
- [Repository layout](repo-layout.md) — current tree, committed-artifact audit and concrete per-owner residual moves.
- [Kernel trimming](kernel-trim/README.md) — public source publication, profile reproduction and historical boot/size progression.
- [Kernel classification](kernel-trim/trim/classification.md) — removed and retained code, source call chains and current boundaries.
- [Direct RM](kernel-trim/trim/direct-rm.md) — kernel NVIDIA interface, submission sequence and unperformed hardware acceptance.
- [Minimal CPU serving](minimal-serve/README.md) — Qwen3-0.6B engine, protocol, token checks, cancellation, reclamation and lifecycle.
- [GPU serving](gpu-serve/README.md) — stock-driver RTX 5090 reference and navigation to L1, L2 and kexec results.
- [Related work entrypoint](related-work.md) — navigation to the detailed research audit and its provenance.
- [Research summary](research/README.md) — source conventions, main findings, design proposals and missing evidence.
- [Competitor matrix](research/competitors.md) — mechanisms, real author baselines, hardware, scoped numbers and artifacts.
- [Feasibility](research/feasibility.md) — megakernel ports, driver dependencies, direct submission, Rust, handoff and passthrough.
- [Motivation numbers](research/motivation-numbers.md) — published decode, interference, memory, startup and isolation evidence with boundaries.
- [Own prior work](research/prior-work-bpf-gpu-server.md) — bpf-gpu-server implementation, bounded negative results and lessons.
- [Seed taxonomy](research/related-work.md) — original 2026-10-31 related-work categories and verification labels.
- [Original conversation](references/chatgpt-2026-10-30-unified-memory-inference.md) — retained source export, separate from audited research conclusions.
- [Canonical fork guide](../kernel/patches/README.md) — public Linux/NVIDIA source ownership, pins and remaining serve integration patches.

- [GPU evidence inventory](gpu-serve/evidence-index.md) — Artifact byte sizes, SHA256, content commits and owner-report provenance.

- [Kexec/KHO GPU handover experiment](gpu-serve/kexec.md) — Stock KHO RAM continuity PASS, trimmed receiver link FAIL, GPU K1/K2 not run.

- [L1: record and replay the RM API](gpu-serve/l1.md) — Hardware kernel-only RM replay, persistent Qwen3 320/320 tokens and remaining service boundaries.

- [L2: GSP RPC and MMIO recording](gpu-serve/l2.md) — Stock-driver RPC/MMIO captures and joint observations; RM-free replay remains unqualified.

- [Kernel evidence navigation](kernel-trim/evidence-index.md) — Artifact byte sizes, SHA256, content commits and owner-report provenance.

- [Fork publication and NV-test evidence](kernel-trim/forks/README.md) — Artifact byte sizes, SHA256, content commits and owner-report provenance.

- [Historical kernel boot and build logs](kernel-trim/logs/README.md) — Artifact byte sizes, SHA256, content commits and owner-report provenance.

- [Trim checkpoint evidence](kernel-trim/trim/evidence-index.md) — Artifact byte sizes, SHA256, content commits and owner-report provenance.

- [CPU serving evidence](minimal-serve/evidence-index.md) — Artifact byte sizes, SHA256, content commits and owner-report provenance.

- [Proposed complete ModelOS design](proposals/design-draft.md) — Lane design proposal for coordinator reconciliation; status snapshot can precede newer GPU evidence.

- [Original reference material](references/README.md) — Artifact byte sizes, SHA256, content commits and owner-report provenance.

- [ModelOS test plan](test-plan.md) — Clean-snapshot CPU and owner-run GPU suites, commands, prerequisites and exact acceptance.

- [CPU test evidence: 2026-10-31-000518Z-578011](test-results/2026-10-31-000518Z-578011/evidence/README.md) — Artifact byte sizes, SHA256, content commits and owner-report provenance.

- [CPU test run 2026-10-31-000518Z-578011](test-results/2026-10-31-000518Z-578011/summary.md) — Historical test-run report; retain its own source pin and verdict.

- [CPU test evidence: 2026-10-31-0012-runtime](test-results/2026-10-31-0012-runtime/evidence/README.md) — Artifact byte sizes, SHA256, content commits and owner-report provenance.

- [Integration: FAIL](test-results/2026-10-31-0012-runtime/summary.md) — Historical test-run report; retain its own source pin and verdict.

- [CPU test evidence: 2026-10-31-235652Z-532171](test-results/2026-10-31-235652Z-532171/evidence/README.md) — Artifact byte sizes, SHA256, content commits and owner-report provenance.

- [CPU test run 2026-10-31-235652Z-532171](test-results/2026-10-31-235652Z-532171/summary.md) — Historical test-run report; retain its own source pin and verdict.

- [CPU test run 2026-10-31-235652Z-532171](test-results/2026-10-31-all.md) — Historical test-run report; retain its own source pin and verdict.

- [Integration: FAIL](test-results/2026-10-31-integration.md) — Historical test-run report; retain its own source pin and verdict.

- [Serve-lane product failure: retained user-entry/user-MM code](test-results/2026-10-31-serve-static-failure.md) — Four retained serving-image symbols, disassembly and serve-owner handoff.

- [CPU acceptance: 2026-10-31 (America/Los_Angeles)](test-results/2026-10-31-summary.md) — Consolidated CPU functional PASS and overall FAIL from the serving-image static audit.

- [Test results and evidence](test-results/README.md) — Artifact byte sizes, SHA256, content commits and owner-report provenance.

- [Kexec/KHO result inventory](../serve/gpu-kexec/results/README.md) — Artifact byte sizes, SHA256, content commits and owner-report provenance.

- [L1 generated replay inputs](../serve/gpu-l1/README.md) — Artifact byte sizes, SHA256, content commits and owner-report provenance.

- [Minimal KHO receiver evidence](kernel-trim/kho/README.md) — Trimmed receive-only warm RAM continuity, sizes, hashes and control/test provenance; GPU handoff unverified.

- [Design review notes: evidence, decisions and numerical targets](proposals/review-notes.md) — Evidence review and numerical-target proposals under the performance-first design; only Claude adopts decisions.

- [CPU rerun evidence: 2026-11-01-183106Z-686884](test-results/2026-11-01-183106Z-686884/evidence/README.md) — Evidence sizes, SHA256 and content-commit provenance for the committed rerun.

- [Owning-lane handoff](test-results/2026-11-01-183106Z-686884/owner-handoff.md) — Literal product/harness failures and owner diagnostics.

- [CPU test run 2026-11-01-183106Z-686884](test-results/2026-11-01-183106Z-686884/summary.md) — Recorded test run or protocol; consult its source pin and explicit verdict.

- [isolation: NOT RUN](test-results/2026-11-01-183106Z-isolation/summary.md) — Protocol only; no measured result or claim acceptance.

- [performance: NOT RUN](test-results/2026-11-01-183106Z-performance/summary.md) — Protocol only; no measured result or claim acceptance.

- [isolation: NOT RUN](test-results/2026-11-01-183616Z-isolation/summary.md) — Protocol only; no measured result or claim acceptance.

- [performance: NOT RUN](test-results/2026-11-01-183616Z-performance/summary.md) — Protocol only; no measured result or claim acceptance.

- [isolation: NOT RUN](test-results/2026-11-01-isolation.md) — Protocol only; no measured result or claim acceptance.

- [Owning-lane handoff — 2026-11-01](test-results/2026-11-01-lane-handoff.md) — Literal product/harness failures and owner diagnostics.

- [performance: NOT RUN](test-results/2026-11-01-performance.md) — Protocol only; no measured result or claim acceptance.

- [ModelOS L1 RM resource trace, version 1](../serve/gpu-l1/trace-format.md) — Versioned symbolic RM replay contract, inputs, relocation rules and validation boundaries.

- [CPU evidence: 2026-11-01-184337Z-773664](test-results/2026-11-01-184337Z-773664/evidence/README.md) — Latest completed CPU rerun artifact sizes, SHA256 and content commits; static FAIL remains explicit.

- [Owning-lane handoff](test-results/2026-11-01-184337Z-773664/owner-handoff.md) — Latest run static failure and literal owning-lane diagnostics.

- [CPU test run 2026-11-01-184337Z-773664](test-results/2026-11-01-184337Z-773664/summary.md) — Completed CPU run report, pinned source and literal suite verdicts.

- [CPU test run 2026-11-01-184337Z-773664](test-results/2026-11-01-all.md) — Completed CPU run report, pinned source and literal suite verdicts.

- [CPU test summary — 2026-11-01](test-results/2026-11-01-summary.md) — Consolidated latest CPU unit/kernel/runtime PASS, overall static FAIL and unqualified GPU/performance claims.

Only Claude edits the governing operator record and design. Documents in
`docs/proposals/` are proposals; lane reports and manifests establish observed
results. New evidence indexes describe retained blobs without moving them.
