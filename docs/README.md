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
- [Design](design.md) — architectural thesis, model objects, claims, implementation paths, evaluation and risks.
- [Repository layout](repo-layout.md) — target structure, names and concrete per-owner migration handoff.
- [Kernel trimming](kernel-trim/README.md) — public source publication, profile reproduction and historical boot/size progression.
- [Kernel classification](kernel-trim/trim/classification.md) — removed and retained code, source call chains and current boundaries.
- [Direct RM](kernel-trim/trim/direct-rm.md) — kernel NVIDIA interface, submission sequence and unperformed hardware acceptance.
- [Minimal CPU serving](minimal-serve/README.md) — Qwen3-0.6B engine, protocol, token checks, cancellation, reclamation and lifecycle.
- [GPU serving](gpu-serve/README.md) — stock-driver RTX 5090 compute reference and pending ModelOS replay steps.
- [Related work entrypoint](related-work.md) — navigation to the detailed research audit and its provenance.
- [Research summary](research/README.md) — source conventions, main findings, design proposals and missing evidence.
- [Competitor matrix](research/competitors.md) — mechanisms, real author baselines, hardware, scoped numbers and artifacts.
- [Feasibility](research/feasibility.md) — megakernel ports, driver dependencies, direct submission, Rust, handoff and passthrough.
- [Motivation numbers](research/motivation-numbers.md) — published decode, interference, memory, startup and isolation evidence with boundaries.
- [Own prior work](research/prior-work-bpf-gpu-server.md) — bpf-gpu-server implementation, bounded negative results and lessons.
- [Seed taxonomy](research/related-work.md) — original 2026-10-31 related-work categories and verification labels.
- [Original conversation](references/chatgpt-2026-10-30-unified-memory-inference.md) — retained source export, separate from audited research conclusions.
- [Canonical fork guide](../kernel/patches/README.md) — public Linux/NVIDIA source ownership, pins and remaining serve integration patches.

The test lane owns the [test plan](test-plan.md), `tests/` and
`docs/test-results/`; the plan is pending publication in this snapshot.
Design details under `docs/design/` and L1/L2/kexec reports under
`docs/gpu-serve/` enter this index when their owners commit them. Refresh the
index and inbound links in the same commit as a document addition or move.
