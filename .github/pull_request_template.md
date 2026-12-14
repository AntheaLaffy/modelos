## Description

**Problem statement:** Describe the reproduced bug, failure symptom, benchmark
regression, or missing capability. Cite the failing test, workload, or receipt.

**Necessity & why existing primitives are insufficient:** Explain the root cause
and why existing runtime, OS, or library primitives cannot solve it directly.

**Scope & diff size:** One independent root cause or cohesive capability; no
unrelated refactors. Report `prod +X/-Y`, `test +A/-B`, `doc +C/-D`.
Net Rust test lines must be `<= 0` unless explicitly approved.

## Type of change

- [ ] Bug fix
- [ ] Performance optimization
- [ ] New feature
- [ ] Refactor or cleanup
- [ ] CI or engineering
- [ ] Documentation

## How Has This Been Tested?

List the exact build and unit test commands and their results. Run unit tests
with the default thread stack (`unset RUST_MIN_STACK`) and zero new compiler
warnings. Mark checks that do not apply and explain why.

Distinguish host unit tests from hardware benchmark receipts. Host-only tests
do not establish hardware latency gains.

## Benchmark and performance impact

Hot paths touched (for example `os/engine`, `os/gpu`, `os/memory`, `os/server`,
`models/src/flash`, `models/src/qwen*`):

| Benchmark | main | this PR | change |
| --- | --- | --- | --- |
| | | | |

For each result, include the commit, exact command, hardware, and receipt.
For a host-only or non-runtime change, use “N/A — host-only / non-runtime change”
and explain why benchmarks do not apply.

## Checklist

- [ ] Follows `CONTRIBUTING.md` and `AGENTS.md`.
- [ ] Single responsibility: one independent root cause or cohesive capability.
- [ ] Necessity proven; smallest diff, without speculative abstractions, unused knobs, or unrequested layers.
- [ ] No test bloat or fake mocks; `<= 0` net Rust test lines unless explicitly approved.
- [ ] Default-stack unit tests pass (`unset RUST_MIN_STACK`) with zero new compiler warnings, or are explained as not applicable above.
- [ ] Short-lived feature worktree removed after opening/updating this PR (`<3h` TTL); no raw benchmark data deleted.
- [ ] Module READMEs and docs updated where applicable.
- [ ] Public-repository hygiene verified; no internal development environment names or attribution.
