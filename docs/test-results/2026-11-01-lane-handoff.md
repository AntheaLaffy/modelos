# Owning-lane handoff — 2026-11-01

Full run `2026-11-01-221341Z-1754356` at `37acf8e680c9780f55db871a390218080fd23920`: **PASS**. No GPU was accessed.

| Owner | Current result and next boundary |
| --- | --- |
| serve / trim | Current serving static failure CLOSED: all four historical symbols absent. Fresh 5x64, concurrency/cancel and 115/115 zero-live accounting pass, source `1b59a988b8a226ad01d96a8c72b1991fabefb293`. Historical failures remain immutable. |
| trim / test | New producer `a703ee7e56de6ee260e23066a8987b307987a487`, 11-patch actual tree `40629c9ccec06beba6c92598b4ad7cc8b7ec5d62`, C/Rust build/static/KVM PASS. New/old record schemas and mismatches checked separately; latest image hashes are informational only. |
| test / infrastructure | ENOSPC attempt 215247Z retained as FAIL; receipt handling fixed and three injected error cases pass. Full clean retry above passes. Reclaimed only own completed input copies; no other owner state changed. |
| GPU L1 / loader | Persistent/TCP/typed Graph, four fixed-position controls and later optimization fixtures are lane evidence, not fresh wrapper runs here. Native device Graph is load-rejected; stock parent-graph reference passes. Preserve the initial optimized-chain timeout. A17: identify exact old Graph image/ELF/config or freeze a new named acceptance; do not substitute a later mutable build. |
| GPU L2 | FECS-retaining CPU compute-object replacement passes; missing-FECS 0x57 is an expected negative. Full RM-free initialization remains unqualified. Preserve CPU/GSP object and static-code distinctions; fix A13 section-family labels in the owned capsule. |
| GPU K | Corrected PAT controls remove the old cold-copy confound. K1 30.497-s median exceeds the proposed 5 s, reruns prefill, and retains no request KV/cursor. Preserve the K2 WPR2 negative and rejected preflight's unknown bad bytes; no generic adoption claim. |
| performance / backend | A07: actual-send TTFT, scheduled-arrival latency and dispatch delay separate. A08: half-open N/rate goodput window excludes drain. A09: intersect and clip trace events. Recalculate owned measurements/bounds while preserving historical runs. Failed specialized megakernel streams remain excluded from eligible wins. |
| Claude / coordinator | Reconcile M3 warm-retention wording with D2 request-state/K2-equivalent completion, plus stale receiver/test/Graph boundaries. C1 full comparison unrun; C2 scoped/partial; C3 deferred. This lane edited no protected files. |

[Latest summary](2026-11-01-summary.md), [current static evidence](2026-11-01-221341Z-1754356/evidence/kernel-image.json),
[real runtime evidence](2026-11-01-221341Z-1754356/evidence/integration-results.json),
[ENOSPC receipt](2026-11-01-215247Z-1647057/run.json),
[GPU owner result paths/stages](2026-11-01-gpu-status.json), [plan](../test-plan.md).
