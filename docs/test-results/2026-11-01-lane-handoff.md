# Owning-lane handoff — 2026-11-01

Fresh full run `2026-11-01-233945Z-2061457` at `d2951a8e75b1e903d4e3c077df78af00f57b01b9`: **PASS**. No GPU was accessed.

| Owner | Result and remaining boundary |
| --- | --- |
| serve / trim | No current CPU failure: all four historical static symbols absent; FP32 5x64, four concurrent plus one cancel, 100-request balance and 115/115 zero-live final counters pass. Serving source `805e7ba2d809bc1d2993153850cbc5ce9868345b`. Historical static failures remain immutable. |
| trim / test | Thirteen exported core patches apply to pristine v6.18.57; tree `6a5e4ea947a4b5b8c993081c1e9765d0dd9eb4a8` matches the new owner format during this run. C/Rust build/static/KVM pass; image hash differences are provenance only. Uncommitted owner pin edits were excluded. |
| test / infrastructure | Prior 215247Z ENOSPC remains FAIL; fixed collector and separate passing retries remain recorded. Only test-owned completed source/model copies reclaimed, with a retention manifest; all evidence and compiled images retained. |
| GPU L1 / loader | Delivered wrapper not run here. Native device Graph rejects unresolved relocations before GPU launch. The five-node optimization chain now passes a published-source run; retain its earlier timeout. Multi-CTA Graph/persistent check 896/896 tokens, with one ordered pass and a large normal-engine performance gap, not C1 evidence. A18 remains an open page-selection qualification gap: the permutation-invariant oracle needs a semantic wrong-mapping control, with no native miscompute inferred. A17 exact old Graph image/ELF/config availability remains unknown; locate exact retained artifacts or freeze a new named acceptance. |
| GPU L2 | All three CPU graphics shadows (CEC0/CE97/902D) have scoped typed-replay passes; combined census 103 CPU instances/23 classes, 64 GSP allocations, 201/217 messages. Catalog pruning and explicit watchdog notification also have scoped owner passes; RM allocation/mapping/FECS/transport/bootstrap remain. `watch-observe` is FAIL despite historical raw pass: timeout/probe 0x65/held resources, final census unknown. Keep `no-boot-3d` INVALID_CLASS 0x22 and missing-FECS 0x57 as negatives. Standalone RM-free suite remains pending. |
| GPU K | New K1 single-request KV/cursor restoration passes 12 positive guests/96 next tokens. Restore pause medians 6.024/6.234 s exceed 5 s, no gateway recovery or optimized Linux baseline; retain corruption rejection as expected negative. Preserve K2 WPR2 bootstrap failure and payload-preflight unknown bad bytes; no general impossibility/adoption conclusion. |
| performance / backend | Full matched protocol remains not_run. Specialized megakernel correctness failures stay excluded from wins. A07/A08/A09: actual-send TTFT versus planned arrival, half-open N/rate goodput window excluding drain, intersect/clip trace intervals; owners recalculate owned measurements while preserving history. |
| Claude / coordinator | Protected design still has stale receiver/test status and inconsistent warm-C2 completion wording versus D2 request-state/K2-equivalent requirements. Reconcile from exact current evidence; C1 unproved, C2 partial, C3 deferred. Test lane edits no protected files. |

[Current summary](2026-11-01-summary.md), [raw static proof](2026-11-01-233945Z-2061457/evidence/kernel-image.json),
[actual runtime](2026-11-01-233945Z-2061457/evidence/integration-results.json), [source/cleanup](2026-11-01-233945Z-2061457/source-provenance.json),
[GPU owner paths](2026-11-01-gpu-status.json), [ENOSPC attempt](2026-11-01-215247Z-1647057/run.json).
