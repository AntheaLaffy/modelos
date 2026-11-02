# Owning-lane handoff — 2026-11-01

Fresh full run `2026-11-01-022031Z-2705975` at `252bf5a8cc1349a6f40730bb45f3bbc37f684f51`: **PASS**. No GPU was accessed.

| Owner | Result and remaining boundary |
| --- | --- |
| serve / trim | No current CPU failure: all four historical static symbols absent; FP32 5x64, four concurrent plus one cancel, 100-request balance and 115/115 zero-live final counters pass. Serving source `805e7ba2d809bc1d2993153850cbc5ce9868345b`. Historical static failures remain immutable. |
| trim / test | Seventeen exported core patches apply to pristine v6.18.57; actual tree `c6d8a9af6e76523735339efd992be87bfe0632bd` and ordered hashes match `controls/series-application.json`. Both C/Rust build/static/KVM checks pass; source pin `f152463669f2e3d20b6bdb814b33e6f65784d218`. ELF comparison uses controls/sysfs after-stage records and is provenance only. |
| test / infrastructure | New event-record compatibility is fixed and validated against actual 15/13/11-patch records; the count/list parser error is retained in the test-only validation capsule. Prior 215247Z ENOSPC remains FAIL; fixed collector and separate passing retries remain recorded. Only test-owned completed source/model copies reclaimed, with a retention manifest; all evidence and compiled images retained. |
| GPU L1 / loader | Delivered wrapper not run here. A12: standalone parallel builder needs an output-directory prerequisite, while the complete ordered prepare/build recipe succeeds; owner documents/initializes it. Native device Graph rejects unresolved relocations before GPU launch. The five-node optimization chain now passes a published-source run; retain its earlier timeout. Multi-CTA Graph/persistent check 896/896 tokens, with one ordered pass and a large normal-engine performance gap, not C1 evidence. A18 remains an open page-selection qualification gap: the permutation-invariant oracle needs a semantic wrong-mapping control, with no native miscompute inferred. A17 exact old Graph image/ELF/config availability remains unknown; locate exact retained artifacts or freeze a new named acceptance. |
| GPU L2 | Typed graphics-shadow replacements have scoped passes. Later direct-BAR0 (102 CPU creations) and no-log-map FECS (103) are independent passes, not a combined result; each retains 64 GSP allocations and 201/217 messages. Catalog pruning and explicit watchdog notification also have scoped owner passes; RM allocation/mapping/FECS/transport/bootstrap remain. `watch-observe` is FAIL despite historical raw pass: timeout/probe 0x65/held resources, final census unknown. Keep `no-boot-3d` INVALID_CLASS 0x22 and missing-FECS 0x57 as negatives. Standalone RM-free suite remains pending. A13 exact-section versus family labels remain an L2 owner correction. |
| GPU K | New K1 single-request KV/cursor restoration passes 12 positive guests/96 next tokens. Restore pause medians 6.024/6.234 s exceed 5 s, no gateway recovery or optimized Linux baseline; retain corruption rejection as expected negative. Preserve K2 WPR2 bootstrap failure and payload-preflight unknown bad bytes; no general impossibility/adoption conclusion. |
| performance / backend | Full matched protocol remains not_run. Quote 48 requires qualified mature megakernel or standard fast-kernel Graph engine selection and port qualification; handwritten paths are functional/size only. Stock CUDA same-arithmetic control checks 448 tokens but not the HTTP/TCP/gateway or SLO path; the native comparison is an earlier run and not OS benefit. Specialized megakernel correctness failures stay excluded from wins. A07/A08/A09: actual-send TTFT versus planned arrival, half-open N/rate goodput window excluding drain, intersect/clip trace intervals; owners recalculate owned measurements while preserving history. |
| Claude / coordinator | Protected design still has stale receiver/test status and inconsistent warm-C2 completion wording versus D2 request-state/K2-equivalent requirements. Reconcile from exact current evidence; C1 unproved, C2 partial, C3 deferred. Test lane edits no protected files. |

[Current summary](2026-11-01-summary.md), [raw static proof](2026-11-01-022031Z-2705975/evidence/kernel-image.json),
[actual runtime](2026-11-01-022031Z-2705975/evidence/integration-results.json), [source/cleanup](2026-11-01-022031Z-2705975/source-provenance.json),
[GPU owner paths](2026-11-01-gpu-status.json), [ENOSPC attempt](2026-11-01-215247Z-1647057/run.json).

Backend owner follow-up ([latest qualification](../megakernel/README.md)):
DPS now passes stock-GPU 5x64 against both CPU/FP32 and HF/FP16, independently
read here against this run's fresh CPU reference; three 128/128 samples also
match. Native replay and matched Linux/ModelOS/SLO comparison remain pending,
B16 unsupported, C1 unproved. AlpinDale original remains 0/5 FP32; head-256
and padded variants each pass only 3/5 FP32 and 1/5 HF BF16. Padded timing
stalled and was terminated; rate unknown. Mirage first failed before graph
compilation on a Transformers compatibility issue; the owner retries in its
isolated environment. Preserve these failures and don't call them GPU-ISA
rejections or eligible wins. No GPU executed by this test lane.

Latest audit follow-up ([control/provenance audit](../audit/2026-11-01-control-repro.md)):
A12 remains with serve/perf: regenerating the frozen throughput client from
archived committed inputs fails because `serve/perf/metrics.py` is absent;
the frozen client itself passes the audit's CPU metric counterexample.
The complete fresh throughput baseline recipe also writes `qwen-gpu.h`
before creating its output directory. Owners publish exact generation inputs
and executable fresh-stage prerequisites. A07/A08 are partially corrected
in the future frozen client, while historical perf implementation/results
and A09 interval accounting still need owner migration. These are independent
audit findings, not failures of this fresh CPU suite or new GPU executions.
The test-owned 15-patch selector/schema finding is independently closed.

L2 owner follow-up ([ownership/MMIO report](../gpu-serve/l2.md)):
Direct-dma reclaims three live VA reservations to zero; a separate flush-owner
variant keeps one required coherent page at PCI-device lifetime. These scoped
passes are independent, not a combined RM-free result; PCI removal is untested.
Launch counters cover instrumented RM accesses and exclude direct consumer
writes; initialization/teardown still retain 201/217 messages. Lossless-ELF storage is independently verified; section labels still mix
families and exact sections. The latest audit confirms A13 remains open: direct-
dma `.data` 735968 includes exact `.data` 636992 and percpu 98976. Standalone RM-free L2 remains pending.

Latest audit/backend refresh ([controls/backend audit](../audit/2026-11-01-controls-backend.md)):
A13 remains with L2: rename exact/family fields and regenerate capsules,
retaining historical evidence. Verified lossless ELF storage does not fix
that label error. A03/A05/A06, A07/A08/A09, A10, A12, A17 and A18 retain their
existing owners and boundaries; the test-owned selector subdetail stays closed.

The later explicit AlpinDale FP32 activation/KV mode now passes stock-GPU
320/320 short-reference and three 128-token outputs; DPS remains the selected
native-port candidate. The new mode does not qualify old BF16 modes or
retroactively remove the padded timing stall. Native replay, whole-path
same-engine OS/SLO acceptance and C1 remain pending. This test lane checked
the published arrays against the fresh CPU and versioned 128-input references:
[readback receipt](2026-11-01-015157Z-2575733/backend-readback.json). No GPU ran.

This request also has an earlier **FAIL** attempt [2026-11-01-021024Z-2649627](2026-11-01-021024Z-2649627/summary.md):
unit/kernel passed, but shared-PVC ENOSPC interrupted serving build and result
writing before a serving VM existed. Integration duration is unknown, with
partial bytes retained. [Infrastructure triage](2026-11-01-021024Z-2649627/infrastructure-triage.json)
and retention receipts preserve the failure and the test-owned cleanup.
The later full retry above is a separate PASS, never a rewrite of that attempt.

The latest L2 owner report composes the fixed cubin's BAR0/VA/flush ownership
and UUID-bound SM-order reply, with checked reclamation/root free, 101 CPU
creations, 63 GSP allocations and 197/213 messages. Named RM text is only 7.55%
smaller (92.45% retained); independent RM-free bootstrap and C1 remain pending.
No GPU ran here. [Owner checkpoint](../../serve/gpu-l2/results/replay-checkpoint.json).

Owner: test/infrastructure for ENOSPC and retention; L2 for independent RM-free initialization. No CPU product regression established by the failed attempt.

Publication follow-up: L2 `watch-direct-map` fails C36F allocation 0x40 after
mapping backing; cleanup restores 4096 bytes, no cubin. Owner L2 tests the
missing GSP NV70-child hypothesis; failed counts do not qualify a reduction.
The separate shutdown control passes but does not propagate its internal
root-Free return. L1 reports checked 448-token body controls near 5 ms and a
fixed large-shared QMD launch policy after Xid13. These are bounded kernel/
launch controls, with one unlocked-clock pass and differing timing brackets;
full matched OS/SLO and native DPS qualification remain pending. Test lane
only read published receipts; no GPU execution.
