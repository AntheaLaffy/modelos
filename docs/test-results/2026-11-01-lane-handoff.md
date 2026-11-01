# Owning-lane handoff — 2026-11-01

Latest full run `2026-11-01-204646Z-1420134`, project `f7c21d107d0431d1ee330f850f47d99251e411c4`, overall **PASS**.
No product code was modified and no GPU was accessed by the test lane.

| Owner | Result and next acceptance boundary |
| --- | --- |
| serve / trim | CLOSED for the tested public serving image: common static audit has no do_mmap, handle_mm_fault, start_thread or user_mode_thread; build, runtime equality, cancel and reclamation all pass. Source pin `35df7f4a7de421246bc8db005979b6e0a5037788`. Prior four-symbol failure remains in the pre-rebase run and is not overwritten. |
| trim | Canonical 9-patch reconstruction, C/Rust build/static/KVM PASS. Actual tree `c804a0db94feeb4261eccdf07d8fdd079fc6136d`; historical ELF hashes are provenance only. |
| GPU VFIO/reference/L1 | Scripts and exact criteria are delivered; these wrappers were not run by the CPU lane. The L1 owner reports TCP/GPU 5x64, concurrent cancellation and 115 balanced releases. Qualify the wrapper's new unique-tagged analyzer paths in modelos-vfio under the shared lock. |
| L2 | RM-free replay remains unqualified. Supply a real replay command and fresh GPU-written output manifest to `gpu-l2`; the direct-GSP compute hybrid passes with retained RM context preparation, but the unprepared-context case still fails and cannot pass RM-free acceptance. |
| K | The published normal-release K1 route reports functional PASS (59039, 30.428 s), above the proposed 5-s target. New default `gpu-k1` wraps the published recipe; GPU owners must qualify the wrapper. Held-context K1 and K2 remain measured failures at live-WPR2/GSP initialization; K2's 0x26 fallback is not an old-handle Control return. Preserve the exact negative and implement a valid import/ownership ABI before claiming adoption. |
| performance / backend | The ordinary-Linux specialized SM120 megakernel fails five-stream token equality against independent BF16 and FP32 references; exclude its speed from eligible wins. Inspect [correctness evidence](../perf/results/20261101T193737Z-megakernel/correctness.json). Test lane did not execute or alter that backend. |
| performance / coordinator | Full 2240-cell C1 and 3840-cell launch protocols NOT RUN, despite the separate ordinary-Linux baseline sweeps. C1 unproven; C3 deferred. Qualify the same-backend service and matched controls before measurement. |
| Claude / design | Reconcile current M3 warm-C2 wording with D2's request-state/K2-equivalent completion condition; update the stale unified-test static-failure row and M3 not-run/link-failure evidence cell from current records. Preserve the distinction between demonstrated weight/cubin/first-token reconstruction and unqualified KV/request-state/live-context continuity. Test lane changed no protected document. |

[Latest summary](2026-11-01-summary.md), [current static evidence](2026-11-01-204646Z-1420134/evidence/kernel-image.json),
[current runtime evidence](2026-11-01-204646Z-1420134/evidence/integration-results.json),
[pre-rebase failure](2026-11-01-195649Z-1104926/evidence/kernel-image.json),
[GPU owner result paths/stages](2026-11-01-gpu-status.json), [test plan](../test-plan.md).
