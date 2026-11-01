# Owning-lane handoff — 2026-11-01

Latest full run `2026-11-01-200835Z-1265041`, project `0ad58329b9dd494f8431a530c8c807ff431378e5`, overall **PASS**.
No product code was modified and no GPU was accessed by the test lane.

| Owner | Result and next acceptance boundary |
| --- | --- |
| serve / trim | CLOSED for the tested public serving image: common static audit has no do_mmap, handle_mm_fault, start_thread or user_mode_thread; build, runtime equality, cancel and reclamation all pass. Source pin `ed56973fd7f055a0f448cb04820f7dd013221893`. Prior four-symbol failure remains in the pre-rebase run and is not overwritten. |
| trim | Canonical 9-patch reconstruction, C/Rust build/static/KVM PASS. Actual tree `c804a0db94feeb4261eccdf07d8fdd079fc6136d`; historical ELF hashes are provenance only. |
| GPU VFIO/reference/L1 | Scripts and exact criteria are delivered; these wrappers were not run by the CPU lane. GPU owners execute them in modelos-vfio under their shared lock. |
| L2 | RM-free replay remains unqualified. Supply a real replay command and fresh GPU-written output manifest to `gpu-l2`; native diagnostics retaining RM cannot pass. |
| K | The published normal-release K1 route reports functional PASS (59039, 30.428 s), above the proposed 5-s target. New default `gpu-k1` wraps the published recipe; GPU owners must qualify the wrapper. Held-context K1 and K2 remain measured failures at live-WPR2/GSP initialization; K2's 0x26 fallback is not an old-handle Control return. Preserve the exact negative and implement a valid import/ownership ABI before claiming adoption. |
| performance / coordinator | All performance cells NOT RUN. C1 unproven; C2 partial and full claim unqualified; C3 deferred. Qualify same-backend service, tuned Linux and launch/standard-feature support before measurement. |

[Latest summary](2026-11-01-summary.md), [current static evidence](2026-11-01-200835Z-1265041/evidence/kernel-image.json),
[current runtime evidence](2026-11-01-200835Z-1265041/evidence/integration-results.json),
[pre-rebase failure](2026-11-01-195649Z-1104926/evidence/kernel-image.json),
[GPU owner result paths/stages](2026-11-01-gpu-status.json), [test plan](../test-plan.md).
