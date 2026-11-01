# Owning-lane handoff — 2026-11-01

Latest full run `2026-11-01-193449Z-1049989`, project `b01ceb5bbe0400873510b6ae4f6665798008d0fe`.
No product code was modified by test lane.

| Owner | Result and next acceptance boundary |
| --- | --- |
| serve / trim | Runtime PASS, serving static FAIL: `do_mmap`, `handle_mm_fault`, `start_thread`, `user_mode_thread`. Publish the complete serving rebase/build recipe, then rerun all. The committed application still reconstructs upstream `2ff600d29ee478d0a8d46ef8a58afb5e038fe692` with its historical patches; no future-migration acceptance is inferred. |
| trim | Official exporter 9-patch source-only reconstruction to tree `c804a0db94feeb4261eccdf07d8fdd079fc6136d`, source pin `d2d392a2e8caff8ce42baa29c460f75d9aba5ed4`, C/Rust build/static/KVM acceptance PASS. Historical ELF hash comparisons are provenance only. |
| GPU VFIO/reference/L1 | Five scripts are delivered, not run here. Require fresh guest identity, checked cubin, and independent L1 5x64 arrays under shared GPU ownership. |
| L2 | Supply real RM-free replay command and fresh checked GPU-written result manifest. Recording/full-driver smoke is insufficient; no fresh GPU failure was inferred. |
| K | Supply real kexec-to-checked-GPU-first-token, GPU completion/image evidence and host monotonic timing. RAM-only KHO/cubin readiness is not K1 or C2 acceptance. |
| performance / coordinator | Primary and four-mechanism matrices/metrics remain NOT RUN. C1/C2 unqualified; C3 deferred by quote 41. Quote 45's optimized GPU mechanisms are requirements, not results. |

Fresh service accounting: after 100 extra requests 110/110, finally 115/115;
active/live/arena bytes 0/0/0. Test VMs exited normally.

[Static evidence](2026-11-01-193449Z-1049989/evidence/kernel-image.json),
[real tokens/counters](2026-11-01-193449Z-1049989/evidence/integration-results.json),
[official source-series evidence](2026-11-01-193449Z-1049989/evidence/kernel-series.json),
[current summary](2026-11-01-summary.md), [test plan](../test-plan.md).

## Late GPU-owner update

K owner: the normal-release K1 first-token path is now lane-reported PASS;
package its reproducible runner/manifest for the unified `gpu-k1` wrapper.
Held-context K1 and K2 are lane-reported FAIL at the GSP/WPR2 bootstrap guard,
before context adoption. Preserve these negative results and keep them separate
from working K1 and partial C2 payload continuity. L2 owner: diagnostic removal
with built-in RM is not RM-free replay. No GPU test was run by this lane.
[Exact result paths and stages](2026-11-01-gpu-status.json).
