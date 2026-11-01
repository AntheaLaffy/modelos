# Owning-lane handoff — 2026-11-01

Latest completed CPU run at this handoff: `2026-11-01-183106Z-686884`, project `2ca7d00492f79d9db5f61e4746745e404eb80c55`.
A second full run of the newer committed trim pin is in progress; no result is
claimed for uncommitted serving migration work.

| Owner | Observed result / action boundary |
| --- | --- |
| serve / trim | CPU host/guest numerics and domain tests PASS; serving-image common static audit FAIL. Retained symbols: `do_mmap`, `handle_mm_fault`, `start_thread`, `user_mode_thread`. Publish the serving rebase/build recipe, then rerun integration/full acceptance. Test lane does not change product code or relax the audit. |
| trim | Clean upstream-to-fork reconstruction, C/Rust builds, static audits and KVM boots PASS. Recorded ELF hash differences are informational provenance, not failures. The new receiver pin is being retested separately. |
| GPU VFIO/reference/L1 owners | New scripts are delivered, but no GPU was used by this lane. `gpu-vfio` now requires PCI identities observed inside a fresh guest, not only host bindings. `gpu-l1` builds/probes and independently checks five 64-token arrays. Run these in modelos-vfio under the shared lock. |
| L2 | `gpu-l2` needs the actual RM-free replay command/result, not capture.sh. Supply the documented fresh-run manifest and checked GPU-written array; no fresh GPU failure is inferred from the missing command. |
| K | `gpu-k1` needs real kexec-to-checked-first-token evidence and host monotonic timing. RAM-only KHO and cubin readiness are insufficient. Supply the owner command/manifest; retained object data and K2 context continuity stay separate. |
| performance owner / coordinator | `performance` remains NOT RUN. Exact matrix and metrics include tuned-Linux/same-backend controls plus best supported engines and the design's 1.3x goal. C1/C2 remain unqualified; C3 is deferred under quote 41 and does not block current work. |

Fresh functional counters: after 100 requests, admitted/released
110/110; final
115/115, active/live/bytes
0/0/0.
The test VM exited 0 through QMP.

- [Static audit](2026-11-01-183106Z-686884/evidence/kernel-image.json)
- [Actual generated tokens and counters](2026-11-01-183106Z-686884/evidence/integration-results.json)
- [Source-series provenance](2026-11-01-183106Z-686884/evidence/kernel-series.json)
- [Full machine results](2026-11-01-cpu-summary.json)
- [Current test plan](../test-plan.md)
