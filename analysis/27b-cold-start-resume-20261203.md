# 27B cold-start guest-resume interval, 2026-12-03

Existing receipt only: lab run 47207263743, commit `1290d0f86`, n=1,
`results/bench/20261203T213009Z-1290d0f86-modelos-lab.json`.
Job: `/workspaces/modelos/jobs/bench-cold-start-27b-modelos-sample20-1796333410269564265`.
Sources are its `cold-start.json` and `cold-0/guest/eval-boot.log`, preserved in
the run's `device-bench-modelos-lab-47207263743-1` artifact.
QEMU start to first HTTP token is 15.977944275 s; QEMU initialization is
4.164632792 s; guest resume to first HTTP token is 11.813311483 s.

| Boundary | Seconds | Clock/source |
| --- | ---: | --- |
| Guest resume to observed SERVE_READY | 3.354461234 | Host serial observation, cold-start.json |
| SERVE_READY to first disk acceptance | 0.022058583 | Guest timestamps |
| First disk acceptance to final disk fence | 5.998613901 | Guest Body disk_io_complete |
| Final disk fence to work_data_ready | 2.370623830 | Guest timestamps |
| work_data_ready to request admission | 0.004934538 | Guest timestamps |
| Request admission to reply flush | 0.061470961 | Guest timestamps |
| Residual between host observation and guest intervals | 0.001148436 | Difference to receipt total |

The guest-only rows are differences within one clock. Combining them with
host-observed SERVE_READY leaves the stated residual; it is not a separate
measured compute phase. The host separately observed role entry at
0.781187363 s, image_metadata at 0.882973980 s and gpu_boot at 1.337470884 s
after resume. These are existing host-observed markers, not per-stage CPU time.

The largest measured guest interval is the 5.998613901 s Body disk window:
21,234,802,688 logical transfer bytes, including weight, rotary and Program
parts and sector padding. Its read-Step intervals sum to 5.926409295 s.
Weight/rotary DMA spans 5.810584415 s inside/overlapping this window, from
first_post_ns to last_fenced_ns; it must not be added to disk wall time.
These logs do not timestamp each part separately. The next 2.370623830 s
includes module parsing/relocation/BAR publication, resource and entry
initialization, command preparation and binding. There is no independent
start/end stamp for template recording. The final 0.061470961 s includes
prefill, any on-demand command preparation, prefix handling and reply framing;
it is not an isolated GPU prefill measurement.

The removed work is in Body's disk path. Native RAM admission already reserved
every staging Object before posting any read, but held them in a second Vec.
During I/O, prepare_native_read_impl revisited the source iterator from its
start for every piece, recalculated its staging and allocation layout, moved
the reserved owner into a Read and retained a second allocation fallback.
Admission now writes each original Read directly into the charged metadata
frame. The I/O loop consumes that same table; the second owner list,
per-piece re-preparation and its allocation fallback are deleted. No weight
bytes, disk records, upload fences or hardware mechanisms are removed.
The source ordering and one active read per source device remain as before.
Step continuation identities keep their reserved count across admission.

This is a static work reduction. No new device measurement was run, and no
latency gain is claimed. Device validation uses the runner timer's existing
RQ2 batch with its unchanged cold-start scene and frozen settings.

## Host validation

At parent `9c8350fcf`, the existing Body group passes 10/10. After the change,
that same group passes 10/10 with and without `kernel`; the existing owner
cold-body RAM wait/wake test passes in both configurations. All four
os/models `cargo test --no-run --lib --tests` configurations and the release
`x86_64-unknown-none` role build pass. Focused
host test results add no failure; the complete suite was not run.
Production Rust decreases by 69 lines and test Rust by 10 lines. Existing
reservation coverage now uses the production read table directly, including
partial-admission rollback, retry, Object ownership and original source order.
Raw build and test logs remain in
`/workspaces/.agent-state/coordinator/pod-agents/t-2232-cold-start-resume/`.
