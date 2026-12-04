# Device benchmark dispatch

The g485 runner pod runs one BusyBox cron daemon, installed by
`bash eval/ci/install-device-schedule.sh`. It dispatches `device-bench.yml` on
`main` with `part=hourly`: g485 at minute 00 UTC and lab at minute 30 UTC.
The RQ1-large slot runs one original large point on g485; on lab it runs the
existing RQ1-small batch because all large points contain Flash. The result
records the actual batch name. Flash model disks are not transferred to lab.
Other lab batches select their existing non-Flash scenes before provisioning;
scenes declaring the Flash weight pack, including mixed chat scenes and a
baseline with that declared disk, stay on g485 in the same five-part rotation.
Baselines with complete successful receipts are reused. Failed, censored or
missing-field historical receipts do not suppress the quote 667 supplement.
`baseline_part` in the benchmark manifest supplies the queue; g485 runs one
pending scene per original RQ slot before regular system points resume.
The `remaining-20261204` campaign records each supplemental launch under
`/workspaces/modelos/evidence/baseline-once/remaining-20261204/<scene>.json`.
That marker prevents duplicate launches in this campaign; it is not a passed
receipt. After a failed supplement, the next scheduled slot advances. Retry
markers follow scene, guest launcher, stock runtime and engine script repairs;
queue-only changes do not renew attempts. This includes the guest lease fix
in `09f9164b7` after the 16:30 lab VFIO-busy failures. Unused Flash disk
dependencies are removed from the 27B MTP W1/session and RQ1 count-eight
controls; real Flash-predecessor activation scenes retain their disk.
Deferred candidates are reconsidered against the actual remaining time after
the reserved jobs finish; each baseline still needs its full original cap.
Missing RQ2 27B activation and cold baselines reserve their full 1200-second
cap before native/session points. RQ4 W1 baselines precede concurrency and W2
points; Linux same-Image controls lead RQ5, ahead of stage collection. Within
each priority, never-attempted points lead prior attempts. Native activation
keeps its 300-second submission-to-teardown cap, including the runtime build.
Run 47325763797 at 614717ddc ended after its three selected jobs (336.154 s):
activation's old 120-second cap terminated the kernel build before guest boot.
Its SGLang cold guest failed on an undeclared default Flash disk. Stock perf
guests now attach only their declared disk; that named repair has one
`cold-start-27b-sglang-sample20-declared-disk.json` attempt marker, retaining the
earlier marker and receipts. Frozen scenes and the hourly GPU slots are unchanged.
A baseline retains its scene's whole-run cap plus the suite's 60-second margin,
so its original readiness budget is no longer cut to 60–90 seconds.
Suite results export `baselines` with original samples, commit and run identity.
Input transfers resolve their source roots through the runner's symlinks, including
lab's `/workspaces/mirror` destinations for the original Qwen3Guard inputs.
GitHub's schedule trigger is removed; the runner's cron is the sole automatic
trigger. Workflow dispatch remains available for an immediate batch.

Before dispatch, the script checks this UTC hour's workflow runs for the device,
including queued runs identified by the workflow run title. Older runs are
identified by job labels. A per-device lock serializes local invocations, and a
successful dispatch receipt prevents another local dispatch before the run is
visible through the API. API lookup failures stop dispatch instead of guessing.
The workflow retains the lab's avoided intervals and its existing concurrency.

Installed scripts, crontabs, locks, receipts and logs live under
`/workspaces/.agent-state/actions-runner/device-schedule`. The installer starts
cron in a detached session and hooks the runner's `run.sh` so restarting the runner also
starts the same cron daemon; its lock prevents duplicate daemons. The token is
read from the Workspace's existing credential mount on each invocation.

`bash eval/ci/install-unit-runner.sh` installs the separate `modelos-unit`
listener on the same pod. An active unit run finishes before the latest pending
main push starts; only the CPU listener has the `modelos-unit` label. The GPU listener retains
`modelos-g485` and `modelos-gpu` for device batches. Unit tests use retained host
inputs without launching a guest or acquiring the GPU.

The unit supervisor starts with the existing GPU runner's `run.sh`, restarts
its listener on exit, and is also restarted by the existing cron each minute.
Its process tree runs in the pod's `modelos-unit` cgroup with a 5 GB memory-high
value, a 6 GB hard limit and no swap. Cargo uses four build workers; Rust tests
run one at a time to bound simultaneous retained input buffers.
The listener and its jobs use nice 15 and idle I/O priority beside device work.
State and logs stay in `/workspaces/.agent-state/actions-runner-unit`.
