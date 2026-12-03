# Device benchmark dispatch

The g485 runner pod runs one BusyBox cron daemon, installed by
`bash eval/ci/install-device-schedule.sh`. It dispatches `device-bench.yml` on
`main` with `part=hourly`: g485 at minute 00 UTC and lab at minute 30 UTC.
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
