# Shared evaluation framework

Use `./modelos test unit|cpu|gpu|perf`. The full contract, prerequisites,
coverage limits, manifests and CI placement are in
[docs/test-plan.md](../../docs/test-plan.md).

| Component | Responsibility |
|---|---|
| `job.py` | One job queue under `/workspaces/modelos/jobs`, immutable source/input snapshots, `done.json` on success or failure; every GPU child under `/workspaces/gpu.lock` |
| `guest.py` | Shared QEMU policy, KVM, tap/vhost, CPU affinity and cleanup; library only |
| `gates.py`, `gate.cc` | Shared own-worker exact tokens/final text and the plan's mismatch-rate policy |
| `loadgen/main.cc` | Compiled Poisson HTTP/SSE generator, both exact/non-exact goodput, dispatch qualification and CPU accounting |
| `perf.py`, `perf_client.py`, `boundary.py` | Plan-shaped workload adapter and the same upstream closed client |
| `result.py` | Atomic versioned result envelope and metadata-index row |
| `health.py` | A short stock-Linux CUDA health witness after a failed GPU gate; failed preparation is distinct from observed GPU failure |

Small guests use eight vCPUs on host CPUs 0–7; offload uses twenty on 0–19.
All have 32768 MiB, default clocks/power, q35/KVM, tap/vhost-net and direct TCP.
QEMU I/O, vhost and the client use CPUs 20–23. The timing disk is raw, local
NVMe, read-only, `cache=none`, `aio=io_uring`, one I/O thread, four queues of
1024. CPU absence tests boot the same image without GPU access. No alternate
setup, TCG fallback or host HTTP gateway qualifies a plan result.

`quiet-host.sh` is the existing host-side receipt wrapper for final runs.
Before M5 all runs are diagnostics. Superseded standalone controllers, including the owner/threaded pair and
capture/oracle wrappers, were preserved under `experiments/testing`, since
deleted; there is no second supported launcher or queue. Numerical,
prefix, cancellation, idle and drain checks remain in the new capability adapter.
B24/B48/prefix adapter scenarios are not_run until the system supports them;
archiving their old source does not qualify those features. See
[the migration record](../../docs/handoff/tests.md). Baseline command definitions
remain in `baselines.py`, with accepted stock preparation in `stock.py`.

The production text component's standalone lifetime/ownership regression is
[`tests/text_lifetime.py`](../../tests/text_lifetime.py). It takes an already
built C/AOT-Wasm library and actual tokenizer files; it is a host component
test, separate from the runtime and GPU jobs.
