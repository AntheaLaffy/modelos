# Model object core

`src/objects.rs` is allocation-free Rust shared by the kernel service and a
Linux control. An Instance exclusively owns its Engine. Transports receive
session-bound, generation-checked Request handles, never arena addresses.
Admission reserves the complete image-declared host/device envelope. Output
completion and transport retirement are separate; uncertain device work is
quarantined rather than recycled. Engines implement load/reserve,
`run_batch(phase, work, outputs)`, release and unload. Batch size must reflect
the backend's actual ABI.

CPU contract checks (no GPU):

```sh
CARGO_TARGET_DIR=/tmp/modelos-core cargo test --manifest-path serve/core/Cargo.toml
```

The CPU engine is a deterministic contract fixture, not a model or performance
baseline. Retain/restore, prefix sharing, training Jobs/Tasks, device-reset
recovery and adversarial isolation are not implemented. No C1/C2 acceptance
follows from these tests. The first engine binding targets existing AlpinDale
prefill/decode without changing its kernels.

## Kernel and Linux bindings

The GPU TCP service in Linux fork commit `c93a9e117` selects the object core
instead of `serve_core.c`. Its transport holds sockets and object handles;
only the Instance-private Engine acquires arenas or submits device work.
`modelos_gpu_run_phase` executes one fenced, unchanged AlpinDale decode or
64-token tensor-prefill quantum. The Rust core selects the next phase and
request. This replaces the service harness's resource and scheduling path;
it does not wrap its old domain scheduler. Existing GPU bootstrap/RM still
prepares the fixed image pool before service activation. On-demand loading,
exact unique physical-byte accounting and reusable device recovery remain open.

Use a private checkout of `yunwei37/linux` at that revision and the existing
qualified AlpinDale L1 build inputs. Install Rust **1.98.1**, its `rust-src`
component and the `x86_64-unknown-none` target. The freestanding build recompiles
`core` for the kernel's static, no-redzone, no-unwind ABI; bounds/invariant panics
trap immediately. It uses Cargo's unstable build-std support with this pinned
toolchain. It does not enable Linux's general Rust module infrastructure.

```sh
bash serve/core/build.sh /workspaces/core-linux
python3 serve/core/build-linux.py
flock /workspaces/gpu.lock python3 serve/core/smoke.py --policy deadline
flock /workspaces/gpu.lock python3 serve/core/smoke.py --linux --policy deadline
```

Repeat the last two commands with `--policy round-robin` for the policy ablation.
The smoke warms 128/128 once, checks a timed 128/128 request, then checks five
short streams arriving together on connections established before their scheduled
sends. Logs go to `/workspaces/logs/core/`, never Git.
This small cohort can reject a mechanism or catch regressions; it cannot certify
P99 capacity, energy or the paper performance target.

The Linux control runs the same Rust bridge and core in a process pinned to
CPU 0, with the same cubins/geometry, weight/header/RoPE bytes, per-request arena
capacity, phase granularity, SLO, greedy numerics and TCP frames. Both use a
four-vCPU, 8-GiB guest. CUDA Graph submission versus native QMD is the backend
submission difference under test; no kernels are changed. Linux uses a compact
poll loop; the kernel uses a transport thread and one scheduler worker.
The comparison measures this implementation pair, not all possible Linux tuning.
The Linux control covers submit, cancel, stats and drain; persistent-session
HELLO is not implemented there. The kernel retains persistent sessions. The
smoke uses a fresh connection per request on both sides.

Shared `serve/sources.env` still belongs to the service lane. Its pin and its
Makefile/source consistency checks need an owner update before the standard
shared builder selects the core. Engine/production-kernel handoff should export
`run_batch(phase, typed_work)` and completion fences; AlpinDale currently declares
`max_batch=1`. Prefix-sharing and tier-placement experiments need an engine that
exports checked KV/weight extents; training needs real Job/Task execution. No
unsupported sharing, tier transfer or optimizer progress is simulated as a result.
