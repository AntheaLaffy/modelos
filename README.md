# ModelOS

ModelOS is a research prototype of a **model-specialized operating system**.
It starts from Linux source and aims to make model instances, inference
requests and training jobs the objects that own machine resources, replacing
the usual general-purpose OS plus model-serving runtime stack.

The target service runs in ring 0 in one privileged address space, without
user processes, POSIX or per-process virtual memory. Hardware page tables,
interrupts, physical memory allocation and driver mechanisms remain as needed.
The design calls for load-time compilation with a mature megakernel backend,
a Rust core and direct submission through a modified NVIDIA driver, without
libcuda or CUDA user space in ModelOS. These are design goals; the current
CPU prototype and GPU experiments below implement only parts of them.

Read the [design](docs/design.md), the governing
[operator instructions](docs/user-instruction.md), and the
[documentation index](docs/README.md).

The current goal is best-in-class performance with a significant advantage
over existing systems; isolation is deferred under the
[performance-first design](docs/design.md#0-performance-focus-quote-41-2026-11-01).
A matched performance advantage has not yet been demonstrated.
The requested launch comparison includes persistent kernels, CUDA Graph
and their combination; graph/hybrid execution is not yet qualified by the
linked runs ([governing instructions](docs/user-instruction.md)).

## Current status

This is an early research system, not a production runtime. The following
records describe completed runs; they do not imply a service is currently up.

| Track | Recorded result and boundary | Evidence |
| --- | --- | --- |
| Kernel trimming | C and Rust kernel-only images boot in KVM without user init or initramfs. Current CPU profiles remove user-entry and process-MM code; internal kernel tasks and hardware mappings remain. | [Report](docs/kernel-trim/README.md), [classification](docs/kernel-trim/trim/classification.md), [CPU boot](docs/kernel-trim/trim/current-cpu-boot.log) |
| CPU serving | Qwen3-0.6B runs in a four-vCPU, 4-GiB KVM guest. Five prompts match 64 greedy reference tokens each; concurrency, cancellation and arena reclamation are checked. The recorded VM was stopped after acceptance. | [Report and reproduction](docs/minimal-serve/README.md), [results](docs/minimal-serve/results.json), [test log](docs/minimal-serve/tests.log) |
| GPU reference | An ordinary Linux guest with the full NVIDIA stack passes a checked RTX 5090 cubin computation. This validates the reference environment, not ModelOS GPU inference. | [Report](docs/gpu-serve/README.md), [result](docs/gpu-serve/reference-result.json), [console](docs/gpu-serve/reference-boot.log) |
| L1 GPU replay | Demonstrated on RTX 5090 in fresh kernel-only guests: direct RM, persistent GPU Qwen3-0.6B and 320/320 tokens per run. A symbolic resource-table interpreter passes both 8-GiB/4-vCPU and 12-GiB/2-vCPU layouts with the same image/trace. Arbitrary CUDA replay, a TCP GPU service and a performance advantage remain unqualified. | [L1 report](docs/gpu-serve/l1.md#follow-up-1-reusable-resource-replay-and-two-guest-configurations), [matrix manifest](docs/gpu-serve/l1-replay-matrix.json) |
| L2 GSP/MMIO replay | In progress: instrumented stock-driver captures and checked cubins are recorded, including joint user-mapping observations. RM-free replay and kernel-only integration are not implemented/qualified; measured RM removal is zero. | [L2 report](docs/gpu-serve/l2.md#joint-observations-and-the-replay-admission-blocker) |
| Kexec/KHO | In progress: stock-to-stock and ordinary-Linux-to-trimmed-receiver warm RAM continuity both pass for 2 MiB. The minimal receive-only path resolves the older producer-config link failure. GPU K1/K2, retained model/device state and first-token timing remain unverified. | [Receiver report](docs/kernel-trim/README.md#kho-receiver-integration-2026-11-01), [warm result](docs/kernel-trim/kho/warm-result.json), [GPU follow-up](docs/gpu-serve/kexec.md#results) |
| CPU test acceptance | Unit/numerics, C/Rust boot/static checks and CPU service runtime checks pass. Overall acceptance remains **FAIL**: the separate serving ELF retains `do_mmap`, `handle_mm_fault`, `start_thread` and `user_mode_thread`. | [Fresh test summary](docs/test-results/2026-11-01-summary.md), [static failure handoff](docs/test-results/2026-11-01-lane-handoff.md) |
| Research | Primary-source survey is recorded. Backend target qualification, an optimized same-backend OS benefit, GPU-state handoff and production training are not established; isolation is deferred. | [Research summary](docs/research/README.md), [related work](docs/related-work.md) |

The original [design proposal](docs/proposals/design-draft.md) is retained as
provenance for the coordinator-adopted [design](docs/design.md). Its original
status snapshot may precede later results; use the evidence-linked track
reports above for current acceptance.

## Evidence and results

| Demonstration | One evidence entrypoint |
| --- | --- |
| Kernel-only C/Rust boot; 644,096-byte CPU bzImages and source/ELF checks | [Kernel acceptance record](docs/test-results/2026-11-01-kernel.json) |
| CPU Qwen3-0.6B serving, 320 reference tokens, concurrency/cancellation and reclamation | [CPU runtime record](docs/test-results/2026-11-01-184337Z-773664/evidence/integration-results.json) |
| Hardware GPU bring-up replay and persistent Qwen3: 320/320 tokens in each of two fresh guest layouts | [L1 replay matrix](docs/gpu-serve/l1-replay-matrix.json) |
| g485 GPU/audio/Thunderbolt passthrough setup exercised by a checked stock guest | [Assignment and reference manifest](docs/gpu-serve/reference-result.json) |
| CPU functional tests pass; one serving-image static acceptance check fails | [Fresh test results](docs/test-results/2026-11-01-summary.md) |

## Repository layout

```text
docs/                   documentation index, design and evidence
  kernel-trim/          trimming reports and recorded measurements
  minimal-serve/        CPU serving report and evidence
  gpu-serve/            stock GPU reference and GPU-path reports
  proposals/            retained design proposal and new review proposals
  research/             literature audit, mechanisms and scoped numbers
  references/           original reference material
  test-results/         test-lane run records
kernel/                 source pins, configs, build/boot and audit tools
serve/                  CPU serving prototype and GPU experiments
tests/                  test-lane entrypoints
```

See the [documentation index](docs/README.md) for every document and evidence
inventory. `docs/design/` is reserved for coordinator-authored detail and is
not yet present. See
[repo-layout.md](docs/repo-layout.md) for current ownership, naming conventions
and the owner-applied migration list. Large source trees, model weights,
firmware, traces, VM disks and build outputs stay outside this repository.

## Build and boot

Run commands from `/workspaces/repository` inside the development Workspace.
The recorded environment is Debian 13 with GCC/binutils, make, flex, bison,
bc, libelf/libssl development headers, Python 3 and QEMU x86 with KVM access.
Current trim profiles also use Clang/LLVM 19; Rust builds used Rust 1.85.1
and bindgen 0.71.1. The [kernel report](docs/kernel-trim/README.md) contains
the profile-specific prerequisites and historical checkpoints.

```sh
JOBS=4 kernel/build.sh modelos-trim-cpu
BOOT_TIMEOUT=30 kernel/boot.sh modelos-trim-cpu
python3 kernel/audit-entry.py /workspaces/build/modelos-trim-cpu/vmlinux
```

For the Rust profile, use `modelos-trim-cpu-rust`. The build helper clones
missing Linux sources outside Git, checks the revision in
[`kernel/sources.env`](kernel/sources.env), and writes to
`/workspaces/build/<profile>`. Preserve an existing source checkout if its
revision differs; do not reset another lane's work to satisfy the helper.
The boot helper runs an isolated four-vCPU, 1-GiB guest without GPU, disk or
network and ends it via QMP. It does not install a host kernel.

Canonical source branches are public:

| Source | Branch | Reproducible pin |
| --- | --- | --- |
| [yunwei37/linux](https://github.com/yunwei37/linux/tree/modelos/v6.18.57) | `modelos/v6.18.57` | [sources.env](kernel/sources.env) |
| [yunwei37/open-gpu-kernel-modules](https://github.com/yunwei37/open-gpu-kernel-modules/tree/modelos/615.78.08) | `modelos/615.78.08` | [sources.env](kernel/sources.env) |

The [fork guide](kernel/patches/README.md) explains the source boundary.
Trim/driver implementations live in those forks; historical patch stacks
remain in Git history. Serve-specific integration patches still live here.

## Serve and test

The network-facing request-domain prototype is CPU-only. Follow the exact pinned dependencies,
model preparation, host-reference check and build in the
[minimal serving reproduction guide](docs/minimal-serve/README.md#reproduce-and-lifecycle).
It uses a separate Linux tree, a CPU Python environment and model artifacts
on the Workspace PVC; its historical source/patch recipe differs from the
current trim profile. After preparation and a successful `serve/build.sh`,
use separate terminals in the same Workspace:

```sh
# Terminal 1: keep this controller running until the guest is stopped.
python3 serve/boot.py
```

```sh
# Terminal 2: wait for SERVE_READY in /workspaces/logs/serve/boot.log.
/workspaces/venvs/serve/bin/python serve/client.py --test
/workspaces/venvs/serve/bin/python serve/client.py --prompt 'Explain what a kernel does in one sentence.' --budget 64
/workspaces/venvs/serve/bin/python serve/client.py --stop
```

Use a fresh guest for the recorded counter checks. The client connects to a
temporary Workspace-local endpoint; tokenization runs outside the guest.
This is not an OpenAI-compatible API or a deployed public service. The
[test plan](docs/test-plan.md) now defines the clean-snapshot suites and
prerequisites. Run `tests/run.sh all`, or select `unit`, `kernel` or
`integration`. Integration regenerates its reference dependency and retains
overall failure even when runtime checks pass: the recorded serving-image
[static failure](docs/test-results/2026-11-01-lane-handoff.md) is still
open. These documentation changes do not constitute a new CPU/GPU test run.

For GPU work, start with the
[stock reference guide](docs/gpu-serve/README.md#reproduce-the-reference).
The demonstrated GPU Qwen path has its own [L1 reproduction recipe](docs/gpu-serve/l1.md#reproduce-qwen).
GPU guests belong in the VFIO Workspace and share its existing
`/workspaces/gpu.lock`. L1 currently uses a validation queue; TCP-domain
integration, GPU concurrency/cancellation and performance qualification remain
open. Follow the separately owned [L2](docs/gpu-serve/l2.md) and
[kexec](docs/gpu-serve/kexec.md) reports for their incomplete acceptance.

## Workspaces and machines

| Environment | Role |
| --- | --- |
| `yunwei356/modelos-dev` on `lab` | Repository, CPU kernel builds and KVM tests; no assigned GPU. Checkout: `/workspaces/repository`. |
| `yunwei356/modelos-vfio` on `g485` | GPU experiments through the `vfio-dev` Coder template, with RTX 5090 and Thunderbolt passthrough resources. Serve, L2 and kexec lanes share the one GPU. |
| DGX Spark / GB10 machines | Planned unified-memory and later multi-node evaluation targets in the design; no ModelOS serving acceptance is claimed. |

Keep existing Workspaces, PVCs, source trees, running guests and lane owners
intact. The infrastructure operator manages host binding and recovery;
repository instructions do not authorize host changes. No credentials or
machine addresses are needed in this documentation.

## Contributing and license

See [CONTRIBUTING.md](CONTRIBUTING.md) for the main-only workflow and
evidence rules. ModelOS is currently private and has no selected project
license. The public Linux and NVIDIA forks retain their upstream licensing;
their publication does not assign a license to this repository.
