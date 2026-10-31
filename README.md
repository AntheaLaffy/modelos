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

## Current status

This is an early research system, not a production runtime. The following
records describe completed runs; they do not imply a service is currently up.

| Track | Recorded result and boundary | Evidence |
| --- | --- | --- |
| Kernel trimming | C and Rust kernel-only images boot in KVM without user init or initramfs. Current CPU profiles remove user-entry and process-MM code; internal kernel tasks and hardware mappings remain. | [Report](docs/kernel-trim/README.md), [classification](docs/kernel-trim/trim/classification.md), [CPU boot](docs/kernel-trim/trim/current-cpu-boot.log) |
| CPU serving | Qwen3-0.6B runs in a four-vCPU, 4-GiB KVM guest. Five prompts match 64 greedy reference tokens each; concurrency, cancellation and arena reclamation are checked. The recorded VM was stopped after acceptance. | [Report and reproduction](docs/minimal-serve/README.md), [results](docs/minimal-serve/results.json), [test log](docs/minimal-serve/tests.log) |
| GPU reference | An ordinary Linux guest with the full NVIDIA stack passes a checked RTX 5090 cubin computation. This validates the reference environment, not ModelOS GPU inference. | [Report](docs/gpu-serve/README.md), [result](docs/gpu-serve/reference-result.json), [console](docs/gpu-serve/reference-boot.log) |
| ModelOS GPU path | Built-in RM and direct submission components compile/link. Hardware initialization and launch in ModelOS remain unverified; L1 RM replay, L2 GSP/MMIO replay and Linux-to-ModelOS kexec are experimental paths. | [Direct RM boundary](docs/kernel-trim/trim/direct-rm.md), [GPU follow-up status](docs/gpu-serve/README.md#l1-and-l2-recordreplay), [design](docs/design.md#8-gpu-bring-up-by-record-and-replay-quotes-32-34) |
| Research | Primary-source survey is recorded. Backend target portability, OS-only performance gains, GPU-state handoff and production training/isolation are not established. | [Research summary](docs/research/README.md), [related work](docs/related-work.md) |

## Repository layout

```text
docs/                   documentation index, design and evidence
  design/               design details (design lane)
  kernel-trim/          trimming reports and recorded measurements
  minimal-serve/        CPU serving report and evidence
  gpu-serve/            stock GPU reference and GPU-path reports
  research/             literature audit, mechanisms and scoped numbers
  references/           original reference material
  test-results/         test-lane run records
kernel/                 source pins, configs, build/boot and audit tools
serve/                  CPU serving prototype and GPU experiments
tests/                  test-lane entrypoints
```

Some lane directories are introduced as their work lands. See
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

The working serving path is CPU-only. Follow the exact pinned dependencies,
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
[test plan](docs/test-plan.md) is owned by the test lane and is pending
publication in this snapshot; until it lands, the linked lane reports and
their raw results are the available test instructions and evidence.

For GPU work, start with the
[stock reference guide](docs/gpu-serve/README.md#reproduce-the-reference).
GPU guests belong in the VFIO Workspace and share its existing
`/workspaces/gpu.lock`. Reference success does not establish L1/L2 replay,
GPU model correctness or GPU-state preservation across kexec.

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
