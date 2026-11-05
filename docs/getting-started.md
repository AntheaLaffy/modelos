# Getting started

Use the GPU-free core check first. The [status table](STATUS.md) states what
it proves. The GPU path remains a hardware-specific research prototype.

## A clean host or guest

The [isolated bootstrap](../bootstrap/README.md) installs a pinned Ubuntu build
environment and all former Workspace prerequisites. Start with
`sudo ./modelos bootstrap --cpu-only --state /var/lib/modelos-cpu-check`.
The same guide lists the required local licensed inputs and the one GPU command
for the freeze. CPU validation has passed; GPU build/capture/native HTTP has
not been run by the repo lane. The remaining sections document the existing
prepared-environment interface.

## Core without a GPU

Install Rust **1.98.1**, Cargo, rustfmt and Clippy on Linux x86-64. From the
repository root:

```sh
cargo build --manifest-path serve/core/Cargo.toml
cargo test --manifest-path serve/core/Cargo.toml
cargo fmt --manifest-path serve/core/Cargo.toml -- --check
```

The ten existing tests exercise admission, stale handles, cancellation,
quarantine, scheduling, prefix ownership and continuous batching with a CPU
fixture. They download no model and need no root/KVM. `target/` is ignored.
[CI](../.github/workflows/ci.yml) contains the lint command and its two existing
host-build exceptions.

## GPU prerequisites

The implemented path targets the prepared x86-64 Workspace, RTX 5090 sm_120,
specific fork pins and capture profile. Spark/GB10, other GPUs and bare-metal
deployment have no acceptance here. The evaluation host has 64 GiB RAM;
plan-v2 guests use 32768 MiB and a passed-through 32-GiB GPU. The shared `serve/eval/guest.py` launcher now replaces legacy CPU/RAM/network
flags in the migrated production and Strata runners. See its
[setup contract](../serve/eval/README.md); current native kernels may still
need rebuilding for eight/twenty CPUs. No final quiet-host table is qualified.

Build tools: GCC, make/binutils, Clang/LLVM 19, flex, bison, bc, libelf/libssl
development files, Python, QEMU/KVM, OVMF, cpio, gzip, Rust 1.98.1 with
`rust-src` and `x86_64-unknown-none`. The capture guest uses SGLang 0.5.23,
Torch 2.14.1+cu130 and NVIDIA 615.78.08. Public source pins are in
[serve/sources.env](../serve/sources.env), [kernel/sources.env](../kernel/sources.env)
and the [fork guide](../kernel/patches/README.md).

The current tool requires these prepared assets outside Git:

| Location | Input |
|---|---|
| `/workspaces/models/qwen3-0.6b/hf` | User-supplied BF16 weights/config/tokenizer |
| `/workspaces/venvs/perf-sglang` | Exact production Python environment |
| `/workspaces/src/nvidia-stock`, `nvidia-modelos` | Stock/modified open driver sources |
| `/workspaces/kernels/linux`, `native`, `init-root` | Prepared pinned kernel source/build and capture guest |
| `/workspaces/build/perf/init-root` | Reference guest assets used by `serve/kernels/prepare.sh` |
| `/workspaces/serve` | Writable captures, images, caches and toolchain |

See [capture provenance](kernels/PROVENANCE.md), the
[reference guest](gpu-serve/README.md) and
[production adapter](../serve/gpu-l1/generic/README.md) for preparation details.
The new bootstrap automates that preparation in an isolated rootfs; the
legacy commands below still expect those paths. Preserve other lanes'
source/build trees. Firmware and extracted closed kernels stay outside Git.

## One CLI to build and run

Expose the existing CLI from the repository root:

```sh
export PATH="$PWD:$PATH"
modelos image build --help
modelos image run --help
```

With the prerequisites prepared, obtain references from the original SGLang
worker and build/run the generic serving image:

```sh
modelos image build --engine sglang \
  --model /workspaces/models/qwen3-0.6b/hf --batch 1 \
  --serve --fresh-reference --output /workspaces/serve/my-image
modelos image run /workspaces/serve/my-image --batch 1
```

The output directory must be new. `--config CONFIG` reuses an accepted
`command.json`/`requests.json` profile. Add `--text-reference` with that exact
profile's original-worker text oracle for tokenization/detokenization in the
HTTP boundary. Without it, this is an ID-boundary diagnostic. `--reference`
reuses an already-qualified exact-profile reference. Other shapes need matching
captured buckets/family cases. `--serve` requires SGLang; the CLI's vLLM capture
option is not a qualified native vLLM service.

Tools acquire `/workspaces/gpu.lock`. The hardware owner handles any existing
stop/falloff condition. Capture uses full Linux/CUDA; the serving image restores
into the kernel-only node. A host Python text gateway is the default. The
in-kernel text option binds a separately built
[CPU text runtime](../serve/cpu-text/README.md); it is not enabled automatically.
Production prefix/chunked-prefill coverage remains incomplete.

`image run` executes the bounded oracle/benchmark harness and tears down its
guest. It is not a daemon installer or public deployment API. Its run directory
contains commands, checks, counters and console output. Preserve it and register
numbers under [results](../results/README.md). Cold restore and warm throughput
are different measurements. Relabeling an old run cannot qualify it under v2.

CPU kernel boot/LLM controls and historical experiments remain in the
[test plan](test-plan.md) and [historical index](maintenance/legacy-index.md).

## Test the merged system

Use one entry point:

```sh
./modelos test unit
./modelos build --out /var/tmp/modelos-build
./modelos test cpu --build /var/tmp/modelos-build --wait
./modelos test gpu --build /var/tmp/modelos-build
```

`unit` needs no GPU or VM. `cpu` boots the same image without a GPU and checks
real HTTP/TCP using a recorded response fixture; it does not prove model math.
VM suites print `/workspaces/modelos/jobs/NAME/done.json`, the success/failure
marker. GPU validation is asynchronous and serialized by the shared GPU lock.
Use `--wait` for CPU CI. Performance runs require an explicit pinned manifest;
see the current [test plan](test-plan.md) for gates, prerequisites, runner
placement, missing capabilities and result registration.
