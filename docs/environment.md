# Reproducing the ModelOS environment

## Status and commands

Templates remain generic capability profiles (`vfio-dev`); repository bootstrap owns project dependencies. Full clean-machine build/CPU qualification is **blocked**. Existing Workspace build, unit and CPU gates pass; that is a separate result from a fresh environment.

```sh
./modelos capture environment --unit       # public unit prerequisites, Ubuntu 24.04 + Python 3, root container
export PATH="$HOME/.cargo/bin:$PATH"
./modelos test unit
./modelos capture environment              # acquire pinned public sources/tokenizer; verify or restore canonical inputs
./modelos build
./modelos test cpu --wait
```

`--unit` installs exact Debian package versions from [ubuntu-unit.lock.json](../kernels/capture/environment/ubuntu-unit.lock.json), with apt source/index access disabled during installation. Rust 1.98.1, its standard library, rustfmt and Clippy use the pinned toolchain version. The load generator is `eval/loadgen/client.py`, copied into a job as `loadgen`; it compiles nothing and an old compiled executable is not an input.

Canonical inputs are named in [environment.lock.json](../kernels/capture/environment/environment.lock.json) by fixed paths, package versions, upstream revisions and sizes. `MODELOS_DOWNLOAD_CACHE` defaults to the `cache` root in [`paths.toml`](../paths.toml); downloads use their versioned URL paths. Existing destinations are preserved and checked for the declared size. Public source/model inputs use fixed Git revisions. Downloads are bounded to 10 GB in the Workspace cache, including streamed downloads with no supplied size. Licensed NVIDIA bytes remain operator-supplied.

## Actual reads and inventory

Inventory source: `543a609` (full revision is in the build receipt). `strace -f -qq -e trace=%file` captured successful `openat(..., O_RDONLY...)` calls during canonical build, unit and CPU execution. The lock records trace paths and sizes and every observed absolute Workspace read. Failed opens and path-name searches are not treated as data dependencies. Generated compiler temporaries, Strata objects and job snapshots in the trace are outputs/intermediates, not pre-existing inputs. Linux sources are fetched by `kernels/capture/image/source.py` from `kernels/capture/environment/sources.env` at commit `6636bb5077ca2b252a60ce62a24ed4c8064e8af6`; the source checkout must be clean and match that pin.

Tree sizes are logical byte totals over the declared files, excluding `.git`, `__pycache__` and unread `.update` metadata. Linked/shared libraries can count more than their disk allocation. The lock contains paths, versions and sizes; it carries no vendor file contents or digest fields.

| Path | Bytes | Provenance / acquisition |
|---|---:|---|
| `/var/tmp/modelos-sources/linux` | 1,539,497,952 | Canonical clean Linux-derived source, kernels/capture/environment/sources.env @ 6636bb5077ca2b252a60ce62a24ed4c8064e8af6 |
| `/workspaces/serve/toolchain` | 720,454,445 | Extracted Debian packages; package versions were not retained with the prefix. WABT 1.0.36 and LLVM 19. |
| `/workspaces/trim/toolchain` | 5,095,428 | Extracted flex/bison toolchain; package versions not retained. |
| `/workspaces/hw/m3/generic64-boot-build/init/modelos_m3_boot/state-data.h` | 269,465 | Retained M3 B64 initialization/capture pair. See serve/hw/m3 and the build manifest. No published byte-identical asset URL. |
| `/workspaces/hw/m3/generic64-boot-build/init/modelos_m3_boot/family-data.h` | 156,712 | Retained M3 B64 initialization/capture pair. See serve/hw/m3 and the build manifest. No published byte-identical asset URL. |
| `/workspaces/hw/m3/generic64-core/image.rs` | 615 | Retained M3 B64 initialization/capture pair. See serve/hw/m3 and the build manifest. No published byte-identical asset URL. |
| `/workspaces/hw/m3/generic64-boot-plan.bin` | 173,741,125 | Retained M3 B64 initialization/capture pair. See serve/hw/m3 and the build manifest. No published byte-identical asset URL. |
| `/workspaces/hw/m3/generic64-boot-build-done.json` | 2,190 | Retained M3 B64 initialization/capture pair. See serve/hw/m3 and the build manifest. No published byte-identical asset URL. |
| `/workspaces/hw/m3-generic64-capture-r3/a/tape.bin` | 1,152,855,626 | Retained M3 B64 initialization/capture pair. See serve/hw/m3 and the build manifest. No published byte-identical asset URL. |
| `/workspaces/hw/m3-generic64-capture-r3/b/tape.bin` | 1,153,238,090 | Retained M3 B64 initialization/capture pair. See serve/hw/m3 and the build manifest. No published byte-identical asset URL. |
| `/workspaces/serve/dma-account-r6/image/memory.bin` | 2,876,921,392 | Retained M3 B64 initialization/capture pair. See serve/hw/m3 and the build manifest. No published byte-identical asset URL. |
| `/workspaces/hw/eval-image/text-reference.json` | 638,728 | Retained SGLang 0.5.23 BF16 oracle; original worker commit/config missing. |
| `/workspaces/models/qwen3-0.6b/hf/tokenizer.json` | 11,422,654 | Qwen/Qwen3-0.6B Hugging Face tokenizer; fixed upstream revision. |
| `/workspaces/models/qwen3-0.6b/hf/model.safetensors` | 1,503,300,328 | Qwen/Qwen3-0.6B weights; capture producer input, not read directly by canonical build. |
| `/workspaces/build/core-step/role-expert/expert-fixture.json` | 549 | Retained layer-47 routing/weight/output oracle. See serve/offload/prepare.py. No public regeneration recipe for this exact fixture. |
| `/workspaces/build/core-step/role-expert/image.raw` | 16,852,480 | Retained layer-47 routing/weight/output oracle. See serve/offload/prepare.py. No public regeneration recipe for this exact fixture. |
| `/workspaces/build/core-step/role-expert/strata-tier-data.h` | 1,734,176 | Retained layer-47 routing/weight/output oracle. See serve/offload/prepare.py. No public regeneration recipe for this exact fixture. |
| `/workspaces/build/core-step/role-expert/strata-dispatch-data.h` | 31,492 | Retained layer-47 routing/weight/output oracle. See serve/offload/prepare.py. No public regeneration recipe for this exact fixture. |
| `/workspaces/build/core-strata/source` | 71,618,077 | https://github.com/sergqwer/strata-nvfp4 @ 586dc5e4611bee21b695098921807b71bb4785b3 |
| `/workspaces/build/core-strata/dependencies/llama.cpp-3cf03257f219afbe7334045ff7c6a06ac68c627d` | 172,252,331 | https://github.com/ggml-org/llama.cpp @ 3cf03257f219afbe7334045ff7c6a06ac68c627d |
| `/workspaces/build/core-strata/dependencies/musl-1.2.5` | 3,481,629 | https://musl.libc.org/releases/musl-1.2.5.tar.gz |
| `/workspaces/build/perf/cuda/nvidia/cu13/include` | 21,411,892 | Installed CUDA 13 header set; source package metadata not retained with this directory. Licensed local extraction. |
| `/workspaces/downloads/NVIDIA-Linux-x86_64-615.78.08.run` | 529,834,675 | NVIDIA 615.78.08 installer; local licensed extraction only. Not directly read by canonical build. |
| `/workspaces/serve/loadgen-tools/root/usr` | 692,055 | Debian libjson-c-dev 0.18+ds-1 extracted prefix; set JSON_C_PREFIX to this path. Canonical build rebuilds the generator from Git. |
| `/workspaces/venvs/perf-sglang` | 10,525,110,923 | Retained optional stock benchmark environment; distribution RECORD and files pinned; no complete versioned wheel source set retained. |
| `/workspaces/venvs/perf-vllm` | 11,802,909,190 | Retained optional stock benchmark environment; distribution RECORD and files pinned; no complete versioned wheel source set retained. |
| `/workspaces/venvs/perf-trtllm` | 16,523,656,168 | Retained optional stock benchmark environment; distribution RECORD and files pinned; no complete versioned wheel source set retained. |
| `/workspaces/build/perf/root/usr/lib/firmware/nvidia/615.78.08/gsp_ga10x.bin` | 27,043,992 | Extract locally from NVIDIA 615.78.08 installer, licensed bytes excluded from Git. |
| `/workspaces/build/perf/root/usr/lib/firmware/nvidia/615.78.08/gsp_tu10x.bin` | 22,901,632 | Extract locally from NVIDIA 615.78.08 installer, licensed bytes excluded from Git. |
| `/workspaces/venvs/perf-sglang/lib/python3.12/site-packages/nvidia/cu13/lib/libcublas.so.13` | 54,177,976 | Local cuBLAS 13.1.1.3 from licensed distribution; never download or redistribute implicitly. |
| `/workspaces/venvs/perf-sglang/lib/python3.12/site-packages/nvidia/cu13/lib/libcublasLt.so.13` | 541,607,888 | Local cuBLAS 13.1.1.3 from licensed distribution; never download or redistribute implicitly. |
| `/workspaces/build/core-step/role-ple/ple-fixture.json` | 534 | Retained cold PLE routing/packed-row/decoded oracle, required by offload:3e60bb98. Exact producer unavailable in canonical bootstrap. |
| `/workspaces/build/core-step/role-ple/image.raw` | 11,437,056 | Retained cold PLE routing/packed-row/decoded oracle, required by offload:3e60bb98. Exact producer unavailable in canonical bootstrap. |
| `/workspaces/build/core-step/role-ple/ple-input.bin` | 12 | Retained cold PLE routing/packed-row/decoded oracle, required by offload:3e60bb98. Exact producer unavailable in canonical bootstrap. |

Build directly reads the M3 headers, identity, two tape files, typed plan, manifest, model/program payload, tokenizer, retained text oracle, Strata fixture/header files, Strata/ggml/musl sources, CUDA headers and toolchain files. `tools/build.py` compiles `os/server/text` directly from Git into the canonical static archive; it does **not** read the old frozen AOT object listed in the historical M3 receipt. The Qwen safetensors, NVIDIA installer/firmware and cuBLAS are capture/stock-control producer inputs rather than direct canonical-build inputs. LLVM/WABT/OVMF are covered by the toolchain tree. `JSON_C_PREFIX=/workspaces/serve/loadgen-tools/root/usr` was required on this host for json-c; a fresh unit bootstrap installs the pinned public json-c development package instead.

Unit reads host Rust/compiler/libcurl/json-c inputs. CPU additionally reads the built kernel, content-addressed disk, frozen oracle/loadgen/gate library, QEMU and OVMF. Build artifacts are named outputs in `build-done.json` and job inputs, not a second environment source.

Perf is manifest-dependent: `eval/artifacts.py` references the selected client environment, interpreter, corpus/reference corpus and explicitly declared artifacts; `eval/stock.py` also reads the selected stock kernel, init-root, modules and perf root. Failure recovery in `eval/health.py` reads the stock CUDA environment. The three retained environments above were inventoried from actual files, not inferred from directory names. Their historical version-only lock does not provide wheel archive paths and producer commits or a portable reconstruction of local CUDA/TensorRT components. **No new perf run was executed for this inventory**, and the arbitrary manifest/stock-root closure remains unqualified. A new manifest is an additional input contract, not covered by a successful unit/CPU run.

Observed host executables (Debian 13.6 Workspace; their shared libraries, headers and Python stdlib come from the OS; the Ubuntu unit-package lock defines the fresh-container equivalent):

| Tool path | Bytes | Package origin |
|---|---:|---|
| `/usr/bin/python3.13` | 6,832,784 | python3.13-minimal |
| `/usr/bin/x86_64-linux-gnu-gcc-14` | 1,162,264 | gcc-14-x86-64-linux-gnu |
| `/usr/bin/x86_64-linux-gnu-g++-14` | 1,166,360 | g++-14-x86-64-linux-gnu |
| `/usr/bin/make` | 278,448 | make |
| `/usr/bin/pkgconf` | 45,096 | pkgconf-bin |
| `/usr/bin/qemu-system-x86_64` | 28,994,112 | qemu-system-x86 |
| `/usr/bin/ip` | 721,912 | iproute2 |
| `/usr/sbin/tc` | 593,608 | iproute2 |
| `/usr/local/bin/git` | 20,507,344 | unknown |
| `/usr/local/cargo/bin/rustup` | 20,838,840 | Rust release distribution (rustup) |
| `/usr/local/cargo/bin/rustup` | 20,838,840 | Rust release distribution (rustup) |

## GPU preparation

```sh
./modelos capture environment --gpu \
  --nvidia-installer /path/to/NVIDIA-Linux-x86_64-615.78.08.run \
  --cublas-dir /path/to/locally-licensed/cu13/lib \
  --cuda-headers-dir /path/to/locally-licensed/cu13/include
```

For a CPU-only build, `./modelos capture environment --cuda-headers-dir /path/to/locally-licensed/cu13/include` can prepare the dispatcher's CUDA headers without probing a GPU.

This checks the supplied installer size, extracts it to temporary Workspace storage without installing a driver, and checks the declared licensed input paths and sizes. Preparation finishes before the shared `/workspaces/gpu.lock` reservation. Under that reservation it reads the PCI vendor ID once and releases the lock. This is a preparation/device check; GPU/VM execution continues through the single `./modelos test gpu` queue.

## Remaining clean-machine and CI blockers

1. M3 headers/identity/tapes/plan/manifest and the 2,876,921,392-byte memory payload have no public byte-identical artifact URL or complete repository-only producer. Existing producer scripts still reach into other prepared source/image trees. The payload combines model data and licensed programs; publishing it as an ordinary Git/release asset is not an acceptable substitute.
2. The Strata layer-47 image, routing headers and expected-output oracle, plus the three cold-PLE inputs added by `3e60bb98` during this lane, are retained capture products. The production source is public/pinned, but the exact fixture producer and input capture are not.
3. The two extracted build toolchain prefixes lack the original complete archive/version manifest. Their observed content is versioned, but the old prefix is only restorable from a supplied cache. CUDA header extraction is likewise a licensed local prerequisite. A new public toolchain needs a build/CPU gate before replacing these pinned prefixes.
4. Optional SGLang/vLLM/TensorRT-LLM environments and stock boot roots need complete wheel/archive paths and producer commits and local licensed extraction recipes for their accepted manifests. A version list alone cannot qualify them.
5. The current build hardcodes prepared `/workspaces` locations and CPU affinity 20–23. The VM launcher hardcodes eight vCPUs, host CPUs 0–7/20–23, KVM, tap/vhost access and `/workspaces` job paths. A small GitHub-hosted runner cannot meet that frozen contract. These kernel/build/launcher changes belong to their owners; this lane does not weaken them to obtain green CI.

Hosted CPU CI remains disabled until **both** full-image public/local-licensed acquisition and a supported hosted CPU execution contract pass in an isolated environment. Existing hosted unit/lint jobs remain enabled. The historical Ubuntu snapshot URL returned HTTP 503 during this run; direct package URLs and paths and producer commits in the new lock remove that snapshot dependency from installation.

## Validation

| Boundary | Result / retained receipt |
|---|---|
| Workspace canonical build | PASS: `/var/tmp/modelos-env/build/build-done.json` |
| Workspace unit | PASS: `/var/tmp/modelos-env/unit/result.json` |
| Workspace CPU | PASS: `/workspaces/modelos/jobs/env-inventory-cpu/done.json`; 1024 exact fixture IDs, TCP traffic, seven negative-image cases, eight halted NMI cores |
| Fresh Ubuntu unit bootstrap | PASS: `/var/tmp/modelos-env/cold-final/rootfs/var/tmp/unit-final/result.json`; independent OS root, public downloads only, no host Workspace |
| Fresh full bootstrap/build/CPU | At the earlier source boundary, full bootstrap exits 1 with exactly 16 missing input groups; pinned Linux/Strata/llama.cpp/musl/tokenizer were acquired and verified. Build/CPU not run because full bootstrap is blocked. Raw log: `/var/tmp/modelos-env/cold-final/rootfs/var/tmp/full-bootstrap-final.log` |
| GPU bootstrap | PASS: `/var/tmp/modelos-env/gpu-check.done.json`; local licensed extraction and size validation and one PCI check under shared flock; no inference claim |

The cold-PLE update from `3e60bb98` was incorporated after that first isolation proof. On the rebased source, isolated unit passed again (`/var/tmp/modelos-env/cold-final/rootfs/var/tmp/unit-current/result.json`), and the updated input checker reported **19** missing groups (`/var/tmp/modelos-env/cold-final/rootfs/var/tmp/bootstrap-current.log`). The three additional inputs are independently pinned in the inventory above.

The lock includes fixed paths for these receipts and the isolated source overlays. The isolated source base is pre-rebase `9adbae8` (public parent `2a916e4c`); CLI/bootstrap files were overlaid explicitly, and their paths and producer commits preserve that distinction. The GPU preparation probe used the working implementation before pre-rebase `4a6fd51`; its exact script revision was not retained, so this is not an exact-final-commit GPU qualification. Current CUDA-header handling was separately checked against the real local header tree. Cache download, corruption rejection, restoration, foreign-destination preservation and licensed-tree relocation passed focused self-checks. Repository lint/format passed. No kernel or build internals were changed.

The rebased canonical build also passed (`/var/tmp/modelos-env/build-current.done.json`); its actual read trace includes all three PLE inputs. The complete collected trace set contains 405 successful absolute Workspace read paths across both source boundaries.

## Workspace recovery and local outputs (2026-11-06)

The Workspace volume is now on g485 NVMe. The pod eviction erased its
`/var/tmp`, including older receipts at paths in the historical audit above.
Those paths do not prove a surviving artifact. Canonical builds now use
`/workspaces/modelos/build`, immutable image disks use `modelos/images`, and
submission snapshots use `modelos/snapshots` under `/workspaces`. The runner
removes every completed submission snapshot, regardless of size, and retains
its input paths and producer commits and cleanup receipt with the job result. GPU submission and
launch require at least 20% free on the host root filesystem.

The frozen QEMU remains 10.2.1, rebuilt from the pinned source after eviction;
the pod's Debian QEMU 10.0.13 is not used. A dedicated stock CUDA recovery check
may run while a recovery marker exists; normal jobs remain blocked. Only a
successful health witness authorizes clearing that marker. This recovery does
not qualify the complete clean-machine environment or full native Qwen Step.
