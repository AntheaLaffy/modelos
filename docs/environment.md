# Reproducing the ModelOS environment

## Status and commands

Templates remain generic capability profiles (`vfio-dev`); repository bootstrap owns project dependencies. Full clean-machine build/CPU qualification is **blocked**. Existing Workspace build, unit and CPU gates pass; that is a separate result from a fresh environment.

```sh
./modelos bootstrap --unit       # public unit prerequisites, Ubuntu 24.04 + Python 3, root container
export PATH="$HOME/.cargo/bin:$PATH"
./modelos test unit
./modelos bootstrap              # acquire pinned public sources/tokenizer; verify or restore canonical inputs
./modelos build
./modelos test cpu --wait
```

`--unit` installs 144 exact Debian-package archives (119,023,860 bytes), each checked against [ubuntu-unit.lock.json](../bootstrap/ubuntu-unit.lock.json), with apt source/index access disabled during installation. Rust 1.98.1 uses the SHA-checked rustup installer, pinned release-manifest digest and individually SHA-checked component archives, supplied through rustup's verified download cache. Cargo registry checksums come from the repository lockfiles; dependency-free manifests without a committed lock are fetched offline. The load generator is compiled from `serve/eval/loadgen/main.cc` and `serve/eval/gate.cc`; an old compiled executable is not an input.

Canonical inputs are indexed in [environment.lock.json](../bootstrap/environment.lock.json). `MODELOS_DOWNLOAD_CACHE` defaults to `/var/tmp/modelos-downloads`. Existing verified files/directories are indexed by SHA-256 with symlinks, without copying multi-GB inputs. Missing data can be restored from a verified hash cache; changed destinations are rejected. Public tokenizer/model files have a fixed Hugging Face revision and SHA; Strata uses a pinned Git commit plus tree SHA; llama.cpp and musl use SHA-checked release archives whose extracted trees were compared with the retained trees. Unknown-size downloads and individual downloads over 10 GB are rejected when the cache resolves under `/workspaces`. Licensed NVIDIA bytes are never downloaded implicitly or committed.

## Actual reads and inventory

Inventory source: `543a609` (full revision is in the build receipt). `strace -f -qq -e trace=%file` captured successful `openat(..., O_RDONLY...)` calls during canonical build, unit and CPU execution. The lock records trace sizes/SHA-256 and every observed absolute Workspace read. Failed opens and path-name searches are not treated as data dependencies. Generated compiler temporaries, Strata objects and job snapshots in the trace are outputs/intermediates, not pre-existing inputs. Linux sources are fetched by `serve/image/source.py` from `serve/sources.env` at commit `6636bb5077ca2b252a60ce62a24ed4c8064e8af6`; the source checkout must be clean and match that pin.

For a tree, SHA-256 is over compact sorted JSON entries `{path,size,sha256}` for sorted relative file paths, dereferencing file symlinks and excluding `.git`, `__pycache__` and unread `.update` metadata. Sizes are logical byte totals, so linked/shared libraries can count more than their disk allocation. No vendor binaries or file contents are in the lock. Exact provenance gaps are retained below.

| Path | Bytes | SHA-256 (tree where applicable) | Provenance / acquisition |
|---|---:|---|---|
| `/var/tmp/modelos-sources/linux` | 1,539,497,952 | `6f0e487ac39ce4a46d523238933fccb7276e0fd6706ad1fc1e8e12ec83c47b25` | Canonical clean Linux-derived source, serve/sources.env @ 6636bb5077ca2b252a60ce62a24ed4c8064e8af6 |
| `/workspaces/serve/toolchain` | 720,454,445 | `33951da9c9fe1375173389d48c704ceceaf077d08a3f0ec8f7b06945499e7205` | Extracted Debian packages; package versions were not retained with the prefix. WABT 1.0.36 and LLVM 19. |
| `/workspaces/trim/toolchain` | 5,095,428 | `f113b0da2679849b020841e00b12c7dadaa64e27f7ffe7c35664c6b9654376d7` | Extracted flex/bison toolchain; package versions not retained. |
| `/workspaces/hw/m3/generic64-boot-build/init/modelos_m3_boot/state-data.h` | 269,465 | `c0809bd0f2ac03b234ec1951f2bf746834adb2e02c70a73a45709d63390f28ec` | Retained M3 B64 initialization/capture pair. See serve/hw/m3 and the build manifest. No published byte-identical asset URL. |
| `/workspaces/hw/m3/generic64-boot-build/init/modelos_m3_boot/family-data.h` | 156,712 | `80a25395f939bb4ce073ad45fb028ab2d5e908a51f19699e6653922a69936875` | Retained M3 B64 initialization/capture pair. See serve/hw/m3 and the build manifest. No published byte-identical asset URL. |
| `/workspaces/hw/m3/generic64-core/image.rs` | 615 | `9a67ca9d01b7adc5af6fd8b52a46aba070f5484ab2d0689e7677618a479863c0` | Retained M3 B64 initialization/capture pair. See serve/hw/m3 and the build manifest. No published byte-identical asset URL. |
| `/workspaces/hw/m3/generic64-boot-plan.bin` | 173,741,125 | `d2ee4a5f3358fb62b74ba8d957ff9428303bac4ee6f09483c215b5a7bff66938` | Retained M3 B64 initialization/capture pair. See serve/hw/m3 and the build manifest. No published byte-identical asset URL. |
| `/workspaces/hw/m3/generic64-boot-build-done.json` | 2,190 | `1681f66417dc6cb2c4946487da81505182c10c4e53a751fea05e4237a300be28` | Retained M3 B64 initialization/capture pair. See serve/hw/m3 and the build manifest. No published byte-identical asset URL. |
| `/workspaces/hw/m3-generic64-capture-r3/a/tape.bin` | 1,152,855,626 | `cc3b4004938d0706caa0a31d7a6de3f451d796aa46d54ca481b1393e75e80f42` | Retained M3 B64 initialization/capture pair. See serve/hw/m3 and the build manifest. No published byte-identical asset URL. |
| `/workspaces/hw/m3-generic64-capture-r3/b/tape.bin` | 1,153,238,090 | `c3e4dbc399c9155cc696ea991cc4c7f1ffed4f4c4c8bc5d71e3a7b5675e51697` | Retained M3 B64 initialization/capture pair. See serve/hw/m3 and the build manifest. No published byte-identical asset URL. |
| `/workspaces/serve/dma-account-r6/image/memory.bin` | 2,876,921,392 | `4a7345e484305d1d537913d42fb4ce1c6fae4575d5b1450540905b427f736e57` | Retained M3 B64 initialization/capture pair. See serve/hw/m3 and the build manifest. No published byte-identical asset URL. |
| `/workspaces/hw/eval-image/text-reference.json` | 638,728 | `62a5cd1771af778252d938d36a5b9ef665097fced17450fa83c48f2722769ee2` | Retained SGLang 0.5.23 BF16 oracle; original worker commit/config missing. |
| `/workspaces/models/qwen3-0.6b/hf/tokenizer.json` | 11,422,654 | `aeb13307a71acd8fe81861d94ad54ab689df773318809eed3cbe794b4492dae4` | Qwen/Qwen3-0.6B Hugging Face tokenizer; content SHA pinned here. |
| `/workspaces/models/qwen3-0.6b/hf/model.safetensors` | 1,503,300,328 | `f47f71177f32bcd101b7573ec9171e6a57f4f4d31148d38e382306f42996874b` | Qwen/Qwen3-0.6B weights; capture producer input, not read directly by canonical build. |
| `/workspaces/build/core-step/role-expert/expert-fixture.json` | 549 | `2985a34e01122430ac4784d802ca6bfaf44956732c15d03509176fd280ffccb3` | Retained layer-47 routing/weight/output oracle. See serve/offload/prepare.py. No public regeneration recipe for this exact fixture. |
| `/workspaces/build/core-step/role-expert/image.raw` | 16,852,480 | `5d0b84ea2c90b2f7ff966a7352e4a3a81c30220c05da5574c3d6cb792fc8cd17` | Retained layer-47 routing/weight/output oracle. See serve/offload/prepare.py. No public regeneration recipe for this exact fixture. |
| `/workspaces/build/core-step/role-expert/strata-tier-data.h` | 1,734,176 | `b8ec4f2fb7e6c5da9a7641e23c1cd476285d802e7ada9b3cd116f4561ceb844a` | Retained layer-47 routing/weight/output oracle. See serve/offload/prepare.py. No public regeneration recipe for this exact fixture. |
| `/workspaces/build/core-step/role-expert/strata-dispatch-data.h` | 31,492 | `9a928b76470e9d4845ae0a0de522978f1b34647e525968fede599d38933328e0` | Retained layer-47 routing/weight/output oracle. See serve/offload/prepare.py. No public regeneration recipe for this exact fixture. |
| `/workspaces/build/core-strata/source` | 71,618,077 | `d4f9ca69a2a7b9beed3032b1273c86b0d285f1497382a0437fe81da583d80687` | https://github.com/sergqwer/strata-nvfp4 @ 586dc5e4611bee21b695098921807b71bb4785b3 |
| `/workspaces/build/core-strata/dependencies/llama.cpp-3cf03257f219afbe7334045ff7c6a06ac68c627d` | 172,252,331 | `0a8dd5b599323b8e465345c6135fde6c2349838af0c4062d77dd227f027175e7` | https://github.com/ggml-org/llama.cpp @ 3cf03257f219afbe7334045ff7c6a06ac68c627d |
| `/workspaces/build/core-strata/dependencies/musl-1.2.5` | 3,481,629 | `96e935a900bb77429a9e3f5604bb4fb170d07c1aa7db3eadddab4e9496fd4950` | https://musl.libc.org/releases/musl-1.2.5.tar.gz |
| `/workspaces/build/perf/cuda/nvidia/cu13/include` | 21,411,892 | `fb76324b8ae4b6cbd7473456e004b6dc0b07481f31603ac5c1d2e3b633574f3b` | Installed CUDA 13 header set; source package metadata not retained with this directory. Licensed local extraction. |
| `/workspaces/downloads/NVIDIA-Linux-x86_64-615.78.08.run` | 529,834,675 | `3e3f6dddc2ee767a08185300af7be3cb286ece76698d2dde3524599782d07ffe` | NVIDIA 615.78.08 installer; local licensed extraction only. Not directly read by canonical build. |
| `/workspaces/serve/loadgen-tools/root/usr` | 692,055 | `f48300ca7bed6850d1d97061d1969e8fad660e01f5f6a9e8b2d5821e52fadfdf` | Debian libjson-c-dev 0.18+ds-1 extracted prefix; set JSON_C_PREFIX to this path. Canonical build rebuilds the generator from Git. |
| `/workspaces/venvs/perf-sglang` | 10,525,110,923 | `abf9fa653d6d60c6efc2be7d1c55c5e7163277408c84e94be48270c33aeeee5c` | Retained optional stock benchmark environment; distribution RECORD and files pinned; no complete hash-locked wheel source set retained. |
| `/workspaces/venvs/perf-vllm` | 11,802,909,190 | `df278cf58e4653d55a11e236ccc9ad74b5143955af1103a7f3e42dbaadee11bc` | Retained optional stock benchmark environment; distribution RECORD and files pinned; no complete hash-locked wheel source set retained. |
| `/workspaces/venvs/perf-trtllm` | 16,523,656,168 | `d30c4b642f4ed48802704d35f229e4c7f77d25be8a9f02dbdc2b0ccace78d336` | Retained optional stock benchmark environment; distribution RECORD and files pinned; no complete hash-locked wheel source set retained. |
| `/workspaces/build/perf/root/usr/lib/firmware/nvidia/615.78.08/gsp_ga10x.bin` | 27,043,992 | `a20100cafd5a85e22b3e13188339730c6ced94bd5f654984dd2ed274ed58d584` | Extract locally from NVIDIA 615.78.08 installer, licensed bytes excluded from Git. |
| `/workspaces/build/perf/root/usr/lib/firmware/nvidia/615.78.08/gsp_tu10x.bin` | 22,901,632 | `0c6124c11d59900a05ab5461e5fc7087fc6687a1badead49a7eeca6ed13eeb3b` | Extract locally from NVIDIA 615.78.08 installer, licensed bytes excluded from Git. |
| `/workspaces/venvs/perf-sglang/lib/python3.12/site-packages/nvidia/cu13/lib/libcublas.so.13` | 54,177,976 | `25cde432108543626df85d887c730bf2cab96803ca16f9654e4abc8d2b45833e` | Local cuBLAS 13.1.1.3 from licensed distribution; never download or redistribute implicitly. |
| `/workspaces/venvs/perf-sglang/lib/python3.12/site-packages/nvidia/cu13/lib/libcublasLt.so.13` | 541,607,888 | `1489aeb75d55ee55782798343ac66f57771d561cc1fe1e0491568deefa0e6515` | Local cuBLAS 13.1.1.3 from licensed distribution; never download or redistribute implicitly. |
| `/workspaces/build/core-step/role-ple/ple-fixture.json` | 534 | `4386cb93e86509890ad77904dfcdc66fa7154c9d52028d6d354269c641e76f70` | Retained cold PLE routing/packed-row/decoded oracle, required by offload:3e60bb98. Exact producer unavailable in canonical bootstrap. |
| `/workspaces/build/core-step/role-ple/image.raw` | 11,437,056 | `3d3f8adf0ad54a4469eb62a620d96499a92d44f9c42e5905700ff4c3639d0bef` | Retained cold PLE routing/packed-row/decoded oracle, required by offload:3e60bb98. Exact producer unavailable in canonical bootstrap. |
| `/workspaces/build/core-step/role-ple/ple-input.bin` | 12 | `27a94466dc08092a6d908717d6d9d98cfae0f8c5fb8cfe4bfa139453c0f60a28` | Retained cold PLE routing/packed-row/decoded oracle, required by offload:3e60bb98. Exact producer unavailable in canonical bootstrap. |

Build directly reads the M3 headers, identity, two tape files, typed plan, manifest, model/program payload, tokenizer, retained text oracle, Strata fixture/header files, Strata/ggml/musl sources, CUDA headers and toolchain files. `serve/image/text.py` compiles tokenizer AOT from Git; it does **not** read the old frozen AOT object listed in the historical M3 receipt. The Qwen safetensors, NVIDIA installer/firmware and cuBLAS are capture/stock-control producer inputs rather than direct canonical-build inputs. LLVM/WABT/OVMF are covered by the toolchain tree. `JSON_C_PREFIX=/workspaces/serve/loadgen-tools/root/usr` was required on this host for json-c; a fresh unit bootstrap installs the pinned public json-c development package instead.

Unit reads host Rust/compiler/libcurl/json-c inputs. CPU additionally reads the built kernel, content-addressed disk, frozen oracle/loadgen/gate library, QEMU and OVMF. Build artifacts are outputs with SHA-256 in `build-done.json` and job inputs, not a second environment source.

Perf is manifest-dependent: `serve/eval/artifacts.py` reads/hashes the selected client environment, interpreter, corpus/reference corpus and explicitly declared artifacts; `serve/eval/stock.py` also reads the selected stock kernel, init-root, modules and perf root. Failure recovery in `serve/eval/health.py` reads the stock CUDA environment. The three retained environments above were hashed from actual files, not inferred from directory names. Their historical version-only lock does not provide wheel archive hashes or a portable reconstruction of local CUDA/TensorRT components. **No new perf run was executed for this inventory**, and the arbitrary manifest/stock-root closure remains unqualified. A new manifest is an additional input contract, not covered by a successful unit/CPU run.

Observed host executables (Debian 13.6 Workspace; their shared libraries, headers and Python stdlib come from the OS; the Ubuntu unit-package lock defines the fresh-container equivalent):

| Tool path | Bytes | SHA-256 | Package origin |
|---|---:|---|---|
| `/usr/bin/python3.13` | 6,832,784 | `889c603f0d17cb54060951bcf4c4f9b8c9ebd9e52b392c70209bbb9755d797d9` | python3.13-minimal |
| `/usr/bin/x86_64-linux-gnu-gcc-14` | 1,162,264 | `a23ecab8ff08f09ad8c80602c2c5df7f49e09c25905cb8975902e101bf72635f` | gcc-14-x86-64-linux-gnu |
| `/usr/bin/x86_64-linux-gnu-g++-14` | 1,166,360 | `6b3696e4dcb85e1c949c732a02befa50e3983ecf94ce7e8e58d9d503b954b79d` | g++-14-x86-64-linux-gnu |
| `/usr/bin/make` | 278,448 | `8a229baf64671988cfb5af43ba3070c6ce7214cf32bcf96155115559d1466fa7` | make |
| `/usr/bin/pkgconf` | 45,096 | `37fdaa317c00805da16bc9c4c8de2300ad1e34511c33bf5e5170bf52c0e3a48e` | pkgconf-bin |
| `/usr/bin/qemu-system-x86_64` | 28,994,112 | `d3c1a558ad220e77a4412048c8d96b44f8c2b41c7ad2a4ecfe522a4b122fe067` | qemu-system-x86 |
| `/usr/bin/ip` | 721,912 | `024784c6d16b183dc7c97d93a943a9270976f167f95f771e14d72442dc657f0c` | iproute2 |
| `/usr/sbin/tc` | 593,608 | `ffc2020f041201283931835bbba41611b286f72f1c606565593b95957450b863` | iproute2 |
| `/usr/local/bin/git` | 20,507,344 | `61bb3501d9bc5d6bcc7a802d32632fb2faea87d98e91e57cf4b2f3bc046303c8` | unknown |
| `/usr/local/cargo/bin/rustup` | 20,838,840 | `4acc9acc76d5079515b46346a485974457b5a79893cfb01112423c89aeb5aa10` | Rust release distribution (rustup) |
| `/usr/local/cargo/bin/rustup` | 20,838,840 | `4acc9acc76d5079515b46346a485974457b5a79893cfb01112423c89aeb5aa10` | Rust release distribution (rustup) |

## GPU preparation

```sh
./modelos bootstrap --gpu \
  --nvidia-installer /path/to/NVIDIA-Linux-x86_64-615.78.08.run \
  --cublas-dir /path/to/locally-licensed/cu13/lib \
  --cuda-headers-dir /path/to/locally-licensed/cu13/include
```

For a CPU-only build, `./modelos bootstrap --cuda-headers-dir /path/to/locally-licensed/cu13/include` can prepare the dispatcher's CUDA headers without probing a GPU.

This validates the installer SHA, extracts it to temporary local storage without installing a driver, checks the extracted firmware and supplied cuBLAS against their SHA-256, and verifies canonical GPU inputs. All downloads, extraction and hashing finish before the shared `/workspaces/gpu.lock` reservation. Under that reservation it only reads the PCI vendor ID once and immediately releases the lock. This is a preparation/device check, not an inference or recapture qualification. GPU/VM execution continues through `./modelos test gpu|perf` and its single runner.

## Remaining clean-machine and CI blockers

1. M3 headers/identity/tapes/plan/manifest and the 2,876,921,392-byte memory payload have no public byte-identical artifact URL or complete repository-only producer. Existing producer scripts still reach into other prepared source/image trees. The payload combines model data and licensed programs; publishing it as an ordinary Git/release asset is not an acceptable substitute.
2. The Strata layer-47 image, routing headers and expected-output oracle, plus the three cold-PLE inputs added by `3e60bb98` during this lane, are retained capture products. The production source is public/pinned, but the exact fixture producer and input capture are not.
3. The two extracted build toolchain prefixes lack the original complete archive/version manifest. Their observed content is hash-locked, but the old prefix is only restorable from a supplied cache. CUDA header extraction is likewise a licensed local prerequisite. A new public toolchain needs a build/CPU gate before replacing these pinned prefixes.
4. Optional SGLang/vLLM/TensorRT-LLM environments and stock boot roots need complete wheel/archive hashes and local licensed extraction recipes for their accepted manifests. A version list alone cannot qualify them.
5. The current build hardcodes prepared `/workspaces` locations and CPU affinity 20–23. The VM launcher hardcodes eight vCPUs, host CPUs 0–7/20–23, KVM, tap/vhost access and `/workspaces` job paths. A small GitHub-hosted runner cannot meet that frozen contract. These kernel/build/launcher changes belong to their owners; this lane does not weaken them to obtain green CI.

Hosted CPU CI remains disabled until **both** full-image public/local-licensed acquisition and a supported hosted CPU execution contract pass in an isolated environment. Existing hosted unit/lint jobs remain enabled. The historical Ubuntu snapshot URL returned HTTP 503 during this run; direct package URLs and hashes in the new lock remove that snapshot dependency from installation.

## Validation

| Boundary | Result / retained receipt |
|---|---|
| Workspace canonical build | PASS: `/var/tmp/modelos-env/build/build-done.json` |
| Workspace unit | PASS: `/var/tmp/modelos-env/unit/result.json` |
| Workspace CPU | PASS: `/workspaces/modelos/jobs/env-inventory-cpu/done.json`; 1024 exact fixture IDs, TCP traffic, seven negative-image cases, eight halted NMI cores |
| Fresh Ubuntu unit bootstrap | PASS: `/var/tmp/modelos-env/cold-final/rootfs/var/tmp/unit-final/result.json`; independent OS root, public downloads only, no host Workspace |
| Fresh full bootstrap/build/CPU | At the earlier source boundary, full bootstrap exits 1 with exactly 16 missing input groups; pinned Linux/Strata/llama.cpp/musl/tokenizer were acquired and verified. Build/CPU not run because full bootstrap is blocked. Raw log: `/var/tmp/modelos-env/cold-final/rootfs/var/tmp/full-bootstrap-final.log` |
| GPU bootstrap | PASS: `/var/tmp/modelos-env/gpu-check.done.json`; local licensed extraction/hash verification and one PCI check under shared flock; no inference claim |

The cold-PLE update from `3e60bb98` was incorporated after that first isolation proof. On the rebased source, isolated unit passed again (`/var/tmp/modelos-env/cold-final/rootfs/var/tmp/unit-current/result.json`), and the updated input checker reported **19** missing groups (`/var/tmp/modelos-env/cold-final/rootfs/var/tmp/bootstrap-current.log`). The three additional inputs are independently pinned in the inventory above.

The lock includes SHA-256 for these receipts and the isolated source overlays. The isolated source base is pre-rebase `9adbae8` (public parent `2a916e4c`); CLI/bootstrap files were overlaid explicitly, and their hashes preserve that distinction. The GPU preparation probe used the working implementation before pre-rebase `4a6fd51`; its exact script digest was not retained, so this is not an exact-final-commit GPU qualification. Current CUDA-header handling was separately checked against the real local header tree. Cache download, corruption rejection, restoration, foreign-destination preservation and licensed-tree relocation passed focused self-checks. Repository lint/format passed. No kernel or build internals were changed.

The rebased canonical build also passed (`/var/tmp/modelos-env/build-current.done.json`); its actual read trace includes all three PLE inputs. The complete collected trace set contains 405 successful absolute Workspace read paths across both source boundaries.

## Workspace recovery and local outputs (2026-11-06)

The Workspace volume is now on g485 NVMe. The pod eviction erased its
`/var/tmp`, including older receipts at paths in the historical audit above.
Those paths do not prove a surviving artifact. Canonical builds now use
`/workspaces/modelos/build`, immutable image disks use `modelos/images`, and
submission snapshots use `modelos/snapshots` under `/workspaces`. The runner
removes every completed submission snapshot, regardless of size, and retains
its input hashes and cleanup receipt with the job result. GPU submission and
launch require at least 20% free on the host root filesystem.

The frozen QEMU remains 10.2.1, rebuilt from the pinned source after eviction;
the pod's Debian QEMU 10.0.13 is not used. A dedicated stock CUDA recovery check
may run while a recovery marker exists; normal jobs remain blocked. Only a
successful health witness authorizes clearing that marker. This recovery does
not qualify the complete clean-machine environment or full native Qwen Step.
