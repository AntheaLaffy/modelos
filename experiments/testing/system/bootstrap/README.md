# Clean-machine bootstrap

`./modelos bootstrap` creates a **private Ubuntu rootfs**, installs pinned build
inputs, and runs the existing Rust CPU checks. `--gpu` continues through source
build, original-worker capture and an in-kernel HTTP answer, then leaves that
native server running until interrupted. It never installs a driver into the
host, rebinds PCI devices, changes host boot configuration, or downloads model
weights/driver firmware/cuBLAS on the operator's behalf.

The GPU continuation is written but **not executed or qualified** by the repo
lane. The CPU part was checked in a fresh Ubuntu 24.04.3 container. This is a
first-answer diagnostic, not a final evaluation run, benchmark or model-family
portability claim.

## Host and supplied inputs

Start with x86-64 Ubuntu 24.04 (or an x86-64 Linux host/guest with equivalent
namespace support). Install the small host prerequisite set:

```sh
sudo apt-get update
sudo apt-get install -y python3 git util-linux mount tar ca-certificates
```

Root/CAP_SYS_ADMIN must permit private mount/PID namespaces and chroot. Everything
else is installed in the selected state directory, not on the host. A namespace
restriction is an error; bootstrap does not fall back to the prepared Workspace.
Only host DNS and OS CA trust roots are copied into the initial isolated base.
A host kernel is never installed or rebooted.

For the GPU continuation, supply KVM, `/dev/vhost-net`, `/dev/net/tun`, CPUs 0–23
available to the shared launcher, 64-GiB-class host RAM, a 32-GiB RTX 5090 and its
required VFIO functions/IOMMU groups. A nested guest must expose those facilities.
Bootstrap refuses a device still owned by the host NVIDIA/display driver. Device
binding is the hardware owner's setup step, not an installer side effect. The
first configured BDF must be the NVIDIA GPU; list its audio function and all
other assigned controllers as needed. The default example's BDFs are examples,
not device autodetection or permission to take over a display GPU.

Allow roughly 100 GiB of local storage for sources, Python/CUDA dependencies,
kernel builds, weights and captures. The state path must be outside the source
checkout, contain no spaces/shell metacharacters and be empty initially. Do not
point it at another lane's `/workspaces` or build tree. An existing owned state
can rerun CPU checks; GPU rebuilds keep existing snapshots and fail clearly if a
partial/existing image would be overwritten. Use `modelos serve` for an already
built image, or a new state for a clean rebuild.

Copy [config.example.json](config.example.json) to your own `bootstrap.json`.
Input paths are relative to that file (or absolute). You must supply:

| Key | Exact local input |
|---|---|
| `driver_run` | NVIDIA-Linux-x86_64-615.78.08.run; extraction only, inside the isolated root |
| `firmware` | Licensed 615.78.08 `gsp_ga10x.bin`, `ucodes_ga10x.bin`, `gsp_tu10x.bin`, `ucodes_tu10x.bin` |
| `cublas` | Locally extracted cuBLAS 13.1.1.3: `include/cublas_v2.h`, `lib/libcublas.so.13`, `lib/libcublasLt.so.13` and their dependencies/license |
| `model` | Complete local Qwen3-0.6B BF16 HF tree: config, tokenizer, safetensors/index as applicable |
| `devices` | Complete VFIO BDF list, GPU first |
| `gpu_lock` | Absolute host lock file shared by **all** jobs using this GPU; default `/run/lock/modelos-gpu.lock` |
| `gpu_stop` | Optional existing hardware-owner recovery marker; if present bootstrap refuses GPU work |
| `prompt` | One bounded text prompt for the initial captured profile/answer |

Use your locally licensed/downloaded driver/CUDA packages to obtain those inputs.
For example, the NVIDIA runfile supports `sh PACKAGE.run --extract-only --target
DIRECTORY`; supply its `firmware/` files. Extract the cuBLAS wheel/package on
your machine and arrange its `include/` and `lib/` directories as above. The
bootstrap deliberately excludes `nvidia-cublas` from its pip install lock. It
snapshots these local inputs under the state directory and records their hashes;
none enters Git or the public export. Model weights are supplied rather than
silently fetched from a moving model branch.

On **g485**, set `gpu_lock` to the coordinator's existing `/workspaces/gpu.lock`
and `gpu_stop` to `/workspaces/logs/gpu-serve/GPU_NEEDS_HOST_REBOOT`, and include
the assigned Thunderbolt functions. The container bind-mounts that exact lock
inode; the capture and serving launchers cannot use a disconnected private lock.
Do not run GPU bootstrap before the freeze/coordinator's hardware window.

## Commands

Inspect the pinned plan without downloads, installs or hardware access:

```sh
./modelos bootstrap --plan
```

CPU-only preparation and existing unit checks, without GPU devices or model
inputs:

```sh
sudo ./modelos bootstrap --cpu-only --state /var/lib/modelos-cpu-check
```

The **one GPU command for the freeze**, after filling `bootstrap.json`, is:

```sh
sudo ./modelos bootstrap --gpu --config bootstrap.json --state /var/lib/modelos
```

It builds the native CPU tokenizer/HTTP component, obtains exact outputs from
unmodified SGLang, captures those GPU programs, builds a fresh Image, launches
it through `serve/eval/guest.py`, and sends text to the guest's `/generate` SSE
endpoint. It requires complete output IDs equal to the original worker and
nonempty decoded text. There is no host text gateway in this path. It prints
`MODELOS_HTTP_READY`, the first answer and endpoint, and remains in the foreground.
Ctrl-C closes the guest/tap and releases the GPU lock. Unsupported capture or
compile formats fail rather than falling back to stock Linux inference.

From another terminal on that host, while it is serving:

```sh
curl --no-buffer http://10.0.2.15:8000/generate \
  -H 'Content-Type: application/json' \
  -d '{"text":"Explain what an operating system kernel does in one sentence.","sampling_params":{"max_new_tokens":16,"temperature":0},"stream":true}'
```

Use the same captured prompt/token length initially. Other lengths, models,
batches and chunk/prefix features require the serving lane's own image support;
this command does not make arbitrary prompts/shapes compatible. `/generate` is
the implemented SGLang-style API, not an OpenAI endpoint. To restart an already
qualified image without capture/build:

```sh
sudo ./modelos serve --state /var/lib/modelos
```

## Pins, generated files and former hidden dependencies

[pins.json](pins.json) fixes the Ubuntu base SHA256, apt snapshot, Rust/uv/Python,
WABT Git commit, QEMU tar SHA256, four Debian 6.12.113 kernel/header/kbuild package
hashes and both public forks/stock driver source commits. The complete observed
production Python environment is [sglang.lock](sglang.lock); its origin is the
existing SGLang environment's `pip freeze`, excluding locally supplied cuBLAS.
The isolated package inventory and input hashes are recorded with each build.

| Former prepared location | Bootstrap construction |
|---|---|
| Host `/workspaces` | Private `STATE/workspace`, mounted as `/workspaces` **only inside the container** |
| `venvs/perf-tools`, `venvs/perf-sglang` | Pinned uv/Python plus full Python lock; no host venv or cache mounted |
| `src/linux-serve`, `nvidia-modelos`, `nvidia-stock` | Fresh exact-commit fetches from public repositories |
| `kernels/linux`, `kernels/native` | Fresh source copy/config/header generation and RM kernel build; no experimental DPS/Alpin artifacts |
| `build/gpu-serve/reference/root` | No reuse; stock modules built against pinned 6.12.113 headers, supplied firmware and a freshly generated busybox initrd |
| `build/perf/root`, `init-root`, `kernels/init-root` | Isolated Ubuntu userland and generated module/9p initrd |
| `build/perf/cuda/nvidia/cu13` | Pinned Python CUDA tool packages and supplied cuBLAS; local compatibility link |
| `serve/toolchain` | Explicit LLVM/OVMF/WABT links to packages/source builds inside the isolated root |
| Driver `.run`, firmware, cuBLAS, HF model paths | Required configuration, validation, immutable local snapshots and hashes |
| Timing disk expected by launcher | Local 64-MiB raw first-answer fixture; not an offload disk or benchmark claim |

`STATE/workspace/bootstrap.log` names every stage/command. `serve/cpu-ready.json`
records CPU validation; `serve/bootstrap-failure.json` names a failed GPU build
stage; `serve/http-ready.json` exists only after the native exact HTTP answer.
`serve/bootstrap-oracle.json`, Image bindings, source records and launcher.json
retain inputs and scope. Large files stay in STATE. Frozen files in the source
checkout are neither moved nor edited; device configuration changes only a
private generated runtime copy. The shared launcher's policy is reused, not
replaced by another measured-run QEMU command.
