"""All formerly hand-prepared capture/build inputs, inside the private rootfs."""

import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import time

from cli import PINS, ROOT, download

WORK = Path("/workspaces")
JOBS = str(min(4, os.cpu_count() or 1))


def run(command, **kwargs):
    print("BOOTSTRAP_COMMAND " + json.dumps(list(map(str, command))), flush=True)
    subprocess.run(list(map(str, command)), check=True, **kwargs)


def fetch(spec, path):
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        run(["git", "init", path])
        run(["git", "-C", path, "fetch", "--depth=1", spec["url"], spec["commit"]])
        run(["git", "-C", path, "checkout", "--detach", "FETCH_HEAD"])
    actual = subprocess.check_output(
        ["git", "-C", str(path), "rev-parse", "HEAD"], text=True
    ).strip()
    if actual != spec["commit"]:
        raise RuntimeError("Pinned source mismatch; preserve existing tree: " + str(path))


def link(target, name):
    name.parent.mkdir(parents=True, exist_ok=True)
    resolved = Path(target) if Path(target).is_absolute() else name.parent / target
    if name.is_symlink():
        if name.resolve() != resolved.resolve():
            raise RuntimeError("Unexpected existing link: " + str(name))
    elif not name.exists():
        name.symlink_to(target, target_is_directory=Path(target).is_dir())


def tools():
    run(["apt-get", "install", "-y", "--no-install-recommends", *PINS["gpu_build_packages"]])
    os.environ["PATH"] = "/usr/lib/llvm-19/bin:" + os.environ["PATH"]
    for key, name in (
        ("linux", "linux-serve"),
        ("nvidia", "nvidia-modelos"),
        ("nvidia_stock", "nvidia-stock"),
    ):
        fetch(PINS[key], WORK / "src" / name)
    for spec in PINS["stock_kernel_packages"]:
        target = WORK / "downloads" / spec["url"].rsplit("/", 1)[-1]
        target.parent.mkdir(exist_ok=True)
        download(spec["url"], target, spec["sha256"])
        run(["dpkg-deb", "-x", target, "/"])
    (WORK / "src/wabt").parent.mkdir(exist_ok=True)
    fetch(PINS["wabt_source"], WORK / "src/wabt")
    run(
        [
            "git",
            "-C",
            WORK / "src/wabt",
            "submodule",
            "update",
            "--init",
            "--recursive",
            "--depth=1",
        ]
    )
    run(
        [
            "cmake",
            "-S",
            WORK / "src/wabt",
            "-B",
            WORK / "build/wabt",
            "-DBUILD_TESTS=OFF",
            "-DCMAKE_BUILD_TYPE=Release",
        ]
    )
    run(["cmake", "--build", WORK / "build/wabt", "-j", JOBS])
    run(["cmake", "--install", WORK / "build/wabt"])
    shutil.copytree(WORK / "src/wabt/wasm2c", "/usr/local/share/wabt/wasm2c", dirs_exist_ok=True)
    qemu = WORK / "downloads/qemu.tar.xz"
    download(PINS["qemu_source"]["url"], qemu, PINS["qemu_source"]["sha256"])
    source = WORK / "src/qemu-10.2.1"
    if not source.exists():
        run(["tar", "-xf", qemu, "-C", WORK / "src"])
    build = WORK / "build/qemu"
    build.mkdir(parents=True, exist_ok=True)
    run(
        [
            source / "configure",
            "--target-list=x86_64-softmmu",
            "--enable-kvm",
            "--enable-virtfs",
            "--enable-vhost-net",
            "--enable-linux-aio",
            "--enable-linux-io-uring",
            "--disable-docs",
        ],
        cwd=build,
    )
    run(["make", "-j" + JOBS], cwd=build)
    run(["make", "install"], cwd=build)
    toolchain = WORK / "serve/toolchain"
    for target, name in [
        ("/boot", "boot"),
        ("/usr/bin/clang-19", "usr/bin/clang-19"),
        ("/usr/local/bin/wasm2c", "usr/bin/wasm2c"),
        ("/usr/include", "usr/include"),
        ("/usr/lib/llvm-19", "usr/lib/llvm-19"),
        ("/usr/share/OVMF", "usr/share/OVMF"),
        ("/usr/local/share/wabt/wasm2c", "usr/share/wabt/wasm2c"),
    ]:
        if not Path(target).exists():
            raise RuntimeError("Installed tool is missing: " + target)
        link(target, toolchain / name)


def python_environment():
    os.environ.update(
        UV_PYTHON_INSTALL_DIR="/opt/modelos-python", UV_CACHE_DIR="/workspaces/serve/uv-cache"
    )
    run(["uv", "python", "install", PINS["python"]])
    venv = WORK / "venvs/perf-sglang"
    if not (venv / "bin/python").exists():
        run(["uv", "venv", "--python", PINS["python"], venv])
    # Complete observed lock, not dependency resolution against drifting latest
    # releases. cuBLAS is deliberately absent and supplied by the operator.
    run(
        [
            "uv",
            "pip",
            "install",
            "--python",
            venv / "bin/python",
            "--no-deps",
            "-r",
            ROOT / "bootstrap/sglang.lock",
        ]
    )
    site = venv / "lib/python3.12/site-packages"
    cuda = site / "nvidia/cu13"
    (cuda / "lib").mkdir(parents=True, exist_ok=True)
    for parent in ("lib", "include"):
        for path in (WORK / "inputs/cublas" / parent).iterdir():
            if not path.is_file():
                continue
            target = cuda / parent / path.name
            target.parent.mkdir(parents=True, exist_ok=True)
            if target.exists() or target.is_symlink():
                target.unlink()
            if path.is_file():
                shutil.copy2(path.resolve(), target)
    for name in ("cublas", "cublasLt", "cudart"):
        link("lib" + name + ".so.13", cuda / "lib" / ("lib" + name + ".so"))
    link("lib", cuda / "lib64")
    link(cuda, WORK / "build/perf/cuda/nvidia/cu13")
    # Both the running native server and the compiler use this exact Python.
    link(venv / "bin/python", Path("/usr/local/bin/modelos-engine-python"))
    os.environ.update(
        PTXAS=str(cuda / "bin/ptxas"),
        CUDA_HOME=str(cuda),
        LD_LIBRARY_PATH=str(cuda / "lib") + ":" + str(site / "torch/lib") + ":/usr/lib",
    )
    if not Path(os.environ["PTXAS"]).is_file():
        raise RuntimeError("Pinned CUDA compiler package did not provide nvidia/cu13/bin/ptxas")
    return venv, cuda


def guest_inputs(venv, cuda):
    config = json.loads((WORK / "bootstrap-inputs.json").read_text())
    package = WORK / "downloads/nvidia-615.78.08"
    if not package.exists():
        run(["sh", WORK / "inputs/driver.run", "--extract-only", "--target", package])
    for lib in (
        "libcuda.so.615.78.08",
        "libnvidia-gpucomp.so.615.78.08",
        "libnvidia-ml.so.615.78.08",
    ):
        source = package / lib
        if not source.is_file():
            raise RuntimeError("Wrong/incomplete local NVIDIA package; missing " + lib)
        shutil.copy2(source, Path("/usr/lib") / lib)
        link(lib, Path("/usr/lib") / (lib.split(".so.")[0] + ".so.1"))
    for source in package.glob("libnvidia-*.so.*"):
        shutil.copy2(source, Path("/usr/lib") / source.name)
        run(["ldconfig"])
    link("libcuda.so.615.78.08", Path("/usr/lib/libcuda.so"))
    for name in ("nvidia-smi",):
        shutil.copy2(package / name, Path("/usr/bin") / name)
    firmware = Path("/lib/firmware/nvidia/615.78.08")
    firmware.mkdir(parents=True, exist_ok=True)
    for source in (WORK / "inputs/firmware").glob("*.bin"):
        shutil.copy2(source, firmware / source.name)
    model = WORK / "models/qwen3-0.6b/hf"
    link(WORK / "inputs/model", model)
    nv = WORK / "src/nvidia-stock"
    run(["make", "-C", nv, "-j" + JOBS, "kernel-open/nvidia/nv-kernel.o_binary"])
    run(
        [
            "make",
            "-C",
            nv / "kernel-open",
            "-j" + JOBS,
            "modules",
            "SYSSRC=/usr/src/linux-headers-6.12.113+deb13-common",
            "SYSOUT=/usr/src/linux-headers-6.12.113+deb13-amd64",
            "NV_KERNEL_MODULES=nvidia nvidia-uvm",
        ]
    )
    init = WORK / "build/perf/init-root"
    init.mkdir(parents=True, exist_ok=True)
    for directory in (
        "bin",
        "dev",
        "proc",
        "sys",
        "sysroot",
        "workspaces",
        "lib/firmware/nvidia/615.78.08",
    ):
        (init / directory).mkdir(parents=True, exist_ok=True)
    shutil.copy2("/bin/busybox", init / "bin/busybox")
    for name in (
        "sh",
        "mount",
        "cat",
        "echo",
        "sleep",
        "poweroff",
        "insmod",
        "mknod",
        "awk",
        "mkdir",
        "chroot",
        "ip",
    ):
        link("busybox", init / "bin" / name)
    shutil.copy2(nv / "kernel-open/nvidia.ko", init / "nvidia.ko")
    shutil.copy2(nv / "kernel-open/nvidia-uvm.ko", init / "nvidia-uvm.ko")
    for name in ("drm", "9p", "9pnet_virtio"):
        output = subprocess.check_output(
            ["modprobe", "--show-depends", "-S", PINS["stock_kernel"], name], text=True
        )
        for line in output.splitlines():
            if not line.startswith("insmod "):
                continue
            source = Path(line.split()[1])
            stem = source.name.removesuffix(".xz").removesuffix(".zst")
            if source.suffix in (".xz", ".zst"):
                command = "xz" if source.suffix == ".xz" else "zstd"
                with (init / stem).open("wb") as target:
                    run([command, "-dc", source], stdout=target)
            else:
                shutil.copy2(source, init / stem)
    for source in firmware.glob("*.bin"):
        shutil.copy2(source, init / "lib/firmware/nvidia/615.78.08" / source.name)
    shutil.copy2(ROOT / "serve/perf/init.sh", init / "init")
    (init / "init").chmod(0o755)
    # The isolated Ubuntu root itself is the stock guest's read-only userland;
    # no host /usr or hand-prepared root tree is reused.
    link("/", WORK / "build/perf/root")
    run(["bash", ROOT / "serve/kernels/prepare.sh"])
    # Device configuration changes only this generated private source overlay.
    guest = ROOT / "serve/kernels/guest.py"
    text = guest.read_text()
    text, count = re.subn(
        r"^DEVICES=.*$", "DEVICES=" + repr(tuple(config["devices"])), text, count=1, flags=re.M
    )
    if count != 1:
        raise RuntimeError("Device adapter changed; expected one DEVICES declaration")
    guest.write_text(text)


def native_base():
    source = WORK / "src/linux-serve"
    nv = WORK / "src/nvidia-modelos"
    link(nv / "kernel-open", source / "drivers/modelos-nvidia")
    run(["make", "-C", nv, "-j" + JOBS, "kernel-open/nvidia/nv-kernel.o_binary"])
    out = WORK / "kernels/native"
    out.mkdir(parents=True, exist_ok=True)
    # Fresh source copy, never another lane's mutable /workspaces/kernels tree.
    target = WORK / "kernels/linux"
    if not target.exists():
        shutil.copytree(source, target, symlinks=True, ignore=shutil.ignore_patterns(".git"))
    shutil.copy2(ROOT / "serve/gpu-l1/modelos.config", out / ".config")
    cfg = [target / "scripts/config", "--file", out / ".config"]
    for option in (
        "NET",
        "INET",
        "NETDEVICES",
        "NET_CORE",
        "VIRTIO_MENU",
        "VIRTIO",
        "VIRTIO_PCI",
        "VIRTIO_NET",
        "IP_PNP",
        "MTRR",
        "X86_PAT",
        "HIGH_RES_TIMERS",
    ):
        run([*cfg, "--enable", option])
    # Generic install supplies the actual serving Engine later. No DPS/Alpin
    # cubin, handmade Qwen header or recorded experimental launch is needed.
    for option in (
        "MODELOS_L1_QWEN",
        "MODELOS_L1_LAUNCH",
        "MODELOS_L1_TCP",
        "MODELOS_SERVE",
        "IPV6",
    ):
        run([*cfg, "--disable", option])
    run([*cfg, "--set-val", "NR_CPUS", "20"])
    run([*cfg, "--set-str", "EXTRA_FIRMWARE_DIR", WORK / "kernels/init-root/lib/firmware"])
    headers = out / "init/modelos_l1"
    headers.mkdir(parents=True, exist_ok=True)
    run(
        [
            "python3",
            ROOT / "serve/gpu-l1/image.py",
            "header",
            ROOT / "serve/gpu-l1/workload-image.json",
            headers / "l1-image.h",
        ]
    )
    run(
        [
            "python3",
            ROOT / "serve/gpu-l1/trace.py",
            "header",
            ROOT / "serve/gpu-l1/resource-trace.json",
            ROOT / "serve/gpu-l1/workload-image.json",
            headers / "l1-plan.h",
        ]
    )
    run(["make", "-C", target, "O=" + str(out), "LLVM=1", "olddefconfig", "prepare"])
    flags = subprocess.check_output(
        [
            "sh",
            str(nv / "kernel-open/conftest.sh"),
            "clang",
            "x86_64",
            str(target),
            str(out),
            "build_cflags",
        ],
        text=True,
    ).strip()
    flags += f" -I{out}/drivers/modelos-nvidia -I{nv}/kernel-open"
    run(
        [
            "make",
            "-C",
            target,
            "O=" + str(out),
            "LLVM=1",
            "-j" + JOBS,
            "IGNORE_CC_MISMATCH=1",
            "NV_CFLAGS_FROM_CONFTEST=" + flags,
            "bzImage",
            "vmlinux",
        ]
    )
    run(["python3", ROOT / "kernel/audit-entry.py", out / "vmlinux"])


def capture(venv):
    config = json.loads((WORK / "bootstrap-inputs.json").read_text())
    prompt = config.get("prompt", "Explain what an operating system kernel does in one sentence.")
    outputs = 16
    # Tokenization runs with the same pinned production library as the node.
    command = [
        str(venv / "bin/python"),
        "-c",
        "from transformers import AutoTokenizer;import json,sys;t=AutoTokenizer.from_pretrained(sys.argv[1],local_files_only=True);print(json.dumps(t.encode(sys.argv[2],add_special_tokens=True)))",
        "/workspaces/models/qwen3-0.6b/hf",
        prompt,
    ]
    ids = json.loads(subprocess.check_output(command, text=True))
    if not 1 <= len(ids) <= 1024:
        raise RuntimeError("Bootstrap prompt must tokenize to 1..1024 IDs")
    profile = WORK / "serve/bootstrap-config"
    profile.mkdir(exist_ok=True)
    worker = [
        str(venv / "bin/python"),
        "-m",
        "sglang.launch_server",
        "--model-path",
        "/workspaces/models/qwen3-0.6b/hf",
        "--served-model-name",
        "perf",
        "--host",
        "127.0.0.1",
        "--port",
        "8000",
        "--dtype",
        "bfloat16",
        "--context-length",
        "8192",
        "--mem-fraction-static",
        ".85",
        "--max-running-requests",
        "128",
        "--chunked-prefill-size",
        "8192",
        "--attention-backend",
        "triton",
        "--cuda-graph-bs-decode",
        "1",
        "--cuda-graph-backend-prefill",
        "disabled",
        "--skip-server-warmup",
    ]
    (profile / "command.json").write_text(json.dumps(worker) + "\n")
    case = dict(input_ids=ids, outputs=outputs)
    (profile / "requests.json").write_text(
        json.dumps(
            dict(
                warmup=case,
                capture=[case, case],
                reference_policy="current-worker",
                record_inputs=True,
                family_max_total_tokens=32768,
            )
        )
        + "\n"
    )
    image = WORK / "serve/bootstrap-image"
    if image.exists():
        raise RuntimeError(
            "Image directory already exists; preserve it and select a new bootstrap state"
        )
    os.environ["MODELOS_TEXT_RUNTIME"] = "/workspaces/serve/text-build"
    run(
        [
            "python3",
            ROOT / "serve/kernels/modelos",
            "image",
            "build",
            "--engine",
            "sglang",
            "--model",
            "/workspaces/models/qwen3-0.6b/hf",
            "--batch",
            "1",
            "--serve",
            "--fresh-reference",
            "--config",
            profile,
            "--output",
            image,
        ]
    )
    binding = json.loads((image / "binding.json").read_text())
    reference = json.loads(Path(binding["reference"]).read_text())
    row = next(row for row in reference if row["phase"] != "warmup" and row["input_ids"] == ids)
    (WORK / "serve/bootstrap-oracle.json").write_text(
        json.dumps(
            dict(prompt=prompt, input_ids=ids, output_ids=row["output_ids"], outputs=outputs)
        )
        + "\n"
    )


def main():
    stage = "prerequisites"
    try:
        tools()
        stage = "pinned Python/CUDA environment and local cuBLAS"
        venv, cuda = python_environment()
        stage = "stock guest modules, firmware and root/initrd"
        guest_inputs(venv, cuda)
        stage = "fresh native RM kernel base"
        native_base()
        stage = "production CPU text component"
        run(["bash", ROOT / "serve/cpu-text/build.sh", WORK / "serve/text-build"])
        run(["bash", ROOT / "serve/cpu-text/link-kernel.sh", WORK / "serve/text-build"])
        stage = "original-worker GPU capture and serving Image build"
        capture(venv)
        stage = "first native HTTP answer"
        os.execv(sys.executable, [sys.executable, str(ROOT / "bootstrap/serve_native.py")])
    except (OSError, RuntimeError, ValueError, subprocess.CalledProcessError) as error:
        record = dict(pass_=False, stage=stage, error=str(error), time_ns=time.time_ns())
        (WORK / "serve/bootstrap-failure.json").write_text(json.dumps(record, indent=2) + "\n")
        raise SystemExit("BOOTSTRAP_FAILED: " + stage + ": " + str(error))


if __name__ == "__main__":
    main()
