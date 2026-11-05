"""Isolated, pinned Ubuntu build environment; host code uses only Python stdlib."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
import re
import shutil
import subprocess
import urllib.request

ROOT = Path(__file__).resolve().parents[1]
PINS = json.loads((ROOT / "bootstrap/pins.json").read_text())


def sha(path):
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def download(url, target, expected):
    if not target.exists():
        part = target.with_suffix(".partial")
        with urllib.request.urlopen(url, timeout=60) as response, part.open("wb") as output:
            shutil.copyfileobj(response, output)
        if sha(part) != expected:
            raise ValueError("SHA256 mismatch for " + url)
        part.replace(target)
    if sha(target) != expected:
        raise ValueError("Cached SHA256 mismatch: " + str(target))


def config_read(path):
    config = json.loads(path.read_text())
    required = {
        "driver_run": "NVIDIA-Linux-x86_64-615.78.08.run",
        "firmware": "licensed 615.78.08 firmware directory",
        "cublas": "locally extracted cuBLAS 13 include/ and lib/ directory",
        "model": "Qwen3-0.6B BF16 Hugging Face directory",
    }
    missing = []
    for key, description in required.items():
        if not config.get(key):
            missing.append(key + ": supply " + description)
            continue
        location = Path(config[key]).expanduser()
        location = (
            (path.parent / location).resolve() if not location.is_absolute() else location.resolve()
        )
        if not location.exists():
            missing.append(key + ": missing " + str(location))
        config[key] = str(location)
    if missing:
        raise ValueError("Missing local licensed inputs:\n  " + "\n  ".join(missing))
    checks = {
        "firmware": ["gsp_ga10x.bin", "ucodes_ga10x.bin", "gsp_tu10x.bin", "ucodes_tu10x.bin"],
        "cublas": ["include/cublas_v2.h", "lib/libcublas.so.13", "lib/libcublasLt.so.13"],
        "model": ["config.json", "tokenizer.json"],
    }
    for key, names in checks.items():
        for name in names:
            if not (Path(config[key]) / name).is_file():
                missing.append(f"{key}: required file {name}")
    if not list(Path(config["model"]).glob("*.safetensors")):
        missing.append("model: no *.safetensors weight files")
    model_config = Path(config["model"]) / "config.json"
    if model_config.is_file():
        dimensions = json.loads(model_config.read_text())
        if (
            dimensions.get("model_type") != "qwen3"
            or dimensions.get("hidden_size") != 1024
            or dimensions.get("num_hidden_layers") != 28
            or dimensions.get("vocab_size") != 151936
        ):
            missing.append(
                "model: this bootstrap profile requires Qwen3-0.6B (qwen3, hidden=1024, layers=28, vocab=151936)"
            )
    if not Path(config["driver_run"]).is_file():
        missing.append("driver_run: expected a file, not an already installed host driver")
    if not config.get("devices") or not all(
        re.fullmatch(r"[0-9a-f]{4}:[0-9a-f]{2}:[0-9a-f]{2}\.[0-7]", name)
        for name in config["devices"]
    ):
        missing.append(
            "devices: list full VFIO BDFs, GPU first, then its functions and any assigned controllers"
        )
    if missing:
        raise ValueError("Missing prerequisites:\n  " + "\n  ".join(missing))
    return config


def source_copy(destination):
    try:
        tracked = (
            subprocess.check_output(["git", "ls-files", "-z"], cwd=ROOT, stderr=subprocess.DEVNULL)
            .decode()
            .strip("\0")
            .split("\0")
        )
        commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    except subprocess.CalledProcessError:
        # Public export has no Git history. Use its manifest and ordinary files.
        commit = json.loads((ROOT / "EXPORT-MANIFEST.json").read_text())["commit"]
        tracked = [
            str(p.relative_to(ROOT))
            for p in ROOT.rglob("*")
            if (p.is_file() or p.is_symlink()) and "__pycache__" not in p.parts
        ]
    tracked += [
        str(p.relative_to(ROOT))
        for p in (ROOT / "bootstrap").rglob("*")
        if p.is_file() and "__pycache__" not in p.parts
    ]
    tracked += ["modelos"]
    for name in sorted(set(tracked)):
        if ".git" in Path(name).parts or name.startswith(("results/", "docs/maintenance/")):
            continue
        source, target = ROOT / name, destination / name
        if not source.is_file() and not source.is_symlink():
            continue
        target.parent.mkdir(parents=True, exist_ok=True)
        if target.is_symlink() or target.is_file():
            target.unlink()
        if source.is_symlink():
            target.symlink_to(os.readlink(source))
        else:
            shutil.copy2(source, target)
    (destination / "BOOTSTRAP-SOURCE.json").write_text(
        json.dumps(
            dict(
                commit=commit,
                frozen_paths_moved=False,
                bootstrap_sha256={
                    str(p.relative_to(ROOT)): sha(p)
                    for p in (ROOT / "bootstrap").rglob("*")
                    if p.is_file() and "__pycache__" not in p.parts
                },
            )
        )
        + "\n"
    )
    return commit


def input_copy(config, workspace):
    target = workspace / "inputs"
    target.mkdir(exist_ok=True)
    hashes = {}
    for key in ("driver_run", "firmware", "cublas", "model"):
        source = Path(config[key])
        dest = target / ("driver.run" if key == "driver_run" else key)
        if dest.exists():
            raise ValueError(
                "Local input snapshot already exists; use a new state directory: " + str(dest)
            )
        if source.is_file():
            shutil.copy2(source, dest)
        else:
            shutil.copytree(source, dest, symlinks=False)
        hashes[key] = {
            str(p.relative_to(target)): sha(p)
            for p in ([dest] if dest.is_file() else sorted(dest.rglob("*")))
            if p.is_file()
        }
    record = {
        key: value
        for key, value in config.items()
        if key not in ("driver_run", "firmware", "cublas", "model")
    }
    record.update(
        driver_run="/workspaces/inputs/driver.run",
        firmware="/workspaces/inputs/firmware",
        cublas="/workspaces/inputs/cublas",
        model="/workspaces/inputs/model",
        input_sha256=hashes,
    )
    (workspace / "bootstrap-inputs.json").write_text(json.dumps(record, indent=2) + "\n")


def hardware(config):
    missing = []
    for device in ("/dev/kvm", "/dev/vhost-net", "/dev/net/tun"):
        if not os.access(device, os.R_OK | os.W_OK):
            missing.append("read/write " + device)
    if not set(range(24)) <= os.sched_getaffinity(0):
        missing.append("host CPUs 0–23 available to the shared plan-v2 launcher")
    for name in config["devices"]:
        path = Path("/sys/bus/pci/devices") / name
        if not path.exists() or (path / "driver").resolve().name != "vfio-pci":
            missing.append(
                "VFIO-owned PCI device " + name + " (bootstrap never rebinds an active host device)"
            )
    stop = config.get("gpu_stop")
    if stop and Path(stop).is_file():
        missing.append("existing GPU stop marker " + stop)
    gpu = Path("/sys/bus/pci/devices") / config["devices"][0]
    if gpu.exists() and (
        (gpu / "vendor").read_text().strip() != "0x10de"
        or not (gpu / "class").read_text().startswith("0x03")
    ):
        missing.append("devices[0] must be the NVIDIA display/compute function")
    if missing:
        raise ValueError("Required KVM/VFIO hardware unavailable:\n  " + "\n  ".join(missing))


def container(state, phase):
    # The mount/PID namespace is private. CPU validation sees no host GPU/KVM
    # devices and no host /workspaces, toolchains, caches or Python venvs.
    launcher = ROOT / "bootstrap/container.sh"
    return subprocess.call(
        [
            "unshare",
            "--mount",
            "--propagation",
            "private",
            "--pid",
            "--fork",
            "bash",
            str(launcher),
            str(state),
            phase,
        ]
    )


def main(arguments=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--state", type=Path, default=Path("/var/lib/modelos-bootstrap"))
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--cpu-only",
        action="store_true",
        help="Install isolated prerequisites and run existing Rust CPU tests; no GPU devices",
    )
    mode.add_argument(
        "--gpu",
        action="store_true",
        help="Full prepare/build/capture/native HTTP first answer; leave server up",
    )
    parser.add_argument("--config", type=Path, help="Local input manifest; required with --gpu")
    parser.add_argument(
        "--plan",
        action="store_true",
        help="Print pinned steps without installs, downloads or hardware access",
    )
    parser.add_argument("--serve-existing", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args(arguments)
    if args.plan:
        print(
            json.dumps(
                dict(
                    pins=PINS,
                    steps=[
                        "isolated Ubuntu base + snapshot apt",
                        "Rust + existing CPU core tests",
                        "validate and snapshot local driver/firmware/cuBLAS/weights",
                        "fetch pinned Linux/open-driver sources and stock kernel packages",
                        "prepare Python/CUDA/OVMF/WABT/QEMU and initial native kernel",
                        "capture original SGLang worker and build native text Image",
                        "shared VFIO launcher + first HTTP answer, then serve until interrupted",
                    ],
                    gpu_execution=bool(args.gpu),
                ),
                indent=2,
            )
        )
        return 0
    if platform.machine() != "x86_64" or os.geteuid() != 0:
        parser.error(
            "Use sudo on x86-64 Linux with util-linux unshare/mount/chroot and Python 3.11+; no host NVIDIA install is performed"
        )
    for command in ("unshare", "mount", "chroot", "tar"):
        if not shutil.which(command):
            parser.error(
                "Missing host prerequisite: "
                + command
                + "; install python3 util-linux mount tar ca-certificates on Ubuntu"
            )
    state = args.state.resolve()
    if (
        state == ROOT
        or state.is_relative_to(ROOT)
        or not re.fullmatch(r"/[A-Za-z0-9_./-]+", str(state))
    ):
        parser.error(
            "State must be an absolute path outside the source checkout without whitespace or shell metacharacters"
        )
    try:
        config = None
        if args.gpu:
            if not args.config:
                parser.error(
                    "--gpu requires --config; see bootstrap/config.example.json for every local input"
                )
            config = config_read(args.config.resolve())
            hardware(config)
        state.mkdir(parents=True, exist_ok=True, mode=0o700)
        marker = state / "bootstrap-state.json"
        if any(state.iterdir()) and not marker.is_file():
            raise ValueError("State directory is not empty and has no ModelOS ownership marker")
        if not marker.exists():
            marker.write_text(json.dumps(dict(pins=PINS, phase="new", gpu_started=False)) + "\n")
        if args.serve_existing:
            config = json.loads((state / "workspace/bootstrap-inputs.json").read_text())
            hardware(config)
            return container(state, "serve")
        workspace = state / "workspace"
        workspace.mkdir(exist_ok=True)
        rootfs = state / "rootfs"
        if not rootfs.exists():
            archive = state / "ubuntu-base.tar.gz"
            download(PINS["ubuntu"]["url"], archive, PINS["ubuntu"]["sha256"])
            rootfs.mkdir()
            subprocess.run(
                ["tar", "--numeric-owner", "-xpf", str(archive), "-C", str(rootfs)], check=True
            )
        shutil.copyfile("/etc/resolv.conf", rootfs / "etc/resolv.conf")
        # Only OS trust roots/DNS cross the boundary, never build tools or caches.
        certificates = rootfs / "etc/ssl/certs/ca-certificates.crt"
        certificates.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile("/etc/ssl/certs/ca-certificates.crt", certificates)
        commit = source_copy(workspace / "repository")
        marker.write_text(
            json.dumps(
                dict(source_commit=commit, pins=PINS, phase="preparing", gpu_started=False),
                indent=2,
            )
            + "\n"
        )
        if config:
            input_copy(config, workspace)
            lock_path = Path(config.get("gpu_lock", "/run/lock/modelos-gpu.lock"))
            if not lock_path.is_absolute():
                raise ValueError(
                    "gpu_lock must be an absolute path shared by all jobs using this GPU"
                )
            lock_path.parent.mkdir(parents=True, exist_ok=True)
            lock_path.touch(exist_ok=True)
            (workspace / "gpu-lock-source").write_text(str(lock_path) + "\n")
        code = container(state, "serve" if args.serve_existing else "gpu" if args.gpu else "cpu")
        if code:
            parser.exit(
                code,
                "Bootstrap failed; exact stage, command and missing prerequisite are in "
                + str(workspace / "bootstrap.log")
                + "\n",
            )
        return 0
    except (ValueError, OSError, subprocess.CalledProcessError) as error:
        parser.exit(1, str(error) + "\n")
