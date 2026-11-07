#!/usr/bin/env python3
"""Acquire public dependencies and verify retained canonical inputs.

Run --unit in a fresh Ubuntu 24.04 container. Full-image inputs without a
published producer remain explicit errors; they are never substituted.
"""

import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import tarfile
import urllib.request

ROOT = Path(__file__).resolve().parents[1]
PINS = json.loads((ROOT / "bootstrap/pins.json").read_text())
CACHE = Path(os.environ.get("MODELOS_DOWNLOAD_CACHE", "/workspaces/modelos/cache"))
LIMIT = 10_000_000_000


def sha256(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def fetch(url, sha, size=None):
    CACHE.mkdir(parents=True, exist_ok=True)
    target = CACHE / sha
    if target.exists():
        if sha256(target) != sha or (size is not None and target.stat().st_size != size):
            raise ValueError("Corrupt cache entry: " + str(target))
        return target
    # The Workspace is local NVMe; keep large build/cache files out of pod scratch.
    if CACHE.resolve().is_relative_to("/workspaces") and (size is None or size > LIMIT):
        raise ValueError("Downloads >10 GB or of unknown size cannot use /workspaces")
    with tempfile.NamedTemporaryFile(dir=CACHE, delete=False) as output:
        temporary = Path(output.name)
        try:
            with urllib.request.urlopen(url, timeout=60) as response:
                total = 0
                while chunk := response.read(1024 * 1024):
                    total += len(chunk)
                    if CACHE.resolve().is_relative_to("/workspaces") and total > LIMIT:
                        raise ValueError("Download exceeds /workspaces size limit")
                    output.write(chunk)
            output.close()
            if sha256(temporary) != sha or (size is not None and total != size):
                raise ValueError("Download size/SHA256 mismatch: " + url)
            os.replace(temporary, target)
        finally:
            temporary.unlink(missing_ok=True)
    return target


def run(*command, **kwargs):
    subprocess.run(list(map(str, command)), check=True, **kwargs)


def install_packages(name):
    if os.geteuid() != 0:
        raise ValueError("Run bootstrap inside a root-owned Ubuntu 24.04 container")
    release = Path("/etc/os-release").read_text()
    if "ID=ubuntu" not in release or 'VERSION_ID="24.04"' not in release:
        raise ValueError("Public package bootstrap requires Ubuntu 24.04; use a fresh container")
    packages = json.loads((ROOT / "bootstrap" / name).read_text())
    archives = []
    for package in packages:
        archive = fetch(package["url"], package["sha256"], package["bytes"])
        archive.chmod(0o644)
        link = CACHE / (package["sha256"] + ".deb")
        if not link.exists():
            link.symlink_to(archive)
        archives.append(link)
    # Every package in the fresh-base closure is a local, SHA-checked .deb.
    # No mutable apt index participates in installation.
    with tempfile.TemporaryDirectory(dir=CACHE) as lists:
        run(
            "apt-get",
            "-o",
            "Dir::State::lists=" + lists,
            "-o",
            "Dir::Etc::sourcelist=/dev/null",
            "-o",
            "Dir::Etc::sourceparts=-",
            "install",
            "-y",
            "--no-install-recommends",
            *archives,
        )


def install_unit():
    install_packages("ubuntu-unit.lock.json")
    rustup = PINS["rustup"]
    installer = fetch(rustup["url"], rustup["sha256"])
    installer.chmod(0o755)
    executable = CACHE / "rustup-init"
    if not executable.exists():
        executable.symlink_to(installer)
    release = json.loads((ROOT / "bootstrap/environment.lock.json").read_text())
    channel = release["rust_channel"]
    fetch(channel["url"], channel["sha256"], channel["bytes"])
    downloads = Path(os.environ.get("RUSTUP_HOME", str(Path.home() / ".rustup"))) / "downloads"
    downloads.mkdir(parents=True, exist_ok=True)
    for component in release["rust_components"]:
        archive = fetch(component["url"], component["sha256"])
        cached = downloads / component["sha256"]
        if cached.exists() and sha256(cached) != component["sha256"]:
            raise ValueError("Corrupt rustup cache entry: " + str(cached))
        if not cached.exists():
            cached.symlink_to(archive)
    run(
        executable,
        "-y",
        "--no-modify-path",
        "--profile",
        "minimal",
        "--default-toolchain",
        PINS["rust"],
        "--component",
        "rust-src,rustfmt,clippy",
        "--target",
        "x86_64-unknown-none,wasm32-unknown-unknown",
    )
    os.environ["PATH"] = str(Path.home() / ".cargo/bin") + ":" + os.environ["PATH"]
    for manifest in [
        "serve/core",
        "serve/hw/runtime",
        "serve/cpu-text",
        "serve/net",
        "kernel/role",
    ]:
        lock = ROOT / manifest / "Cargo.lock"
        run(
            "cargo",
            "fetch",
            "--locked" if lock.exists() else "--offline",
            "--manifest-path",
            ROOT / manifest / "Cargo.toml",
        )
    sysroot = Path(subprocess.check_output(["rustc", "--print", "sysroot"], text=True).strip())
    library = sysroot / "lib/rustlib/src/rust/library"
    expected = json.loads((ROOT / "bootstrap/environment.lock.json").read_text())[
        "rust_std_lock_sha256"
    ]
    if sha256(library / "Cargo.lock") != expected:
        raise ValueError("Rust standard-library source lock differs from the pinned release")
    for target in ["x86_64-unknown-none", "wasm32-unknown-unknown"]:
        run(
            "cargo",
            "fetch",
            "--locked",
            "--target",
            target,
            "--manifest-path",
            library / "Cargo.toml",
            env=dict(os.environ, RUSTC_BOOTSTRAP="1"),
        )
    # Rebuild the generator from Git. No old compiled executable is imported.
    sys.path.insert(0, str(ROOT))
    from tools.host_client import build

    build(Path("/workspaces/modelos/bootstrap/client"))
    print("Public unit environment ready; PATH=$HOME/.cargo/bin:$PATH", flush=True)


def fingerprint(path):
    path = Path(path)
    if not path.is_dir():
        return path.stat().st_size, sha256(path)
    entries = []
    for file in sorted(path.rglob("*")):
        if (
            file.is_file()
            and ".git" not in file.parts
            and "__pycache__" not in file.parts
            and ".update" not in file.parts
        ):
            entries.append(
                dict(
                    path=str(file.relative_to(path)), size=file.stat().st_size, sha256=sha256(file)
                )
            )
    digest = hashlib.sha256(
        json.dumps(entries, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()
    return sum(e["size"] for e in entries), digest


def acquire(item, destination):
    """Build source caches without altering an existing checkout."""
    source = item.get("source")
    if not source:
        return False
    CACHE.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=CACHE) as temporary:
        tree = Path(temporary) / "tree"
        if source["kind"] == "git":
            run("git", "init", "-q", tree)
            run("git", "-C", tree, "fetch", "--depth=1", source["url"], source["commit"])
            run("git", "-C", tree, "checkout", "--detach", source["commit"])
        elif source["kind"] == "debs":
            tree.mkdir()
            for index, package in enumerate(source["packages"]):
                archive = fetch(package["url"], package["sha256"], package["bytes"])
                if package.get("paths"):
                    unpacked = Path(temporary) / str(index)
                    run("dpkg-deb", "-x", archive, unpacked)
                    for relative in package["paths"]:
                        target = tree / relative
                        target.parent.mkdir(parents=True, exist_ok=True)
                        shutil.copyfile(unpacked / relative, target)
                else:
                    run("dpkg-deb", "-x", archive, tree)
            for index, overlay in enumerate(source.get("overlays", [])):
                archive = fetch(overlay["url"], overlay["sha256"], overlay["bytes"])
                unpacked = Path(temporary) / ("overlay-" + str(index))
                unpacked.mkdir()
                with tarfile.open(archive) as stream:
                    stream.extractall(unpacked, filter="data")
                for relative, target_path in overlay["files"].items():
                    target = tree / target_path
                    target.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copyfile(unpacked / relative, target)
        else:
            archive = fetch(source["url"], source["sha256"], source["bytes"])
            unpacked = Path(temporary) / "unpacked"
            unpacked.mkdir()
            with tarfile.open(archive) as stream:
                stream.extractall(unpacked, filter="data")
            unpacked.joinpath(source["directory"]).rename(tree)
        if fingerprint(tree) != (item["bytes"], item["sha256"]):
            raise ValueError("Acquired tree differs from retained input: " + str(destination))
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copytree(tree, destination, symlinks=True)
    return True


def verify_inputs(gpu=False):
    lock = json.loads((ROOT / "bootstrap/environment.lock.json").read_text())
    missing = []
    linux = next((item for item in lock["inputs"] if item["recipe"] == "linux"), None)
    if linux and not Path(linux["path"]).exists():
        path = Path(linux["path"])
        path.parent.mkdir(parents=True, exist_ok=True)
        with (path.parent / ("." + path.name + "-build.lock")).open("a") as reservation:
            fcntl.flock(reservation, fcntl.LOCK_EX)
            if not path.exists():
                acquire(linux, path)
    for item in lock["inputs"]:
        if item.get("environment") and os.environ.get(item["environment"]) != item["path"]:
            continue
        if item["recipe"] in {"weights", "firmware", "cublas", "perf-environment"} and not gpu:
            continue
        if item["recipe"] == "licensed" and item["path"].endswith(".run") and not gpu:
            continue
        if item["recipe"] == "perf-environment":
            continue  # Optional perf client environment; selected/frozen by its manifest.
        path, digest = Path(item["path"]), item["sha256"]
        cached = CACHE / digest
        if path.exists():
            if fingerprint(path) != (item["bytes"], digest):
                missing.append(str(path) + " (changed; refusing to overwrite)")
                continue
            CACHE.mkdir(parents=True, exist_ok=True)
            if not cached.exists():
                cached.symlink_to(path.resolve())
        elif cached.exists() and fingerprint(cached) == (item["bytes"], digest):
            path.parent.mkdir(parents=True, exist_ok=True)
            if item["kind"] == "tree":
                shutil.copytree(cached, path, symlinks=True)
            else:
                shutil.copyfile(cached, path)
            if fingerprint(path) != (item["bytes"], digest):
                raise ValueError("Restored input failed verification: " + str(path))
        elif acquire(item, path):
            continue
        elif item.get("url"):
            archive = fetch(item["url"], digest, item["bytes"])
            path.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(archive, path)
        else:
            missing.append(f"{path} ({item['bytes']} bytes, sha256={digest}; {item['recipe']})")
    if missing:
        raise ValueError("Canonical inputs unavailable or changed:\n" + "\n".join(missing))
    print(
        "Canonical input hashes verified (retained cache; not a clean-machine qualification)",
        flush=True,
    )


def extract_licensed(installer, cublas, cuda_headers):
    """Only user-supplied NVIDIA files are extracted; no driver is installed."""
    inputs = json.loads((ROOT / "bootstrap/environment.lock.json").read_text())["inputs"]
    firmware = [i for i in inputs if i["recipe"] == "firmware"]
    if installer:
        expected = next(i for i in inputs if i["path"].endswith("615.78.08.run"))
        if fingerprint(installer) != (expected["bytes"], expected["sha256"]):
            raise ValueError("NVIDIA installer size/SHA256 mismatch")
        CACHE.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=CACHE) as temporary:
            extracted = Path(temporary) / "nvidia"
            run("sh", installer, "--extract-only", "--target", extracted)
            for item in firmware:
                source = next(extracted.rglob(Path(item["path"]).name))
                retain(item, source)
    if cuda_headers:
        item = next(i for i in inputs if i["path"].endswith("cuda/nvidia/cu13/include"))
        retain(item, cuda_headers)
    if cublas:
        for item in inputs:
            if item["recipe"] == "cublas":
                retain(item, cublas / Path(item["path"]).name)


def retain(item, source):
    if fingerprint(source) != (item["bytes"], item["sha256"]):
        raise ValueError("Licensed extraction size/SHA256 mismatch: " + str(source))
    destination = Path(item["path"])
    if destination.exists():
        if fingerprint(destination) != (item["bytes"], item["sha256"]):
            raise ValueError("Refusing to overwrite differing licensed input: " + str(destination))
    else:
        destination.parent.mkdir(parents=True, exist_ok=True)
        if source.is_dir():
            shutil.copytree(source, destination, symlinks=True)
        else:
            shutil.copyfile(source, destination)
        if fingerprint(destination) != (item["bytes"], item["sha256"]):
            raise ValueError("Relocated licensed input failed verification: " + str(destination))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--unit", action="store_true", help="Install pinned public unit dependencies")
    mode.add_argument(
        "--gpu", action="store_true", help="Verify GPU inputs and briefly check the reserved device"
    )
    mode.add_argument(
        "--check",
        action="store_true",
        help="Verify/restore inputs without installing packages",
    )
    mode.add_argument(
        "--capture-producer",
        type=Path,
        help="Build and queue paired offline native GPU input production under DIR",
    )
    mode.add_argument(
        "--training",
        type=Path,
        help="Pin the Qwen3-0.6B LoRA training reference inputs under DIR",
    )
    parser.add_argument(
        "--training-model", type=Path, default=Path("/workspaces/models/qwen3-0.6b/hf")
    )
    parser.add_argument("--firmware-dir", type=Path, help="Local extracted capture firmware root")
    parser.add_argument("--ptxas", type=Path, help="Explicit local SM120 PTX assembler")
    parser.add_argument("--wait", action="store_true", help="Wait for a queued producer check")
    parser.add_argument(
        "--nvidia-installer", type=Path, help="Local licensed 615.78.08 .run; extract only"
    )
    parser.add_argument(
        "--cublas-dir", type=Path, help="Local licensed cuBLAS 13.1.1.3 library directory"
    )
    parser.add_argument(
        "--cuda-headers-dir", type=Path, help="Local licensed CUDA 13 include directory"
    )
    args = parser.parse_args()
    try:
        if args.training:
            # Tokenization is CPU-only, in the pinned existing Python environment.
            run(
                "/workspaces/venvs/perf-sglang/bin/python",
                "-c",
                "import sys,json;sys.path.insert(0,sys.argv[1]);"
                "from serve.training.reference import prepare;"
                "print(json.dumps(prepare(sys.argv[2],sys.argv[3])))",
                ROOT,
                args.training,
                args.training_model,
            )
            return 0
        if args.capture_producer:
            if not args.firmware_dir or not args.ptxas:
                raise ValueError("--capture-producer requires --firmware-dir and --ptxas")
            from bootstrap.capture import prepare
            from serve.eval.job import submit

            manifest = prepare(args.capture_producer, args.firmware_dir, args.ptxas)
            return submit(Path("auto"), "producer", args.wait, config=manifest)
        if args.firmware_dir or args.ptxas or args.wait:
            raise ValueError("Producer arguments require --capture-producer")
        if (args.nvidia_installer or args.cublas_dir) and not args.gpu:
            raise ValueError("Firmware/cuBLAS preparation requires --gpu")
        if args.unit and args.cuda_headers_dir:
            raise ValueError("CUDA headers apply to full or GPU bootstrap")
        if args.unit:
            install_unit()
        else:
            if not args.check and "ID=ubuntu" in Path("/etc/os-release").read_text():
                install_unit()
                from bootstrap.build_tools import prepare

                prepare()
            if args.nvidia_installer or args.cublas_dir or args.cuda_headers_dir:
                extract_licensed(args.nvidia_installer, args.cublas_dir, args.cuda_headers_dir)
            verify_inputs(gpu=args.gpu)
            if args.gpu:
                # Downloads/hashing finish before taking the shared reservation.
                with Path("/workspaces/gpu.lock").open("a") as reservation:
                    fcntl.flock(reservation, fcntl.LOCK_EX)
                    config = Path("/sys/bus/pci/devices/0000:02:00.0/config")
                    with config.open("rb", buffering=0) as stream:
                        vendor = int.from_bytes(stream.read(2), "little")
                    if vendor != 0x10DE:
                        raise ValueError(f"GPU PCI vendor invalid: {vendor:#x}")
                    print("GPU reservation/PCI check passed; inference not tested", flush=True)

        return 0
    except (ValueError, OSError, subprocess.CalledProcessError) as error:
        detail = (
            f"{error.cmd[0]} exited {error.returncode}"
            if isinstance(error, subprocess.CalledProcessError)
            else str(error)
        )
        print("bootstrap: " + detail, file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
