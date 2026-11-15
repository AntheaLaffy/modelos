"""Install pinned native build packages and build the frozen QEMU release."""

import json
import os
from pathlib import Path
import tarfile
import tempfile

from kernels.capture.environment.environment import CACHE, ROOT, fetch, install_packages, run
from tools.paths import paths


def prepare():
    packages = ROOT / "kernels/capture/environment/ubuntu-build.lock.json"
    spec = json.loads((ROOT / "kernels/capture/environment/environment.lock.json").read_text())[
        "public_build_sources"
    ]["qemu"]
    provenance = dict(packages=str(packages), source=spec, recipe=__file__)
    state = paths["bootstrap"]
    state.mkdir(parents=True, exist_ok=True)
    binary = Path("/usr/local/bin/qemu-system-x86_64")
    receipt = state / "qemu.json"
    install_packages("ubuntu-build.lock.json")
    if receipt.exists() and binary.exists():
        old = json.loads(receipt.read_text())
        if old["provenance"] == provenance:
            print("Pinned QEMU build cache verified", flush=True)
            return
    archive = fetch(spec["url"], spec["bytes"])
    source = CACHE / "sources" / spec["directory"]
    complete = source / ".complete"
    if source.exists() and not complete.exists():
        raise ValueError("Incomplete QEMU source cache: " + str(source))
    if not source.exists():
        source.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=source.parent) as temporary:
            extracted = Path(temporary) / "source"
            extracted.mkdir()
            with tarfile.open(archive) as stream:
                members = [
                    member
                    for member in stream.getmembers()
                    if member.name not in spec["omit_paths"]
                ]
                stream.extractall(extracted, members=members, filter="data")
            (extracted / ".complete").write_text(spec["url"] + "\n")
            extracted.rename(source)
    source = source / spec["directory"]
    output = state / "qemu" / spec["directory"]
    output.mkdir(parents=True, exist_ok=True)
    run(
        source / "configure",
        "--target-list=x86_64-softmmu",
        "--enable-kvm",
        "--enable-virtfs",
        "--enable-vhost-net",
        "--enable-linux-aio",
        "--enable-linux-io-uring",
        "--disable-docs",
        "--disable-download",
        cwd=output,
    )
    # Matches the existing kernel build's concurrency without involving a GPU.
    run("make", "-j" + str(min(4, os.cpu_count() or 1)), cwd=output)
    run("make", "install", cwd=output)
    temporary = receipt.with_suffix(".next")
    temporary.write_text(
        json.dumps(dict(provenance=provenance, binary=str(binary)), indent=2) + "\n"
    )
    temporary.replace(receipt)
    print("Public native build environment ready", flush=True)
