"""Install pinned native build packages and build the frozen QEMU release."""

import json
import os
from pathlib import Path
import tarfile
import tempfile

from bootstrap.environment import CACHE, ROOT, fetch, install_packages, run, sha256


def prepare():
    packages = ROOT / "bootstrap/ubuntu-build.lock.json"
    spec = json.loads((ROOT / "bootstrap/environment.lock.json").read_text())[
        "public_build_sources"
    ]["qemu"]
    provenance = dict(packages_sha256=sha256(packages), source=spec, recipe_sha256=sha256(__file__))
    state = Path("/workspaces/modelos/bootstrap")
    state.mkdir(parents=True, exist_ok=True)
    binary = Path("/usr/local/bin/qemu-system-x86_64")
    receipt = state / "qemu.json"
    install_packages("ubuntu-build.lock.json")
    if receipt.exists() and binary.exists():
        old = json.loads(receipt.read_text())
        if old["provenance"] == provenance and old["binary_sha256"] == sha256(binary):
            print("Pinned QEMU build cache verified", flush=True)
            return
    archive = fetch(spec["url"], spec["sha256"], spec["bytes"])
    source = CACHE / "sources" / spec["sha256"]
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
            (extracted / ".complete").write_text(spec["sha256"] + "\n")
            extracted.rename(source)
    source = source / spec["directory"]
    output = state / "qemu" / spec["sha256"][:16]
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
        json.dumps(dict(provenance=provenance, binary_sha256=sha256(binary)), indent=2) + "\n"
    )
    temporary.replace(receipt)
    print("Public native build environment ready", flush=True)
