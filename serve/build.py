#!/usr/bin/env python3
"""Assemble the qualified M3 B64 program with the M4 role platform privately."""

import argparse
import hashlib
import json
import os
import shutil
import struct
import subprocess
import zlib
from pathlib import Path
from serve.image.aliases import generate as generate_aliases
from tools.host_client import build as build_client

os.sched_setaffinity(0, {20, 21, 22, 23})
REPO = Path(__file__).resolve().parents[1]
HERE = REPO / "serve/platform"
p = argparse.ArgumentParser()
p.add_argument("--out", type=Path, default=Path("/var/tmp/modelos-build"))
p.add_argument("--code-only", action="store_true")
a = p.parse_args()
OUT = a.out.resolve()
SRC = Path(os.environ.get("MODELOS_LINUX_SOURCE", "/workspaces/worktrees/merge-linux"))
DATA = OUT / "init/modelos_role"
GPU = DATA / "gpu"
GPU.mkdir(parents=True, exist_ok=True)
tc = Path("/workspaces/serve/toolchain/usr")
os.environ["PATH"] = (
    "/workspaces/trim/toolchain/usr/bin:"
    + str(tc / "lib/llvm-19/bin")
    + ":"
    + str(tc / "bin")
    + ":"
    + os.environ["PATH"]
)
os.environ["BISON_PKGDATADIR"] = "/workspaces/trim/toolchain/usr/share/bison"
os.environ["HOSTCFLAGS"] = "-I" + str(tc / "include")
os.environ["HOSTLDFLAGS"] = "-L" + str(tc / "lib/x86_64-linux-gnu")
(OUT / "build-done.json").unlink(missing_ok=True)
M3 = Path("/workspaces/hw/m3")
NATIVE = M3 / "generic64-build/init/modelos_l1"


def run(cmd, **kw):
    subprocess.run(list(map(str, cmd)), check=True, **kw)


def digest(p):
    with Path(p).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


pins = dict(
    line.split("=", 1)
    for line in (REPO / "serve/sources.env").read_text().splitlines()
    if line and not line.startswith("#")
)
assert (
    subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=SRC, text=True).strip()
    == pins["LINUX_COMMIT"]
), "Linux source must match serve/sources.env"
assert not subprocess.check_output(["git", "status", "--porcelain"], cwd=SRC, text=True), (
    "Linux source has uncommitted changes"
)
# Data headers are immutable local artifacts; CPU adapter sources are canonical.
source = M3 / "generic64-boot-build/init/modelos_m3_boot"
for n in ["state-data.h", "family-data.h"]:
    shutil.copyfile(source / n, GPU / n)
generate_aliases(Path("/workspaces/hw/m3-generic64-capture-r3"), GPU / "bringup-aliases.h")
(GPU / "generic-engine.h").write_text(
    '#include "' + str(REPO / "serve/gpu-l1/generic/engine.h") + '"\n'
)
(GPU / "core.h").write_text((REPO / "serve/core/core.h").read_text())
(GPU / "production.c").write_text('#include "' + str(HERE / "restore.c") + '"\n')
for name, path in [
    ("boot", REPO / "serve/hw/m3/boot.c"),
    ("owner", REPO / "serve/core/http-owner.c"),
    ("text", HERE / "text.c"),
    ("image", HERE / "image.c"),
    ("service", HERE / "service.c"),
    ("engine", REPO / "serve/core/engine.c"),
]:
    (GPU / (name + ".c")).write_text('#include "' + str(path) + '"\n')
shutil.copyfile(REPO / "serve/hw/m3/runtime.h", GPU / "runtime.h")
# Qualified generic bridge; current object/Step implementation and GPU Op.
core = GPU / "core"
(core / "freestanding").mkdir(parents=True, exist_ok=True)
# Compile the canonical Rust source. Identity is the sole generated source.
shutil.copyfile(M3 / "generic64-core/image.rs", GPU / "image.rs")
# No captured artifact or new GPU kernel is committed. Disk has tokenizer,
# original program/weights payload, and M3 typed bring-up tape.
built = json.loads((M3 / "generic64-boot-build-done.json").read_text())
assert built["pass_"]
reference = json.loads(Path("/workspaces/hw/eval-image/text-reference.json").read_text())[0]
inputs = reference["input_ids"]
outputs = reference["output_ids"]
(OUT / "fixture.bin").write_bytes(
    struct.pack("<II", len(inputs), len(outputs))
    + struct.pack("<" + "I" * (len(inputs) + len(outputs)), *(inputs + outputs))
)
segments = [
    (1, 0x300000000, Path("/workspaces/models/qwen3-0.6b/hf/tokenizer.json")),
    (2, 0x9800000, OUT / "fixture.bin"),
    (3, 0x100000000, Path(built["payload"])),
    (4, 0x200000000, M3 / "generic64-boot-plan.bin"),
]
arenas = [
    (0x10000000, 512 << 20, 1),
    (0x30000000, 4 << 20, 2),
    (0x40000000, 512 << 20, 4),
    (0x400000000, 2 << 30, 4),
]
image = Path("/var/tmp/modelos-disk-tier/trim/image.raw")
image.parent.mkdir(parents=True, exist_ok=True)
if not a.code_only:
    header = bytearray(512)
    struct.pack_into("<8sIIII", header, 0, b"MOSGPU01", 1, 0, len(segments), len(arenas))
    sector = 1
    manifest = []
    image = Path("/var/tmp/modelos-disk-tier/trim/image.raw")
    image.parent.mkdir(parents=True, exist_ok=True)
    with image.open("wb") as f:
        f.write(header)
        for i, (kind, pa, path) in enumerate(segments):
            crc = 0
            bytes_ = path.stat().st_size
            assert f.tell() == sector * 512
            with path.open("rb") as src:
                while chunk := src.read(4 << 20):
                    crc = zlib.crc32(chunk, crc)
                    f.write(chunk)
            f.write(bytes((-bytes_) % 512))
            struct.pack_into("<IIQQQII", header, 24 + i * 40, kind, 0, pa, bytes_, sector, crc, 0)
            manifest.append(
                dict(
                    kind=kind,
                    physical=pa,
                    bytes=bytes_,
                    sector=sector,
                    path=str(path),
                    sha256=digest(path),
                )
            )
            sector += (bytes_ + 511) // 512
        for i, (pa, n, kind) in enumerate(arenas):
            struct.pack_into("<QQII", header, 344 + i * 24, pa, n, kind, 0)
        struct.pack_into("<I", header, 12, zlib.crc32(header))
        f.seek(0)
        f.write(header)
    (OUT / "image.json").write_text(
        json.dumps(dict(segments=manifest, arenas=arenas, disk_sha256=digest(image)), indent=2)
        + "\n"
    )
link = OUT / "image.raw"
if link.is_symlink():
    link.unlink()
if not link.exists():
    link.symlink_to(image)
shutil.copyfile(REPO / "kernel/modelos.config", OUT / ".config")
run(
    [
        SRC / "scripts/config",
        "--file",
        OUT / ".config",
        "--enable",
        "MODELOS_ROLE_BOOT",
        "--enable",
        "ACPI",
        "--enable",
        "EFI",
        "--enable",
        "EFI_STUB",
        "--disable",
        "RANDOMIZE_BASE",
        "--disable",
        "RANDOMIZE_MEMORY",
    ]
)
# The same published tokenizer AOT, latest polled stack and object memory.
components = json.loads((M3 / "http-components.json").read_text())
text = components["components"]["text-aot.bin"]
assert digest(text["path"]) == text["sha256"]
shutil.copyfile(text["path"], DATA / "text-aot.o")
run(["bash", REPO / "kernel/role/build-runtime.sh", OUT / "role-runtime"])
shutil.copyfile(OUT / "role-runtime/role-runtime.o", DATA / "role-runtime.o")
run(["bash", REPO / "serve/net/build.sh", OUT / "net-runtime"])
shutil.copyfile(OUT / "net-runtime/net-stack.o", DATA / "net-stack.o")
env = dict(
    os.environ,
    MODELOS_IMAGE_RS=str(GPU / "image.rs"),
    CARGO_TARGET_DIR=str(OUT / "core-target"),
    RUSTC_BOOTSTRAP="1",
    RUSTFLAGS="-Zunstable-options -Zplt=yes -Cforce-unwind-tables=no -Cpanic=immediate-abort -Crelocation-model=static -Ccode-model=kernel -Cno-redzone=yes -Cjump-tables=no -Cforce-frame-pointers=yes",
)
run(
    [
        "cargo",
        "build",
        "--release",
        "--target=x86_64-unknown-none",
        "-Zbuild-std=core",
        "--manifest-path",
        REPO / "serve/core/freestanding/Cargo.toml",
    ],
    env=env,
)
roots = "mos_init mos_admit mos_admit_batch mos_advance mos_submit mos_poll mos_in_flight mos_step_budget mos_ready_work mos_cancel mos_ack mos_stats mos_stop mos_prefix_configure mos_prefix_layout mos_prefix_flush mos_prefix_stats".split()
run(
    [
        "ld.lld",
        "-r",
        "--gc-sections",
        *[v for n in roots for v in ["-u", n]],
        OUT / "core-target/x86_64-unknown-none/release/libmodelos_kernel_core.a",
        "-o",
        DATA / "core-runtime.o",
    ]
)
run(["make", "-C", SRC, "O=" + str(OUT), "LLVM=1", "olddefconfig"])
assert "CONFIG_MODELOS_ROLE_BOOT=y\n" in (OUT / ".config").read_text(), (
    "Kconfig rejected the role entry; refusing a conventional Linux image"
)
run(
    [
        "make",
        "-C",
        SRC,
        "O=" + str(OUT),
        "LLVM=1",
        "MODELOS_TEXT_SOURCE=" + str(REPO / "serve/cpu-text"),
        "MODELOS_CORE_SOURCE=" + str(REPO / "serve/core"),
        "MODELOS_NET_SOURCE=" + str(REPO / "serve/net"),
        "MODELOS_ROLE_GPU_SOURCE=" + str(HERE),
        "-j4",
        "bzImage",
    ]
)
build_client(OUT / "client")
(OUT / "build-done.json").write_text(
    json.dumps(
        dict(
            pass_=True,
            kernel=str(OUT / "arch/x86/boot/bzImage"),
            kernel_sha256=digest(OUT / "arch/x86/boot/bzImage"),
            disk=str(image),
            repo=subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=REPO, text=True).strip(),
            linux=subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=SRC, text=True).strip(),
        ),
        indent=2,
    )
    + "\n"
)
