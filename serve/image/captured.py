# SPDX-License-Identifier: MIT
"""Admit paired bootstrap ownership and the qualified captured program inputs."""
import json
import shutil
from pathlib import Path
from serve.image.native_model import digest


def prepare(config, target):
    root, target = Path(config["directory"]), Path(target)
    manifest = root / "input.json"
    if digest(manifest) != config["manifest_sha256"]:
        raise ValueError("Changed dual-path input manifest")
    data = json.loads(manifest.read_text())
    expected = {"plan.bin", "memory.bin", "state-data.h", "family-data.h", "bringup-aliases.h"}
    if data.get("format") != "modelos-dual-path-input-v1" or set(data["files"]) != expected:
        raise ValueError("Incomplete dual-path input")
    for name, pin in data["files"].items():
        if not (root / name).is_file() or (root / name).is_symlink() or digest(root / name) != pin:
            raise ValueError("Changed dual-path input: " + name)
    owner = data["owner"]
    if len(owner) != 8 or owner[0] != 1 or owner[2] < 4 << 30 or owner[4] < 32 << 30:
        raise ValueError("Missing real dual-path owner reservation")
    target.mkdir(parents=True, exist_ok=True)
    for name in expected - {"plan.bin", "memory.bin"}:
        shutil.copyfile(root / name, target / name)
    report = dict(data, owner=dict(zip(("version", "vram", "vram_bytes", "va", "va_bytes",
                                      "physical_handle", "virtual_handle", "channel"), owner)))
    return root / "plan.bin", root / "memory.bin", report
