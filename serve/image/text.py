"""Compile/cache the canonical text sources; frozen AOT objects are evidence."""

import hashlib
import json
import os
from pathlib import Path
import subprocess


def digest(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def prepare(repo, output):
    source = Path(repo) / "serve/cpu-text"
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    toolchain = Path(os.environ.get("MODELOS_TEXT_TOOLCHAIN", "/workspaces/serve/toolchain"))
    paths = [
        source / n
        for n in [
            "Cargo.toml",
            "Cargo.lock",
            "build.sh",
            "bridge.c",
            "bridge.h",
            "instance.h",
            "tokenizer-instance.c",
            "kernel-runtime.c",
            "kernel-memory.h",
        ]
    ]
    paths += sorted((source / "src").rglob("*.rs"))
    provenance = dict(
        sources={str(p.relative_to(repo)): digest(p) for p in paths},
        rustc=subprocess.check_output(["rustc", "--version", "--verbose"], text=True),
        tools={
            n: digest(toolchain / n)
            for n in ["usr/bin/wasm2c", "usr/bin/clang-19", "usr/lib/llvm-19/bin/ld.lld"]
        },
    )
    receipt = output / "component.json"
    obj = output / "text-aot.o"
    if receipt.exists() and obj.exists():
        old = json.loads(receipt.read_text())
        if old["provenance"] == provenance and old["object_sha256"] == digest(obj):
            return obj, old
    receipt.unlink(missing_ok=True)
    subprocess.run(["bash", str(source / "build.sh"), str(output)], check=True)
    result = dict(
        provenance=provenance,
        object_sha256=digest(obj),
        wasm_sha256=digest(
            output / "wasm/wasm32-unknown-unknown/release/modelos_production_text.wasm"
        ),
    )
    temp = receipt.with_suffix(".next")
    temp.write_text(json.dumps(result, indent=2) + "\n")
    temp.replace(receipt)
    return obj, result
