"""Compile/cache canonical text sources by checkout commit and fixed tool paths."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tools.paths import paths



import json
import os
import subprocess


def prepare(repo, output):
    repo, output = Path(repo), Path(output)
    source = repo / "serve/cpu-text"
    output.mkdir(parents=True, exist_ok=True)
    toolchain = Path(
        os.environ.get("MODELOS_TEXT_TOOLCHAIN", str(paths["toolchain"]))
    )
    provenance = dict(
        source=str(source.resolve()),
        producer_commit=subprocess.check_output(
            ["git", "-C", str(repo), "rev-parse", "HEAD"], text=True
        ).strip(),
        rustc=subprocess.check_output(["rustc", "--version", "--verbose"], text=True),
        tools=[
            str(toolchain / n)
            for n in [
                "usr/bin/wasm2c",
                "usr/bin/clang-19",
                "usr/lib/llvm-19/bin/ld.lld",
            ]
        ],
    )
    receipt, obj = output / "component.json", output / "text-aot.o"
    if receipt.exists() and obj.exists():
        old = json.loads(receipt.read_text())
        if old.get("provenance") == provenance:
            return obj, old
    receipt.unlink(missing_ok=True)
    subprocess.run(["bash", str(source / "build.sh"), str(output)], check=True)
    result = dict(
        provenance=provenance,
        object=str(obj),
        wasm=str(
            output / "wasm/wasm32-unknown-unknown/release/modelos_production_text.wasm"
        ),
    )
    temp = receipt.with_suffix(".next")
    temp.write_text(json.dumps(result, indent=2) + "\n")
    temp.replace(receipt)
    return obj, result
