"""Build the one compiled generator and shared exact-gate library."""

from pathlib import Path
import os
import subprocess

ROOT = Path(__file__).resolve().parents[1]


def build(output):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    prefix = Path(os.environ.get("JSON_C_PREFIX", "/workspaces/serve/loadgen-tools/root/usr"))
    subprocess.run(
        [
            "c++",
            "-std=c++17",
            "-O3",
            "-DNDEBUG",
            "-Wall",
            "-Wextra",
            "-pthread",
            "-I" + str(prefix / "include"),
            str(ROOT / "serve/eval/loadgen/main.cc"),
            str(ROOT / "serve/eval/gate.cc"),
            str(prefix / "lib/x86_64-linux-gnu/libjson-c.a"),
            "-lcurl",
            "-o",
            str(output / "loadgen"),
        ],
        check=True,
    )
    subprocess.run(
        [
            "c++",
            "-std=c++17",
            "-O2",
            "-fPIC",
            "-shared",
            str(ROOT / "serve/eval/gate.cc"),
            "-o",
            str(output / "libmodelos_gate.so"),
        ],
        check=True,
    )
