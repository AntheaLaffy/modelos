"""Build the compiled generator and its shared exact-gate library (no CUDA)."""

import os
from pathlib import Path
import shlex
import subprocess
from tools.paths import paths

ROOT = Path(__file__).resolve().parents[1]


def build(output):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    prefix = os.environ.get("JSON_C_PREFIX")
    if prefix and not Path(prefix).is_dir():prefix = None
    prepared = paths["tools"] / "host-client/usr"
    if not prefix and prepared.is_dir():prefix = str(prepared)
    if prefix:
        prefix = Path(prefix)
        flags = [
            "-I" + str(prefix / "include"),
            str(prefix / "lib/x86_64-linux-gnu/libjson-c.a"),
            "-lcurl",
        ]
    else:
        try:
            flags = shlex.split(
                subprocess.check_output(
                    ["pkg-config", "--cflags", "--libs", "libcurl", "json-c"], text=True
                )
            )
        except (FileNotFoundError, subprocess.CalledProcessError) as error:
            raise RuntimeError(
                "Install g++, pkg-config, libcurl4-openssl-dev and libjson-c-dev; "
                "or set JSON_C_PREFIX to a prepared json-c prefix"
            ) from error
    subprocess.run(
        [
            "c++",
            "-std=c++17",
            "-O3",
            "-DNDEBUG",
            "-Wall",
            "-Wextra",
            "-pthread",
            str(ROOT / "serve/eval/loadgen/main.cc"),
            str(ROOT / "serve/eval/gate.cc"),
            *flags,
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
            "-Wall",
            "-Wextra",
            "-fPIC",
            "-shared",
            str(ROOT / "serve/eval/gate.cc"),
            "-o",
            str(output / "libmodelos_gate.so"),
        ],
        check=True,
    )
