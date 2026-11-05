#!/usr/bin/env python3
"""The unit, cpu, gpu and perf suites for the one ModelOS image."""

import argparse
import os
from pathlib import Path
import subprocess
import sys
import tempfile

from tools.host_client import build
from serve.eval.result import record, save

ROOT = Path(__file__).resolve().parents[1]
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("suite", choices=["unit", "cpu", "gpu", "perf"])
parser.add_argument("--output", type=Path)
parser.add_argument("--wait", action="store_true", help="Foreground execution for CI")
args = parser.parse_args()
if args.suite == "unit":
    Path("/var/tmp/modelos-results").mkdir(exist_ok=True)
    output = args.output or Path(tempfile.mkdtemp(prefix="unit-", dir="/var/tmp/modelos-results"))
    output.mkdir(parents=True, exist_ok=True)
    result = record(
        "unit", boundary="Existing Rust contracts and host HTTP/SSE parser checks; no VM"
    )
    try:
        env = dict(os.environ, CARGO_TARGET_DIR="/var/tmp/modelos-tests")
        for manifest in ["serve/core/Cargo.toml", "serve/hw/runtime/Cargo.toml"]:
            subprocess.run(
                ["cargo", "test", "--manifest-path", str(ROOT / manifest)], env=env, check=True
            )
        build(output / "client")
        subprocess.run(
            [
                sys.executable,
                str(ROOT / "tests/test_loadgen.py"),
                str(output / "client/loadgen"),
                "--output",
                str(output / "protocol"),
            ],
            check=True,
        )
        result["pass_"] = True
    except BaseException as error:
        result["error"] = repr(error)
        raise
    finally:
        save(output / "result.json", result)
else:
    command = [
        sys.executable,
        str(ROOT / "serve/eval/job.py"),
        "submit",
        str(args.output) if args.output else "auto",
        "--suite",
        args.suite,
    ]
    if args.wait:
        command.append("--wait")
    raise SystemExit(subprocess.call(command, cwd=ROOT))
