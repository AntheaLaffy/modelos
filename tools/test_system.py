#!/usr/bin/env python3
"""The unit, cpu, gpu and perf suites for the one ModelOS image."""

import argparse
import os
from pathlib import Path
import subprocess
import sys
import tempfile

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tools.host_client import build
from tools.paths import paths
from serve.eval.result import record, save

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("suite", choices=["unit", "cpu", "gpu", "perf"])
    parser.add_argument(
        "--output", type=Path, help="Unit output or VM job under the configured jobs root"
    )
    parser.add_argument("--build", type=Path, default=paths["build"])
    parser.add_argument("--config", type=Path, help="Perf manifest; see docs/test-plan.md")
    parser.add_argument("--wait", action="store_true", help="Foreground execution for CI")
    parser.add_argument("--loss", type=float, default=0, help="CPU TCP netem loss percentage")
    parser.add_argument(
        "--idle", action="store_true", help="Same-image spin/HLT idle diagnostic for CPU or GPU"
    )
    args = parser.parse_args()
    if args.idle and args.suite not in ("cpu", "gpu"):
        parser.error("--idle requires the cpu or gpu suite")
    if args.suite != "unit":
        from serve.eval.job import submit

        return submit(
            args.output or Path("auto"),
            args.suite,
            args.wait,
            build_dir=args.build,
            config=args.config,
            loss=args.loss,
            idle=args.idle,
        )
    base = paths["results"]
    base.mkdir(exist_ok=True)
    output = args.output or Path(tempfile.mkdtemp(prefix="unit-", dir=base))
    output.mkdir(parents=True, exist_ok=True)
    result = record(
        "unit",
        boundary="Rust contracts and Python HTTP/SSE parser checks; no VM",
        configuration={"manifests": ["serve/core", "serve/hw/runtime", "serve/gpu-native"]},
    )
    try:
        if result.get("setup_error"):
            raise ValueError(result["setup_error"])
        env = dict(os.environ, CARGO_TARGET_DIR=str(output / "cargo"))
        for manifest in result["configuration"]["manifests"]:
            features = ["--features", "role-block"] if manifest == "serve/core" else []
            subprocess.run(
                [
                    "cargo",
                    "test",
                    "--offline",
                    "--manifest-path",
                    str(ROOT / manifest / "Cargo.toml"),
                    *features,
                ],
                env=env,
                check=True,
            )
        ring_test = output / "rtl8126-ring"
        subprocess.run(
            [
                "cc",
                "-std=c11",
                "-Wall",
                "-Wextra",
                "-Werror",
                "-fsanitize=address,undefined",
                str(ROOT / "tests/rtl8126-ring.c"),
                "-o",
                str(ring_test),
            ],
            check=True,
        )
        subprocess.run([str(ring_test)], check=True)
        block_test = output / "block-ring"
        subprocess.run(
            [
                "cc",
                "-std=c11",
                "-Wall",
                "-Wextra",
                "-Werror",
                "-fsanitize=address,undefined",
                str(ROOT / "tests/block-ring.c"),
                "-o",
                str(block_test),
            ],
            check=True,
        )
        subprocess.run([str(block_test)], check=True)
        nvme_test = output / "nvme-queue"
        subprocess.run([
            "cc", "-std=c11", "-Wall", "-Wextra", "-Werror",
            "-fsanitize=address,undefined", str(ROOT / "tests/nvme-queue.c"),
            "-o", str(nvme_test),
        ], check=True)
        subprocess.run([str(nvme_test)], check=True)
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
        subprocess.run(
            [sys.executable, "-m", "unittest", "tests.test_framework", "tests.test_bringup"],
            cwd=ROOT,
            check=True,
        )
        result["pass_"] = True
    except BaseException as error:
        result["error"] = repr(error)
    finally:
        save(output / "result.json", result)
    print(output / "result.json")
    return 0 if result["pass_"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
