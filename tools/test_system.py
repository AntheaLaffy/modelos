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
from serve.eval.result import record, save

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("suite", choices=["unit", "cpu", "gpu", "perf"])
    parser.add_argument(
        "--output", type=Path, help="Unit output or VM job under /workspaces/modelos/jobs"
    )
    parser.add_argument("--build", type=Path, default=Path("/workspaces/modelos/build"))
    parser.add_argument("--config", type=Path, help="Perf manifest; see docs/test-plan.md")
    parser.add_argument("--wait", action="store_true", help="Foreground execution for CI")
    parser.add_argument("--loss", type=float, default=0, help="CPU TCP netem loss percentage")
    parser.add_argument(
        "--uefi", action="store_true", help="Boot the same image from a NVMe ESP"
    )
    parser.add_argument(
        "--nvme", action="store_true", help="CPU: read the Image through the polled NVMe driver"
    )
    args = parser.parse_args()
    if (args.uefi or args.nvme) and args.suite not in ("cpu", "gpu"):
        parser.error("Firmware/storage qualification requires cpu or gpu")
    if args.suite != "unit":
        from serve.eval.job import submit

        return submit(
            args.output or Path("auto"),
            args.suite,
            args.wait,
            build_dir=args.build,
            config=args.config,
            loss=args.loss,
            uefi=args.uefi,
            nvme=args.nvme or args.uefi,
        )
    base = Path("/workspaces/modelos/results")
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
            [sys.executable, "-m", "unittest", "tests.test_framework"], cwd=ROOT, check=True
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
