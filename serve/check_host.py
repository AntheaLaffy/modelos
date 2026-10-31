#!/usr/bin/env python3
"""Compare the actual portable C engine to independent HF reference sequences."""
import json
from pathlib import Path
import subprocess
import time

root = Path("/workspaces/repository")
build = Path('/workspaces/build/serve')
build.mkdir(parents=True, exist_ok=True)
subprocess.run(['gcc', '-O3', '-mavx2', '-mfma', '-ffp-contract=off',
                '-fno-math-errno', '-fno-strict-aliasing', str(root/'serve/qwen_fp.c'),
                str(root/'serve/host_check.c'), '-o', str(build/'host-check')], check=True)
reference = json.loads((root / "docs/minimal-serve/reference.json").read_text())
process = subprocess.Popen(["/workspaces/build/serve/host-check", "/workspaces/models/qwen3-0.6b/qwen3-bf16.bin"],
                           stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, bufsize=1)
results = []
try:
    for index, case in enumerate([reference["smoke"], *reference["cases"]]):
        inputs, expected = case["input_ids"], case["output_ids"]
        started = time.monotonic()
        process.stdin.write(f"{len(inputs)} {len(expected)} " + " ".join(map(str, inputs)) + "\n")
        process.stdin.flush()
        actual = list(map(int, process.stdout.readline().split()))
        elapsed = time.monotonic() - started
        mismatch = next((i for i, (a, b) in enumerate(zip(actual, expected)) if a != b), None)
        result = dict(case=index, expected=len(expected), actual=len(actual), equal=actual == expected,
                      seconds=elapsed, first_mismatch=mismatch)
        results.append(result)
        print(json.dumps(result), flush=True)
        if actual != expected:
            print("ACTUAL", actual, "EXPECTED", expected, flush=True)
            raise RuntimeError("C/HF token mismatch")
finally:
    process.stdin.close()
    process.wait(timeout=30)
    (root / "docs/minimal-serve/host-check.json").write_text(json.dumps(results, indent=2) + "\n")
assert process.returncode == 0
print("C_REFERENCE_MATCHED", flush=True)
