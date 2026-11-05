"""The result envelope shared by all suites; raw artifacts stay outside Git."""
import json
import os
import subprocess
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def record(suite, **fields):
    return {
        "format_version": 1,
        "suite": suite,
        "pass_": False,
        "diagnostic": True,
        "repo_commit": os.environ.get("MODELOS_SOURCE_COMMIT") or subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True
        ).strip(),
        "start": time.time(),
        **fields,
    }


def save(path, result):
    result["end"] = time.time()
    Path(path).write_text(json.dumps(result, indent=2) + "\n")
