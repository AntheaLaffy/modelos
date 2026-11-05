"""Atomic result envelopes and one-line records for results/index.jsonl."""

from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[2]


def digest(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def record(suite, **fields):
    commit = (
        os.environ.get("MODELOS_SOURCE_COMMIT")
        or subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    )
    return {
        "format_version": 1,
        "suite": suite,
        "pass_": False,
        "diagnostic": True,
        "repo_commit": commit,
        "commit": commit,
        "start": time.time(),
        "date": datetime.now(timezone.utc).isoformat(),
        "command": sys.argv,
        "configuration": {},
        "setup": "plan-v2; diagnostic until explicitly qualified",
        "boundary": "unspecified",
        "status": "current",
        **fields,
    }


def save(path, result):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    result["end"] = time.time()
    temporary = path.with_name(path.name + ".next")
    temporary.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def index_row(path, table="conformance"):
    """Return, never commit, the small metadata row; raw responses stay local."""
    path = Path(path).resolve()
    row = json.loads(path.read_text())
    return {
        "id": path.parent.name,
        "table": table,
        "boundary": row["boundary"],
        "date": row["date"],
        "commit": row["commit"],
        "command": row["command"],
        "configuration": row["configuration"],
        "raw_data": [str(path)],
        "raw_sha256": digest(path),
        "status": row["status"],
        "setup": row["setup"],
        "values": {"suite": row["suite"], "pass": row["pass_"], "diagnostic": row["diagnostic"]},
    }
