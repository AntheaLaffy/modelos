"""Atomic result envelopes and one-line records for results/index.jsonl."""

from datetime import datetime, timezone
import json
import os
import re
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]


def source_identity(root=None):
    """One source pin for a checkout, frozen worker, or history-free export."""
    root = Path(root or ROOT)
    supplied = os.environ.get("MODELOS_SOURCE_COMMIT")
    if supplied:
        commit, kind = supplied, "frozen-job-environment"
    elif (root / "EXPORT-MANIFEST.json").is_file():
        manifest = json.loads((root / "EXPORT-MANIFEST.json").read_text())
        if not isinstance(manifest, dict) or "commit" not in manifest:
            raise ValueError("Invalid EXPORT-MANIFEST.json source identity")
        commit = manifest["commit"]
        kind = "export-manifest"
    else:
        try:
            commit = subprocess.check_output(
                ["git", "rev-parse", "HEAD"], cwd=root, text=True, stderr=subprocess.DEVNULL
            ).strip()
        except (OSError, subprocess.CalledProcessError) as error:
            raise ValueError(
                "Missing source identity: use a Git checkout or EXPORT-MANIFEST.json"
            ) from error
        kind = "git-checkout"
    return {"commit": commit, "source": kind}


def record(suite, **fields):
    # Even identity/setup failures must leave a serializable failure envelope.
    error = None
    try:
        identity = source_identity()
    except (ValueError, KeyError, OSError) as failure:
        identity = {"commit": None, "source": "unavailable"}
        error = str(failure)
    result = {
        "format_version": 1,
        "suite": suite,
        "pass_": False,
        "diagnostic": True,
        "repo_commit": identity["commit"],
        "commit": identity["commit"],
        "source_identity": identity,
        "start": time.time(),
        "date": datetime.now(timezone.utc).isoformat(),
        "command": sys.argv,
        "configuration": {},
        "setup": "plan-v2; diagnostic until explicitly qualified",
        "boundary": "unspecified",
        "status": "current",
        **fields,
    }
    if error:
        result["setup_error"] = error
    return result


def path_metadata(value):
    """Discard obsolete digest fields from legacy input receipts."""
    if isinstance(value, dict):
        return {
            key: path_metadata(item)
            for key, item in value.items()
            if not re.search(r"(?:^|[_-])sha(?:1|224|256|384|512)?(?:$|[_-])", key, re.I)
        }
    if isinstance(value, list):
        return [path_metadata(item) for item in value]
    return value


def save(path, result):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    result["end"] = time.time()
    temporary = path.with_name(path.name + ".next")
    temporary.write_text(json.dumps(path_metadata(result), indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


CONFIGURATION_KEEP = ("suite", "uefi", "nvme", "framework_commit", "oracle_provenance", "loss", "end")


def _lean_configuration(configuration):
    """The identifying part of a job's configuration, not its build receipt.

    The receipt is ~1.5 MB and no table reads it, but every results line carried a copy: 1933 rows reached
    118 MB, past GitHub's 100 MB file limit. The whole receipt stays in the job directory, which is raw data.
    """
    if not isinstance(configuration, dict):
        return configuration
    lean = {k: v for k, v in configuration.items() if k in CONFIGURATION_KEEP}
    build = configuration.get("build")
    if isinstance(build, dict):
        lean["build"] = {k: build.get(k) for k in
                         ("commit", "disk", "kernel", "required_memory_mib", "source_identity")
                         if k in build}
    return lean


def index_row(path, table="conformance"):
    """Return, never commit, the small metadata row; raw responses stay local."""
    path = Path(path).resolve()
    row = path_metadata(json.loads(path.read_text()))
    return {
        "id": path.parent.name,
        "table": table,
        "boundary": row["boundary"],
        "date": row["date"],
        "commit": row["commit"],
        "command": row["command"],
        # The build receipt is ~1.5 MB and no table reads it, but every results line would carry a copy
        # (1933 rows = 118 MB, past GitHub's 100 MB file limit). Keep what identifies the build; the whole
        # receipt stays in the job directory, which is raw data.
        "configuration": _lean_configuration(row["configuration"]),
        "raw_data": [str(path)],
        "status": row["status"],
        "setup": row["setup"],
        "values": {"suite": row["suite"], "pass": row["pass_"], "diagnostic": row["diagnostic"]},
    }
