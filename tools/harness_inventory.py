#!/usr/bin/env python3
"""Audit tracked references and queued input paths before retiring test harnesses."""

import argparse
import json
from pathlib import Path
from tools.paths import paths
import subprocess

ROOT = Path(__file__).resolve().parents[1]


def inventory(candidates):
    paths = subprocess.check_output(["git", "ls-files", "-z"], cwd=ROOT).decode().split("\0")
    texts = {}
    for name in filter(None, paths):
        path = ROOT / name
        if path.is_file():
            data = path.read_bytes()
            if b"\0" not in data:
                texts[name] = data.decode(errors="replace")
    queued = {}
    jobs = paths["jobs"]
    if jobs.exists():
        for job in jobs.iterdir():
            if job.is_dir() and not (job / "done.json").exists():
                for name in ["inputs.json", "job.json", "config.json", "queued.json"]:
                    path = job / name
                    if path.exists():
                        queued[str(path)] = path.read_text(errors="replace")
    rows = []
    for candidate in candidates:
        basename = Path(candidate).name
        full = [name for name, text in texts.items() if candidate in text and name != candidate]
        bare = [name for name, text in texts.items() if basename in text and name != candidate]
        code = [
            name
            for name in bare
            if Path(name).suffix in {".py", ".sh", ".rs", ".c", ".cc", ".yml", ".yaml"}
            and not name.startswith(("experiments/", "results/", "docs/"))
        ]
        rows.append(
            dict(
                path=candidate,
                path_references=full,
                bare_name_references=bare,
                possible_code_consumers=code,
                queued_inputs=[
                    name for name, text in queued.items() if candidate in text or basename in text
                ],
            )
        )
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("paths", nargs="+")
    args = parser.parse_args()
    print(json.dumps(inventory(args.paths), indent=2))
