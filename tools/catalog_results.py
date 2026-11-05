#!/usr/bin/env python3
"""Catalog retained numeric JSON evidence without duplicating its payloads."""

import hashlib
import json
from pathlib import Path
import re
import subprocess

ROOT = Path(__file__).resolve().parents[1]


def numeric_count(value):
    if isinstance(value, bool):
        return 0
    if isinstance(value, (int, float)):
        return 1
    if isinstance(value, dict):
        return sum(numeric_count(item) for item in value.values())
    if isinstance(value, list):
        return sum(numeric_count(item) for item in value)
    return 0


def main():
    snapshot = "ef8171b"
    paths = subprocess.check_output(
        ["git", "ls-tree", "-r", "--name-only", snapshot], cwd=ROOT, text=True
    ).splitlines()
    rows = []
    for name in paths:
        if not name.endswith(".json") or not name.startswith(("docs/", "serve/")):
            continue
        path = ROOT / name
        if not path.is_file():
            continue
        data = path.read_bytes()
        try:
            value = json.loads(data)
        except (ValueError, UnicodeDecodeError):
            continue
        count = numeric_count(value)
        if not count:
            continue
        canonical = str(path.resolve().relative_to(ROOT))
        meta = value if isinstance(value, dict) else {}

        def pointer(keys):
            for key in keys:
                if key in meta:
                    return dict(artifact=canonical, json_pointer="/" + key)
            return None

        boundary = next(
            (meta[key] for key in ("boundary", "scope") if isinstance(meta.get(key), str)),
            None,
        )
        stamp = next(
            (
                meta[key]
                for key in ("date", "timestamp", "started", "started_at")
                if isinstance(meta.get(key), str) and re.match(r"20\d\d[-/]\d\d[-/]\d\d", meta[key])
            ),
            None,
        )
        commit = next(
            (
                meta[key]
                for key in ("source_commit", "repo_commit", "modelos_commit", "commit")
                if isinstance(meta.get(key), str) and re.fullmatch(r"[0-9a-f]{7,40}", meta[key])
            ),
            None,
        )
        rows.append(
            dict(
                artifact=canonical,
                original_path=name,
                table=str(Path(name).parent),
                source_snapshot=snapshot,
                bytes=len(data),
                sha256=hashlib.sha256(data).hexdigest(),
                numeric_leaves=count,
                boundary=boundary,
                date=stamp,
                commit=commit,
                command=pointer(("command", "cmd", "argv", "commands")),
                configuration=pointer(("configuration", "config", "environment", "parameters")),
                raw_data=[canonical],
                qualification=pointer(("pass", "pass_", "qualified", "status", "verdict")),
                status="superseded",
                superseded_by="plan-v2 protocol; final reruns pending",
                setup="historical evidence; pre-v2 measurements were measured under the old setup",
            )
        )
    (ROOT / "results/artifacts.jsonl").write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows)
    )
    print(f"Cataloged {len(rows)} JSON artifacts; payloads retained at their source locations")


if __name__ == "__main__":
    main()
