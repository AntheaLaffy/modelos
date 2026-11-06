#!/usr/bin/env python3
"""Fetch only public bounded inputs; retain no full Functions CSV or extra corpus.

Use --unrar PATH if unrar is not installed. The 18 MB public archive needs a
RAR5-capable decoder. No credentials, tokens or Hugging Face client are used.
Rebuilding the ShareGPT subset needs ijson (same dependency as corpus.py).
"""

import argparse
import collections
import csv
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import urllib.request

HERE = Path(__file__).resolve().parent


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def check(path, pin):
    if path.stat().st_size != pin["bytes"] or sha(path) != pin["sha256"]:
        raise ValueError("Input bytes changed: " + str(path))


def download(path, pin):
    if path.exists():
        check(path, pin)
        return
    part = path.with_suffix(path.suffix + ".partial")
    try:
        with (
            urllib.request.urlopen(pin["url"], timeout=60) as source,
            part.open("wb") as out,
        ):
            # BurstGPT is cut at physical row 20000, including failed requests.
            if pin.get("first_data_rows"):
                for i, line in enumerate(source):
                    if i > pin["first_data_rows"]:
                        break
                    out.write(line)
            else:
                total = 0
                while chunk := source.read(1024 * 1024):
                    total += len(chunk)
                    if total > pin["bytes"]:
                        raise ValueError("Download exceeds pinned byte budget")
                    out.write(chunk)
        check(part, pin)
        part.replace(path)
    finally:
        part.unlink(missing_ok=True)


def functions(root, unrar):
    if not unrar:
        raise ValueError("Pass --unrar with a RAR5-capable decoder")

    def rows():
        child = subprocess.Popen(
            [unrar, "p", "-inul", str(root / "functions2021.rar")],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        try:
            for i, row in enumerate(csv.DictReader(child.stdout)):
                t = float(row["end_timestamp"]) - float(row["duration"])
                if 0 <= t < 86400:
                    yield t, i, row["app"] + ":" + row["func"], row
            if child.wait():
                raise RuntimeError("unrar failed: " + child.stderr.read())
        finally:
            if child.poll() is None:
                child.terminate()
                child.wait()

    counts = collections.Counter(k for t, i, k, row in rows())
    keys = set(sorted(k for k, v in counts.items() if 2 <= v <= 128)[:32])
    selected = sorted((t, i, row) for t, i, k, row in rows() if k in keys)
    path = root / "functions2021-pool32.csv"
    # newline='' matches the original csv.DictWriter byte representation.
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(
            f, fieldnames=["source_row", "app", "func", "end_timestamp", "duration"]
        )
        writer.writeheader()
        for t, i, row in selected:
            writer.writerow(dict(source_row=i, **row))


def sharegpt(root, pin, parent):
    import ijson

    path = Path(parent["path"])
    if path.exists():
        if sha(path) != parent["sha256"]:
            raise ValueError("ShareGPT parent changed")
        source = path.open("rb")
    else:
        source = urllib.request.urlopen(parent["url"], timeout=60)
    with source, (root / "sharegpt-first6000.jsonl").open("w") as dest:
        count = 0
        for i, item in enumerate(ijson.items(source, "item")):
            turns = item.get("conversations", [])
            if not turns or not isinstance(turns[0].get("value"), str):
                continue
            dest.write(
                json.dumps(
                    dict(source_index=i, source_id=item.get("id"), text=turns[0]["value"]),
                    ensure_ascii=False,
                )
                + "\n"
            )
            count += 1
            if count == 6000:
                break
    check(root / "sharegpt-first6000.jsonl", pin)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, default=Path("/workspaces/datasets/traces"))
    p.add_argument("--unrar", default=shutil.which("unrar"))
    a = p.parse_args()
    a.data.mkdir(parents=True, exist_ok=True)
    pins = json.loads((HERE / "sources.json").read_text())
    derived = {"sharegpt-first6000.jsonl", "functions2021-pool32.csv"}
    for name, pin in pins["local_inputs"].items():
        if name not in derived:
            download(a.data / name, pin)
    for name in sorted(derived):
        if not (a.data / name).exists():
            if name.startswith("functions"):
                functions(a.data, a.unrar)
            else:
                sharegpt(a.data, pins["local_inputs"][name], pins["sharegpt_parent"])
        check(a.data / name, pins["local_inputs"][name])
    print("Public source pins verified; no gated dataset requested.")


if __name__ == "__main__":
    main()
