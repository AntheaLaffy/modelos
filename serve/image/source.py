# SPDX-License-Identifier: MIT
"""Acquire the one pinned Linux-derived source tree, without a lane worktree."""

from pathlib import Path
import hashlib
import json
import re
import subprocess


def source_identity(root):
    root = Path(root).resolve()
    if (root / ".git").exists():
        return dict(
            commit=subprocess.check_output(
                ["git", "rev-parse", "HEAD"], cwd=root, text=True
            ).strip(),
            provenance="git",
        )
    manifest = root / "EXPORT-MANIFEST.json"
    value = json.loads(manifest.read_text())
    commit = value.get("commit", "")
    if not re.fullmatch(r"[0-9a-f]{40}", commit) or value.get("history_included") is not False:
        raise ValueError("Invalid history-free export identity")
    return dict(
        commit=commit,
        provenance="EXPORT-MANIFEST.json",
        manifest_sha256=hashlib.sha256(manifest.read_bytes()).hexdigest(),
    )


def source_tree(path, pins, explicit=False):
    path = Path(path).resolve()

    def git(*arguments, capture=False):
        command = ["git", "-C", str(path), *arguments]
        if capture:
            return subprocess.check_output(command, text=True).strip()
        subprocess.run(command, check=True)

    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(["git", "init", "-q", str(path)], check=True)
        git("remote", "add", "origin", pins["LINUX_URL"])
        git("fetch", "--depth=1", "origin", pins["LINUX_COMMIT"])
        git("checkout", "--detach", pins["LINUX_COMMIT"])
    if git("rev-parse", "--show-toplevel", capture=True) != str(path):
        raise ValueError("Linux source is not a checkout root: " + str(path))
    if git("status", "--porcelain", capture=True):
        raise ValueError("Linux source must be clean: " + str(path))
    if git("rev-parse", "HEAD", capture=True) != pins["LINUX_COMMIT"]:
        if explicit:
            raise ValueError("Linux source must match serve/sources.env: " + str(path))
        git("fetch", "--depth=1", pins["LINUX_URL"], pins["LINUX_COMMIT"])
        git("checkout", "--detach", pins["LINUX_COMMIT"])
    return path
