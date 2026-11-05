#!/usr/bin/env python3
"""Print the deferred migration commands; apply only after the code freeze."""

import argparse
from datetime import date
import os
from pathlib import Path
import subprocess

ROOT = Path(__file__).resolve().parents[1]
MOVES = [
    ("serve/gpu-l1/throughput", "experiments/gpu-l1/throughput"),
    *[
        ("serve/kernels/" + name, "experiments/composed/" + name)
        for name in ("compose.py", "compose-batch.py", "compose-prefill.py", "bind-compose.py")
    ],
]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--apply", action="store_true")
    args = parser.parse_args()
    print("# Deferred until 2026-11-24; run from a clean private worktree.")
    print("# Keep generic/production/kernel dependencies at their serving paths.")
    print("# The mixed production runner stays active; only composed-only modules move.")
    print("# Active core/generic/capture/engine/gpu/multi/hw components stay in place.")
    for old, new in MOVES:
        print(f"git mv {old} {new}")
        print(f"ln -s {os.path.relpath(ROOT / new, (ROOT / old).parent)} {old}")
    if not args.apply:
        return
    if date.today() < date(2026, 11, 24):
        parser.error("code freeze has not arrived")
    if subprocess.check_output(["git", "status", "--porcelain"], cwd=ROOT):
        parser.error("use a clean worktree")
    # Preflight the entire plan before the first mutation, not halfway through.
    for old, new in MOVES:
        source, target = ROOT / old, ROOT / new
        if not source.exists() or source.is_symlink() or target.exists() or target.is_symlink():
            parser.error(f"migration already applied or destination exists: {old}")
        if len(Path(old).parts) != len(Path(new).parts):
            parser.error(f"repository depth would change: {old}")
    for old, new in MOVES:
        source, target = ROOT / old, ROOT / new
        target.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(["git", "mv", old, new], cwd=ROOT, check=True)
        source.symlink_to(
            os.path.relpath(target, source.parent), target_is_directory=target.is_dir()
        )
    # Equal depth preserves repository-root __file__.parents calculations.
    # Preserve sibling imports used by archived controls as compatibility links.
    parent = ROOT / "experiments/gpu-l1"
    for sibling in (ROOT / "serve/gpu-l1").iterdir():
        link = parent / sibling.name
        if not link.exists() and not link.is_symlink():
            link.symlink_to(os.path.relpath(sibling, parent), target_is_directory=sibling.is_dir())
    # bind-compose and compose import this sibling directly. Python follows
    # executable symlinks when selecting sys.path[0], so the old filename alone
    # does not preserve that import after moving the composed-only modules.
    composed = ROOT / "experiments/composed"
    (composed / "inventory.py").symlink_to("../../serve/kernels/inventory.py")
    print(
        "Review/stage only these moves and compatibility links; rerun consumer/path checks before committing."
    )


if __name__ == "__main__":
    main()
