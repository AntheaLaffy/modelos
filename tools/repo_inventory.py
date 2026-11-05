#!/usr/bin/env python3
"""Inventory tracked directories and literal/bare-name consumers, without execution."""

import collections
import json
from pathlib import Path
import re
import subprocess

ROOT = Path(__file__).resolve().parents[1]
RETIRED = ("serve/gpu-kexec", "serve/gpu-l2", "serve/megakernel", "tests/omp")
FROZEN = (
    "serve/core",
    "serve/gpu-l1/generic",
    "serve/kernels",
    "serve/engine",
    "serve/gpu",
    "serve/multi",
    "serve/hw",
    "serve/cpu-text",
    "serve/gpu-l1/production",
    "serve/gpu-l1/throughput",
    "serve/gpu-l1/launch",
    "serve/perf",
)


def tracked():
    return (
        subprocess.check_output(["git", "ls-files", "-z"], cwd=ROOT)
        .decode()
        .strip("\0")
        .split("\0")
    )


def is_code(name):
    return Path(name).suffix in {".py", ".sh", ".rs", ".c", ".h", ".cu", ".cuh", ".cpp"} or Path(
        name
    ).name in {"modelos", "Makefile", "Makefile.kernel"}


def main():
    actual_files = tracked()
    original_files = subprocess.check_output(
        ["git", "ls-tree", "-r", "--name-only", "ef8171b"], cwd=ROOT, text=True
    ).splitlines()
    # Include every directory visible through preserved serve aliases, not only
    # the symlink entries Git stores after archival.
    files = sorted(
        set(
            actual_files
            + [
                name
                for name in original_files
                if name.startswith("serve/") and (ROOT / name).is_file()
            ]
        )
    )
    directories = set()
    basenames = collections.defaultdict(list)
    for name in files:
        p = Path(name)
        basenames[p.name].append(name)
        if (ROOT / name).is_symlink() and (ROOT / name).is_dir():
            directories.add(name)
        for parent in p.parents:
            if str(parent) != ".":
                directories.add(str(parent))
    names = re.compile(r"[\w.+-]+")
    references = collections.defaultdict(set)
    direct = collections.defaultdict(set)
    for name in actual_files:
        p = ROOT / name
        if p.is_symlink() or not p.is_file():
            continue
        data = p.read_bytes()
        if b"\0" in data[:8192]:
            continue
        source = data.decode(errors="replace")
        for token in set(names.findall(source)) & basenames.keys():
            for target in basenames[token]:
                if target != name:
                    references[target].add(name)
        # Tokenize paths once, then visit ancestors rather than rescanning
        # hundreds of MB once for every directory.
        for candidate in set(re.findall(r"(?:serve|docs|kernel|tests)(?:/[\w.+-]+)+", source)):
            for parent in (Path(candidate), *Path(candidate).parents):
                directory = str(parent)
                if directory in directories and not name.startswith(directory + "/"):
                    direct[directory].add(name)
    result = []
    for directory in sorted(directories):
        if "/" in directory and not directory.startswith("serve/"):
            continue
        descendants = [n for n in files if n.startswith(directory + "/")]
        consumers = set(direct[directory])
        for name in descendants:
            consumers.update(references[name])
        consumers = sorted(n for n in consumers if not n.startswith(directory + "/"))
        code = [n for n in consumers if is_code(n) and not n.startswith(("docs/", "results/"))]
        state = (
            "retired"
            if any(directory == p or directory.startswith(p + "/") for p in RETIRED)
            else "active"
        )
        if directory.startswith("serve/gpu-l1/throughput"):
            state = "retired"
        if directory == "experiments":
            state = "retired"
        owner = next(
            (p for p in FROZEN + RETIRED if directory == p or directory.startswith(p + "/")),
            directory,
        )
        result.append(
            dict(
                path=directory,
                status=state,
                owner=owner,
                frozen=any(directory == p or directory.startswith(p + "/") for p in FROZEN),
                tracked_files=len(descendants),
                code_consumers=code,
                literal_code_consumers=sorted(
                    n
                    for n in direct[directory]
                    if is_code(n) and not n.startswith(("docs/", "results/"))
                ),
                document_consumer_count=len(consumers) - len(code),
                reference_method="literal directory + all matching bare filenames; ambiguous names are conservative candidates",
            )
        )
    output = ROOT / "docs/maintenance/directory-inventory.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps(
            dict(
                source_commit=subprocess.check_output(
                    ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True
                ).strip(),
                directories=result,
            ),
            indent=2,
        )
        + "\n"
    )
    lines = [
        "# Directory inventory",
        "",
        "Current tracked-tree snapshot; generated by `tools/repo_inventory.py`.",
        "Owners are the source lanes, not permission to move their work. Bare names",
        "are matched across **all tracked files**; common names yield conservative",
        "candidate consumers. The JSON retains every code consumer. Unknown queued",
        "jobs cannot be enumerated from Git, so compatibility paths remain.",
        "",
        "| Directory | State | Owner / use | Code users (literal examples; full candidates in JSON) | Freeze |",
        "|---|---|---|---:|---|",
    ]
    for row in result:
        users = row["literal_code_consumers"][:3]
        examples = ", ".join(f"`{name}`" for name in users) or "no external literal path found"
        lines.append(
            f"| `{row['path']}` | {row['status']} | `{row['owner']}` | {examples}; {len(row['code_consumers'])} candidates | {'hold' if row['frozen'] else '—'} |"
        )
    lines += [
        "",
        "`serve/gpu-l1/throughput` is retired as a product engine but supplies",
        "core smoke/build controls. `serve/gpu-l1/production` contains both the",
        "active generic-image runner and retired composed controls. Both remain",
        "frozen dependencies. Evidence directories inherit their lane's state;",
        "they are not executable service components.",
    ]
    (output.parent / "directories.md").write_text("\n".join(lines) + "\n")
    print(
        f"Inventoried {len(result)} directories; full consumer candidates in {output.relative_to(ROOT)}"
    )


if __name__ == "__main__":
    main()
