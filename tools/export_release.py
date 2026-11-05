#!/usr/bin/env python3
"""Export an exact tag without history and report publication-review findings."""

import argparse
import hashlib
import io
import json
import os
from pathlib import Path, PurePosixPath
import re
import subprocess
import tarfile

ROOT = Path(__file__).resolve().parents[1]
ARTIFACTS = "results/archive/experiments/gpu-kexec/runs/queue-poll/artifacts/"
OMIT = {
    ARTIFACTS + "original.cubin": (
        "f5f4e06fe26376d9931ceeac1608d27d0ce523e3fbec993c6716c4c0ca255988",
        ["python3", "experiments/gpu-kexec/continuation/prepare.py"],
    ),
    ARTIFACTS + "leader.cubin": (
        "654e9e32e65d3023e086291ed2177d4b68231d95daef2bfbaf1675eb8f1549e7",
        ["python3", "experiments/gpu-kexec/queue-poll/build.py"],
    ),
}
PATTERNS = {
    "token_candidate": re.compile(
        rb"(?:gh[pousr]_[A-Za-z0-9]{20,}|github_pat_[A-Za-z0-9_]{20,}|"
        rb"hf_[A-Za-z0-9]{25,}|AKIA[A-Z0-9]{16}|sk-(?:proj-)?[A-Za-z0-9_-]{24,})"
    ),
    "private_key": re.compile(rb"-----BEGIN (?:RSA |EC |OPENSSH )?PRIVATE KEY-----"),
    "bearer_or_jwt_candidate": re.compile(
        rb"(?i)(?:Bearer\s+[A-Za-z0-9_.-]{24,}|eyJ[A-Za-z0-9_-]{16,}\.eyJ[A-Za-z0-9_-]{16,}\.[A-Za-z0-9_-]{16,})"
    ),
    "credential_assignment": re.compile(
        rb"(?i)(?:password|api[_-]?key|access[_-]?token|secret)[\"']?\s*[:=]\s*"
        rb"[\"'][A-Za-z0-9/+_=.-]{24,}[\"']"
    ),
    "personal_path": re.compile(rb"(?<![\w/])/(?:home|Users)/[^/\s\"'<>]+"),
    "root_home_path": re.compile(rb"(?<![\w/])/root(?:/[^\s\"'<>]*)?"),
    "embedded_binary_candidate": re.compile(
        rb'(?:0x7f\s*,\s*0x45\s*,\s*0x4c\s*,\s*0x46|\b127\s*,\s*69\s*,\s*76\s*,\s*70\s*,|"7f454c46[0-9a-fA-F]{64,}|"f0VMRg[A-Za-z0-9+/]{64,})'
    ),
    # Kept for the coordinator to decide what internal records to publish.
    "internal_workspace_reference": re.compile(rb"/workspaces(?:/[^\s\"'<>]*)?"),
}


def protected(name):
    return name in {
        "docs/design.md",
        "docs/user-instruction.md",
        "docs/osdi/plan.md",
    } or name.startswith("docs/design/")


def scan_tree(tree):
    findings = []
    files = 0
    for path in sorted(tree.rglob("*")):
        name = path.relative_to(tree).as_posix()
        if path.is_symlink():
            target = os.readlink(path)
            if Path(target).is_absolute() or not path.resolve().is_relative_to(tree):
                findings.append(
                    dict(path=name, category="external_symlink", count=1, protected=protected(name))
                )
            continue
        if not path.is_file():
            continue
        files += 1
        data = path.read_bytes()
        binary = data.startswith((b"\x7fELF", b"\x50\xed\x55\xba", b"\xb1\x43\x62\x46", b"MZ"))
        suspicious_name = re.search(
            r"(?i)(?:libcublas|libcuda|libnvidia|NVIDIA-Linux).*\.(?:so|bin|run|cubin)", path.name
        )
        if binary or suspicious_name:
            findings.append(
                dict(
                    path=name,
                    category="potential_proprietary_binary"
                    if suspicious_name or b"NVIDIA Corporation" in data
                    else "compiled_binary",
                    count=1,
                    sha256=hashlib.sha256(data).hexdigest(),
                    protected=protected(name),
                )
            )
        for category, pattern in PATTERNS.items():
            matches = list(pattern.finditer(data))
            if matches:
                findings.append(
                    dict(
                        path=name,
                        category=category,
                        count=len(matches),
                        first_lines=[
                            data.count(b"\n", 0, match.start()) + 1 for match in matches[:5]
                        ],
                        protected=protected(name),
                    )
                )
    return dict(files_scanned=files, findings=findings, review_required=bool(findings))


def export(repo, tag, destination, report):
    if destination.exists() or report.exists():
        raise ValueError("Output and report must be new paths; existing data is never overwritten")
    subprocess.run(["git", "check-ref-format", "refs/tags/" + tag], cwd=repo, check=True)
    subprocess.run(
        ["git", "show-ref", "--verify", "refs/tags/" + tag],
        cwd=repo,
        check=True,
        stdout=subprocess.DEVNULL,
    )
    commit = subprocess.check_output(
        ["git", "rev-parse", "refs/tags/" + tag + "^{commit}"], cwd=repo, text=True
    ).strip()
    archive = subprocess.check_output(
        ["git", "archive", "--format=tar", "refs/tags/" + tag], cwd=repo
    )
    destination.mkdir(parents=True)
    removed = []
    with tarfile.open(fileobj=io.BytesIO(archive)) as stream:
        for member in stream:
            relative = PurePosixPath(member.name)
            if relative.is_absolute() or ".." in relative.parts or ".git" in relative.parts:
                raise ValueError("Unsafe archive path: " + member.name)
            path = destination / member.name
            if any(parent.is_symlink() for parent in path.parents if parent != destination.parent):
                raise ValueError("Archive writes through a symlink: " + member.name)
            if member.isdir():
                path.mkdir(parents=True, exist_ok=True)
                continue
            path.parent.mkdir(parents=True, exist_ok=True)
            if member.issym():
                path.symlink_to(member.linkname)
                continue
            if not member.isfile():
                raise ValueError("Unsupported archive entry: " + member.name)
            data = stream.extractfile(member).read()
            if member.name in OMIT:
                expected, command = OMIT[member.name]
                actual = hashlib.sha256(data).hexdigest()
                if actual != expected:
                    raise ValueError("Coordinator-approved cubin hash changed: " + member.name)
                record = dict(
                    omitted=member.name,
                    sha256=actual,
                    bytes=len(data),
                    rebuild_command=command,
                    requirements="Historical pinned DPS/CUDA inputs, model headers and receipts named by that script; no GPU execution required for compilation. Rebuild not qualified by export.",
                    provenance="Retained queue-poll build.json/raw-sha256.json; original/leader source SHA256 are recorded there. Missing historical inputs are not reconstructed.",
                )
                path.with_name(path.name + ".REBUILD.json").write_text(
                    json.dumps(record, indent=2) + "\n"
                )
                path.with_name(path.name + ".sha256").write_text(actual + "  " + path.name + "\n")
                removed.append(record)
            else:
                path.write_bytes(data)
                path.chmod(member.mode & 0o777)
    if set(item["omitted"] for item in removed) != set(OMIT):
        raise ValueError(
            "Tag does not contain both coordinator-named cubins; select the intended release tag"
        )
    manifest = dict(
        tag=tag,
        commit=commit,
        history_included=False,
        omitted=removed,
        publication_authorized=False,
    )
    (destination / "EXPORT-MANIFEST.json").write_text(json.dumps(manifest, indent=2) + "\n")
    result = dict(
        **manifest,
        **scan_tree(destination),
        report_policy="Paths, counts and line numbers only; never copies secret values. Findings do not authorize deletion/redaction of quotes, protected documents or internal records.",
    )
    report.parent.mkdir(parents=True, exist_ok=True)
    report.write_text(json.dumps(result, indent=2) + "\n")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tag", help="Exact existing local tag; branches/HEAD are not accepted")
    parser.add_argument("output", type=Path)
    parser.add_argument("--report", type=Path)
    parser.add_argument("--repo", type=Path, default=ROOT)
    args = parser.parse_args()
    output = args.output.resolve()
    report = (args.report or output.with_name(output.name + ".report.json")).resolve()
    try:
        result = export(args.repo.resolve(), args.tag, output, report)
    except (ValueError, OSError, subprocess.CalledProcessError) as error:
        parser.exit(1, str(error) + "\n")
    print(
        json.dumps(
            dict(
                output=str(output),
                report=str(report),
                commit=result["commit"],
                files_scanned=result["files_scanned"],
                findings=len(result["findings"]),
            )
        )
    )
    return 2 if result["review_required"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
