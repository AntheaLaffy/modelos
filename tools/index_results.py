#!/usr/bin/env python3
"""Index reported Markdown numbers, retaining missing provenance as null."""

import json
import os
from pathlib import Path
import re
import subprocess

ROOT = Path(__file__).resolve().parents[1]
NUMBER = re.compile(r"(?<![\w])\d[\d,]*(?:\.\d+)?(?:%|x|×)?(?![\w])")


def main():
    baseline = "ef8171b"
    paths = subprocess.check_output(
        ["git", "ls-tree", "-r", "--name-only", baseline], cwd=ROOT, text=True
    ).splitlines()
    reports = {}
    rows = []
    excluded = []
    for path in paths:
        if not path.endswith(".md"):
            continue
        if path in {
            "AGENTS.md",
            "CONTRIBUTING.md",
            # the operator's instruction log (private) stays excluded from historical imports.
            "docs/design.md",
            "docs/osdi/plan.md",
        } or path.endswith("-instruction.md") or path.startswith(("docs/research/", "docs/references/", "docs/proposals/")):
            excluded.append(
                dict(
                    path=path,
                    reason="governing instructions, design, literature or proposal; not measured project results",
                )
            )
            continue
        # Read original committed bytes: link repairs and current prose must not
        # silently change the historical numeric snapshot.
        source = subprocess.check_output(["git", "show", f"{baseline}:{path}"], cwd=ROOT).decode(
            errors="replace"
        )
        rid = path
        source_commit = subprocess.check_output(
            ["git", "log", "-1", "--format=%H", baseline, "--", path], cwd=ROOT, text=True
        ).strip()
        evidence = []
        for link in re.findall(r"\[[^\]\n]*\]\(([^\s)]+)\)", source):
            if "://" in link or link.startswith("#"):
                continue
            target = os.path.normpath(os.path.join(os.path.dirname(path), link.split("#")[0]))
            if target.endswith((".json", ".csv", ".tsv", ".log")) and (ROOT / target).is_file():
                evidence.append(str((ROOT / target).resolve().relative_to(ROOT)))
        reports[rid] = dict(
            source_path=path,
            source_snapshot=baseline,
            content_commit=source_commit,
            boundary="See the named table/section and original owner report; boundaries differ within reports.",
            date=None,
            commit=None,
            command=None,
            configuration=None,
            raw_data=sorted(set(evidence)) or None,
            provenance_status="not transcribed; source report/adjacent manifests must supply each measurement's provenance",
            status="superseded",
            superseded_by="docs/osdi/plan.md version 2; final reruns pending",
            setup="measured under the old setup; no plan-v2 qualification",
        )
        section = "preamble"
        fenced = False
        for line_number, line in enumerate(source.splitlines(), 1):
            if line.startswith("```"):
                fenced = not fenced
            if line.startswith("#"):
                section = line.lstrip("# ").strip()
            numbers = NUMBER.findall(line)
            if not numbers or fenced or line.startswith("#"):
                continue
            # Index numeric rows/prose by source line, not raw token arrays or source
            # snapshots. Literature and target/design prose are excluded above.
            rows.append(
                dict(
                    id=f"{rid}:{line_number}",
                    report=rid,
                    table=section,
                    source_line=line_number,
                    numbers=numbers,
                    kind="table_row" if line.startswith("|") else "prose",
                )
            )
    out = ROOT / "results"
    out.mkdir(exist_ok=True)
    (out / "reports.json").write_text(
        json.dumps(
            dict(
                source_snapshot=baseline,
                field_rule="null means missing/untranscribed, never inferred from a document commit",
                reports=reports,
                exclusions=excluded,
            ),
            indent=2,
        )
        + "\n"
    )
    (out / "historical.jsonl").write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows)
    )
    (out / "index.jsonl").touch(exist_ok=True)
    print(
        f"Indexed {len(rows)} numeric report rows from {len(reports)} reports; provenance gaps remain explicit"
    )


if __name__ == "__main__":
    main()
