"""Report engineering candidates. Findings never decide build or run admission."""
import argparse
import ast
from collections import defaultdict
import filecmp
import json
from pathlib import Path
import re
import subprocess

ROOT = Path(__file__).resolve().parents[1]
CODE = {".py", ".sh", ".rs", ".c", ".h", ".cpp", ".cc", ".cu", ".cuh"}
CATEGORIES = (
    "ad_hoc_checks", "model_facts", "absolute_paths", "copies", "dead_code_and_fallbacks",
    "silent_failure", "one_off_code_among_runtime", "generated_output_in_source",
    "test_behaviour_in_runtime", "names_from_history",
)
# These are lexical candidates, including legitimate safety checks. Classification
# belongs to a person reading the code, never to this report.
PATTERNS = {
    "ad_hoc_checks": re.compile(r"\b(?:raise|assert|panic!|BUG_ON|BUG|assert!)\b|return\s+-(?:EINVAL|E2BIG|ENOSPC|ERANGE)\b"),
    "model_facts": re.compile(r"\b(?:Qwen\w*|Flash\w*|151936)\b|(?:model\.layers\.|lm_head\.weight|q_proj|v_proj|gate_up_proj)"),
    "absolute_paths": re.compile(r"/workspaces/[^\s\"'<>;)]*"),
    "dead_code_and_fallbacks": re.compile(r"\b(?:fallback|retired|deprecated)\b|TODO.*(?:remove|delete)", re.I),
    "test_behaviour_in_runtime": re.compile(r"\b(?:fixture|probe|mock|test_mode)\w*\b", re.I),
    "names_from_history": re.compile(r"\b(?:m[0-9]+|trim|strata)[_\w-]*\b|(?:^|[-_])r[0-9]+(?:[-_.]|$)", re.I),
}


def inventory():
    names = subprocess.check_output(["git", "ls-files", "-z"], cwd=ROOT).decode().split("\0")
    return [n for n in names if n and not n.startswith(("docs/", "results/", "experiments/", ".github/"))]


def report():
    findings = {name: [] for name in CATEGORIES}
    errors = []
    groups = defaultdict(list)
    files = inventory()
    for name in files:
        path = ROOT / name
        if path.is_symlink() or not path.is_file():
            continue
        runtime = name.startswith(("serve/core/", "serve/engine/", "serve/platform/", "serve/gpu-native/src/", "os/"))
        generated = path.suffix in {".raw", ".bin", ".o", ".so", ".cubin", ".log", ".jsonl"} or "/results/" in name
        if generated:
            findings["generated_output_in_source"].append(dict(path=name, line=None))
        code = path.suffix in CODE or path.name in {"modelos", "Makefile", "Makefile.kernel"}
        if not code:
            continue
        groups[path.stat().st_size].append(name)
        try:
            with path.open(errors="replace") as stream:
                for number, line in enumerate(stream, 1):
                    for category, pattern in PATTERNS.items():
                        if category == "test_behaviour_in_runtime" and not runtime:
                            continue
                        if pattern.search(line):
                            findings[category].append(dict(path=name, line=number))
                    if "generated" in line.lower() and number <= 5:
                        findings["generated_output_in_source"].append(dict(path=name, line=number))
            if runtime and path.suffix in {".py", ".sh"}:
                findings["one_off_code_among_runtime"].append(dict(path=name, line=None))
            if path.suffix == ".py":
                tree = ast.parse(path.read_text())
                for node in ast.walk(tree):
                    if isinstance(node, ast.ExceptHandler) and all(isinstance(n, ast.Pass) for n in node.body):
                        findings["silent_failure"].append(dict(path=name, line=node.lineno))
        except (OSError, SyntaxError, UnicodeError) as error:
            errors.append(dict(path=name, error=str(error)))
    # Byte comparison reports only exact duplicate code files, without digests.
    for candidates in groups.values():
        remaining = list(candidates)
        while remaining:
            first = remaining.pop(0)
            for other in remaining[:]:
                try:
                    if filecmp.cmp(ROOT / first, ROOT / other, shallow=False):
                        findings["copies"].append(dict(path=other, same_as=first, line=None))
                        remaining.remove(other)
                except OSError as error:
                    errors.append(dict(path=other, error=str(error)))
    return dict(boundary="Tracked live source only; lexical candidates, not proven violations. Copies means byte-identical code; dynamic reachability and semantic duplication are not inferred. No thresholds or admission decisions.",
        files=len(files), counts={name: len(rows) for name, rows in findings.items()}, findings=findings, errors=errors)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--json", action="store_true", help="Print the report as JSON")
    parser.add_argument("--details", action="store_true", help="Include candidate paths and lines")
    args = parser.parse_args()
    try:
        result = report()
    except (OSError, subprocess.CalledProcessError) as error:
        result = dict(counts={name: None for name in CATEGORIES}, errors=[dict(error=str(error))],
                      boundary="Inventory could not complete; no build or job is blocked.")
    if not args.details:
        result.pop("findings", None)
    if args.json:
        print(json.dumps(result, indent=2))
    else:
        print(result["boundary"])
        for name, count in result["counts"].items():
            print(f"{name}: {count}")
        for error in result["errors"]:
            print("audit error:", json.dumps(error))
        if args.details:
            for category, rows in result.get("findings", {}).items():
                for row in rows:
                    print(category, json.dumps(row))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
