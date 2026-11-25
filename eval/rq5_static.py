#!/usr/bin/env python3
"""RQ5 static receipts: kernel text by subsystem, and lines of code per model.

docs/osdi/experiments.md RQ5: "kernel text by subsystem (plan.md Q6)" and
"Generality: dense, hybrid and MoE models through one graph composer; lines per
model."  This script reads only built files and the checkout; it builds nothing.

  python3 eval/rq5_static.py text  --vmlinux V --out DIR [--input LABEL=PATH ...]
  python3 eval/rq5_static.py lines --repo R --out DIR
  python3 eval/rq5_static.py linux --out DIR --elf LABEL=PATH ...

Each subcommand writes its raw outputs and one JSON file into DIR.
"""

import argparse
import ast
import io
import json
import os
import re
import subprocess
import sys
import tokenize

WORKSPACE_CRATES = {
    "modelos_core": "os",
    "modelos_models": "models",
    "modelos_role_runtime": "kernel/role",
    "modelos_production_text": "os/server/text",
    "modelos_policy_abi": "os/policy-abi",
    "modelos_policy_sample": "os/policy-sample",
}
# The Rust standard library and the crates it vendors for backtraces.  `object`
# is left out: the OS crate also depends on it (gpu::cubin).
RUST_RUNTIME = {"core", "alloc", "std", "compiler_builtins", "panic_abort",
                "panic_unwind", "std_detect", "rustc_demangle", "unwind",
                "addr2line", "gimli", "miniz_oxide", "adler2"}
PATH_RE = re.compile(r"(?<![A-Za-z0-9_])([A-Za-z_][A-Za-z0-9_]*)((?:::[A-Za-z_][A-Za-z0-9_]*)+)")
DISAMBIG_RE = re.compile(r"\[[0-9a-f]{1,16}\]")


def run(cmd, data=None):
    return subprocess.run(cmd, input=data, capture_output=True, check=True,
                          text=True).stdout


def text_section(path, readelf):
    for line in run([readelf, "-SW", path]).splitlines():
        cols = line.replace("[ ", "[").split()
        if len(cols) >= 6 and cols[1] == ".text":
            return int(cols[3], 16), int(cols[5], 16)
    raise SystemExit(f"{path}: no .text section")


def parse_nm(out):
    rows = []
    for line in out.splitlines():
        cols = line.split()
        if len(cols) == 4:
            rows.append((int(cols[0], 16), int(cols[1], 16), cols[2], cols[3]))
        elif len(cols) == 3:
            rows.append((int(cols[0], 16), 0, cols[1], cols[2]))
    return rows


def demangle_all(names, tool):
    out = run([tool], "\n".join(names) + "\n").splitlines()
    if len(out) != len(names):
        raise SystemExit(f"{tool}: {len(out)} lines for {len(names)} names")
    return out


def owner(name, demangled):
    """(group, detail) for one symbol.

    Rust: the first path in the demangled name that belongs to a workspace crate
    (so core and alloc generics instantiated for a workspace type count for that
    type's module); else the first path's crate.  C++: the leading namespaces.
    Plain C or assembly names: group "c-asm", refined by the --input objects.
    """
    s = DISAMBIG_RE.sub("", demangled)
    rust = name.startswith("_R") or (name.startswith("_ZN") and re.search(r"17h[0-9a-f]{16}E", name))
    if rust:
        paths = [(m.group(1), m.group(2).split("::")[1:]) for m in PATH_RE.finditer(s)]
        for crate, rest in paths:
            if crate in WORKSPACE_CRATES:
                mods = []
                for p in rest:
                    if not p[0].islower():
                        break
                    mods.append(p)
                top = WORKSPACE_CRATES[crate]
                if crate in ("modelos_core", "modelos_models") and mods:
                    return f"{top}::{mods[0]}", f"{top}::" + "::".join(mods[:2])
                return top, top + ("::" + mods[0] if mods else "")
        for crate, _ in paths:
            if crate in RUST_RUNTIME:
                return "rust-core-alloc-std", crate
            return "third-party-crates", crate
        if s.startswith("<"):
            return "rust-core-alloc-std", "impls on primitive types"
        return "rust-other", s.split("::")[0]
    if name.startswith("_Z") and demangled != name:
        head = demangled.split("(")[0]
        while True:
            stripped = re.sub(r"<[^<>]*>", "", head)
            if stripped == head:
                break
            head = stripped
        head = head.split()[-1] if head.split() else head
        parts = [p for p in head.split("::") if p]
        return "cpu-kernels-c++", "::".join(parts[:3]) if len(parts) > 1 else "global namespace"
    return "c-asm", "unattributed"


def path_group(path):
    """Group of a DWARF source path, for symbols whose names carry no crate."""
    m = re.search(r"/workspaces/repository/(os|models/src|kernel/role)/([^/:]+)", path)
    if m:
        if "/os/server/text/" in path:
            return "os/server/text", "os/server/text"
        mod = m.group(2).split(".")[0]
        if m.group(1) == "os":
            return f"os::{mod}", f"os::{mod}"
        if m.group(1) == "models/src":
            return f"models::{mod}", f"models::{mod}"
        return "kernel/role", "kernel/role"
    m = re.search(r"/rustlib/src/rust/library/([^/]+)/", path)
    if m:
        return "rust-core-alloc-std", m.group(1).replace("-", "_")
    m = re.search(r"/registry/src/[^/]+/([A-Za-z0-9_-]+?)-\d+\.", path)
    if m:
        return "third-party-crates", m.group(1).replace("-", "_")
    return None


def cmd_text(args):
    os.makedirs(args.out, exist_ok=True)
    start, size = text_section(args.vmlinux, args.readelf)
    raw = run([args.nm, "-S", "--defined-only", args.vmlinux])
    with open(os.path.join(args.out, "nm-vmlinux.txt"), "w", newline="\n") as f:
        f.write(raw)
    sizes = run([args.size, "-A", args.vmlinux])
    with open(os.path.join(args.out, "size-vmlinux.txt"), "w", newline="\n") as f:
        f.write(sizes)
    rows = [r for r in parse_nm(raw) if start <= r[0] < start + size and r[2] in "TtWw"]
    # One symbol per address (aliases share code), the longest; clip overlaps.
    by_addr = {}
    for addr, sz, typ, name in rows:
        if addr not in by_addr or sz > by_addr[addr][1]:
            by_addr[addr] = (addr, sz, typ, name)
    uniq = sorted(by_addr.values())
    clipped = []
    for i, (addr, sz, typ, name) in enumerate(uniq):
        nxt = uniq[i + 1][0] if i + 1 < len(uniq) else start + size
        clipped.append((addr, min(sz, nxt - addr), typ, name))
    dem = demangle_all([r[3] for r in clipped], args.demangle)
    inputs = {}
    for spec in args.input:
        label, path = spec.split("=", 1)
        for _, _, typ, name in parse_nm(run([args.nm, "--defined-only", path])):
            if typ in "TtWw":
                inputs.setdefault(name, label)
    owners = [owner(r[3], d) for r, d in zip(clipped, dem)]
    unnamed = [i for i, o in enumerate(owners) if o[0] == "c-asm"]
    lines = run([args.addr2line, "-e", args.vmlinux],
                "".join(f"{clipped[i][0]:x}\n" for i in unnamed)).splitlines()
    if len(lines) != len(unnamed):
        raise SystemExit(f"{args.addr2line}: {len(lines)} lines for {len(unnamed)} addresses")
    for i, src in zip(unnamed, lines):
        pg = path_group(src)
        label = inputs.get(clipped[i][3])
        if pg:
            owners[i] = pg
        elif label:
            owners[i] = tuple(label.split(":", 1)) if ":" in label else ("c-asm", label)
    groups, details = {}, {}
    table = []
    for (addr, sz, typ, name), d, (g, det) in zip(clipped, dem, owners):
        groups[g] = groups.get(g, 0) + sz
        details[(g, det)] = details.get((g, det), 0) + sz
        table.append(f"{addr:016x}\t{sz}\t{typ}\t{g}\t{det}\t{d}")
    with open(os.path.join(args.out, "text-by-symbol.tsv"), "w", newline="\n") as f:
        f.write("addr\tbytes\ttype\tgroup\tdetail\tdemangled\n" + "\n".join(table) + "\n")
    attributed = sum(groups.values())
    result = {
        "vmlinux": os.path.abspath(args.vmlinux),
        "text_section_bytes": size,
        "symbols_in_text": len(rows),
        "distinct_addresses": len(uniq),
        "attributed_bytes": attributed,
        "unattributed_bytes": size - attributed,
        "unattributed_note": "alignment padding and code without a sized symbol",
        "by_group": dict(sorted(groups.items(), key=lambda kv: -kv[1])),
        "by_detail": [{"group": g, "detail": d, "bytes": b}
                      for (g, d), b in sorted(details.items(), key=lambda kv: -kv[1])],
        "method": "nm -S of the ELF; symbols inside .text; one per address (longest), "
                  "sizes clipped at the next symbol; Rust names grouped by the first "
                  "workspace-crate path in the demangled name, else by crate; C++ names "
                  "by namespace; unmangled names by their DWARF source path (addr2line), "
                  "else by the input object that defines them (--input)",
    }
    with open(os.path.join(args.out, "text-by-subsystem.json"), "w", newline="\n") as f:
        json.dump(result, f, indent=1)
        f.write("\n")
    for g, b in result["by_group"].items():
        print(f"{b:>10} {100.0 * b / size:5.1f}% {g}")
    print(f"{size:>10} .text, {size - attributed} unattributed")


# ---------------------------------------------------------------- lines of code

def rust_code_lines(src):
    """Per-line flags: True where code remains after removing comments.

    Also returns the set of line numbers inside items marked #[cfg(test)].
    """
    n = len(src)
    code = [False] * (src.count("\n") + 2)
    line = 1
    i = 0
    depth = 0
    pending_test = False
    test_depth = None
    test_lines = set()
    attr_buf = ""
    while i < n:
        c = src[i]
        if c == "\n":
            line += 1
            i += 1
            continue
        if src.startswith("//", i):
            j = src.find("\n", i)
            i = n if j < 0 else j
            continue
        if src.startswith("/*", i):
            nest, i = 1, i + 2
            while i < n and nest:
                if src.startswith("/*", i):
                    nest, i = nest + 1, i + 2
                elif src.startswith("*/", i):
                    nest, i = nest - 1, i + 2
                else:
                    if src[i] == "\n":
                        line += 1
                    i += 1
            continue
        if test_depth is not None:
            test_lines.add(line)
        if c.isspace():
            i += 1
            continue
        code[line] = True
        m = re.match(r'(b|c)?r(#*)"', src[i:i + 40]) if c in "brc" else None
        if m and (i == 0 or not (src[i - 1].isalnum() or src[i - 1] == "_")):
            end = '"' + m.group(2)
            j = src.find(end, i + m.end())
            j = n if j < 0 else j + len(end)
            seg = src[i:j]
            for k in range(1, seg.count("\n") + 1):
                code[line + k] = True
                if test_depth is not None:
                    test_lines.add(line + k)
            line += seg.count("\n")
            i = j
            continue
        if c == '"' or (c in "bc" and i + 1 < n and src[i + 1] == '"'):
            j = i + (2 if c != '"' else 1)
            while j < n and src[j] != '"':
                if src[j] == "\\":
                    j += 1
                elif src[j] == "\n":
                    line += 1
                    code[line] = True
                    if test_depth is not None:
                        test_lines.add(line)
                j += 1
            i = j + 1
            continue
        if c == "'":
            m = re.match(r"'(\\[^']{1,10}|[^\\'])'", src[i:i + 14])
            if m:
                i += m.end()
                continue
            i += 1
            continue
        if src.startswith("#[cfg(test)]", i) or src.startswith("#[cfg(all(test", i):
            pending_test = True
            test_lines.add(line)
            i += src[i:].find("]") + 1
            continue
        if c == "{":
            depth += 1
            if pending_test and test_depth is None:
                test_depth = depth
                test_lines.add(line)
            pending_test = False
        elif c == "}":
            if test_depth is not None and depth == test_depth:
                test_lines.add(line)
                test_depth = None
            depth -= 1
        elif c == ";" and pending_test and test_depth is None:
            test_lines.add(line)
            pending_test = False
        i += 1
    return code, test_lines


def count_rust(src):
    code, test_lines = rust_code_lines(src)
    total = sum(1 for k, v in enumerate(code) if v)
    tests = sum(1 for k, v in enumerate(code) if v and k in test_lines)
    return total - tests, tests


def count_python(src):
    lines = set()
    try:
        for tok in tokenize.generate_tokens(io.StringIO(src).readline):
            if tok.type in (tokenize.COMMENT, tokenize.NL, tokenize.NEWLINE,
                            tokenize.INDENT, tokenize.DEDENT, tokenize.ENDMARKER):
                continue
            lines.update(range(tok.start[0], tok.end[0] + 1))
        tree = ast.parse(src)
    except (SyntaxError, tokenize.TokenError):
        return sum(1 for l in src.splitlines() if l.strip() and not l.strip().startswith("#")), 0
    for node in ast.walk(tree):
        if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
            body = node.body
            if body and isinstance(body[0], ast.Expr) and isinstance(getattr(body[0], "value", None), ast.Constant) \
                    and isinstance(body[0].value.value, str):
                lines.difference_update(range(body[0].lineno, body[0].end_lineno + 1))
    return len(lines), 0


def is_test_file(rel):
    base = os.path.basename(rel)
    parts = rel.split("/")
    return (base.endswith("_tests.rs") or base == "tests.rs" or base.startswith("test_")
            or base.endswith("_test.py") or "tests" in parts[:-1] or base.endswith("_tests"))


def tracked(repo, rev, prefixes):
    out = run(["git", "-C", repo, "ls-tree", "-r", "--name-only", rev, "--"] + prefixes)
    return [p for p in out.splitlines() if p.endswith((".rs", ".py", ".toml"))]


def blob(repo, rev, rel):
    """File content at the commit, so uncommitted edits in the checkout never count."""
    return subprocess.run(["git", "-C", repo, "show", f"{rev}:{rel}"], capture_output=True,
                          check=True).stdout.decode("utf-8", errors="replace")


# Which checkout paths each count covers.  Qwen3-0.6B and 8B share one module and
# differ only in their catalog entries.
FAMILIES = {
    "dense Qwen3 (0.6B and 8B)": {
        "rust": ["models/src/qwen3"], "python": ["models/qwen3"], "catalog": []},
    "Qwen3-0.6B catalog": {"rust": [], "python": [], "catalog": ["models/catalog/qwen3-0.6b.toml"]},
    "Qwen3-8B catalog": {"rust": [], "python": [], "catalog": ["models/catalog/qwen3-8b.toml"]},
    "hybrid Qwen3.8-27B": {
        "rust": ["models/src/qwen3_5"], "python": ["models/qwen3_5"],
        "catalog": ["models/catalog/qwen3.8-27b-nvfp4.toml"]},
    "MoE Flash": {
        "rust": ["models/src/flash"], "python": ["models/flash"],
        "catalog": ["models/catalog/flash.toml"]},
    "shared models crate root": {
        "rust": ["models/src/lib.rs", "models/src/activation.rs", "models/src/verify.rs"],
        "python": [], "catalog": []},
}


def cmd_lines(args):
    os.makedirs(args.out, exist_ok=True)
    repo = args.repo
    head = run(["git", "-C", repo, "rev-parse", args.rev]).strip()
    rows = []
    summary = {}

    def account(label, rel, kind, prefix):
        src = blob(repo, head, rel)
        if kind == "catalog":
            prod = sum(1 for l in src.splitlines() if l.strip() and not l.strip().startswith("#"))
            tests = 0
        elif rel.endswith(".rs"):
            prod, tests = count_rust(src)
        else:
            prod, tests = count_python(src)
        if is_test_file(rel):
            prod, tests = 0, prod + tests
        rows.append(f"{label}\t{kind}\t{rel}\t{prod}\t{tests}")
        s = summary.setdefault(label, {})
        s[kind] = s.get(kind, 0) + prod
        s[kind + "_tests"] = s.get(kind + "_tests", 0) + tests
        s.setdefault("paths", set()).add(prefix)

    for label, spec in FAMILIES.items():
        for kind in ("rust", "python", "catalog"):
            if not spec[kind]:
                continue
            ext = {"rust": ".rs", "python": ".py", "catalog": ".toml"}[kind]
            for prefix in spec[kind]:
                for rel in tracked(repo, head, [prefix]):
                    if rel.endswith(ext):
                        account(label, rel, kind, prefix)
    # The OS crate by top-level module: the graph composer and runtime every model
    # goes through live here.
    for rel in tracked(repo, head, ["os"]):
        if not rel.endswith(".rs"):
            continue
        parts = rel.split("/")
        mod = parts[1] if len(parts) > 2 else parts[1].rsplit(".", 1)[0]
        account(f"os::{mod}", rel, "rust", "/".join(parts[:2]))
    for rel in tracked(repo, head, ["kernel/role"]):
        if rel.endswith(".rs"):
            account("kernel/role", rel, "rust", "kernel/role")
    with open(os.path.join(args.out, "lines-by-file.tsv"), "w", newline="\n") as f:
        f.write("label\tkind\tpath\tcode_lines\ttest_lines\n" + "\n".join(rows) + "\n")
    for s in summary.values():
        s["paths"] = sorted(s["paths"])
    result = {
        "repo": os.path.abspath(repo),
        "commit": head,
        "rule": "non-blank lines with code after removing comments (Rust // and /* */, "
                "Python # and docstrings); test files (*_tests.rs, tests/, test_*.py) and "
                "#[cfg(test)] items count as test lines; files as committed at the commit",
        "by_label": summary,
    }
    with open(os.path.join(args.out, "lines-per-model.json"), "w", newline="\n") as f:
        json.dump(result, f, indent=1)
        f.write("\n")
    for label, s in summary.items():
        print(label, {k: v for k, v in s.items() if k != "paths"})


def cmd_linux(args):
    os.makedirs(args.out, exist_ok=True)
    result = {}
    for spec in args.elf:
        label, path = spec.split("=", 1)
        out = run([args.size, "-A", path])
        safe = re.sub(r"[^A-Za-z0-9_.-]", "_", label)
        with open(os.path.join(args.out, f"size-{safe}.txt"), "w", newline="\n") as f:
            f.write(out)
        secs = {}
        for line in out.splitlines()[2:]:
            cols = line.split()
            if len(cols) >= 2 and cols[1].isdigit():
                secs[cols[0]] = int(cols[1])
        text = sum(v for k, v in secs.items() if k == ".text" or k.startswith(".text.")
                   or k in (".init.text", ".noinstr.text", ".entry.text", ".altinstr_replacement"))
        result[label] = {"path": path, "file_bytes": os.path.getsize(path),
                         "text_bytes": secs.get(".text", 0), "text_like_bytes": text}
    with open(os.path.join(args.out, "linux-text.json"), "w", newline="\n") as f:
        json.dump(result, f, indent=1)
        f.write("\n")
    for k, v in result.items():
        print(k, v)


def parse_host_receipt(path):
    """Kernel text bounds and NVIDIA module sections from a host receipt.

    The receipt holds /proc/kallsyms lines for _stext/_etext/_sinittext/_einittext
    and `size -A` of each decompressed module, each after a "== PATH" header.
    """
    syms, mods, cur = {}, {}, None
    with open(path, encoding="utf-8") as f:
        for line in f:
            cols = line.split()
            if len(cols) == 3 and cols[2] in ("_stext", "_etext", "_sinittext", "_einittext"):
                syms[cols[2]] = int(cols[0], 16)
            elif line.startswith("== "):
                cur = os.path.basename(cols[1]).split(".ko")[0]
                mods[cur] = {}
            elif cur and len(cols) >= 2 and cols[0].startswith(".") and cols[1].isdigit():
                mods[cur][cols[0]] = int(cols[1])
    out = {"kernel_text_bytes": syms["_etext"] - syms["_stext"],
           "kernel_init_text_bytes": syms["_einittext"] - syms["_sinittext"],
           "modules": {m: {"text": s.get(".text", 0), "init_exit_text": s.get(".init.text", 0) + s.get(".exit.text", 0),
                           "rodata": s.get(".rodata", 0), "data": s.get(".data", 0)} for m, s in mods.items()}}
    out["modules_text_bytes"] = sum(v["text"] for v in out["modules"].values())
    return out


def cmd_combine(args):
    with open(os.path.join(args.out, "text-by-subsystem.json")) as f:
        text = json.load(f)
    with open(os.path.join(args.out, "lines-per-model.json")) as f:
        lines = json.load(f)
    host = parse_host_receipt(args.host_receipt) if args.host_receipt else None
    stock = None
    if args.stock_kernel_size:
        secs = {}
        with open(args.stock_kernel_size, encoding="utf-8") as f:
            for line in f:
                cols = line.split()
                if len(cols) >= 2 and cols[0].startswith(".") and cols[1].isdigit():
                    secs[cols[0]] = int(cols[1])
        with open(os.path.join(args.out, "linux-text.json")) as f:
            mods = json.load(f)
        stock = {"kernel_receipt": os.path.basename(args.stock_kernel_size),
                 "kernel_text_bytes": secs[".text"],
                 "kernel_init_exit_text_bytes": secs.get(".init.text", 0) + secs.get(".exit.text", 0),
                 "modules_text_bytes": {k: v["text_bytes"] for k, v in mods.items()}}
        stock["modules_text_total"] = sum(stock["modules_text_bytes"].values())
        stock["kernel_plus_modules_text"] = stock["kernel_text_bytes"] + stock["modules_text_total"]
    groups = text["by_group"]
    result = {
        "question": "RQ5 static parts: kernel text by subsystem; lines per model",
        "modelos_kernel": {"elf": text["vmlinux"], "text_bytes": text["text_section_bytes"],
                           "by_group": groups,
                           "unattributed_bytes": text["unattributed_bytes"]},
        "linux_vendor_stock_guest": stock,
        "linux_vendor_g485_host": host,
        "lines": {k: {kk: vv for kk, vv in v.items() if kk != "paths"}
                  for k, v in lines["by_label"].items()},
        "lines_commit": lines["commit"],
        "provenance": dict(kv.split("=", 1) for kv in args.provenance),
    }
    with open(os.path.join(args.out, "result.json"), "w", newline="\n") as f:
        json.dump(result, f, indent=1)
        f.write("\n")
    with open(os.path.join(args.out, "provenance.json"), "w", newline="\n") as f:
        json.dump(result["provenance"], f, indent=1)
        f.write("\n")
    print(json.dumps({k: result[k] for k in ("linux_vendor_stock_guest", "linux_vendor_g485_host")}, indent=1))


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = p.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("text")
    t.add_argument("--vmlinux", required=True)
    t.add_argument("--out", required=True)
    t.add_argument("--input", action="append", default=[],
                   help="GROUP:DETAIL=object (or LABEL=object) for unmangled symbols without DWARF")
    t.add_argument("--addr2line", default="addr2line")
    t.add_argument("--nm", default="nm")
    t.add_argument("--readelf", default="readelf")
    t.add_argument("--size", default="size")
    t.add_argument("--demangle", default="c++filt")
    l = sub.add_parser("lines")
    l.add_argument("--repo", required=True)
    l.add_argument("--out", required=True)
    l.add_argument("--rev", default="HEAD", help="commit whose files are counted")
    x = sub.add_parser("linux")
    x.add_argument("--out", required=True)
    x.add_argument("--elf", action="append", default=[], help="LABEL=ELF file")
    x.add_argument("--size", default="size")
    c = sub.add_parser("combine")
    c.add_argument("--out", required=True)
    c.add_argument("--host-receipt", help="host kallsyms and module sizes receipt")
    c.add_argument("--stock-kernel-size", help="size -A receipt of the stock guest's vmlinux")
    c.add_argument("--provenance", action="append", default=[], help="KEY=VALUE")
    a = p.parse_args(argv)
    {"text": cmd_text, "lines": cmd_lines, "linux": cmd_linux, "combine": cmd_combine}[a.cmd](a)


if __name__ == "__main__":
    main()
