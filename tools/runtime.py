# SPDX-License-Identifier: MIT
"""Discover runtime ABI roots and adjacent unit suites from their own inputs.

Runtime C ABI names use the mos_/m3_ namespace. Rust compiler support symbols
are implementation details, even when an archive makes them externally visible.
Cargo owns Rust module discovery; no source text is parsed by this linker.
"""
import argparse
import importlib.util
import itertools
import sys
import types
import unittest
from pathlib import Path
import subprocess
import tomllib


def exports(inputs, nm="llvm-nm"):
    names = set()
    for path in inputs:
        listing = subprocess.check_output(
            [str(nm), "--defined-only", "--extern-only", "--format=posix", str(path)],
            text=True,
        )
        for line in listing.splitlines():
            row = line.split()
            if len(row) >= 2 and row[0].startswith(("mos_", "m3_")):
                names.add(row[0])
    return names


def partial_link(inputs, output, *, provided_by=(), nm="llvm-nm", linker="ld.lld"):
    roots = sorted(exports(inputs, nm) - exports(provided_by, nm))
    if not roots:
        raise ValueError(f"No runtime ABI exports in {inputs}")
    subprocess.run(
        [str(linker), "-r", "--gc-sections",
         *[arg for name in roots for arg in ("-u", name)],
         *map(str, inputs), "-o", str(output)],
        check=True,
    )
    return roots


def source_files(repo):
    """Inventory active source files, including another lane's new files."""
    repo = Path(repo)
    names = subprocess.check_output(
        ["git", "-C", str(repo), "ls-files", "--cached", "--others",
         "--exclude-standard", "-z"], text=True,
    ).split("\0")
    roots = {"os", "models", "kernels", "serve", "kernel", "tests", "tools", "eval"}
    return [Path(name) for name in sorted(set(names))
            if name and Path(name).parts[0] in roots
            and (repo / name).is_file()]


def crate_manifest(repo, package):
    """Cargo package identity follows a directory move."""
    repo = Path(repo)
    found = []
    for path in source_files(repo):
        if path.name == "Cargo.toml":
            data = tomllib.loads((repo / path).read_text())
            if data.get("package", {}).get("name") == package:
                found.append(repo / path)
    if len(found) != 1:
        raise ValueError(f"Expected one Cargo package {package}, found {found}")
    return found[0]


def unit_inputs(repo):
    """Discover library tests and per-crate unit features beside their code."""
    repo = Path(repo)
    crates, modules = [], []
    for path in source_files(repo):
        if path.name == "Cargo.toml":
            data = tomllib.loads((repo / path).read_text())
            lib = data.get("lib", {})
            kinds = lib.get("crate-type", ["rlib"])
            if ("rlib" in kinds or "lib" in kinds) and (
                "lib" in data or (repo / path.parent / "src/lib.rs").is_file()
            ):
                options = data.get("package", {}).get("metadata", {}).get("modelos", {})
                crates.append(dict(path=str(path.parent),
                                   features=options.get("unit-features", [])))
        elif path.name.startswith("test_") and path.suffix == ".py":
            modules.append(str(path))
    return crates, modules


_suite_ids = itertools.count()

def python_suite(repo, files):
    """Load adjacent files in a source namespace, including os/ and hyphens."""
    repo = Path(repo)
    suite = unittest.TestSuite()
    namespace = "_modelos_unit_" + str(next(_suite_ids))
    for name in files:
        path = Path(name)
        parent = namespace
        parts = [(), *[path.parts[:i] for i in range(1, len(path.parts))]]
        for components in parts:
            package = ".".join((namespace, *components))
            if package not in sys.modules:
                module = types.ModuleType(package)
                module.__path__ = [str(repo.joinpath(*components))]
                sys.modules[package] = module
            parent = package
        key = parent + "." + path.stem
        spec = importlib.util.spec_from_file_location(key, repo / path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[key] = module
        spec.loader.exec_module(module)
        suite.addTests(unittest.defaultTestLoader.loadTestsFromModule(module))
    return suite


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--nm", default="llvm-nm")
    parser.add_argument("--linker", default="ld.lld")
    parser.add_argument("--provided-by", type=Path, action="append", default=[])
    parser.add_argument("--output", type=Path)
    parser.add_argument("--manifest", help="Locate a Cargo package by identity")
    parser.add_argument("--repo", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("inputs", nargs="*", type=Path)
    args = parser.parse_args()
    if args.manifest:
        print(crate_manifest(args.repo, args.manifest))
        return
    if not args.output or not args.inputs:
        parser.error("Linking requires --output and component inputs")
    roots = partial_link(args.inputs, args.output, provided_by=args.provided_by,
                         nm=args.nm, linker=args.linker)
    print(f"{args.output}: retained {len(roots)} runtime ABI exports")


if __name__ == "__main__":
    main()
