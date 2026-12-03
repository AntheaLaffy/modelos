"""Reuse canonical build outputs by source identity and input file metadata."""
import json
import os
from pathlib import Path
import subprocess

from eval.result import source_identity


def metadata(path):
    path = Path(path)
    try:
        info = path.stat()
    except FileNotFoundError:
        return dict(path=str(path), missing=True)
    return dict(path=str(path), bytes=info.st_size, modified_ns=info.st_mtime_ns,
                link=os.readlink(path) if path.is_symlink() else None)


def state(repo, inputs, catalog=None, linux_source=None):
    """Stat source and declared input trees; never read model payloads.

    Results are outputs, so appending a receipt cannot invalidate the build.
    Input JSON may name payloads outside its bundle, so follow its file
    references too. Only explicitly configured directories are walked;
    producer provenance directories are not additional build inputs.
    """
    repo, inputs = Path(repo).resolve(), Path(inputs).resolve()
    names = subprocess.check_output(
        ["git", "ls-files", "--cached", "--others", "--exclude-standard", "-z", "--", ".", ":(exclude)results"], cwd=repo
    ).decode().split("\0")
    source = [metadata(repo/name) for name in sorted(set(names)) if name]
    files, walked, parsed, directory_ids = {}, set(), set(), set()

    def add(path, directory=False, manifest=False):
        path = Path(path).absolute()
        key = str(path)
        files[key] = metadata(path)
        if path.is_dir():
            if directory and key not in walked:
                walked.add(key)
                for root, dirs, members in os.walk(path, followlinks=True):
                    info = Path(root).stat()
                    identity = info.st_dev, info.st_ino
                    if identity in directory_ids:
                        dirs[:] = []
                        continue
                    directory_ids.add(identity)
                    dirs[:] = sorted(d for d in dirs if d not in (".git", "__pycache__"))
                    files[str(Path(root))] = metadata(root)
                    for name in sorted(members):add(Path(root)/name)
            return
        # Payloads can themselves be JSON (for example a tokenizer). Only
        # explicit manifests describe dependencies; payload bytes are stat-only.
        if manifest and key not in parsed and path.is_file():
            parsed.add(key)
            references(json.loads(path.read_text()), path.parent)

    def references(value, base, directories=False, field=None):
        if isinstance(value, dict):
            for key, child in value.items():references(child, base, directories, key)
        elif isinstance(value, list):
            for child in value:references(child, base, directories, field)
        elif isinstance(value, str) and value:
            path = Path(value)
            if not path.is_absolute():path = base/path
            if Path(value).is_absolute() or path.exists():
                add(path, directories, manifest=field == "manifest")

    files[str(inputs)] = metadata(inputs)
    references(json.loads(inputs.read_text()), inputs.parent, True)
    # Catalog is TOML registration/demand data, not a JSON payload manifest.
    # Its own metadata changes the build identity; it names no loaded payloads.
    if catalog:add(Path(catalog).resolve())
    linux = dict(path=str(Path(linux_source).resolve()), identity=None, changed=[]) if linux_source else None
    if linux_source and (Path(linux_source)/".git").exists():
        root = Path(linux_source)
        dirty = subprocess.check_output(["git", "ls-files", "--modified", "--others", "--exclude-standard", "-z"], cwd=root).decode().split("\0")
        linux = dict(path=str(root.resolve()), identity=source_identity(root),
                     changed=[metadata(root/name) for name in sorted(set(dirty)) if name])
    return dict(source=source_identity(repo), files=source, inputs=[files[k] for k in sorted(files)], linux=linux)


def reusable(receipt, current):
    return bool(receipt.get("pass_") and receipt.get("reuse_state") == current
                and receipt.get("reuse_outputs")
                and all(metadata(row["path"]) == row and not row.get("missing")
                        for row in receipt["reuse_outputs"]))


def needs_modelos(suite, config=None):
    config = config or {}
    if suite == "perf":return config.get("engine") == "modelos"
    if suite == "gpu" and set(config) in ({"strata_baseline"}, {"offload_oracle"}, {"source_control"}):return False
    if suite == "gpu" and set(config) == {"lifecycle"}:
        return config["lifecycle"].get("engine") == "modelos"
    return True
