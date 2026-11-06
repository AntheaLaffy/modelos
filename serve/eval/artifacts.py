"""Freeze declared workload/boot inputs; never borrow a queued job's files."""

import json
import hashlib
import os
from pathlib import Path
import shutil
import subprocess
import uuid

from serve.eval.result import digest

COPY_LIMIT = 1 << 30


def snapshot_file(source, target, pin, *, immutable=False):
    """Reference declared immutable inputs; never silently copy a large file.

    immutable is a producer promise: no host writer may modify this inode.
    Consumers remain read-only and must recheck pins after execution too. Small
    mutable files keep independent copies, preserving their snapshot semantics.
    """
    source, target = Path(source).resolve(), Path(target)
    if type(immutable) is not bool:
        raise ValueError("immutable must be a producer boolean")
    before = source.stat()
    if not source.is_file() or digest(source) != pin:
        raise ValueError("Missing or changed snapshot input: " + str(source))
    if target.exists() or target.is_symlink():
        raise ValueError("Snapshot target already exists: " + str(target))
    try:
        if immutable:
            os.link(source, target)
        elif before.st_size >= COPY_LIMIT:
            result = subprocess.run(
                ["cp", "--reflink=always", "--", str(source), str(target)],
                capture_output=True,
            )
            if result.returncode:
                raise ValueError(
                    "Large mutable input needs reflink or a producer-declared immutable artifact: "
                    + str(source)
                )
            shutil.copymode(source, target)
        else:
            shutil.copy2(source, target)
        after = source.stat()

        def fields(value):
            return value.st_dev, value.st_ino, value.st_size, value.st_mtime_ns

        if fields(before) != fields(after) or digest(target) != pin:
            raise ValueError("Snapshot input changed while referencing: " + str(source))
    except BaseException:
        target.unlink(missing_ok=True)
        raise
    return str(target)


def snapshot_tree(source, target, *, immutable=False, existing=False):
    def member(src, dst):
        return snapshot_file(src, dst, digest(src), immutable=immutable)

    shutil.copytree(source, target, symlinks=True, copy_function=member, dirs_exist_ok=existing)


def tree_digest(root):
    import hashlib

    rows = []
    for path in sorted(Path(root).rglob("*")):
        relative = path.relative_to(root).as_posix()
        if path.is_symlink():
            value = [relative, "symlink", os.readlink(path)]
        elif path.is_file():
            value = [relative, "file", path.stat().st_mode & 0o777, digest(path)]
        elif path.is_dir():
            value = [relative, "directory", path.stat().st_mode & 0o777]
        else:
            raise ValueError("Unsupported input file: " + str(path))
        rows.append(value)
    return hashlib.sha256(json.dumps(rows, separators=(",", ":")).encode()).hexdigest()


def freeze_perf(config, storage, job, *, require_corpus=True):
    """Require pins for all consumed paths and rewrite them to owned copies.

    Writable shares must be inside this job. Immutable guest trees are copied
    as trees, including symlink metadata; the host OS remains a frozen runtime
    prerequisite. Broad /workspaces shares cannot be frozen safely.
    """
    config = dict(config)
    pins, immutable_inputs = {}, set()
    for item in config.get("artifacts", []):
        path = Path(item["path"])
        if not path.is_absolute() or ".." in path.parts:
            raise ValueError("Artifact paths must be absolute: " + str(path))
        pins[str(path)] = item["sha256"]
        if type(item.get("immutable", False)) is not bool:
            raise ValueError("immutable must be a producer boolean")
        if item.get("immutable"):
            immutable_inputs.add(str(path))
    receipts = []
    frozen = {}

    def copy(path, directory=False):
        path = Path(path)
        key = str(path)
        if not path.is_absolute() or ".." in path.parts or key not in pins:
            raise ValueError("Missing artifact pin: " + key)
        if key in frozen:
            return frozen[key]
        if directory and (
            path.is_symlink() or path in [Path("/"), Path("/workspaces"), job.parent]
        ):
            raise ValueError("Supply a compact immutable input bundle, not " + key)
        fingerprint = tree_digest if directory else digest
        if fingerprint(path) != pins[key]:
            raise ValueError("Input changed before submission: " + key)
        target = storage / ("input-" + uuid.uuid4().hex)
        immutable = key in immutable_inputs or (not directory and path.name == pins[key] + ".raw")
        if directory:
            snapshot_tree(path, target, immutable=immutable)
        else:
            snapshot_file(path, target, pins[key], immutable=immutable)
        if fingerprint(target) != pins[key]:
            raise ValueError("Input changed while freezing: " + key)
        frozen[key] = str(target)
        receipts.append(
            dict(
                source=key,
                path=str(target),
                sha256=pins[key],
                directory=directory,
                immutable=immutable,
            )
        )
        return str(target)

    for key in [
        "corpus",
        "long_corpus",
        "reference_corpus",
        "disk",
        "server_script",
        "open_config",
        "replay",
        "tokenizer_file",
    ]:
        if config.get(key):
            config[key] = copy(config[key])
    from serve.eval.replay import paths

    replay_paths = paths(config)
    if replay_paths:
        if "replays" in config:
            config["replays"] = [copy(path) for path in replay_paths]
        if not config.get("tokenizer_file"):
            raise ValueError("Replay requires a pinned tokenizer_file")
    elif config.get("replay_smoke"):
        raise ValueError("replay_smoke requires replay or replays")
    if require_corpus and not replay_paths and not config.get("corpus"):
        raise ValueError("Missing perf corpus")
    environment = config.get("client_environment")
    if not environment:
        raise ValueError("Missing pinned client_environment tree")
    python = Path(config["python"])
    environment = Path(environment)
    if ".." in python.parts or not python.is_relative_to(environment):
        raise ValueError("python must be inside client_environment")
    for link in environment.rglob("*"):
        if link.is_symlink() and not link.resolve().is_relative_to(environment.resolve()):
            if link.resolve() != python.resolve():
                raise ValueError("External client-environment link is not frozen: " + str(link))
    target_env = Path(copy(environment, directory=True))
    # Materialize the interpreter link so a changed external interpreter cannot
    # substitute bytes after submission. OS libraries/stdlib remain host setup.
    interpreter = target_env / python.relative_to(environment)
    interpreter_pin = pins.get(str(python))
    if interpreter_pin is None or digest(python) != interpreter_pin:
        raise ValueError("Missing or changed Python interpreter pin")
    interpreter.unlink()
    shutil.copy2(python, interpreter)
    receipts[-1]["sha256"] = tree_digest(target_env)
    config["python"] = str(interpreter)
    config["client_environment"] = str(target_env)
    receipts.append(
        dict(source=str(python), path=str(interpreter), sha256=interpreter_pin, directory=False)
    )

    payload = list(config.get("payload", []))
    i = 1
    while i < len(payload):
        if i + 1 >= len(payload):
            raise ValueError("Incomplete boot payload")
        option, value = payload[i : i + 2]
        if option in ["-kernel", "-initrd"]:
            payload[i + 1] = copy(value)
        elif option in ["-device", "-fw_cfg", "-smbios"]:
            parts = value.split(",")
            for n, part in enumerate(parts):
                if part.startswith("file="):
                    parts[n] = "file=" + copy(part[5:])
            payload[i + 1] = ",".join(parts)
        elif option == "-virtfs":
            parts = value.split(",")
            fields = dict(part.split("=", 1) for part in parts if "=" in part)
            path = Path(fields["path"])
            if not path.resolve().is_relative_to(job.resolve()):
                if fields.get("readonly") != "on":
                    raise ValueError("External virtfs must be a pinned read-only bundle")
                replacement = copy(path, directory=True)
                parts = [
                    "path=" + replacement if part.startswith("path=") else part for part in parts
                ]
            payload[i + 1] = ",".join(parts)
        elif option == "-drive":
            raise ValueError("Use the pinned disk field instead of an inline drive")
        elif option not in ["-append", "-global"]:
            raise ValueError("Unsupported boot payload input: " + option)
        i += 2
    if payload:
        config["payload"] = payload
    config["artifacts"] = receipts
    return config


def verify(config):
    for artifact in config["artifacts"]:
        fingerprint = tree_digest if artifact.get("directory") else digest
        if fingerprint(artifact["path"]) != artifact["sha256"]:
            raise ValueError("Frozen input changed: " + artifact["path"])


def cleanup(storage, job):
    storage = Path(storage)
    owner = storage / "owner.json"
    if not owner.is_file() or json.loads(owner.read_text()).get("job") != str(job):
        raise ValueError("Refusing cleanup of storage not owned by this submission")
    size, inodes = 0, {}
    for path in storage.rglob("*"):
        if not path.is_file() or path.is_symlink():
            continue
        stat = path.stat()
        size += stat.st_size
        key = stat.st_dev, stat.st_ino
        count, _ = inodes.get(key, (0, stat))
        inodes[key] = count + 1, stat
    exclusive = sum(
        stat.st_blocks * 512 for count, stat in inodes.values() if count == stat.st_nlink
    )
    shutil.rmtree(storage)
    return dict(
        storage=str(storage),
        job=str(job),
        bytes=size,
        logical_bytes_removed=size,
        exclusive_allocated_bytes=exclusive,
        reason="completed submission snapshots removed; original pins retained",
    )


def freeze_capabilities(config, storage, job):
    """The optional GPU capability client uses the same immutable-input rules."""
    config = dict(config)
    load = None
    if config.get("open_config"):
        original = Path(config["open_config"])
        pins = {item["path"]: item["sha256"] for item in config.get("artifacts", [])}
        data = original.read_bytes()
        if pins.get(str(original)) != hashlib.sha256(data).hexdigest():
            raise ValueError("Missing or changed capability open_config pin")
        load = json.loads(data)
        config["corpus"] = load["corpus"]
    frozen = freeze_perf(config, storage, job, require_corpus=load is not None)
    if load is not None:
        load["corpus"] = frozen.pop("corpus")
        load.pop("cpu_stat", None)  # Live target counters are supplied by the launcher.
        target = job / "capability-open-config.json"
        target.write_text(json.dumps(load, indent=2) + "\n")
        frozen["open_config"] = str(target)
        frozen["artifacts"].append(dict(path=str(target), sha256=digest(target), directory=False))
    return frozen
