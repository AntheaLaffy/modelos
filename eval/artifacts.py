"""Freeze declared workload/boot inputs; never borrow a queued job's files."""

import json
from pathlib import Path
from tools.paths import paths as roots
import shutil
import subprocess
import uuid


COPY_LIMIT = 1 << 30


def snapshot_file(source, target, *, immutable=False):
    """Reference declared immutable inputs; never silently copy a large file.

    immutable is a producer promise: no host writer may modify this inode.
    Consumers remain read-only. Small
    mutable files keep independent copies, preserving their snapshot semantics.
    """
    source, target = Path(source).resolve(), Path(target)
    if type(immutable) is not bool:
        raise ValueError("immutable must be a producer boolean")
    before = source.stat()
    if not source.is_file():
        raise ValueError("Missing or changed snapshot input: " + str(source))
    if immutable:
        return str(source)
    if target.exists() or target.is_symlink():
        raise ValueError("Snapshot target already exists: " + str(target))
    try:
        if before.st_size >= COPY_LIMIT:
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

        if fields(before) != fields(after):
            raise ValueError("Snapshot input changed while referencing: " + str(source))
    except BaseException:
        target.unlink(missing_ok=True)
        raise
    return str(target)


def snapshot_tree(source, target, *, immutable=False, existing=False):
    shutil.copytree(source, target, symlinks=True, copy_function=snapshot_file, dirs_exist_ok=existing)


def freeze_perf(config, storage, job, *, require_corpus=True):
    """Freeze consumed paths; optional declarations select immutable references.

    Writable shares must be inside this job. Immutable guest trees are copied
    as trees, including symlink metadata; the host OS remains a frozen runtime
    prerequisite. Broad workspace shares cannot be frozen safely.
    """
    config = dict(config)
    immutable_inputs = set()
    for item in config.get("artifacts", []):
        path = Path(item["path"]).resolve()
        if type(item.get("immutable", False)) is not bool:
            raise ValueError("immutable must be a producer boolean")
        if item.get("immutable"):
            immutable_inputs.add(str(path))
    receipts = []
    frozen = {}

    def copy(path, directory=False):
        path = Path(path).resolve()
        key = str(path)
        if key in frozen:
            return frozen[key]
        if directory and (
            path.is_symlink() or path in [Path("/"), roots["workspace"], job.parent]
        ):
            raise ValueError("Supply a compact immutable input bundle, not " + key)
        if not (path.is_dir() if directory else path.is_file()):
            raise ValueError("Missing declared input: " + key)
        immutable = key in immutable_inputs
        target = path if immutable else storage / ("input-" + uuid.uuid4().hex)
        if not immutable:
            if directory:
                snapshot_tree(path, target)
            else:
                snapshot_file(path, target)
        frozen[key] = str(target)
        receipts.append(
            dict(
                source=key,
                path=str(target),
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
    if config.get('scene', {}).get('windows'):
        config['scene'] = dict(config['scene'], windows=[dict(window, corpus=copy(window['corpus']))
            for window in config['scene']['windows']])
    if config.get("witness"):
        witness = dict(config["witness"])
        if witness.get("reference_corpus"):
            witness["reference_corpus"] = copy(witness["reference_corpus"])
        if witness.get("segments"):
            witness["segments"] = [dict(segment, reference_corpus=copy(segment["reference_corpus"]))
                                   if segment.get("reference_corpus") else dict(segment)
                                   for segment in witness["segments"]]
        config["witness"] = witness
    if config.get("data_disks"):
        config["data_disks"]=[dict(disk,path=copy(disk["path"])) for disk in config["data_disks"]]
    if config.get("cold_start"):
        mode = dict(config["cold_start"])
        mode["files"] = [copy(path) for path in mode.get("files", [])]
        config["cold_start"] = mode
    if config.get("lifecycle"):
        mode=dict(config["lifecycle"])
        mode["models"]=[dict(model,path=copy(model["path"],directory=True),
                             **(dict(corpus=copy(model["corpus"])) if model.get("corpus") else {}))
                        for model in mode["models"]]
        for model in mode["models"]:
            if model.get("checkpoint",{}).get("stdio"):
                checkpoint=dict(model["checkpoint"])
                checkpoint["stdio"]=dict(checkpoint["stdio"],input=copy(checkpoint["stdio"]["input"]))
                model["checkpoint"]=checkpoint
        config["lifecycle"]=mode
    from eval.arrivals import paths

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
    # Compiled scenes consume the canonical loadgen; no Python client tree.
    if not config.get("scene"):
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
        interpreter = target_env / python.relative_to(environment)
        if not python.is_file():
            raise ValueError("Missing Python interpreter: " + str(python))
        if target_env != environment:
            interpreter.unlink()
            shutil.copy2(python, interpreter)
        config["python"] = str(interpreter)
        config["client_environment"] = str(target_env)
        receipts.append(dict(source=str(python), path=str(interpreter), directory=False))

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
        path = Path(artifact["path"])
        if not (path.is_dir() if artifact.get("directory") else path.is_file()):
            raise ValueError("Missing declared input: " + str(path))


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
        reason="completed submission snapshots removed; original paths retained",
    )


def freeze_capabilities(config, storage, job):
    """The optional GPU capability client uses the same immutable-input rules."""
    config = dict(config)
    load = None
    if config.get("open_config"):
        original = Path(config["open_config"])
        declared = {item["path"] for item in config.get("artifacts", [])}
        data = original.read_bytes()
        if str(original) not in declared:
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
        frozen["artifacts"].append(dict(path=str(target), directory=False))
    return frozen
