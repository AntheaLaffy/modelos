# SPDX-License-Identifier: MIT
"""Publish a new Image that carries named records beside an existing Image.

Original tensors and program payloads stay unchanged; hybrid metadata replaces
its reserved span. Each record becomes a RAW tensor row whose
bytes live in the directory (`inline_bytes`) and whose bank extent names the
start of the weights bank. When SOURCE_DIR and OUTPUT_DIR are the same, replace the named records in
place. The original banks stay at the same offsets and no second Image is made.

    python3 -m tools.arch.publish SOURCE_DIR OUTPUT_DIR name=file [name=file ...]
"""
import copy
import fcntl
from contextlib import ExitStack
import json
import os
import shutil
import shlex
import subprocess
import sys
import tempfile
from pathlib import Path

from kernels.capture.image import native_descriptor, native_image
from kernels.capture.image.metadata import producer_commit
from tools.paths import paths
from tools.arch.encoder import compiler


def publish(source, output, records):
    source, output = Path(source), Path(output)
    old = json.loads((source / "image.json").read_text())
    layout = old["layout"]
    names = {row["name"]: row.get("inline_bytes") for row in layout["tensors"]}
    inplace = source.resolve() == output.resolve()
    new = copy.deepcopy(old)
    for name, data in records.items():
        row = dict(name=name, offset=layout["weights_offset"], bytes=len(data),
                   shape=[len(data)], dtype="RAW", inline_bytes=data.hex())
        if name == "modelos.qwen3_5": row["offset"] = old["hybrid_metadata"]["offset"]
        if name in names:
            if not inplace:
                raise ValueError("Record already in the Image: " + name)
            index = next(i for i, t in enumerate(new["layout"]["tensors"]) if t["name"] == name)
            new["layout"]["tensors"][index] = row
        else:
            new["layout"]["tensors"].append(row)
    if old.get("architecture") == "qwen3_5" and "modelos.recipe" in records:
        programs = new["layout"]["programs"]
        if not any(p["role"] == "state/promote" for p in programs):
            original = next(p for p in programs if "indexSelectSmallIndexIN3c108BFloat16EljLi2ELi2ELin2E" in p["entry"])
            programs.append(dict(original, role="state/promote",
                entry=original["entry"].replace("Li2ELi2ELin2E", "Li3ELi3ELin2E")))
            sources = new.get("inputs", {}).get("program_sources", [])
            if sources: sources.append(dict(entry=programs[-1]["entry"], module=next(p["module"] for p in sources if p["entry"] == original["entry"])))
    body = native_image.align(layout["programs_offset"] + layout["programs_bytes"])
    base = dict(new, layout=dict(new["layout"], bytes=body))
    page, directory, info = native_descriptor.publication(base, native_image.transport_header(base))
    if info["offset"] != old["runtime_descriptor"]["offset"]:
        raise ValueError("The new directory would move the program bank")
    payload = source / old["payload"]["file"]
    if not inplace:
        output.mkdir(parents=True, exist_ok=False)
    partial = payload if inplace else output / "image.bin.next"
    with ExitStack() as held:
        if inplace:
            guard = held.enter_context(paths['gpu_lock'].open('a'))
            fcntl.flock(guard, fcntl.LOCK_EX)
        with partial.open("r+b" if inplace else "w+b") as stream:
            if inplace:
                stream.seek(info["offset"])
            else:
                stream.write(page)
                native_image.copy_input(payload, stream, offset=native_image.PAGE, count=info["offset"] - native_image.PAGE)
            stream.write(directory)
            stream.write(bytes(info["image_bytes"] - stream.tell()))
            stream.truncate()
            stream.seek(0)
            stream.write(page)
        if "modelos.qwen3_5" in records:
            data = records["modelos.qwen3_5"]
            with partial.open("r+b") as stream:
                stream.seek(old["hybrid_metadata"]["offset"])
                stream.write(data + bytes(old["hybrid_metadata"]["bytes"] - len(data)))
            new["hybrid_metadata"] = dict(name="modelos.qwen3_5", offset=old["hybrid_metadata"]["offset"], bytes=len(data), inline_bytes=len(data))
        new["layout"]["bytes"] = info["image_bytes"]
        new["payload"] = dict(old["payload"], bytes=info["image_bytes"])
        new["runtime_descriptor"] = dict(
            old["runtime_descriptor"], format="modelos-image-directory-v11",
            offset=info["offset"], bytes=info["bytes"],
            source=str(source / "image.json"),
            boundary="Original weight, rotary and program bytes unchanged; directory records " + ", ".join(records),
        )
        new["producer_commit"] = producer_commit()
        with partial.open("rb") as stream:
            native_descriptor.read_published(new, stream)
        if not inplace:
            partial.replace(output / "image.bin")
        (output / "image.json").write_text(json.dumps(new, indent=2) + "\n")
    return new


def records(pairs, env=None):
    """Produce each selected Image's records with one host compiler invocation."""
    pairs = [(Path(source), Path(output)) for source, output in pairs]
    env = dict(os.environ if env is None else env, CARGO_TARGET_DIR=str(paths["build"] / "cargo"))
    executable = compiler(env)
    runner = shlex.split(env.get('CARGO_TARGET_X86_64_UNKNOWN_LINUX_GNU_RUNNER', ''))
    with tempfile.TemporaryDirectory() as temporary:
        targets = [Path(temporary) / str(i) for i in range(len(pairs))]
        for source, _ in pairs:
            manifest = json.loads((source / "image.json").read_text())
            if manifest.get("architecture") == "qwen3_5":
                data = bytes.fromhex(next(t["inline_bytes"] for t in manifest["layout"]["tensors"] if t["name"] == "modelos.qwen3_5"))
                if data[8:12] != b"\x04\0\0\0": (source / "hybrid-source.bin").write_bytes(data)
        subprocess.run(
            [*runner, executable, "records",
             *(str(path) for (source, _), target in zip(pairs, targets)
               for path in (source / "image.bin", target))], env=env, check=True)
        for (source, output), target in zip(pairs, targets):
            hybrid = json.loads((source / "image.json").read_text()).get("architecture") == "qwen3_5"
            values = {"modelos." + name: (target / (name + ".bin")).read_bytes()
                       for name in (("arch", "recipe", "program", "qwen3_5") if hybrid else ("arch", "recipe"))}
            yield source, output, values


def with_records(pairs):
    for source, output, values in records(pairs):
        publish(source, output, values)
        if source.resolve() != output.resolve():
            shutil.rmtree(source)


if __name__ == "__main__":
    pairs = [a.split("=", 1) for a in sys.argv[3:]]
    publish(sys.argv[1], sys.argv[2], {name: Path(file).read_bytes() for name, file in pairs})
