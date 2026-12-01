# SPDX-License-Identifier: MIT
"""Publish a new Image that carries named records beside an existing Image.

The original weight, rotary and program banks are copied unchanged; only the
directory and header page are new. Each record becomes a RAW tensor row whose
bytes live in the directory (`inline_bytes`) and whose bank extent names the
start of the weights bank. The source Image stays as it is.

    python3 -m tools.arch.publish SOURCE_DIR OUTPUT_DIR name=file [name=file ...]
"""
import copy
import json
import shutil
import subprocess
import sys
from pathlib import Path

from kernels.capture.image import native_descriptor, native_image
from kernels.capture.image.metadata import producer_commit


def publish(source, output, records):
    source, output = Path(source), Path(output)
    old = json.loads((source / "image.json").read_text())
    layout = old["layout"]
    names = {row["name"] for row in layout["tensors"]}
    new = copy.deepcopy(old)
    for name, data in records.items():
        if name in names:
            raise ValueError("Record already in the Image: " + name)
        new["layout"]["tensors"].append(
            dict(name=name, offset=layout["weights_offset"], bytes=len(data),
                 shape=[len(data)], dtype="RAW", inline_bytes=data.hex())
        )
    body = native_image.align(layout["programs_offset"] + layout["programs_bytes"])
    base = dict(new, layout=dict(new["layout"], bytes=body))
    page, directory, info = native_descriptor.publication(base, native_image.transport_header(base))
    if info["offset"] != old["runtime_descriptor"]["offset"]:
        raise ValueError("The new directory would move the program bank")
    payload = source / old["payload"]["file"]
    output.mkdir(parents=True, exist_ok=False)
    partial = output / "image.bin.next"
    with partial.open("w+b") as stream:
        stream.write(page)
        native_image.copy_input(payload, stream, offset=native_image.PAGE, count=info["offset"] - native_image.PAGE)
        stream.write(directory)
        stream.write(bytes(info["image_bytes"] - stream.tell()))
    new["layout"]["bytes"] = info["image_bytes"]
    new["payload"] = dict(old["payload"], bytes=info["image_bytes"])
    new["runtime_descriptor"] = dict(
        old["runtime_descriptor"], offset=info["offset"], bytes=info["bytes"],
        source=str(source / "image.json"),
        boundary="Original weight, rotary and program bytes unchanged; the directory adds " + ", ".join(records),
    )
    new["producer_commit"] = producer_commit()
    with partial.open("rb") as stream:
        native_descriptor.read_published(new, stream)
    partial.replace(output / "image.bin")
    (output / "image.json").write_text(json.dumps(new, indent=2) + "\n")
    return new


def with_records(source, output):
    """Publish `source` as `output`, adding the dense graph record the host tool
    derives from the Image's geometry and the BF16 recipe record, then drop the
    intermediate `source`."""
    root = Path(__file__).resolve().parents[2]
    records = {}
    for name, command, args in [("modelos.arch", "dense-graph", [str(Path(source) / "image.bin")]), ("modelos.recipe", "dense-recipe", [])]:
        path = Path(str(output) + "." + command)
        subprocess.run(
            ["cargo", "run", "--release", "-q", "--manifest-path", str(root / "tools/arch/Cargo.toml"),
             "--", command, *args, str(path)],
            check=True)
        records[name] = path.read_bytes()
        path.unlink()
    manifest = publish(source, output, records)
    shutil.rmtree(source)
    return manifest


if __name__ == "__main__":
    pairs = [a.split("=", 1) for a in sys.argv[3:]]
    publish(sys.argv[1], sys.argv[2], {name: Path(file).read_bytes() for name, file in pairs})
