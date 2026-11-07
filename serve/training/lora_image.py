"""Append the qualified TorchInductor q/v modules to the actual model Image.

Weights, numerical configuration and rotary inputs remain those of the pinned
serving Image. No captured launch addresses or training state are embedded.
"""

import argparse
import json
from pathlib import Path
import shutil

from serve.image.native_image import HEADER, PAGE, align
from serve.image.native_model import producer_commit


ENTRY = "triton_poi_fused_add_mul_slice_0"


def prepare(source, compiled, qualification, output):
    source, compiled, qualification, output = map(Path, (source, compiled, qualification, output))
    receipt = json.loads(qualification.read_text())
    gate = receipt.get("native_kernel", {}).get("modelos", {}).get("training_lora_strided", {})
    if not receipt.get("pass_") or not gate.get("pass_") or gate.get("count") != 56:
        raise ValueError("Missing successful native/CUDA strided q/v qualification")
    manifest = json.loads((source / "image.json").read_text())
    image = manifest["layout"]
    if any(r["role"].startswith("lora_add_") for r in image["programs"]):
        raise ValueError("Training programs already present")
    kernels = []
    for role, projection, elements in (("lora_add_q", "q", 131072), ("lora_add_v", "v", 65536)):
        abi = json.loads((compiled / f"optimizer-strided_{projection}-abi.json").read_text())["kernel"]
        expected = [dict(buffer="qkv", add=0, bytes=8), dict(buffer="delta", add=0, bytes=8),
                    dict(buffer="qkv", add=0, bytes=8), dict(i32=elements, bytes=4),
                    dict(u64=0, bytes=8), dict(u64=0, bytes=8)]
        if (abi["entry"] != ENTRY or abi["parameters"] != expected or abi["grid"] != [128, 1, 1]
                or abi["block"] != [128, 1, 1] or abi["dynamic_shared"] != 0):
            raise ValueError("Different qualified q/v module calling convention")
        path = compiled / abi["cubin"]
        if path.parent != compiled or not 0 < path.stat().st_size <= 1 << 20:
            raise ValueError("Invalid qualified q/v ELF input")
        with path.open("rb") as stream:
            if stream.read(4) != b"\x7fELF":
                raise ValueError("Training program is not an ELF module")
        kernels.append((role, path))
    original = source / manifest["payload"]["file"]
    if original.parent != source or original.stat().st_size != image["bytes"]:
        raise ValueError("Invalid source ModelImage extent")
    with original.open("rb") as stream:
        values = list(HEADER.unpack(stream.read(HEADER.size)))
    if (tuple(values[:3]) != (b"MOSNAT01", 2, PAGE) or values[3] != image["bytes"]
            or values[14] != len(image["programs"])):
        raise ValueError("Source ModelImage header differs")
    output.mkdir(parents=True, exist_ok=False)
    partial = output / "image.bin.next"
    try:
        with partial.open("xb") as stream, original.open("rb") as prior:
            shutil.copyfileobj(prior, stream, 1 << 20)
            for role, path in kernels:
                offset = align(stream.tell())
                stream.write(bytes(offset - stream.tell()))
                with path.open("rb") as module:
                    shutil.copyfileobj(module, stream, 1 << 20)
                image["programs"].append(dict(role=role, entry=ENTRY, offset=offset,
                    bytes=path.stat().st_size, provenance=dict(input=str(path), qualification=str(qualification))))
            image["programs_bytes"] = stream.tell() - image["programs_offset"]
            image["bytes"] = align(stream.tell())
            stream.write(bytes(image["bytes"] - stream.tell()))
            values[3], values[9], values[14] = image["bytes"], image["programs_bytes"], len(image["programs"])
            stream.seek(0)
            stream.write(HEADER.pack(*values))
        manifest.update(producer_commit=producer_commit(), source_image=str(source / "image.json"),
            payload=dict(file="image.bin", bytes=image["bytes"]),
            training_programs=dict(rank=8, alpha=16, rows=64, compiled=str(compiled),
                qualification=str(qualification), qualification_commit=receipt["commit"],
                boundary="Image-owned q/v ELF inputs only; full LoRA forward/Job/loss still unqualified"))
        partial.replace(output / "image.bin")
        (output / "image.json").write_text(json.dumps(manifest, indent=2) + "\n")
        return manifest
    except BaseException:
        shutil.rmtree(output)
        raise


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "compiled", "qualification", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    prepare(args.source, args.compiled, args.qualification, args.output)
