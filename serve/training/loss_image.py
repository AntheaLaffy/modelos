"""Append qualified loss derivative ELFs to the one immutable ModelImage."""
import argparse
import json
from pathlib import Path
import shutil

from serve.image.native_image import HEADER, PAGE, align
from serve.image.native_model import producer_commit

ENTRIES = ["triton_red_fused__to_copy_prepare_softmax_online_0",
           "triton_per_fused__to_copy_prepare_softmax_online_1",
           "triton_poi_fused__softmax__to_copy_arange_div_eq_sub_unsqueeze_2"]
ROLES = ["loss_partial", "loss_reduce", "loss_gradient"]


def qualified(root):
    root = Path(root)
    d = json.loads((root / "gradient.json").read_text())
    return d


def prepare(source, compiled, output):
    source, compiled, output = map(Path,(source,compiled,output))
    evidence = qualified(compiled)
    manifest = json.loads((source / "image.json").read_text())
    image = manifest["layout"]
    names = [p["role"] for p in image["programs"]]
    if any(n in names for n in ROLES) or not {"lora_add_q","lora_add_v"}.issubset(names):
        raise ValueError("Require the paired LoRA Image without loss programs")
    original = source / manifest["payload"]["file"]
    if original.parent != source or original.stat().st_size != image["bytes"]:
        raise ValueError("Different source ModelImage extent")
    with original.open("rb") as stream:
        values = list(HEADER.unpack(stream.read(HEADER.size)))
    if tuple(values[:3]) != (b"MOSNAT01",2,PAGE) or values[3] != image["bytes"] or values[14] != len(image["programs"]):
        raise ValueError("Different source ModelImage header")
    output.mkdir(parents=True,exist_ok=False)
    try:
        with (output / "image.bin").open("xb") as stream, original.open("rb") as prior:
            shutil.copyfileobj(prior,stream,1<<20)
            for i, role in enumerate(ROLES):
                module = compiled / f"gradient-{i}.cubin"
                offset = align(stream.tell())
                stream.write(bytes(offset-stream.tell()))
                with module.open("rb") as src:
                    shutil.copyfileobj(src,stream,1<<20)
                image["programs"].append(dict(role=role,entry=ENTRIES[i],offset=offset,
                    bytes=module.stat().st_size,provenance=dict(input=str(module),producer_commit=evidence["producer_commit"])))
            image["programs_bytes"] = stream.tell()-image["programs_offset"]
            image["bytes"] = align(stream.tell())
            stream.write(bytes(image["bytes"]-stream.tell()))
            values[3],values[9],values[14] = image["bytes"],image["programs_bytes"],len(image["programs"])
            stream.seek(0)
            stream.write(HEADER.pack(*values))
        manifest.update(producer_commit=producer_commit(),source_image=str(source/"image.json"),
            payload=dict(file="image.bin",bytes=image["bytes"]),
            loss_gradient_programs=dict(compiled=str(compiled),producer_commit=evidence["producer_commit"],
                boundary="Immutable source-compiled ELFs only; native loss-gradient execution unqualified"))
        (output/"image.json").write_text(json.dumps(manifest,indent=2)+"\n")
        return manifest
    except BaseException:
        shutil.rmtree(output)
        raise


def prepare_derivative(source, compiled, output, *, description, role):
    source, compiled, output = map(Path, (source, compiled, output))
    evidence = json.loads((compiled / description).read_text())
    manifest = json.loads((source / "image.json").read_text())
    image = manifest["layout"]
    original = source / manifest["payload"]["file"]
    call = evidence["observed_calls"][0]
    module = compiled / call["cubin"]
    with original.open("rb") as stream:
        values = list(HEADER.unpack(stream.read(HEADER.size)))
    output.mkdir(parents=True, exist_ok=False)
    try:
        with (output / "image.bin").open("xb") as stream, original.open("rb") as prior:
            shutil.copyfileobj(prior, stream, 1 << 20)
            offset = align(stream.tell())
            stream.write(bytes(offset - stream.tell()))
            with module.open("rb") as src:
                shutil.copyfileobj(src, stream, 1 << 20)
            image["programs"].append(dict(role=role, entry=call["entry"],
                offset=offset, bytes=module.stat().st_size,
                provenance=dict(input=str(module), producer_commit=evidence["producer_commit"])))
            image["programs_bytes"] = stream.tell() - image["programs_offset"]
            image["bytes"] = align(stream.tell())
            stream.write(bytes(image["bytes"] - stream.tell()))
            values[3], values[9], values[14] = image["bytes"], image["programs_bytes"], len(image["programs"])
            stream.seek(0)
            stream.write(HEADER.pack(*values))
        manifest.update(producer_commit=producer_commit(), source_image=str(source / "image.json"),
            payload=dict(file="image.bin", bytes=image["bytes"]),
            **{role + "_program":dict(compiled=str(compiled), producer_commit=evidence["producer_commit"],
                comparison=evidence["comparison"], boundary="Source-compiled ELF; native execution not yet measured")})
        (output / "image.json").write_text(json.dumps(manifest, indent=2) + "\n")
        return manifest
    except BaseException:
        shutil.rmtree(output)
        raise


def prepare_head(source, compiled, output):
    return prepare_derivative(source,compiled,output,description="head.json",role="head_gradient")


def prepare_norm(source, compiled, output):
    return prepare_derivative(source,compiled,output,description="norm.json",role="final_norm_gradient")


def prepare_down(source, compiled, output):
    return prepare_derivative(source,compiled,output,description="down.json",role="mlp_down_gradient")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("source","compiled","output"):
        parser.add_argument("--"+name,type=Path,required=True)
    args=parser.parse_args()
    prepare(args.source,args.compiled,args.output)


def prepare_silu(source, compiled, output):
    return prepare_derivative(source,compiled,output,description="silu.json",role="silu_gradient")


def prepare_gate_up(source, compiled, output):
    return prepare_derivative(source,compiled,output,description="gate_up.json",role="gate_up_gradient")
