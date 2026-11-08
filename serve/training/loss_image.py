"""Append qualified loss derivative ELFs to the one immutable ModelImage."""
import argparse
import json
from pathlib import Path
import shutil

from serve.image.native_image import HEADER, PAGE, align
from serve.image.native_model import producer_commit
from serve.training.loss_backward import ROWS, VOCAB, TOLERANCE
from serve.training.optimizer_native import parameter_sizes

ENTRIES = ["triton_red_fused__to_copy_prepare_softmax_online_0",
           "triton_per_fused__to_copy_prepare_softmax_online_1",
           "triton_poi_fused__softmax__to_copy_arange_div_eq_sub_unsqueeze_2"]
ROLES = ["loss_partial", "loss_reduce", "loss_gradient"]


def qualified(root):
    root = Path(root)
    d = json.loads((root / "gradient.json").read_text())
    done = json.loads((root / "done.json").read_text())
    comparison = d["comparison"]
    if (not done.get("pass_") or not comparison["pass_"] or comparison["failures"]
            or not comparison["repeated_exact"] or comparison["tolerance"] != TOLERANCE
            or d["format"] != "modelos-loss-gradient-compiled-v1" or d["programs"] != 3
            or d["shape"] != [ROWS, VOCAB] or len(d["observed_calls"]) != 3
            or (d["input_dtype"], d["output_dtype"], d["label_dtype"]) != ("BF16", "BF16", "I64")):
        raise ValueError("Require qualified fixed loss-gradient programs")
    expected = [("logits",19447808),("labels",512),("gradient",19447808),
                ("temporary-0",2560),("temporary-1",2560),("temporary-2",256),("temporary-3",256)]
    if set(d["buffers"]) != {name for name, _ in expected} or any(d["buffers"][name]["bytes"] != size for name, size in expected):
        raise ValueError("Changed loss-gradient workspace geometry")
    layouts = [(["logits","temporary-0","temporary-1"],[640,15194],640,256,32),
               (["temporary-0","temporary-1","temporary-2","temporary-3"],[64,10],64,64,0),
               (["logits","temporary-2","temporary-3","labels","gradient"],[9723904],9496,128,0)]
    for i, (names, integers, grid, block, shared) in enumerate(layouts):
        call = d["observed_calls"][i]
        args = call["parameters"]
        expected_widths = [8]*len(names)+[4]*len(integers)+[8,8]
        if (call["ordinal"] != i or call["program"] != i or call["entry"] != ENTRIES[i]
                or call["cubin"] != f"gradient-{i}.cubin" or call["grid"] != [grid,1,1]
                or call["block"] != [block,1,1] or call["dynamic_shared"] != shared
                or [p["bytes"] for p in args] != expected_widths
                or [(p.get("buffer"),p.get("add")) for p in args[:len(names)]] != [(n,0) for n in names]
                or [p.get("i32") for p in args[len(names):-2]] != integers
                or args[-2:] != [dict(u64=0,bytes=8)]*2):
            raise ValueError("Changed loss-gradient source calling convention")
        path = root / call["cubin"]
        if path.is_symlink() or not 0 < path.stat().st_size <= 1 << 20 or parameter_sizes(path,ENTRIES[i]) != expected_widths:
            raise ValueError("Changed loss-gradient CUDA parameter widths")
    if any((root/name).stat().st_size != ROWS*VOCAB*2 for name in ("gradient-reference.bf16","gradient-cuda.bf16")):
        raise ValueError("Missing qualified loss-gradient outputs")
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


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("source","compiled","output"):
        parser.add_argument("--"+name,type=Path,required=True)
    args=parser.parse_args()
    prepare(args.source,args.compiled,args.output)
