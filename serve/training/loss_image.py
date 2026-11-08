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


def prepare_post_norm(source, compiled, output):
    return prepare_derivative(source,compiled,output,description="post_norm.json",role="post_norm_gradient")


def program_operands(description, role):
    """Map compiler buffer names to live owner objects, without GPU addresses."""
    if role == "post_norm_gradient":
        element_bytes = description["buffers"]["hidden"]["bytes"]
        return {
            "hidden": ("MOS_TRAINING_NORM_INPUTS", 2 * element_bytes, None),
            "residual": ("MOS_TRAINING_NORM_INPUTS", 3 * element_bytes, None),
            "hidden_gradient": ("MOS_TRAINING_GATE_UP_GRADIENT", 0, None),
            "skip_gradient": ("MOS_TRAINING_NORM_GRADIENT", 0, None),
            "norm_weight": ("MOS_TRAINING_WEIGHT", description["norm"]["offset"], None),
            "residual_gradient": ("MOS_TRAINING_OUTPUT", 0, None),
        }, "residual_gradient", "POST_NORM"
    return {
        "hidden_gradient": ("MOS_TRAINING_PROGRAM_GRADIENT", 0, "post_norm_gradient"),
        "output_weight": ("MOS_TRAINING_WEIGHT", description["head"]["offset"], None),
        "attention_gradient": ("MOS_TRAINING_OUTPUT", 0, None),
    }, "attention_gradient", "OUTPUT"


def _program_template(description, role):
    """Emit an immutable compiler-authored launch; all addresses stay unbound."""
    import struct
    buffers = description["buffers"]
    operands, output, receipt = program_operands(description, role)
    symbol = "training_" + role
    call = description["observed_calls"][0]
    parameters, bindings = bytearray(), []
    scalar_formats = dict(i32="<i", u32="<I", i64="<q", u64="<Q", f32="<f", f64="<d")
    for argument in call["parameters"]:
        if "buffer" in argument:
            if argument["bytes"] != 8:
                raise ValueError("CUDA pointer parameter must occupy its eight-byte ABI slot")
            name = argument["buffer"]
            source, offset, dependency = operands[name]
            bindings.append((len(parameters), source, offset + argument["add"], buffers[name]["bytes"],
                             json.dumps(dependency) if dependency else "NULL"))
            parameters.extend(bytes(argument["bytes"]))
        else:
            kind = next(key for key in argument if key in scalar_formats)
            parameters.extend(struct.pack(scalar_formats[kind], argument[kind]))
    c_vector = lambda values: "{" + ",".join(map(str, values)) + "}"
    shape = buffers[output]["shape"]
    declaration = ("static const struct mos_native_model_op " + symbol + "_op={.kind=0,.grid=" + c_vector(call["grid"])
        + ",.block=" + c_vector(call["block"]) + ",.shared=" + str(call["dynamic_shared"])
        + ",.parameter_bytes=" + str(len(parameters)) + ",.parameters=" + c_vector(parameters) + "};\n"
        + "static const struct mos_training_program_binding " + symbol + "_bindings[]={\n"
        + "".join("{%d,%s,%dULL,%dULL,%s},\n" % binding for binding in bindings) + "};\n")
    initializer = ("{.role=" + json.dumps(role) + ",.receipt=" + json.dumps(receipt)
        + ",.op=&" + symbol + "_op,.bindings=" + symbol + "_bindings"
        + ",.binding_count=" + str(len(bindings)) + ",.rows=" + str(shape[0])
        + ",.width=" + str(shape[1]) + ",.output_bytes=" + str(buffers[output]["bytes"]) + "ULL}")
    return declaration, initializer


def emit_programs(programs):
    templates = [_program_template(description, role) for role, description in programs]
    return ("#define MOS_TRAINING_PROGRAMS " + str(len(templates)) + "U\n"
        + "".join(declaration for declaration, _ in templates)
        + "static const struct mos_training_program training_programs[]={\n"
        + ",\n".join(initializer for _, initializer in templates) + "};\n")


def emit_program_template(description, role="post_norm_gradient"):
    """Render a single-program Image through the same program-table emitter."""
    return emit_programs([(role, description)])


def prepare_program_catalog(source, catalog, output):
    """Use the current kernel catalog while preserving training weights/ELFs."""
    source, catalog, output = map(Path, (source, catalog, output))
    manifest = json.loads((source / "image.json").read_text())
    kernels = json.loads((catalog / "image.json").read_text())
    image = manifest["layout"]
    original = source / manifest["payload"]["file"]
    program_source = catalog / kernels["payload"]["file"]
    with original.open("rb") as stream:
        values = list(HEADER.unpack(stream.read(HEADER.size)))
    output.mkdir(parents=True, exist_ok=False)
    try:
        with (output / "image.bin").open("xb") as stream, original.open("rb") as prior, program_source.open("rb") as modules:
            shutil.copyfileobj(prior, stream, 1 << 20)
            programs = {program["role"]: program for program in image["programs"]}
            for program in kernels["layout"]["programs"]:
                offset = align(stream.tell())
                stream.write(bytes(offset - stream.tell()))
                modules.seek(program["offset"])
                remaining = program["bytes"]
                while remaining:
                    block = modules.read(min(remaining, 1 << 20))
                    if not block:
                        raise EOFError("Truncated kernel catalog extent: " + program["role"])
                    stream.write(block)
                    remaining -= len(block)
                programs[program["role"]] = dict(program, offset=offset,
                    provenance=dict(catalog_image=str(catalog / "image.json"),
                                    producer_commit=kernels["producer_commit"]))
            image["programs"] = list(programs.values())
            image["programs_bytes"] = stream.tell() - image["programs_offset"]
            image["bytes"] = align(stream.tell())
            stream.write(bytes(image["bytes"] - stream.tell()))
            values[3], values[9], values[14] = image["bytes"], image["programs_bytes"], len(image["programs"])
            stream.seek(0)
            stream.write(HEADER.pack(*values))
        manifest.update(producer_commit=producer_commit(), source_image=str(source / "image.json"),
            payload=dict(file="image.bin", bytes=image["bytes"]),
            program_catalog=dict(image=str(catalog / "image.json"), producer_commit=kernels["producer_commit"],
                configuration_match=manifest["configuration"] == kernels["configuration"],
                boundary="Current serving kernel catalog with unchanged training weight bytes and retained derivative programs; numerical comparisons remain observations"))
        (output / "image.json").write_text(json.dumps(manifest, indent=2) + "\n")
        return manifest
    except BaseException:
        shutil.rmtree(output)
        raise
