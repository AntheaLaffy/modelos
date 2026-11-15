"""Assemble compiler-authored training programs into an immutable ModelImage."""
import argparse
import json
from pathlib import Path
import shutil

from kernels.capture.image.native_image import HEADER, PAGE, align
from kernels.capture.image.metadata import producer_commit

ROLES = ["loss_partial", "loss_reduce", "loss_gradient"]


def qualified(root):
    return json.loads((Path(root) / "gradient.json").read_text())


def _assemble(source, output, modules, metadata):
    """Copy weight bytes once and replace/append bounded program extents."""
    source, output = Path(source), Path(output)
    manifest = json.loads((source / "image.json").read_text())
    image = manifest["layout"]
    original = source / manifest["payload"]["file"]
    with original.open("rb") as stream:
        values = list(HEADER.unpack(stream.read(HEADER.size)))
    output.mkdir(parents=True, exist_ok=False)
    try:
        with (output / "image.bin").open("xb") as stream, original.open("rb") as prior:
            shutil.copyfileobj(prior, stream, 1 << 20)
            programs = {program["role"]: program for program in image["programs"]}
            for path, source_offset, program in modules:
                offset = align(stream.tell())
                stream.write(bytes(offset - stream.tell()))
                with Path(path).open("rb") as module:
                    capacity = module.seek(0, 2)
                    remaining = program["bytes"]
                    if source_offset < 0 or remaining < 0 or source_offset > capacity or remaining > capacity - source_offset:
                        raise EOFError("Program extent exceeds source file: " + program["role"])
                    module.seek(source_offset)
                    while remaining:
                        block = module.read(min(remaining, 1 << 20))
                        if not block:
                            raise EOFError("Truncated program extent: " + program["role"])
                        stream.write(block)
                        remaining -= len(block)
                programs[program["role"]] = dict(program, offset=offset)
            image["programs"] = list(programs.values())
            image["programs_bytes"] = stream.tell() - image["programs_offset"]
            image["bytes"] = align(stream.tell())
            stream.write(bytes(image["bytes"] - stream.tell()))
            values[3], values[9], values[14] = image["bytes"], image["programs_bytes"], len(image["programs"])
            stream.seek(0)
            stream.write(HEADER.pack(*values))
        manifest.update(producer_commit=producer_commit(), source_image=str(source / "image.json"),
            payload=dict(file="image.bin", bytes=image["bytes"]), **metadata)
        (output / "image.json").write_text(json.dumps(manifest, indent=2) + "\n")
        return manifest
    except BaseException:
        shutil.rmtree(output)
        raise


def _compiled_module(compiled, evidence, call, role):
    module = Path(compiled) / call["cubin"]
    return module, 0, dict(role=role, entry=call["entry"], bytes=module.stat().st_size,
        provenance=dict(input=str(module), producer_commit=evidence["producer_commit"]))


def prepare(source, compiled, output):
    evidence = qualified(compiled)
    modules = [_compiled_module(compiled, evidence, call, role)
        for role, call in zip(ROLES, evidence["observed_calls"])]
    return _assemble(source, output, modules, dict(loss_gradient_programs=dict(
        compiled=str(compiled), producer_commit=evidence["producer_commit"],
        boundary="Compiler-authored loss programs; native execution measured separately")))


def prepare_derivative(source, compiled, output, *, description, role):
    evidence = json.loads((Path(compiled) / description).read_text())
    calls = {call["program"]: call for call in evidence["observed_calls"]}
    roles = compiler_roles(evidence, role)
    modules = [_compiled_module(compiled, evidence, call, roles[index]) for index, call in calls.items()]
    return _assemble(source, output, modules, {role + "_program":dict(
        compiled=str(compiled), producer_commit=evidence["producer_commit"],
        program_roles=roles, comparison=evidence["comparison"],
        boundary="Complete compiler program set; native execution measured separately")})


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
    if "operands" in description:
        return dict(description["operands"]),description["output_buffer"],description["receipt"]
    if role == "layer_backward":
        operands,output,_=program_operands(description,"qkv_projection_gradient")
        operands["upstream"]=("MOS_TRAINING_NORM_GRADIENT",0,None)
        operands.update({name:("MOS_TRAINING_WEIGHT",tensor["offset"],None) for name,tensor in description["weights"].items()})
        operands["rope"]=("MOS_TRAINING_WEIGHT",description["rope"]["offset"],None)
        return operands,output,"LAYER"
    if role == "qkv_projection_gradient":
        operands={
            "raw_qkv_gradient": ("MOS_TRAINING_PROGRAM_GRADIENT",0,"qk_norm_rope_gradient"),
            "qkv_weight": ("MOS_TRAINING_WEIGHT",description["weight"]["offset"],None),
            "projection_gradient": ("MOS_TRAINING_OUTPUT",0,None),
        }
        operands.update({name:("MOS_TRAINING_TAPE",offset,None) for name,offset in description["tape"].items()})
        operands.update({name:("MOS_TRAINING_PARAMETER",record["offset"],None) for name,record in description["parameters"].items()})
        return operands,"projection_gradient","QKV"
    if role == "qk_norm_rope_gradient":
        return {
            "raw_qkv": ("MOS_TRAINING_TAPE", description["raw_tape_offset"], None),
            "qkv_gradient": ("MOS_TRAINING_PROGRAM_GRADIENT", 0, "attention_backward"),
            "query_weight": ("MOS_TRAINING_WEIGHT", description["weights"][0]["offset"], None),
            "key_weight": ("MOS_TRAINING_WEIGHT", description["weights"][1]["offset"], None),
            "rope": ("MOS_TRAINING_WEIGHT", description["rope"]["offset"], None),
            "raw_qkv_gradient": ("MOS_TRAINING_OUTPUT", 0, None),
        }, "raw_qkv_gradient", "QK_NORM_ROPE"
    if role == "attention_backward":
        return {
            "qkv": ("MOS_TRAINING_FORWARD_QKV", 0, None),
            "attention_gradient": ("MOS_TRAINING_PROGRAM_GRADIENT", 0, "attention_output_gradient"),
            "qkv_gradient": ("MOS_TRAINING_OUTPUT", 0, None),
        }, "qkv_gradient", "ATTENTION"
    return {"attention_output_gradient": ({
        "hidden_gradient": ("MOS_TRAINING_PROGRAM_GRADIENT", 0, "post_norm_gradient"),
        "output_weight": ("MOS_TRAINING_WEIGHT", description["head"]["offset"], None),
        "attention_gradient": ("MOS_TRAINING_OUTPUT", 0, None),
    }, "attention_gradient", "OUTPUT")}[role]


def program_description(directory, name):
    """Resolve the ABI from each actual compiler module, including padding."""
    directory = Path(directory)
    return resolve_program_abi(directory,json.loads((directory / name).read_text()))


def resolve_program_abi(directory, description):
    from kernels.capture.recording.abi import parameter_layout
    directory = Path(directory)
    for call in description["observed_calls"]:
        abi = parameter_layout(directory / call["cubin"], call["entry"])
        call["parameter_bytes"] = abi["bytes"]
        for parameter, location in zip(call["parameters"], abi["parameters"], strict=True):
            if parameter["bytes"] != location["bytes"]:
                raise ValueError("Observed CUDA parameter width differs from its module")
            parameter["offset"] = location["offset"]
    return description


def compiler_roles(description, role):
    indices = list(dict.fromkeys(call["program"] for call in description["observed_calls"]))
    return {index: role if len(indices) == 1 else f"{role}_{index}" for index in indices}


def _program_template(description, role):
    """Describe every launch and scratch extent; bind addresses in the owner."""
    import struct
    buffers = description["buffers"]
    operands, output, receipt = program_operands(description, role)
    workspace = description.get("workspace_bytes",0)
    for name, buffer in buffers.items():
        if name.startswith("temporary-"):
            operands[name] = ("MOS_TRAINING_WORKSPACE", workspace, None)
            workspace += align(buffer["bytes"])
    symbol = "training_" + role
    roles = compiler_roles(description, description.get("kernel_role",role))
    declarations, launches = [], []
    scalar_formats = dict(i32="<i", u32="<I", i64="<q", u64="<Q", f32="<f", f64="<d")
    vector = lambda values: "{" + ",".join(map(str, values)) + "}"
    for ordinal, call in enumerate(description["observed_calls"]):
        name = f"{symbol}_{ordinal}"
        parameters, bindings = bytearray(call["parameter_bytes"]), []
        for argument in call["parameters"]:
            if "buffer" in argument:
                if argument["bytes"] != 8:
                    raise ValueError("CUDA pointer parameter must occupy its eight-byte ABI slot")
                buffer = argument["buffer"]
                source, offset, dependency = operands[buffer]
                bindings.append((argument["offset"], source, offset + argument["add"],
                    buffers[buffer]["bytes"] - argument["add"], json.dumps(dependency) if dependency else "NULL"))
            else:
                kind = next(key for key in argument if key in scalar_formats)
                value = struct.pack(scalar_formats[kind], argument[kind])
                parameters[argument["offset"]:argument["offset"]+len(value)] = value
        declarations.append("static const struct mos_native_model_op " + name + "_op={.kind=0,.grid=" + vector(call["grid"])
            + ",.block=" + vector(call["block"]) + ",.shared=" + str(call["dynamic_shared"])
            + ",.parameter_bytes=" + str(len(parameters)) + ",.parameters=" + vector(parameters) + "};\n"
            + "static const struct mos_training_program_binding " + name + "_bindings[]={\n"
            + "".join("{%d,%s,%dULL,%dULL,%s},\n" % binding for binding in bindings) + "};\n")
        launches.append("{.role=" + json.dumps(roles[call["program"]]) + ",.op=&" + name
            + "_op,.bindings=" + name + "_bindings,.binding_count=" + str(len(bindings)) + "}")
    declarations.append("static const struct mos_training_launch " + symbol + "_launches[]={\n"
                        + ",\n".join(launches) + "};\n")
    shape = buffers[output]["shape"] if output is not None else [0,0]
    output_bytes = buffers[output]["bytes"] if output is not None else 0
    initializer = ("{.role=" + json.dumps(role) + ",.receipt=" + json.dumps(receipt)
        + ",.launches=" + symbol + "_launches,.launch_count=" + str(len(launches))
        + ",.rows=" + str(shape[0]) + ",.width=" + str(shape[1])
        + ",.output_bytes=" + str(output_bytes) + "ULL,.workspace_bytes=" + str(workspace)
        + "ULL,.mutates=" + str(int(description.get("mutates",False))) + "U}")
    return "".join(declarations), initializer


def emit_programs(programs):
    templates = [_program_template(description, role) for role, description in programs]
    extras = list(dict.fromkeys(kernel for role, description in programs
        if role not in ("post_norm_gradient", "attention_output_gradient")
        for kernel in compiler_roles(description, description.get("kernel_role",role)).values()))
    return ("#define MOS_TRAINING_PROGRAMS " + str(len(templates)) + "U\n"
        + "#define MOS_TRAINING_LAUNCHES " + str(sum(len(d["observed_calls"]) for _,d in programs)) + "U\n"
        + "#define MOS_TRAINING_EXTRA_ROLES " + str(len(extras)) + "U\n"
        + "#define MOS_TRAINING_EXTRA_ROLE_NAMES " + ",".join(map(json.dumps, extras)) + "\n"
        + "".join(declaration for declaration, _ in templates)
        + "static const struct mos_training_program training_programs[]={\n"
        + ",\n".join(initializer for _, initializer in templates) + "};\n")


def prepare_program_catalog(source, catalog, output):
    """Use the current kernel catalog while preserving training weights/ELFs."""
    catalog = Path(catalog)
    kernels = json.loads((catalog / "image.json").read_text())
    prior = json.loads((Path(source) / "image.json").read_text())
    path = catalog / kernels["payload"]["file"]
    modules = [(path, program["offset"], dict(program,
        provenance=dict(catalog_image=str(catalog / "image.json"), producer_commit=kernels["producer_commit"])))
        for program in kernels["layout"]["programs"]]
    return _assemble(source, output, modules, dict(program_catalog=dict(
        image=str(catalog / "image.json"), producer_commit=kernels["producer_commit"],
        configuration_match=prior["configuration"] == kernels["configuration"],
        boundary="Current serving kernels with unchanged training weights and retained derivative programs")))
