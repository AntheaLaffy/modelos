"""Pack the retained initial LoRA parameters for owner-held training tensors.

This is CPU input preparation only. It creates no live Job, gradient, GPU
address, launch descriptor or optimizer update, and downloads nothing.
"""

import argparse
import json
from pathlib import Path
import shutil
import struct

from eval.result import source_identity


RANK = 8
PADDED_RANK = 128


def geometry(header):
    """Layers, hidden width and q/v widths, read from the adapter names."""
    adapters = {}
    for name, row in header.items():
        if name == "__metadata__":
            continue
        parts = name.split(".")
        if len(parts) < 6 or parts[0] != "model" or parts[1] != "layers" or parts[3] != "self_attn":
            continue
        target = parts[4].removesuffix("_proj")
        if not parts[4].endswith("_proj") or target not in ("q", "v"):
            continue
        adapters.setdefault(int(parts[2]), {})[target] = row["shape"]
    if not adapters:
        raise ValueError("No q/v LoRA adapters in the retained state")
    layers = sorted(adapters)
    if layers != list(range(len(layers))):
        raise ValueError("Non-contiguous LoRA layer names")
    for rows in adapters.values():
        if set(rows) != {"q", "v"}:
            raise ValueError("A layer lacks its q or v adapter")
    widths = {target: max(rows[target][0] for rows in adapters.values()) for target in ("q", "v")}
    return len(layers), widths["q"], widths["v"]


def prepare(snapshot, reference_commit, output):
    snapshot, output = Path(snapshot).resolve(), Path(output).resolve()
    with snapshot.open("rb") as stream:
        raw = stream.read(8)
        if len(raw) != 8:
            raise ValueError("Truncated initial safetensors header")
        header_bytes = struct.unpack("<Q", raw)[0]
        if not 0 < header_bytes <= snapshot.stat().st_size - 8:
            raise ValueError("Initial parameter header exceeds its file")
        header = json.loads(stream.read(header_bytes))
    layers, q_width, v_width = geometry(header)
    hidden = header[f"model.layers.0.self_attn.q_proj.a"]["shape"][1]
    expected = {}
    for layer in range(layers):
        for target, width in (("q", q_width), ("v", v_width)):
            adapter = f"model.layers.{layer}.self_attn.{target}_proj"
            expected[adapter + ".a"] = (layer, target, "a", [RANK, hidden], [PADDED_RANK, hidden])
            expected[adapter + ".b"] = (layer, target, "b", [width, RANK], [width, PADDED_RANK])
    source_bytes = snapshot.stat().st_size - 8 - header_bytes
    intervals = []
    for name, (_, _, _, shape, _) in expected.items():
        row = header[name]
        lo, hi = row["data_offsets"]
        if (row["dtype"] != "BF16" or row["shape"] != shape or type(lo) is not int
                or type(hi) is not int or lo < 0 or hi > source_bytes
                or hi - lo != shape[0] * shape[1] * 2):
            raise ValueError("Invalid initial parameter extent: " + name)
        intervals.append((lo, hi))
    intervals.sort()
    if intervals[0][0] != 0 or intervals[-1][1] != source_bytes or any(
            left[1] != right[0] for left, right in zip(intervals, intervals[1:])):
        raise ValueError("Missing, overlapping or trailing initial parameter bytes")
    total = sum(padded[0] * padded[1] * 2 for *_, padded in expected.values())
    if shutil.disk_usage(output.parent).free < 15_000_000_000 + total + (1 << 20):
        raise ValueError("Initial parameter preparation would cross the15GB disk floor")
    output.mkdir(parents=True, exist_ok=False)
    records = []
    try:
        with snapshot.open("rb") as source, (output / "weights.bin").open("xb") as packed:
            for name, (layer, target, matrix, shape, padded) in expected.items():
                lo, hi = header[name]["data_offsets"]
                source.seek(8 + header_bytes + lo)
                raw = source.read(hi - lo)
                if len(raw) != hi - lo:
                    raise ValueError("Truncated initial parameter: " + name)
                words = [word for (word,) in struct.iter_unpack("<H", raw)]
                numeric = dict(nonfinite_elements=sum(w & 0x7f80 == 0x7f80 for w in words),
                               nonzero_elements=sum(bool(w & 0x7fff) for w in words))
                offset = packed.tell()
                blob = bytearray(padded[0] * padded[1] * 2)
                for row in range(shape[0]):
                    blob[row * padded[1] * 2:row * padded[1] * 2 + shape[1] * 2] = raw[row * shape[1] * 2:(row + 1) * shape[1] * 2]
                packed.write(blob)
                records.append(dict(name=name, layer=layer, target=target, matrix=matrix,
                    dtype="BF16", shape=shape, padded_shape=padded, offset=offset, bytes=len(blob),
                    source_offset=8 + header_bytes + lo, source_bytes=hi - lo,
                    numeric_observations=numeric, moments=dict(first="separate same-shaped BF16 zero tensor",
                                 second="separate same-shaped BF16 zero tensor")))
        result = dict(format="modelos-lora-initial-state-v1", producer_commit=source_identity()["commit"],
            reference_snapshot=str(snapshot), reference_producer_commit=reference_commit,
            step=0, rank=RANK, alpha=16, layers=layers, parameters=records,
            logical_parameters=sum(r["shape"][0] * r["shape"][1] for r in records),
            payload=dict(file="weights.bin", bytes=total), padding="exact BF16 zero",
            boundary="CPU input layout for112 initial weight tensors and separate zero moment initializers; no live Job/GPU execution, gradient objects or loss qualification")
        (output / "state.json").write_text(json.dumps(result, indent=2) + "\n")
        return result
    except BaseException:
        shutil.rmtree(output)
        raise



def prepare_step(snapshot, reference_commit, output):
    """Restore the retained state before reference Step1, including Adam.

    These weights/moments were produced by stock PyTorch. This is a nonzero
    combined-forward gate, never a claim of a native optimizer transition.
    """
    snapshot, output = Path(snapshot).resolve(), Path(output).resolve()
    with snapshot.open("rb") as stream:
        prefix = stream.read(8)
        if len(prefix) != 8:
            raise ValueError("Truncated retained state header")
        header_bytes = struct.unpack("<Q", prefix)[0]
        if not 0 < header_bytes <= snapshot.stat().st_size - 8:
            raise ValueError("Retained state header exceeds its file")
        header = json.loads(stream.read(header_bytes))
    base = 8 + header_bytes
    layers, widths = geometry(header)
    hidden = header["model.layers.0.self_attn.q_proj.a"]["shape"][1]
    source_bytes = snapshot.stat().st_size - base
    intervals = []
    for name, row in header.items():
        if name == "__metadata__":
            continue
        lo, hi = row["data_offsets"]
        size = {"BF16": 2, "F32": 4}.get(row["dtype"])
        elements = 1
        for dim in row["shape"]:
            if type(dim) is not int or dim <= 0:
                raise ValueError("Invalid retained state dimension")
            elements *= dim
        if (size is None or type(lo) is not int or type(hi) is not int
                or lo < 0 or hi > source_bytes or hi - lo != elements * size):
            raise ValueError("Invalid retained state extent")
        intervals.append((lo, hi))
    intervals.sort()
    if (not intervals or intervals[0][0] != 0 or intervals[-1][1] != source_bytes
            or any(a[1] != b[0] for a, b in zip(intervals, intervals[1:]))):
        raise ValueError("Overlapping, missing or trailing retained state bytes")
    total = sum(
        (PADDED_RANK * hidden if matrix == "a" else width * PADDED_RANK) * 2
        for _ in range(layers) for width in widths.values() for matrix in ("a", "b")
    )
    if shutil.disk_usage(output.parent).free < 15_000_000_000 + 3 * total + (1 << 20):
        raise ValueError("Retained state preparation would cross the15GB disk floor")
    output.mkdir(parents=True, exist_ok=False)
    records, nonzero_b, optimizer_steps = [], 0, {}
    try:
        with snapshot.open("rb") as source, (output / "weights.bin").open("xb") as weights, (output / "moments.bin").open("xb") as moments:
            for layer in range(layers):
                for target, width in (("q", widths["q"]), ("v", widths["v"])):
                    for matrix in ("a", "b"):
                        name = f"model.layers.{layer}.self_attn.{target}_proj.{matrix}"
                        shape = [RANK, hidden] if matrix == "a" else [width, RANK]
                        padded = [PADDED_RANK, hidden] if matrix == "a" else [width, PADDED_RANK]
                        step = header[name + ".optimizer_before.step"]
                        if step["dtype"] != "F32" or step["shape"] != []:
                            raise ValueError("Invalid Adam step scalar")
                        source.seek(base + step["data_offsets"][0])
                        optimizer_steps[name] = struct.unpack("<f", source.read(4))[0]
                        row = dict(name=name, layer=layer, target=target, matrix=matrix,
                            shape=shape, padded_shape=padded, dtype="BF16", moments={})
                        for kind, suffix, sink in (("weight", ".before", weights),
                                ("first", ".optimizer_before.exp_avg", moments),
                                ("second", ".optimizer_before.exp_avg_sq", moments)):
                            tensor = header[name + suffix]
                            lo, hi = tensor["data_offsets"]
                            if tensor["dtype"] != "BF16" or tensor["shape"] != shape:
                                raise ValueError("Different restored parameter/moment shape")
                            source.seek(base + lo)
                            raw = source.read(hi - lo)
                            if len(raw) != hi - lo:
                                raise ValueError("Truncated restored parameter/moment")
                            words = [word for (word,) in struct.iter_unpack("<H", raw)]
                            row.setdefault("numeric_observations", {})[kind] = dict(
                                nonfinite_elements=sum(w & 0x7f80 == 0x7f80 for w in words),
                                negative_elements=sum(bool(w & 0x8000 and w & 0x7fff) for w in words))
                            if matrix == "b" and kind == "weight":
                                nonzero_b += sum(bool(w & 0x7fff) for w in words)
                            blob = bytearray(padded[0] * padded[1] * 2)
                            for r in range(shape[0]):
                                blob[r * padded[1] * 2:r * padded[1] * 2 + shape[1] * 2] = raw[r * shape[1] * 2:(r + 1) * shape[1] * 2]
                            record = dict(offset=sink.tell(), bytes=len(blob), source_offset=base + lo, source_bytes=hi - lo)
                            sink.write(blob)
                            if kind == "weight":
                                row.update(record)
                            else:
                                row["moments"][kind] = record
                        records.append(row)
        result = dict(format="modelos-lora-state-v1", producer_commit=source_identity()["commit"],
            reference_snapshot=str(snapshot), reference_producer_commit=reference_commit,
            step=1, rank=RANK, alpha=16, layers=layers, parameters=records,
            logical_parameters=sum(r["shape"][0] * r["shape"][1] for r in records),
            nonzero_b_elements=nonzero_b, optimizer_step_observations=optimizer_steps,
            payload=dict(file="weights.bin", bytes=total),
            optimizer_payload=dict(file="moments.bin", bytes=2 * total), padding="exact BF16 zero",
            boundary="Retained PyTorch state before Step1:112 nonzero-adapter weight inputs and224 real Adam moment inputs; restoration only, zero native optimizer transitions")
        (output / "state.json").write_text(json.dumps(result, indent=2) + "\n")
        return result
    except BaseException:
        shutil.rmtree(output)
        raise


def emit(directory, output, forward=None):
    """Link small immutable initial weights into the one EFI Image.

    The native ModelImage stays unchanged: a code-only build can retain the
    existing NVMe disk. Each Instance copies these bytes into separate mutable
    Tensor objects; the linked source is never optimizer storage.
    """
    output = Path(output)
    header = output / "training-state-data.h"
    if directory is None:
        header.write_text("#define MOS_TRAINING_PARAMETERS 0U\n#define MOS_TRAINING_FORWARD 0U\n")
        return None
    directory = Path(directory).resolve()
    state = json.loads((directory / "state.json").read_text())
    records = state["parameters"]
    payload = directory / state["payload"]["file"]
    payload_bytes = payload.stat().st_size
    cursor = sum(row["bytes"] for row in records)
    weight_bytes = cursor
    # The linked bytes cross into native address arithmetic. Bound each extent
    # against its actual file; model geometry and numeric contents are data.
    for row in records:
        offset, size = row["offset"], row["bytes"]
        if offset < 0 or size < 0 or offset > payload_bytes or size > payload_bytes - offset:
            raise ValueError("LoRA parameter exceeds linked payload: " + row["name"])
    moment_payload = None
    if state.get("optimizer_payload"):
        moment_payload = directory / state["optimizer_payload"]["file"]
        moment_bytes = moment_payload.stat().st_size
        # Native Adam storage follows each packed weight's two same-sized
        # extents. Numeric contents and padding do not affect address safety.
        if moment_bytes < 2 * cursor:
            raise ValueError("Linked Adam payload is shorter than its weight-paired extents")
        for row in records:
            for kind in ("first", "second"):
                moment = row["moments"][kind]
                offset, size = moment["offset"], moment["bytes"]
                if offset < 0 or size < 0 or offset > moment_bytes or size > moment_bytes - offset:
                    raise ValueError("Adam moment exceeds linked payload: " + row["name"] + "." + kind)
    probe = None
    if forward is not None:
        from kernels.capture.training.reference import recipe
        meta_path, loss_path = Path(forward["reference"]), Path(forward["loss_reference"])
        meta, losses = json.loads(meta_path.read_text()), json.loads(loss_path.read_text())
        inputs = json.loads((meta_path.parent / "inputs.json").read_text())
        settings = recipe()
        reference_observations = dict(input_settings_match=meta["settings"] == settings,
            loss_settings_match=losses["settings"] == settings, reference_completed=losses.get("pass_"),
            producer_match=forward.get("producer_commit") == state["reference_producer_commit"],
            loss_steps=len(losses["losses"]))
        reference_observations["token_rows"] = {
            name: [len(row) for row in inputs[name]] for name in ("input_ids", "labels")}
        # The selected forward recipe consumes this many linked IDs/labels;
        # prevent native readers from walking beyond either emitted array.
        if any(len(inputs[name][0]) < settings["sequence"] for name in ("input_ids", "labels")):
            raise ValueError("Linked training token array is shorter than the selected forward extent")
        reference_observations["labels_shift_match"] = inputs["labels"][0][:-1] == inputs["input_ids"][0][1:]
        probe = dict(reference=str(meta_path), input_producer_commit=meta["producer_commit"],
            loss_reference=str(loss_path), reference_producer_commit=forward["producer_commit"],
            input_ids=inputs["input_ids"][0], labels=inputs["labels"][0],
            initial_loss=losses["losses"][state["step"]], reference_step=state["step"], activations=True,
            tolerance=settings["loss_tolerance"], reference_observations=reference_observations,
            boundary="actual combined LoRA forward on retained state; host-computed diagnostic loss only, no native training transition/backward/optimizer")
    if probe and forward.get("loss_gradient"):
        from kernels.capture.training.loss_image import qualified
        gradient = forward["loss_gradient"]
        evidence = qualified(Path(gradient["compiled"]))
        logits = Path(gradient["logits"])

        probe["loss_gradient"] = dict(compiled=gradient["compiled"], logits=str(logits),
            producer_commit=evidence["producer_commit"], tolerance=evidence["comparison"]["tolerance"],
            labels_match=evidence["labels"] == probe["labels"])
    for name in ("head_gradient", "norm_gradient", "down_gradient", "silu_gradient", "gate_up_gradient", "post_norm_gradient", "attention_output_gradient", "attention_gradient", "qk_norm_rope_gradient", "qkv_projection_gradient", "layer_gradient", "backbone_gradient"):
        if probe and forward.get(name):
            probe[name] = dict(forward[name])
    if probe and forward.get("optimizer"):
        probe["optimizer"]=dict(forward["optimizer"])
    if probe and forward.get("attention_inputs"):
        image_path = Path(forward["attention_inputs"]["image"])
        image = json.loads(image_path.read_text())
        geometry = image["configuration"]
        rows = len(probe["input_ids"])
        q_heads, kv_heads, head_dim = (geometry[key] for key in
            ("num_attention_heads", "num_key_value_heads", "head_dim"))
        probe["attention_inputs"] = dict(image=str(image_path),
            image_producer_commit=image["producer_commit"], rows=rows,
            query_heads=q_heads, key_value_heads=kv_heads, head_dim=head_dim,
            views=[dict(name="qkv", source="MOS_TRAINING_FORWARD_QKV", rows=rows,
                        width=(q_heads+2*kv_heads)*head_dim, bytes=rows*(q_heads+2*kv_heads)*head_dim*2),
                   dict(name="attention", source="MOS_TRAINING_FORWARD_ATTENTION", rows=rows,
                        width=q_heads*head_dim, bytes=rows*q_heads*head_dim*2)])
        packed_bytes=rows*(q_heads+2*kv_heads)*head_dim*2
        layer=geometry["num_hidden_layers"]-1
        padded_rank=next(record["padded_shape"][0] for record in records if record["matrix"]=="a")
        layer_bytes=rows*(geometry["hidden_size"]+2*padded_rank)*2
        probe["attention_inputs"]["qkv_layer_bytes"]=packed_bytes
        probe["attention_inputs"]["views"].append(dict(name="raw_qkv",source="MOS_TRAINING_TAPE",
            rows=rows,width=(q_heads+2*kv_heads)*head_dim,bytes=packed_bytes,
            offset=geometry["num_hidden_layers"]*layer_bytes+layer*packed_bytes))
        saved=[];cursor=0
        for name,width in (("input_hidden",geometry["hidden_size"]),("input_residual",geometry["hidden_size"]),
            ("post_hidden",geometry["hidden_size"]),("post_residual",geometry["hidden_size"]),
            ("gate_up",2*geometry["intermediate_size"]),("rotated_qkv",(q_heads+2*kv_heads)*head_dim),("attention",q_heads*head_dim)):
            size=rows*width*2
            saved.append(dict(name=name,offset=cursor,bytes=size,shape=[rows,width]))
            cursor=(cursor+size+4095)&~4095
        saved_offset=geometry["num_hidden_layers"]*(layer_bytes+packed_bytes)
        probe["attention_inputs"]["saved_layout"]=dict(layer_bytes=cursor,offset=saved_offset,views=saved,
            boundary="Per-layer native forward operands. Layer zero has no pre-add input_hidden; its adjoint does not consume that slot.")
        probe["attention_inputs"]["views"].extend([
            dict(name="raw_qkv_layers",source="MOS_TRAINING_TAPE",rows=geometry["num_hidden_layers"]*rows,width=(q_heads+2*kv_heads)*head_dim,
                bytes=geometry["num_hidden_layers"]*packed_bytes,offset=geometry["num_hidden_layers"]*layer_bytes),
            dict(name="saved_layers",source="MOS_TRAINING_TAPE",rows=1,width=geometry["num_hidden_layers"]*cursor//2,
                bytes=geometry["num_hidden_layers"]*cursor,offset=saved_offset)])
    header.write_text(f"#define MOS_TRAINING_PARAMETERS {len(records)}U\n"
        "extern const u8 mos_training_initial_weights[], mos_training_initial_weights_end[];\n"
        "static const struct mos_training_initial_parameter training_initial_parameters[]={\n"
        + "".join("{%dULL,%dULL},\n" % (r["offset"], r["bytes"]) for r in records)
        + "};\n#define MOS_TRAINING_RESTORE_STEP " + str(state["step"]) + "U\n"
        + ("extern const u8 mos_training_moments[], mos_training_moments_end[];\n" if moment_payload else "")
        + ("#define MOS_TRAINING_FORWARD 1U\nstatic const u32 training_forward_ids[]={"
           + ",".join(map(str, probe["input_ids"])) + "};\nstatic const u64 training_forward_labels[]={"
           + ",".join(map(str, probe["labels"])) + "};\n" if probe else "#define MOS_TRAINING_FORWARD 0U\n"))
    if probe:
        from kernels.capture.training.loss_image import emit_programs, program_description
        programs = []
        for name, description in (("post_norm_gradient", "post_norm.json"),
                                  ("attention_output_gradient", "output.json"),
                                  ("attention_gradient", "attention.json"),
                                  ("qk_norm_rope_gradient", "qk_norm_rope.json"),
                                  ("qkv_projection_gradient", "qkv.json"),
                                  ("layer_gradient", "layer.json")):
            if probe.get(name):
                programs.append(({"attention_gradient":"attention_backward","layer_gradient":"layer_backward"}.get(name,name), program_description(probe[name]["compiled"], description)))
        if probe.get("backbone_gradient"):
            from kernels.capture.training.backbone import native_programs
            programs.extend(native_programs(probe["backbone_gradient"]["compiled"]))
        if probe.get("optimizer"):
            from kernels.capture.training.optimizer import native_programs as optimizer_programs
            programs.extend(optimizer_programs(probe['optimizer']['compiled'],probe['optimizer']['backbone']))
        if programs:
            with header.open("a") as stream:
                stream.write(emit_programs(programs))
    if probe and probe.get("attention_inputs"):
        views = probe["attention_inputs"]["views"]
        saved=probe["attention_inputs"]["saved_layout"]
        tape_initializer="{.layer_bytes=%dULL," % saved["layer_bytes"]+",".join(".%s={%dULL,%dULL}" % (view["name"],view["offset"],view["bytes"]) for view in saved["views"])+"}"
        with header.open("a") as stream:
            stream.write("#define MOS_TRAINING_LAYER_TAPE "+tape_initializer+"\n"
                +f"#define MOS_TRAINING_VIEWS {len(views)}U\n"
                f"#define MOS_TRAINING_QKV_LAYER_BYTES {probe['attention_inputs']['qkv_layer_bytes']}ULL\n"
                "static const struct mos_training_view training_views[]={\n"
                + "".join('{"%s",%s,%d,%d,%dULL,%dULL},\n' %
                    (view["name"], view["source"], view["rows"], view["width"], view["bytes"], view.get("offset",0)) for view in views)
                + "};\n")
    assembly = output / "training-state.S"
    assembly.write_text('.section .rodata.mos_training,"a",@progbits\n.balign 4096\n'
        '.global mos_training_initial_weights, mos_training_initial_weights_end\n'
        'mos_training_initial_weights:\n.incbin ' + json.dumps(str(payload))
        + '\nmos_training_initial_weights_end:\n'
        + ('.balign 4096\n.global mos_training_moments, mos_training_moments_end\n'
           'mos_training_moments:\n.incbin ' + json.dumps(str(moment_payload))
           + '\nmos_training_moments_end:\n' if moment_payload else '')
        + '.section .note.GNU-stack,"",@progbits\n')
    return dict(directory=str(directory), producer_commit=state["producer_commit"],
        reference_producer_commit=state["reference_producer_commit"], parameters=len(records),
        padded_weight_bytes=weight_bytes, optimizer_step=state["step"], restored_moment_bytes=2 * weight_bytes if moment_payload else 0, forward=probe, boundary="linked immutable initializer; owner copies weight/moment inputs into persistent Tensor objects and binds Job; no Step/loss qualification")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--snapshot", type=Path, required=True)
    parser.add_argument("--step", type=int, choices=(0, 1), default=0)
    parser.add_argument("--reference-commit", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    from eval.memory import Admission
    from eval.guest import client_affinity

    with Admission(1024, "build"), client_affinity():
        (prepare_step if args.step == 1 else prepare)(args.snapshot, args.reference_commit, args.output)
