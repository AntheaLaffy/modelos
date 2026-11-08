"""Pack the retained initial LoRA parameters for owner-held training tensors.

This is CPU input preparation only. It creates no live Job, gradient, GPU
address, launch descriptor or optimizer update, and downloads nothing.
"""

import argparse
import json
from pathlib import Path
import shutil
import struct

from serve.eval.result import source_identity


LAYERS = 28
RANK = 8
PADDED_RANK = 128


def prepare(snapshot, reference_commit, output):
    snapshot, output = Path(snapshot).resolve(), Path(output).resolve()
    if not reference_commit:
        raise ValueError("Initial parameter input requires its producing Git commit")
    with snapshot.open("rb") as stream:
        raw = stream.read(8)
        if len(raw) != 8:
            raise ValueError("Truncated initial safetensors header")
        header_bytes = struct.unpack("<Q", raw)[0]
        if not 0 < header_bytes <= 1 << 20:
            raise ValueError("Oversized initial parameter header")
        header = json.loads(stream.read(header_bytes))
    expected = {}
    for layer in range(LAYERS):
        for target, width in (("q", 2048), ("v", 1024)):
            adapter = f"model.layers.{layer}.self_attn.{target}_proj"
            expected[adapter + ".a"] = (layer, target, "a", [RANK, 1024], [PADDED_RANK, 1024])
            expected[adapter + ".b"] = (layer, target, "b", [width, RANK], [width, PADDED_RANK])
    if set(header) - {"__metadata__"} != set(expected):
        raise ValueError("Initial snapshot must contain exactly112 q/v adapter tensors")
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
                if any(word[0] & 0x7f80 == 0x7f80 for word in struct.iter_unpack("<H", raw)):
                    raise ValueError("Non-finite initial BF16 parameter")
                if matrix == "b" and any(raw):
                    raise ValueError("Initial LoRA B must be zero, as in the pinned reference")
                offset = packed.tell()
                blob = bytearray(padded[0] * padded[1] * 2)
                for row in range(shape[0]):
                    blob[row * padded[1] * 2:row * padded[1] * 2 + shape[1] * 2] = raw[row * shape[1] * 2:(row + 1) * shape[1] * 2]
                packed.write(blob)
                records.append(dict(name=name, layer=layer, target=target, matrix=matrix,
                    dtype="BF16", shape=shape, padded_shape=padded, offset=offset, bytes=len(blob),
                    source_offset=8 + header_bytes + lo, source_bytes=hi - lo,
                    moments=dict(first="separate same-shaped BF16 zero tensor",
                                 second="separate same-shaped BF16 zero tensor")))
            if packed.tell() != total:
                raise ValueError("Unexpected padded initial state extent")
        result = dict(format="modelos-lora-initial-state-v1", producer_commit=source_identity()["commit"],
            reference_snapshot=str(snapshot), reference_producer_commit=reference_commit,
            step=0, rank=RANK, alpha=16, layers=LAYERS, parameters=records,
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
    if not reference_commit:
        raise ValueError("State restoration requires its producing Git commit")
    with snapshot.open("rb") as stream:
        prefix = stream.read(8)
        if len(prefix) != 8:
            raise ValueError("Truncated retained state header")
        header_bytes = struct.unpack("<Q", prefix)[0]
        if not 0 < header_bytes <= 1 << 20:
            raise ValueError("Oversized retained state header")
        header = json.loads(stream.read(header_bytes))
    base = 8 + header_bytes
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
    total = 36700160
    if shutil.disk_usage(output.parent).free < 15_000_000_000 + 3 * total + (1 << 20):
        raise ValueError("Retained state preparation would cross the15GB disk floor")
    output.mkdir(parents=True, exist_ok=False)
    records, nonzero_b = [], 0
    try:
        with snapshot.open("rb") as source, (output / "weights.bin").open("xb") as weights, (output / "moments.bin").open("xb") as moments:
            for layer in range(28):
                for target, width in (("q", 2048), ("v", 1024)):
                    for matrix in ("a", "b"):
                        name = f"model.layers.{layer}.self_attn.{target}_proj.{matrix}"
                        shape = [8, 1024] if matrix == "a" else [width, 8]
                        padded = [128, 1024] if matrix == "a" else [width, 128]
                        step = header[name + ".optimizer_before.step"]
                        if step["dtype"] != "F32" or step["shape"] != []:
                            raise ValueError("Invalid Adam step scalar")
                        source.seek(base + step["data_offsets"][0])
                        if struct.unpack("<f", source.read(4))[0] != 1.0:
                            raise ValueError("Expected Adam state before reference Step1")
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
                            if any(w & 0x7f80 == 0x7f80 for w in words):
                                raise ValueError("Non-finite restored parameter/moment")
                            if kind == "second" and any(w & 0x8000 and w & 0x7fff for w in words):
                                raise ValueError("Negative Adam second moment")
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
            if weights.tell() != total or moments.tell() != 2 * total or not nonzero_b:
                raise ValueError("Incomplete restored state or zero LoRA B stand-in")
        result = dict(format="modelos-lora-state-v1", producer_commit=source_identity()["commit"],
            reference_snapshot=str(snapshot), reference_producer_commit=reference_commit,
            step=1, rank=8, alpha=16, layers=28, parameters=records,
            logical_parameters=1146880, nonzero_b_elements=nonzero_b,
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
    if (state.get("format") not in ("modelos-lora-initial-state-v1", "modelos-lora-state-v1") or state.get("step") not in (0, 1)
            or (state.get("rank"), state.get("alpha"), state.get("layers")) != (8, 16, 28)
            or not state.get("producer_commit") or not state.get("reference_producer_commit")):
        raise ValueError("Unsupported pinned LoRA initializer")
    records = state["parameters"]
    if len(records) != 112:
        raise ValueError("Initial LoRA initializer requires112 parameters")
    cursor = 0
    for i, row in enumerate(records):
        layer, within = divmod(i, 4)
        target, matrix = ("q", "v")[within // 2], ("a", "b")[within % 2]
        width = 2048 if target == "q" else 1024
        shape = [8, 1024] if matrix == "a" else [width, 8]
        padded = [128, 1024] if matrix == "a" else [width, 128]
        size = padded[0] * padded[1] * 2
        if (row.get("name") != f"model.layers.{layer}.self_attn.{target}_proj.{matrix}"
                or (row.get("layer"), row.get("target"), row.get("matrix")) != (layer, target, matrix)
                or row.get("shape") != shape or row.get("padded_shape") != padded
                or row.get("dtype") != "BF16" or row.get("offset") != cursor
                or row.get("bytes") != size):
            raise ValueError("Different initial LoRA parameter layout")
        if state["step"] == 1:
            for j, kind in enumerate(("first", "second")):
                moment = row["moments"][kind]
                if moment["offset"] != 2 * cursor + j * size or moment["bytes"] != size:
                    raise ValueError("Different restored Adam moment layout")
        cursor += size
    payload = directory / state["payload"]["file"]
    if payload.parent != directory or state["payload"]["bytes"] != cursor or payload.stat().st_size != cursor:
        raise ValueError("Different initial LoRA payload extent")
    # Check streamed rows again at the build boundary. This is semantic input
    # validation, without loading the whole payload or computing a digest.
    nonzero_b = 0
    with payload.open("rb") as stream:
        for row in records:
            logical, padded = row["shape"], row["padded_shape"]
            for r in range(padded[0]):
                raw = stream.read(padded[1] * 2)
                if len(raw) != padded[1] * 2:
                    raise ValueError("Truncated initial LoRA row")
                if any(word[0] & 0x7f80 == 0x7f80 for word in struct.iter_unpack("<H", raw)):
                    raise ValueError("Non-finite initial LoRA row")
                used = logical[1] * 2 if r < logical[0] else 0
                if any(raw[used:]) or (state["step"] == 0 and row["matrix"] == "b" and any(raw)):
                    raise ValueError("Changed zero padding or initial LoRA B")
                if row["matrix"] == "b":
                    nonzero_b += sum(bool(w & 0x7fff) for (w,) in struct.iter_unpack("<H", raw))
    moment_payload = None
    if state["step"] == 1:
        moment_payload = directory / state["optimizer_payload"]["file"]
        if (not nonzero_b or moment_payload.parent != directory
                or state["optimizer_payload"]["bytes"] != 2 * cursor
                or moment_payload.stat().st_size != 2 * cursor):
            raise ValueError("Missing real nonzero adapter/Adam state")
        with moment_payload.open("rb") as stream:
            for row in records:
                logical, padded = row["shape"], row["padded_shape"]
                for kind in ("first", "second"):
                    for r in range(padded[0]):
                        raw = stream.read(padded[1] * 2)
                        if len(raw) != padded[1] * 2:
                            raise ValueError("Truncated restored moment row")
                        words = [w for (w,) in struct.iter_unpack("<H", raw)]
                        if any(w & 0x7f80 == 0x7f80 for w in words):
                            raise ValueError("Non-finite restored moment row")
                        if kind == "second" and any(w & 0x8000 and w & 0x7fff for w in words):
                            raise ValueError("Negative restored second moment")
                        used = logical[1] * 2 if r < logical[0] else 0
                        if any(raw[used:]):
                            raise ValueError("Changed restored moment padding")
    probe = None
    if forward is not None:
        from serve.training.reference import recipe
        meta_path, loss_path = Path(forward["reference"]), Path(forward["loss_reference"])
        meta, losses = json.loads(meta_path.read_text()), json.loads(loss_path.read_text())
        inputs = json.loads((meta_path.parent / "inputs.json").read_text())
        settings = recipe()
        reference_observations = dict(input_settings_match=meta["settings"] == settings,
            loss_settings_match=losses["settings"] == settings, reference_completed=losses.get("pass_"),
            producer_match=forward.get("producer_commit") == state["reference_producer_commit"],
            loss_steps=len(losses["losses"]))
        for name in ("input_ids", "labels"):
            rows = inputs[name]
            if (len(rows) != 1 or len(rows[0]) != 64
                    or any(type(x) is not int or not 0 <= x < 151936 for x in rows[0])):
                raise ValueError("Invalid training forward token shape")
        reference_observations["labels_shift_match"] = inputs["labels"][0][:-1] == inputs["input_ids"][0][1:]
        probe = dict(reference=str(meta_path), input_producer_commit=meta["producer_commit"],
            loss_reference=str(loss_path), reference_producer_commit=forward["producer_commit"],
            input_ids=inputs["input_ids"][0], labels=inputs["labels"][0],
            initial_loss=losses["losses"][state["step"]], reference_step=state["step"], activations=True,
            tolerance=settings["loss_tolerance"], reference_observations=reference_observations,
            boundary="actual combined LoRA forward on retained state; host-computed diagnostic loss only, no native training transition/backward/optimizer")
    if probe and forward.get("loss_gradient"):
        from serve.training.loss_image import qualified
        gradient = forward["loss_gradient"]
        evidence = qualified(Path(gradient["compiled"]))
        logits = Path(gradient["logits"])

        probe["loss_gradient"] = dict(compiled=gradient["compiled"], logits=str(logits),
            producer_commit=evidence["producer_commit"], tolerance=evidence["comparison"]["tolerance"],
            labels_match=evidence["labels"] == probe["labels"])
    for name in ("head_gradient", "norm_gradient", "down_gradient", "silu_gradient", "gate_up_gradient", "post_norm_gradient"):
        if probe and forward.get(name):
            probe[name] = dict(forward[name])
    header.write_text("#define MOS_TRAINING_PARAMETERS 112U\n"
        "extern const u8 mos_training_initial_weights[], mos_training_initial_weights_end[];\n"
        "static const struct mos_training_initial_parameter training_initial_parameters[]={\n"
        + "".join("{%dULL,%dULL},\n" % (r["offset"], r["bytes"]) for r in records)
        + "};\n#define MOS_TRAINING_RESTORE_STEP " + str(state["step"]) + "U\n"
        + ("extern const u8 mos_training_moments[], mos_training_moments_end[];\n" if moment_payload else "")
        + ("#define MOS_TRAINING_FORWARD 1U\nstatic const u32 training_forward_ids[]={"
           + ",".join(map(str, probe["input_ids"])) + "};\nstatic const u64 training_forward_labels[]={"
           + ",".join(map(str, probe["labels"])) + "};\n" if probe else "#define MOS_TRAINING_FORWARD 0U\n"))
    if probe and probe.get("post_norm_gradient"):
        from serve.training.loss_image import emit_program_template
        description = json.loads((Path(probe["post_norm_gradient"]["compiled"]) / "post_norm.json").read_text())
        with header.open("a") as stream:
            stream.write(emit_program_template(description))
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
        reference_producer_commit=state["reference_producer_commit"], parameters=112,
        padded_weight_bytes=cursor, optimizer_step=state["step"], restored_moment_bytes=2 * cursor if moment_payload else 0, forward=probe, boundary="linked immutable initializer; owner copies into336 persistent Tensor objects and binds Job; no Step/loss qualification")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--snapshot", type=Path, required=True)
    parser.add_argument("--step", type=int, choices=(0, 1), default=0)
    parser.add_argument("--reference-commit", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    from serve.eval.memory import Admission
    from serve.eval.guest import client_affinity

    with Admission(1024, "build"), client_affinity():
        (prepare_step if args.step == 1 else prepare)(args.snapshot, args.reference_commit, args.output)
