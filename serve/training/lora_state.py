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
    if shutil.disk_usage(output.parent).free < 50_000_000_000 + total + (1 << 20):
        raise ValueError("Initial parameter preparation would cross the50GB disk floor")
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


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--snapshot", type=Path, required=True)
    parser.add_argument("--reference-commit", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    from serve.eval.memory import Admission
    from serve.eval.guest import client_affinity

    with Admission(1024, "build"), client_affinity():
        prepare(args.snapshot, args.reference_commit, args.output)
