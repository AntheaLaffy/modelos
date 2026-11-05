# SPDX-License-Identifier: MIT
"""Compile the paired bring-up recorder's CPU aliases; never copy C sources."""

import importlib.util
import struct
from pathlib import Path


def generate(capture: Path, output: Path) -> None:
    source = Path(__file__).resolve().parents[1] / "hw/m3/compile_boot.py"
    spec = importlib.util.spec_from_file_location("modelos_bringup_records", source)
    reader = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(reader)
    observed = []
    for side in ["a", "b"]:
        rows = [
            (address, kind, data)
            for _, _, address, kind, data in reader.records(capture / side / "tape.bin")
            if kind in (39, 40)
        ]
        observed.append(rows)
    if observed[0] != observed[1]:
        raise ValueError("Bring-up CPU aliases/channel tokens differ between captures")
    aliases, tokens, context = {}, {}, None
    for address, kind, data in observed[0]:
        if kind == 39:
            index, offset, size, cls = struct.unpack("<4Q", data)
            if offset or index in aliases or not size:
                raise ValueError("Fragmented or empty CPU alias needs an explicit range mapper")
            aliases[index] = address, size, cls
        elif address == 0:
            context = struct.unpack("<4Q", data)
        else:
            tokens[address - 1] = struct.unpack("<3Q", data)[2]
    if (
        not context
        or sorted(aliases) != list(range(context[2]))
        or sorted(tokens) != list(range(context[3]))
    ):
        raise ValueError("Incomplete bring-up CPU alias/channel metadata")
    rows = ",\n".join("{%dULL,%dULL,%d}" % aliases[i] for i in range(len(aliases)))
    output.write_text(
        "/* Generated from two identical bring-up recordings. */\n"
        "static const struct m3_alias m3_aliases[]={" + rows + "};\n"
        "static const NvU32 m3_tokens[]={"
        + ",".join(str(tokens[i]) + "U" for i in range(len(tokens)))
        + "};\n"
        "static const u64 m3_doorbell=" + str(context[0]) + "ULL;\n"
    )
