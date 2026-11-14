"""The one compile-time header a native build generates for the captured-restore path.

`serve/platform/restore.c` is compiled into every image. Its channel
aliases, token handoff and doorbell are read only when no native context
exists: `m3_generic_start` returns through `native_context_start` first. A
build whose `gpu_path` is native therefore needs the header to exist with the
right types and sizes, not to carry another model's captured channel
addresses.

`state-data.h` and `family-data.h` are not like this: the compiled generic
engine reads their tables at run time through `serve/gpu-l1/generic/engine.h`
(`generic_programs[]`, `state_submissions[]`, `state_copy_host_chunk`), so
those two still come from the captured input.
"""

from pathlib import Path


def binding(manifest, header, output, *, training=False, captured=False):
    """Only old v2/paired training inputs need a compiled compatibility table.

    A v3 external source carries no model shape, identity, expected bytes or
    semantic tables in the kernel. The owner discovers them on activation.
    """
    from serve.image.native_image import HEADER, emit_header
    values = HEADER.unpack(header)
    if values[0] != b"MOSNAT01" or values[1] not in (2, 3):
        raise ValueError("Unsupported native input binding")
    output = Path(output)
    if values[1] == 3:
        if training:
            raise ValueError("Paired training requires its explicit legacy descriptor")
        output.write_text("/* Model metadata is read from the selected v3 disk. */\n"
                          "#define MOS_NATIVE_RUNTIME_ONLY 1\n")
        return "runtime-directory"
    emit_header(manifest, output)
    with output.open("a") as stream:
        if captured:
            stream.write("#define MOS_CAPTURED_KV_SLOTS (64U*1152U+1U)\n")
        stream.write(f"static const u8 native_expected_header[{HEADER.size}]={{" +
                     ",".join(map(str, header)) + "};\n")
    return "legacy-v2"


def bringup_aliases(allocations, resources):
    """Zeroed alias/token tables that match the compiled-in state tables.

    restore.c asserts the alias table matches `state_allocations` and the
    token table matches `state_resources`. A native context start returns
    before either is read, so only their sizes matter.
    """
    return (
        "/* Native builds start from the boot's own channels. */\n"
        "static const struct m3_alias m3_aliases[]={"
        + ",".join("{0ULL,0ULL,0}" for _ in range(allocations)) + "};\n"
        "static const u32 m3_tokens[]={"
        + ",".join("0U" for _ in range(resources)) + "};\n"
        "static const u64 m3_doorbell=0ULL;\n"
    )
