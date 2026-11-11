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