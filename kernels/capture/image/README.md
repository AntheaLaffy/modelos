# Image input serializers

The public offline interface is `modelos capture`; `tools/build.py` consumes
the selected `inputs.json`. Runtime readers and activation live in `os/image`.
In-place named-record publication always re-encodes the current directory,
including when the record contents have not changed.

`initializers` binds Tensor sources; `code_banks` admits original code banks;
`program_templates` describes original QMD/PB templates; `semaphores` lowers
declared dependencies. `tokenizer_import` reads original model metadata.
One native Program format serves all Qwen3 Images; there is no second paged producer.
`entry_library` admits observed ELF entries without packing captured arguments.
The model/family/origin identifiers in their data remain the producer's own.

Dependencies are the original immutable checkpoint/capture inputs and the
sole canonical build directory. The Flash weight pack stays readonly beside
its small cold-parts disk. The canonical system publisher produces one GPT/ESP;
its transient raw writer input is removed before publication.

Metadata checks are in `tests/` and `kernels/capture/offload/test_*.py`.
The explicit `rebuild.json` recipe drives full byte reconstruction without
publishing another Image; its receipt grants no inference or performance result.

`flash-source.json` declares Flash's source-only cold inputs for the existing
262,144-token, one-slot configuration, matching the checkpoint's native GGUF
context and the retained Strata configuration: original pack/catalogue,
registered kernels and prompt budget. The activation leases driver windows and binds them into the
entry constants; captured Images retain their original Context for replay.
`modelos capture flash` consumes the source recipe without a capture
manifest, opaque Programs, control banks or saved State. Optional draft-head rows
are copied unchanged into the initialization payload and loaded in one span.
After changing the architecture record layout, rerun `modelos capture flash`
with the same source recipe and publish its initializer into the existing parts
disk. The factory retirement test reads that producer's initializer under
`{build}/capture/flash-source/`. The installed-disk activation test in `tests/flash_validate.rs` reads those
published declarations directly, including connected layer ports, the native
window and Commit layout. Replay fixtures regenerate graph declarations in
memory and therefore do not exercise the installed disk's publication.
Publish those cold inputs with `modelos capture parts --weights PACK
--initializer INITIALIZER --output DIRECTORY`. Omit `--programs` for a native
graph; retained captured Images can still supply their opaque Program payload.
`rebuild.json` retains the captured recipe used by the replay host fixtures.
Replay fixtures read `{cache}/flash-live8-captured/flash-parts.raw` and its
`rebuild.json`, regenerated from that recipe through the current producers.
Both producers publish Live v8 with the same slot/window/input/append layout;
native input extents have zero addresses until activation binds their storage.
Both captured and composed inputs contain v6 weight declarations (Tensor tags
and byte offsets) and a v7 prompt with its explicit native launch geometry, including
an empty native table when unused. No runtime reader accepts older formats.
The archived parts and receipts remain at
`{model_disks}/item9-flash-agent-8k-20261123/` and
`{jobs}/item9-flash-agent-8k-20261123/`; they are no longer fixture inputs.
`MODELOS_FLASH_PARTS` overrides the replay input.

Entry-library provenance records original paths/module IDs and launch ABI. It
compares original bytes and decoded entry referents directly; no input, output
or report digests are computed.

`python -m kernels.capture.image.native_compile MODEL BASE OUTPUT --dry-run`
shows the source instantiations for a model Program bank. Elementwise kernels
use the requested Image dimensions; attention reuses the base only when its
compiled Q/KV/head geometry matches, otherwise it instantiates the same
upstream source. This does not publish an Image or qualify inference.

`python -m kernels.capture rebind IMAGE --programs BANK --attention-maximum N
--dry-run` preflights a native Program replacement. Without `--dry-run` it
rewrites only the same Image's rotary, Program and directory tail under both
writer leases. Learned tensor geometry and byte offsets stay fixed; no second
Image body or backup is made. Runtime execution policy is explicit beside the
retained numerical reference record, which is never relabelled or changed.

If this producer is interrupted after invalidating its header, `--resume`
finishes the same binding. It accepts only a zeroed magic with every other
header byte matching the original published manifest. It never admits that
invalid header as a usable model or restores an older Program version.

Graph build inputs may name `weights_disk` and `parts_disk` independently of
`parts_manifest`. These select the current locations of the same moved media;
producer-time paths and filesystem IDs stay in the original manifest as
provenance. The builder reads the selected directory and declared extents,
never the weight payload, and never copies a pack or rewrites its manifest.

Captured window declarations include the original three mapped-input QMDs,
their CB0 bytes and source-pointer offsets. Rebuild captured declarations
through the existing recipe when publishing this input-binding format; a
captured window without those declarations is rejected at Image parsing.
The original capture payload and receipts are retained. Both producers bind
the runtime's NativeInputFrame records, including window-capacity position
planes, through the shared recorder and its existing CB0 relocation.
