# Bind native models when their disks are opened

The 2026-11-13 23:20 todo assigns native model binding to Codex. The many-model
experiment and policy work belongs to Flash. Existing copy, load-operation,
idle, parking and request-wake mechanisms remain available to that experiment.

The current `mos_native_model_header` is 216 bytes. It describes byte ranges,
counts and attention policy. It does **not** describe model geometry, tensor
names, original program entries or admission demand. Those currently come from
`native-image-data.h`, `image.rs` and the selected captured family's tables.
Deleting the comparison with `native_expected_header` would therefore admit
bytes that the owner still interprets using another model's dimensions.

The first change is an explicit version-3 disk format. It keeps the existing
216-byte header structure, with version 3 and an updated total size. A locator
immediately after that header names a directory appended after the original
program bank. Weight, rotary and program offsets and bytes stay unchanged.
Old kernels reject version 3. Existing immutable version-2 inputs are never
rewritten. `native_image.prepare(..., runtime_metadata=True, catalog=...)` publishes the new
directory only into its own unpublished output before the atomic rename;
ordinary publication remains version 2 during the runtime migration.
The catalogue identity is mandatory for the new directory. Architecture names
such as `qwen3` cannot substitute for distinct checkpoint identities.

The directory contains family, geometry, numerical policy, catalogue key/name,
serving demand, typed tensor records, original program entry/origin records and
an offset-based string table. It contains no addresses, hardware handles,
launch trace or hashes. A tied tensor or shared original module can still have
several semantic references to the same input bytes. Duplicate tensor names
and program roles are rejected. Descriptor parsing checks the complete tables
and every range before publishing a borrowed view. It does not claim to verify
GPU kernel ABI or numerical parity: the existing original-program loader and
family composer still do that work.

The directory reader performs at most one synchronous transport operation of
at most 1 MiB per owner pass. Its selected reader, header, locator and RAM
backing remain bound even after a transport error. Partial data never becomes
a descriptor view. The Image owns directory RAM through all Programs and
Instances borrowing its names and tables. Directory retirement must follow
the last such borrower; a weight upload completion is insufficient.

The next changes are part of the same task:

1. Give initial activation a header/directory phase before geometry-dependent
   allocation or program submission. Version-2 inputs retain an explicit legacy
   binding while the version-3 path derives its own descriptor. No foreign-disk
   error falls back to the compiled model.
2. Replace compile-time geometry in allocation sizes and scalar parameters
   with an Instance-owned layout. Fixed host array capacities remain capacity
   limits, checked before adoption; they are not another model's dimensions.
3. Compile both existing native family dispatchers into the one kernel and
   select roles/composition from the loaded Image. Keep their existing original
   GPU binaries and precision policies. The 8B path currently requires its
   exact 36-layer production ABI; an unknown family is unsupported.
4. Supply catalogue identity and the actual loaded envelope to Rust adoption,
   rather than deriving identity from the bootstrap Image. Select text routing
   and vocabulary from the selected Instance too. A shared tokenizer requires
   an explicit compatible input identity; equal vocabulary size alone is not
   proof of equal tokenizer contents.
5. Remove model-dependent generated kernel input tables after both families
   use the descriptor path. Bootstrap/device configuration remains build input.
   Then exercise 0.6B and 8B with the **same** kernel build before the ordinary
   final benchmarks. Directory CPU tests are not that execution evidence.

The existing transport has one active virtio data borrower. Native initial
readers serialize; resident Flash keeps its pack port open for ongoing expert
reads. This change does not supply per-device queues or establish native cold
load beside resident Flash. That remains a separate transport requirement.

This proposal is implementation discussion, not an edit to `docs/design.md`.
The version-3 format is explicit until runtime binding is implemented. If its
record schema cannot represent a required original program ABI, extend the
schema version before publishing that input; do not silently reinterpret it.
