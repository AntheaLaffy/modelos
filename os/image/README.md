# Images and activation

The module admits immutable model-disk directories and their original Program,
tensor, state and text descriptions. Every producer writes the same `MOSFLS01`
directory and `MOSFLEND` locator.
The embedded Qwen schema and captured/composed Program data remain model inputs.
`tools/native_input.rs` decodes retained capture sources for host tools and fixtures;
runtime activation reads the final sector for every Image. `ImageLoads` describes
exact bank loads without running a device or owning a second activation loop. Directory
views keep original file offsets over the retained suffix, so model metadata
and module access do not require a RAM mirror of streamed weight banks.
Load counts come from that same iterator. Source catalogues are parsed by
their disk/model consumers, rather than retained again by the load view.
Program bank loading and alias placement share one aligned layout walk.
Native records are bounded individually by their Image or metadata file;
parsing does not require sibling bank ownership, ordering or padding.
Native tensor/program tables, tensor/control tables, directory Program banks
and aliases, and their string ranges are bounded at parsing. Tensor/control views derive their counts from those
slices and discard the parsed header. Accessors borrow the admitted slices directly;
name lookups still report absent names, while indexed access uses table indices.
`NativeBinding::mapped` projects an admitted directory tensor through its
retained Mapping; callers resolve names through the directory before projection.

Directories also retain architecture declaration records, independently
of captured command templates. `Directory::architecture` bounds each requested
record within the directory and borrows its bytes; the graph parser admits its
names, terms and ports before the shared composer uses it.

`activation::Activation::open` is the runtime activation entry. The same retained
reader flows through payload loads, mapping/upload, module/template/local/KV
initialization and final native binding to one registered Instance. All real
Move/Program work uses the original DiskDevice/GpuDevice and Step; publication
requires the matching whole fence. Failure retains source, mappings, pins,
channels and partial frames until actual drainage or reset.
Graph residency's remaining VRAM demand includes the same packed C7 descriptor
backing that Resources allocates before Acceptance's workspace. Graph directories
with no program banks carry their ELF modules in the retained suffix; Code uploads
those modules directly, without a program-bank arena.

`modules::upload` owns the common original module relocation/upload capability;
its `Entry` and `Registry` retain exact Image source/code identity.
Flash prompt v8 and native directory v2 publish dispatchable ordinals in the
same order activation binds them; recording indexes those retained entries.
`Uploaded` keeps every code Mapping, including callable dependencies; relocation
resolves their exports directly without a second callable binding table.
Native `Entry` retains the uploaded code Mapping, entry resources and constant
template. A vendor entry retains its loaded ordinal and original CUBIN
requirements, with no native code Mapping. Both record through the same
Sequence; the caller retains the actual driver module through its stream fence.

The metadata side depends on shared resources and immutable Image bytes. Runtime
activation depends on original Memory, disk/GPU ports and model builders. Its
remaining direct Qwen builder dependency is still being replaced by the admitted
model interface; this relocation alone does not complete that cleanup item.

Run scoped Image tests through `os/Cargo.toml` and `models/Cargo.toml`, including
the kernel feature and role target build, with the Workspace's PATH Cargo wrapper.
`native-model-r10` on `c7f24a28` is the first actual Qwen3-0.6B128/128 exact
request (see [receipt](../../docs/reports/native-request.md)). Source relocation
has no new guest or broader-model qualification.

The selected Native schema binds through `model::activation::Model`. The
Image stages retain all allocation, Mapping, upload and Step/channel ownership;
model ports supply state extents, opaque CPU argument layout, serializer and
compiler. The final `model::runtime::Binding` goes to the original Instance,
returning the same resources on refusal. This removes architecture names from
the boot/activation owner without creating a second loader or owner loop.

The activation owner walks the admitted catalogue's models in order without
interpreting model names or geometry. `ImageLoads` projects every producer's
banks into the same source/destination records; actual runtime ownership, DMA
and publication remain in activation.
Program consumers borrow the admitted slice directly; Image identity stays in
the model facts rather than a second Program-list or upload key.

Metadata parsing, template selection and retained bank bindings return
`image::Result` with named `image::Error` classes. Graph templates borrow bounded
QMD, push, wait, input and rank tables and payload bytes; their table accessors read directly
and panic for indices outside that table. `bank_binding::Bank::new` admits bank rows
and selection geometry; address projection reports `Missing` for an uncovered
canonical address, while `BankBinding` resolves retained mappings.
Invalid, missing and no-device remain distinct. `TensorBinding::range` projects a caller's subrange through
the retained alias Mapping without rereading directory aliases or bank bounds.
Only the existing numeric boot/control boundaries convert the stable error
representation to their status value. Rust consumers do not use errno aliases.

Completed native Images also lend the same Space to the Engine's prefix
service once per owner pass. Prefix RAM frames use
Image Allocation/Retirement capabilities; a prefix transfer does not create
a second activation path or free old mappings before its Request drains.

Source catalogues recognize the format at parsing and bound each extent or object
record when read, without deriving a required table layout. Extent output buffers
match the declared count. Boot metadata permits an empty external Program record
and rejects empty initializers. RAM kind admission precedes imports.
