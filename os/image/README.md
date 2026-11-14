# Model Image metadata and activation

mod.rs admits native model directories and owns bounded reads.
layout.rs derives private storage from admitted model geometry. directory.rs and
tensors.rs admit immutable directory identity, original Program banks and exact
Tensor/control initialization sources. graphs.rs admits original QMD/PB
bytes, Program row metadata, counters, ranks and wait patch points, and
reifies pointer tables into charged private owner RAM. Its templates, context
and mutable capacities come from the Image. Root version 10 binds the selected Image original source catalogue as an
opaque checked extent and its live-role metadata as an opaque directory part;
older versions are rejected. Models validates the live roles, shape and CPU
plan operands and the GPU residency table (live wire version 4), plus the original MTP ports and geometry, and charges token and position buffers to the same owner from
the actual window length. Loader source-view ports
receive that Image retained raw bytes, and each owner borrows its own catalogue.
Wire references are directory offsets;
published pointers borrow the original immutable Image RAM.

activation.rs sequences raw-directory discovery, Program loading, Tensor
initialization, provider binding and the initialized state fence. loader.rs
owns the underlying source borrow, disk binding, charged metadata and Tensor
lifetime. Pending or unknown fences retain all affected owners. Retirement
hides public views before releasing storage and consumes each borrow once.

loader.h exposes the current Linux/provider boundary. Port
tables carry ABI sizes and callbacks, not model geometry. The existing Tensor
component remains behind that boundary; its pin and fence contract is shared
with checkpoint operations.

Rust unit tests sit beside their code. test_loader.py and
../../serve/image/test_flash_descriptor.py exercise actual Rust admission and
lifetime APIs with explicit host fences. They do not qualify GPU arithmetic
or reference-model output.

Graph source and pointer ABIs are declared in graphs.h. Original opaque
Program bytes remain immutable; the engine binds them through its existing
Program interface. Root version8 adds an optional prompt catalogue extent at
offset92; models/flash validates its original modules, entry names, MMQ
rows and weight/geometry facts. The Engine charges its binding arrays and PLE token snapshot to one RAM
Object sized from that catalogue, rather than generated C model tables.
Offset84 for an optional opaque checkpoint extent in the
same initialized model payload. Image validates the extent and its alignment;
Memory's checkpoint codec validates its content. The provider borrows those
immutable bytes through initial restoration. It no longer rebuilds the state
description from kernel compilation constants. Slot ranges, commit ports and charged multi-sequence scratch now follow that Image; external Flash
model-disk activation remain separate unfinished parts of the migration.

Other Rust modules import the public interface from mod.rs. The Image loader
uses Memory ObjectId directly; its host ABI fixture imports that same owner
module. Directory parsing and activation exports use functional names. Architecture tensor semantics live in models/ and consume the checked
NativeDirectory view. C header boundaries and native owner execution still
need their remaining model/driver separation.


`payload.rs` materializes an admitted disk's original Program payload through
an explicit selected-source read port. One owner pass issues at most one
bounded read. Header mismatch, transport failure, invalid extents and cursor
errors retain staging and source ownership; completion is idempotent.
The former C reader in `serve/engine` is removed. `test_payload.py` calls the
actual Rust/C interface with simulated disk transport and sanitizer checks;
it checks byte transfer and lifetime boundaries, not GPU arithmetic.


`native.h` owns the native disk wire records and current C interface.
`binding.rs` derives one checked, charged table tail, then publishes borrowed
Tensor/Program views over the immutable directory. Architecture admission
belongs to `models/`; the Image layer has no checkpoint dimensions or tensor
names. The old engine-side wire headers and table-materialization loops are
removed. The actual decoder/activation contracts exercise these Rust routines
through C, including insufficient storage, alignment and overflow rejection.


`mod.rs` is the public Rust interface. The C metadata/activation interface is
`image.h`, which owns the description imported by Engine and provider
adapters. It includes the private native wire and payload declarations and
has no Engine dependency. The old `serve/core/image.h` is removed.
The remaining Graph/Loader resource headers describe the Linux provider
bridge while its resource types move into their sole owner modules.


The initialized-directory wire version7 carries an optional tokenizer JSON
extent in the original model input. `mos_image_directory_text` returns that
checked, immutable span through the public interface. Each Instance borrows
its own bytes through CPU text initialization and close; the old compiled
text offset/length macros and conditional build paths are deleted. A directory
without text has a zero span and allocates no model text state.


Catalogue keys name models; `ImageFormat` names their Program representation.
They are independent. The32-byte description carries the admitted model key,
and the activation ABI is56bytes. Native Images can use key2; graph Images
can use any nonzero key. Engine and server select operations by the retained
format, including after backend parking, rather than interpreting model keys.


Program wait records carry their immutable flag address and target value,
admitted from the original control initializer at Image construction. Runtime
preparation resolves the flag through the Instance's owned RAM mapping and
emits its native device acquire. It never requests a CPU view of a control
Object that activation has moved to VRAM. Version7 uses32-byte wait records;
the older24-byte parameter-address format is rejected. Original GPU code and
control bytes remain unchanged. The retained-control tests bind every original
window's operands through the Rust decoder and actual C prepare function.


`weights.rs` plans physical parts of one immutable weight VA range from the
mapper's actual large-page geometry. The native adapter allocates and maps
each part consecutively, then uses the same fenced Move on each part for
parking and wake. Tensor views validate every intersecting part. The charged
part records remain owned until all copies, mappings and retirement finish.
This replaces the single contiguous physical weight allocation, so parking
does not require a16GB contiguous RAM extent. The GPU VA and original weight
bytes are unchanged; no alternate allocator or device program is involved.

External native readers use the selected device's actual capacity. The system
Image's old length does not constrain a new model disk. The Rust header reader
still admits its own directory and payload against that capacity, and every
transport read remains sector-aligned and bounded by the same opened device.
The adjacent disk-port fixture covers stale boot lengths, both size directions,
real device bounds and stale reader generations.

MOSGPU01 version3 carries an explicit companion-device ordinal in each kind8
source descriptor. The Rust loader passes its retained source slot to the
provider name port. Device order and the default Native model never select a
Flash companion implicitly. The build attaches that same readonly source
input with its Native model disks. Programs and initialization still occupy
boot extents; the standalone Flash container remains unfinished.
