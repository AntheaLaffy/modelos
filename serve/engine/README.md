# Historical engine work

Historical engine tuning and standalone guest wrappers lived in
experiments/pre-one-system/serve/engine, which has been deleted. Their prior results retain their original boundaries. Current work uses the one image and ./modelos test suites; frozen stock-Linux baseline workers remain under serve/perf and serve/core.


The canonical native provider in `native-owner.c` takes an explicit
`source_instance` on every stateful operation, including relocation and the
forward emitter callback. Program bindings, owned objects, request/KV slots,
metadata, command frames, tickets and profiling counters belong to that state.
The production dual-path adapter in `serve/core/engine.c` currently owns one
default state and keeps the existing ABI. The GPU channel remains a serialized
device lease; passing an Instance does not create a context or a new reservation.

The native-owner host test interleaves two independently allocated states with
the same request/slot IDs and different prompts and VA ranges. It checks device
lease contention, refusal to consume another state’s completion, partial-prefill
resumption, metadata and KV ownership, and independent release. Device arithmetic
and completion are mocked. This proves state separation inside the provider;
it does not qualify two distinct model Images, producer VA partitioning, the
Rust service registry or actual multi-model GPU activation.


Native loading now receives a `source_image` descriptor from its caller and
binds it to the Instance. Tensor lookup, program offsets, payload size and
numerical device settings use that bound Image. Rebinding an allocated or
retained state to a different descriptor is rejected until unload ends its
lifetime. The default dual-path service passes its existing compiled Image;
its captured programs and shared KV behavior are unchanged.

The host ownership test binds different tensor tables to two states, checks
independent bindings for the same tensor name and rejects rebinding. This is
metadata/lifetime coverage. The disk adapter still supplies one model payload,
the producer arena still needs per-Instance VA ownership, and no distinct
second model or full IQ3S forward is qualified by this change.

Native Instance addresses are leased from the device owner's producer-reserved
interval. The first8GiB local/shared windows remain outside that allocator.
Load computes its reservation from the Image's expanded modules and object
footprints, including alignment, the temporary input and a2GiB copy alias.
Every native mapping is bounded by its Instance reservation. Unload retires
its temporary Image mapping as well as model objects before returning the
address ticket; the owner rejects release while any mapping, alias or MMU
operation overlaps, and stale tickets cannot release a reused address.
This changes VA ownership only: physical capacity still comes from the one
ObjectMemory pool. Production still supplies one Image and one Rust SERVICE;
full IQ3S forward and actual second-model activation remain unqualified.

Parking the drained native Instance now posts an empty-batch Step through
its production GPU adapter. The Step retains its generation through the C
boundary and owns the existing fenced relocation state machine. Weights and
private KV move to RAM on park and to VRAM on activation; active serving still
keeps weights hot. The Instance remains Parking/Restoring until every copy,
MMU update and guard check completes; uncertainty keeps its Step quarantined.
The shared HTTP control adds POST /modelos/control/park; POST /modelos/control/load
activates a retained Instance. Existing captured/native selection remains.
Programs, scratch and captured banks remain allocated. This is partial object
parking, not full physical eviction, IQ3S offload or a second real model.
Host tests use simulated GPU fences and do not qualify device arithmetic.

## Runtime native activation

Native model identity, geometry and tensor/Program extents come from the
selected model disk. The allocation-free Rust decoder in ../../os/image/mod.rs
checks the complete directory and owns its bounded read cursor.
native-image-binding.c publishes the checked directory
and native-layout.h derives storage before any geometry-dependent allocation.
The owner retains those immutable bytes through Instance teardown. The native
loader has no compiled default model geometry or embedded v2 input fallback.

Weights use the shared ObjectMemory GPU mapper and become usable after its
MMU fence. The actual mapper reports their leaf granule; copy, mapping and
execution uncertainty retains every affected object and reader.

The adjacent tests/native_owner.c fixture exercises the actual C owner and
Rust registry using explicit runtime fixture data. Its mock completions verify
ownership, rather than GPU arithmetic or model output.


Native submission and polling provide typed ports to the shared
`os/engine/execution.rs` controller. The old native upload/compute/completion
control loop is removed. Final output stays borrowed until the device channel
returns; an unposted composition error can release and retry, while uncertain
device acceptance remains owned. Adjacent owner and registry checks link the
actual Rust controller and exercise both paths with simulated device fences.
