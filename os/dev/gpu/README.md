# GPU device mechanisms

`mod.rs` is the public module root. It owns command encoding and the exclusive
post/poll transport; callers supply mapped storage and hardware addresses.
There is no model, Request, scheduling policy or GPU kernel in this module.

- `channel` owns FIFO credits, direct GPFIFO doorbell publication and ticket retirement.
- `dma` encodes copy-engine transfers, device semaphore acquires and SYS releases.
- `launch` encodes compute descriptors and dependent launch chains.
- `transfer` retains native transfer leases until their exact ticket retires.
- `waits` lowers admitted scalar waits to FE semaphore acquires and their original continuation.

The native library imports this root and reexports its existing API names for
its callers. Its former mechanism source files are deleted, so types and
implementations have one owner. Rust checks are adjacent to the mechanisms;
the serving C fixtures link the same implementations. Hardware bring-up and
page-table code remain at their current ports until their owners move them.

The sampling-counter kernel argument builder stays with the native kernel
composition library; it is not a copy-engine device mechanism.

Wait lowering admits an original read-only scalar wait and a QMD with no
release side effects and one SCHEDULE or DECREMENT edge. After the producer's
SYS release and the external GEQ acquire, FE launches the original successor
with that edge's operation. The wait kernel receives no triggering arrival.
An original counter-2 wait has its address/load and first arrival replaced by
NOPs: publication order and the producer fence already cover both dependencies,
so no dormant wait is left in the scheduler. A successor's counter join keeps
its DECREMENT. Original QMD bytes and final fences remain
owned through full Program retirement. Unsupported side effects are rejected
before any staging bytes change. This replaces the earlier path that launched
the now-ready wait kernel after its semaphore acquire.

Each wait patch also records a paired GPU timestamp in 32 owned bytes:
`ready, reserved, start_ns, done, reserved, end_ns`. Start is the producer's
actual SYS completion; end is the external GEQ becoming ready, before the
successor is launched. The end timestamp has its own acquire before
continuation, so the full Program fence also covers the record. Each patch
uses 34 FE words. Serving emits the records after the full fence and before
reuse; missing observations remain explicit. These are rendezvous intervals,
not per-kernel active time. The former completion-spacing estimator is removed.


`transfer` is the shared owner of copy-channel leases for both linear Moves
and caller-built native batches. `mos_ce_transfer_channel` borrows its initialized
channel; the owner stays alive through exact native ticket retirement. Return
checks both Linear's ticket and the channel's own FIFO credit. Flash uses two
instances of this owner for LIST and Expert publications; its former C pool
acquisition/return loop is deleted. An uncertain acquisition or failed return
retains the lease instead of making it available to another owner.


Checkpoint scatter Move uses checkpoint.rs and the public checkpoint.h.
It consumes Memory's canonical running/main/draft plans, posts through the
same DMA/channel ports and publishes one terminal SYS release. Cancellation
drains exact posted tickets; an uncertain post retains all operands. The
Image-pin adapter exposes os/image/checkpoint.h and uses the existing
generation-bearing Data Image ports until that owner moves. It does not
parse model geometry, match prefix keys or provide a second copy path.

The native runtime assembles this mechanism through mod.rs and reexports the
existing checkpoint_copy module name. The former serving-local implementation
and headers are removed. Run python3 os/dev/gpu/tests/test_checkpoint.py and
the same command with --image. The existing C fixtures link actual Rust
state/DMA/channel code and cover full logical payload permutation, pooled
spare repair, exact tickets, uncertain retirement and Data Image generation
pins. They emulate byte movement on CPU, not GPU arithmetic or cache hits.

The existing checkpoint module also sequences a versioned state transaction.
Its one ImageCopy child first reads current main/draft page tables into private
RAM, then uses Memory's canonical logical state plan for SAVE or RESTORE.
The frozen Commit is checked at both fences. Version zero uses the same
transaction with running state only. Caller-owned staging is charged for that
version, rather than assuming activation's smaller descriptor capacity.
Cancellation drains the child; stale versions and uncertain copies never
publish a snapshot. The adjacent Data Image fixture saves and restores actual
opaque main/draft bytes under changed physical maps and tests both fences.
Flash's normal initialized restore now uses this transaction. Its checkpoint
port accepts provider-owned payload/staging for an exclusive session bank;
slot-window projection and cache-key publication are separate owner work.

`fault` owns C369 DMA notification consumption. It follows the producer's
`clc369.h` and Blackwell `dev_fault.h` layouts from the pinned NVIDIA sources.
VALID is the release indication; PUT alone does not publish an entry. Overflow
and aliased outputs retain the entry, while successful consumption preserves
both instance and address apertures. The old C entry-decoding loop is deleted;
bring-up supplies only coherent backing and the MMIO GET/PUT doorbell ports.
Fault classification is not a placement or replay completion. First-touch
service must additionally validate the actual instance/aperture, generation and
owned range, complete Memory placement and mapping, then issue real replay.
Those service and hardware first-use receipts remain required.

`mapping::MappingView` is the value ABI for the actual live mapping ticket,
Object generation, VA, extent and hardware leaf size. The kernel owner returns
it only after the MMU fence and current Object validation. Pending relocation
or an old/replaced ticket leaves output untouched. The existing granule query
uses that same check. First-touch placement and slot projection must check this
actual identity rather than trusting a nominal Image alias after rebinding.

A separate optional producer binding carries the channel's original instance
allocation and aperture, from RM `GET_CHANNEL_MEM_INFO`. This is not the PDB
or a logical Instance ID. Compute bindings include the original replay-root
updates/readbacks and the explicit fault-ownership handoff; copy bindings
record identity with roots0 and grant no replay capability. NativeContextv2
stays288B. Paired record43 becomes boot operation32 only after channel,
aperture, producer allocation and both replay-root readbacks agree. Legacy
inputs lacking this record still load, but cannot admit first-touch faults.
`tests/test_fault_bindings.py` compiles actual producer functions against the
pinned original RM headers and tests the paired admission; it is CPU-only.

`notification::DmaRing` owns the C369/C365 coherent VALID/acquire and GET
acknowledgement protocol. `fault_buffer::FaultBuffer` owns Blackwell VF MMU
ring1 disable/drain/configure and consumption. It borrows the GPU's one MMIO
owner per action. It does not publish a fault before GET acknowledgement;
failed acknowledgement preserves the original event and backing for recovery.
Only actual producer stop plus DMA drain permits buffer release. `fault` is
pure packet classification and explicit channel-instance/aperture matching;
its unused C exports are removed. These CPU mechanisms still need platform
MMIO/drain wiring and the placement/MMU/replay service; no physical fault or
replay is established by the unit tests.

`access` consumes actual C365 notifications through the same `DmaRing` and
retained RM register geometry. KV attribution borrows the existing live Mapping
leases, checks exact Object generation/version, and rejects granules spanning
Objects. Counts go to Memory's `placement::KvUsage`, not a second residency
index. Hardware tags/banks/subregion masks remain intact. Original privileged
host MEM_OP clear words are encoded here; submission still needs a qualified
privileged channel and its terminal SYS fence. Rebinding an Object requires
old notifications drained and counter clear fenced because GVA packets contain
no Object epoch. Producer capability/buffer handoff and serving policy wiring
remain unfinished; no actual access-counter observation is claimed yet.

`page_tables::bar` maps a full VRAM aperture through the SAME PageTables/MMU,
with the actual BAR1 PDB and peer-domain resource handed off explicitly. It
reserves only existing driver table Objects, not a payload allocation spanning
all VRAM. A Window is returned only after the MMU fence and bounded readback
of every leaf, including a small-page tail. Peer address calculation uses its
verified BAR virtual offset and selected NVMe route; wrong device, overflow or
VRAM bounds fail. `disk::PeerDma` borrows this Window and requires explicit GPU
visibility before/after peer DMA. Actual BAR1 PDB/format handoff, topology/IOMMU
route qualification and GPU cache maintenance are platform integration still
to be completed. CPU fixtures above 4 GiB do not qualify physical peer I/O.

`page_tables::demand` supplies first-touch installation for Image-declared KV
and N-gram extents. It matches the real channel instance/aperture and PDB,
consumes a non-Copy current Object/data-ready receipt, and reuses the SAME
map_backing. Only completely absent translations are installed; no
Quiescent/work-completion is invented for the faulted work. A caller-charged
batch waits for every mapping MMU fence, posts one root replay through the
existing Mmu, then waits for its replay acknowledgement. Unknown publication
or replay holds all mappings/Objects. Original GPU work still needs its own
terminal fence. Data initialization/Move receipts, actual channel handoff and
engine fault-service polling remain runtime integration work; CPU ownership
fixtures do not establish hardware first touch or replay.
