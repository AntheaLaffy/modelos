# GPU mechanisms

The sole OS crate compiles this directory directly. Models own architecture
and original operator composition. These mechanisms allocate no model state,
choose no placement policy, and run no independent request owner loop.

`entry`, `cubin`, `program` and `launch` prepare the original device modules,
arguments, descriptors and dependent launches. A window's spin waits
become `Sequence::wait_external` device semaphore acquires where Flash records the
Program. No replacement GPU kernel is introduced. `program::Storage` can retain a
separate descriptor destination. `Sequence::upload_descriptors` publishes the
used bytes through the same CAB5 encoder and device acquire before compute;
physical-alias checks and the final Step fence cover both source and target.
Coherent-only callers keep the same path. `Sequence::copy_slot` retains a
copy's command position and dependency, so a drained prepared Program can
refresh data operands/length with the same CAB5 encoder. The slot grants no
fence or storage lifetime; source/target mappings stay with the owner.

`Sequence::on_stream` emits those same original entries and COPYs through the
vendor driver seam, without native descriptors or a second model composer.
Its COPY slots retain driver-node ordinals for shared preparation replay.
The same stream emits Flash worker flag publication and GEQ waits. The Linux
binding retains pinned coherent UVA words and records these dependencies as
vendor graph memory-operation nodes; replay rebinds the current prelude wait
value after the preceding Step drains. The enclosing Step still owns CPU results.

`channel` owns one inherited exclusive GPFIFO, dynamic charged pending metadata,
FIFO credit and direct doorbell/release access. A release, rather than a cursor
or timeout, retires a ticket. `execution::GpuDevice` implements the shared resource Device contract:
one Op names one prepared linked Program, one native post, and one final SYS
release. Channel holds each original Step ticket beside its release in the sole
pending table's occupied prefix; collection returns that ticket without a native-ticket mapping.
The prefix length supplies FIFO credit and busy state, and polling reads only
those tickets. Collecting a release fills its slot with the last pending entry and shrinks
the prefix. Simultaneously ready tickets may return in any order; unused FIFO
capacity is never scanned for completion.
Cancellation keeps accepted work draining. Multiple Ops mean multiple posts even in one call to Step::post_ready.
Serving Steps use the original `GpuDevice` directly. `copy::Pool` lends
exclusive channels to transfer and control owners through `Lease`; worker
COPY keeps its own Mover and lease through its actual fence.
Submission borrows command storage as `MappedRange`, shared with Program slots
and prelinked Image commands; its unsafe preparation contract
also retains every initialized operand and coherent release CPU alias through
fencing or actual reset recovery. Returning an occupied Channel is refused.

`dma` is the one CAB5 encoder. Prefix Store writes canonical Memory Regions
as `CopyOperands` into its existing charged frame in one pass. The encoder
handles batch capacity and attaches one final release; the same Engine Step
retains the payload and Mapping owners through that fence. `frame_layout`
sizes the charged snapshot frame. Model bindings use Memory's Mapping types
directly, with no alternate transport or codec.

`device::mover` times each accepted COPY through its actual SYS completion.
Only RAM-to-VRAM Moves contribute their operand bytes to the Channel's fastest
observed upload rate. This host interval includes completion-poll latency; it
excludes preceding disk reads, mappings and worker preparation. Channel handoff
keeps that rate for the Instance's existing placement policy context; no sample
means zero. Empty, RAM-only and prepared compute Ops never supply a link rate.

`page_tables` owns the sole ObjectMemory/PTE/MMU path. Mapping is returned only
after the actual MMU fence, pins its exact Object generation and must remain
held through work drainage. `page_tables::mmu` borrows actual BAR0 plus RAM
access. `page_tables::bar` maps the owner VRAM extent into free intervals of the
actual BAR1 PDB, preserving inherited translations. Space retains its CPU
mapping and advances full PTE readback before code activation writes through
the window. Peer I/O separately requires a qualified device-domain BAR base
and GPU visibility fences before and after DMA.

`fault_buffer` and `access` consume C369/C365 notifications through the shared
DMA-ring mechanism, and `device::events` brings both rings up over the domain
MMU's BAR0 port (the replayable fault ring at VF 0x3020, access counter 0's
notify buffer at the published GB100 VF offsets 0x3108 to 0x311C) and services
them every owner pass: faults are counted and handed to the owner, access notifications
are counted. Fault packets are decoded without per-packet trace formatting.
Fault overflow retains valid entries: GET advances before a separate
write clears overflow, allowing fault delivery to resume. Both writes and GET
readback must succeed before the entry is returned; a failed clear keeps the
pending CPU packet for retry. VALID is cleared only when taking that snapshot,
so a retry cannot clear a new packet in a slot the GPU already reused. This follows NVIDIA's
[`uvm_hal_turing_fault_buffer_write_get`](https://github.com/NVIDIA/open-gpu-kernel-modules/blob/main/kernel-open/nvidia-uvm/uvm_turing_fault_buffer.c).
Access attribution returns a borrowed Mapping observation;
`memory::access::KvUsage` keeps versioned per-Object counts.
`page_tables::demand` batches admitted KV first-touch mappings, waits all MMU
fences and issues one replay; it serves a fault once an Image declares a demand
range. A mapping change under the counter requires old notifications drained and
the actual clear fence.

Platform channel/PCI/BAR/drain/cache handoff and Engine serving integration are
still incomplete. CPU Object/PTE/command/Step checks do not qualify physical
GPU copies, faults, counters, peer NVMe, or new serving outputs. Historical C
runtime measurements do not qualify this Rust runtime.

`bootstrap::execution::Program::parse` reads the existing paired-producer NativeContext v2 ABI,
including dynamic queue counts and actual engine roles. It is metadata only.
`Context::inherit` requires actual bootstrap/idle/MMU fences, exact pinned RAM
CPU aliases and the actual retained doorbell BAR mapping. Channel's lifetime
now carries those RAM/BAR/metadata borrows through GpuDevice and hand-back;
its legacy raw-pointer constructor remains explicitly unsafe. Original FIFO
geometry is an ABI contract, never a model capacity. No RM calls, allocation,
polling, replay execution or GPU Ready fallback is introduced. Scoped
`gpu_native_handoff` tests use the existing original bootstrap and CPU aliases;
physical GPU bootstrap still needs the real platform execution/owner path.

Channel borrows the initialized pending slice together with its original Memory
pin for the same lifetime. Bootstrap uses the existing `ports::Bar` for its
doorbell; the unsafe binding retains the original C layout and MMIO owner.
GpuDevice keeps Channel resources separate from per-Op metadata lifetimes and
returns the original Channel on refusal/hand-back. `Op::Gpu` posts the owner-prepared
Submission on that device; it carries no second binding identity. The owner
replaces or clears the submission only after the actual final fence. Actual context engine role
is preserved: copy-only channels accept `Submission::new` with `needs_compute = false`, ordinary
compute Programs are refused before any post, and model Binding needs Compute.
This is runtime resource admission, not a packet classifier or new scheduler.

`gsp::Frame::encode` constructs its bounded header once; parsed input and live
RX still enter through the original framing checks. Cubin section decoding is
directly in `Cubin::section`, and symbol-table counting reads its parsed headers.

`gsp::Queue` is the one retained firmware MCTP ring transport. It posts original
framed bytes, bounds TX credit, reads fresh coherent RX memory and returns every
reply/event without filtering. `platform::mmio::Mmio` (the one `Registers` implementation) accesses the actual retained BAR0;
all ring bytes use the same Memory pin. Full/incomplete/corrupt/short-buffer
cases preserve ownership; unknown publication requires actual reset. No sleep,
allocation, RM link or bootstrap owner loop. The actual bootstrap dispatcher,
including live timer patches and full resource construction, remains unfinished.
Run gpu_gsp and gpu_native_handoff via os/Cargo.toml in the sole mtp-build/cargo;
CPU framing/ring checks do not qualify physical firmware or model execution.

`bootstrap::execution::Executor` advances the existing original tape as one
Engine Op; each poll performs one operation or at most 4 KiB of a store/copy.
Full tape/range admission precedes hardware writes. Live timer samples patch
only the existing wire fields; read-once ports are never retried as polls.
`bootstrap::domain` accepts the private VAS only from actually sent constructor
requests and successful live GSP replies, checked against the recorded domain.
Unknown publication/fault/reply failure fails the same Step and retains
resources until actual reset. There is no bootstrap owner loop or recorded RX
injection. The unsafe Hardware port requires real owned RAM, BAR/PCI/coherence,
wall clock and the one GSP Queue; concrete platform construction and entry
invocation remain incomplete. Scoped CPU fixtures cannot qualify physical boot.

`bootstrap::ports::Mapped` supplies actual volatile RAM/BAR access, bounded
cache publication and the same live GSP Queue to the executor. BAR aliases and
RAM pins are retained, overlap/generation identities admitted, and no live GSP
ring may be overwritten by a later raw store. PCI configuration and real-time
clock remain explicit unsafe platform providers; no no-op defaults exist.
Bootstrap and the existing post-boot MMU now share ONE `aperture` implementation
for PRAMIN selection, readback, partial byte access and write drainage. There
is no second walker, allocator or VRAM copy transport. Entry still must import
original memory, claim/map actual PCI resources and supply the clock/PCI ports;
CPU tests do not qualify physical bootstrap or serving.

The original RM_ALLOC ABI declares fixed 64-byte RPC length and separately
names allocation parameters with paramsSize. NVIDIA rpcRmApiAlloc_GSP and
message_queue_cpu.c publish those declared parameters in the same whole TX
page. Domain validation reads only that bounded declared typed extent from
ACTUALLY posted Frame bytes; it neither truncates parameters to the logical
header nor treats arbitrary padding as a grant. Original framing is unchanged.

`bootstrap::topology` correlates the original already posted static-GR control
with its actual successful GSP response. Its checked TPC/SM product stays with
the completed Booted owner and inherited Channels; no captured count, new RPC
or independent transport supplies a hardware fact. CPU fixtures simulate this
reply and cannot qualify live geometry.

`program::StagingLayout` describes one caller-retained descriptor arena and
hardware-bounded pushbuffer. Model builders compute its capacity; Image owns
and maps the actual storage. The shared record creates no Program or fence.

`device::Claim` is the sole physical PCI/UC BAR takeover. Its retained Restore,
space and channel owners drive the same bootstrap Executor, page tables and
MMU fences. No platform GPU entry or forwarding alias remains. Platform RAM,
MMIO and clock dependencies are unchanged. CPU bootstrap/channel tests cover
contracts; physical qualification uses unified `modelos test boot` GPU modes.

`space::Mapped::unmap` clears a drained Mapping's PTEs and posts one MMU
invalidate; `Unmapping::poll` drops the physical pin and returns the VA only
once that fence completes. PTE writes alone release nothing. The CPU `gpu_mmu`
case exercises actual Memory/PageTables/MMIO adapters with an emulated fence;
it is not a physical GPU retirement receipt. `frame_layout` returns typed GPU errors and
is called by the snapshot's composition owner, never from Memory.

`device::mover::Mover` executes COPY operand lists through one batch encoder,
channel post and ticket collector. Upload and retained-state owners project
their mapped-object Moves into those same operands before appending their nodes;
each list stays with its original owner through the Move's fence.
The Step retains the producer, independent channel lease, command storage and
release alias until drainage; an empty list still produces exactly one completion.
Stage Programs retain their existing Submission and device timing.

Bootstrap context admission rejects repeated native channel identities after
checking each operation payload boundary.
