# Memory tiers

The tier module owns the existing Expert RAM pool and retained Snapshot Store.
Both use the canonical ObjectMemory for physical RAM/VRAM/disk extents. The
prefix Store, its frame/MMU transfer bookkeeping, Medium and Migration are
implemented here; `engine::prefix` is only a port to this Store. The boot lends
the one Medium from Memory directly, on its original owner pass. No Engine
placement implementation or second tier remains alongside this module.
Graph placement checks free bytes and reserve, then simulates the aligned
group followed by every remaining ask in the original first-fit ledger.

Expert pool adoption and growth consume C7's exact chunk and table grants.
RamTier retains their original pins and slot metadata; missing grants allocate
nothing. C7 supplies RAM room for both growth and surplus selection, while
mapped detached chunks retain their RAM until their MMU retirement completes.

RamTier publishes kept GPU-source eligibility when a blob is kept, its mapping
lands or leaves, or placement returns it to the clock. Flash publishes resident
facts at initial binding and landed slot replacement. Placement and Join copy
these owner-maintained facts instead of observing every Expert again.
Assignment claims the fitting Expert prefix once, fixing its retained atomic
slot table and required reads before publishing the source request. Capacity
leaves that prefix pinned; completion or drained cancellation releases the same
table. Assignment first protects cached keys throughout the requested batch,
so an earlier miss cannot evict a later hit and trigger a redundant disk read.
If the full request cannot fit, those temporary reservations return to the
clock so the fitting prefix still progresses; unclaimed hits retain no pin.
Replacement exhausts unused slots by draw and scan before considering
released blobs, so a missed random draw cannot discard a warm Expert while an
empty slot remains. Keep handling shares one usable/kept clock count between
cursor limiting and surplus return.
Ranked seed keys use Source's ordinary multi-lane requests, including across
layers. Only complete requests set KEPT, within the current keep budget; stopped
requests retain their slot ownership until accepted I/O drains, leaving complete
blobs readable and returning partial blobs empty.

The Engine retains a Flight's SAVE frames together, or one RESTORE, and drives
them from the existing Image owner using the same GPU Space, model Device and Step.
Contiguous mapping slots share map and unmap fences. The first frame's charged
staging holds the combined COPY list and one final SYS release. Its StepTicket
owns each original Snapshot and copy pin until that work drains; radix publication
and cancellation remain per frame. One CompletedStep supplies the outcome.
The public contract is
`Engine`'s prefix methods; this module adds no owner loop, kernel, allocator
namespace, cache index or runtime test export.

Dense Qwen lends committed ranges to the sole radix under the KV pool's original
extent pins and logical leases. Hits adopt those slots and Version without a
RAM frame or payload COPY. Writers append into private slots; Request readers
adopt hits through Runtime, which refreshes their existing input index view, and
retain the ranges even after radix eviction. Detaching the model hides these
entries before retiring its KV pool and mappings. Hybrid/Flash recurrent state
keeps the Snapshot path below, including its actual transfer fences.
Frames use original RamBuffer Objects, Image Mapping/retirement capabilities
and COPY operands posted through Move/Mover on the original model channel. Only the exact drained Step may publish
a snapshot radix entry or a copied private consumed Version. Cached frames survive park;
old compiler Mapping references are removed before rebinding. Once an invalid
entry, readers and mapping drain, backing retirement clears its key and workspaces.
A later SAVE in the same scope reuses that Frame's slot, Box and Vec capacities;
its registered radix nodes stay in their original arena.

The Store binds the original Instance Object and Image key. The Image owner
invalidates saved prefixes before installing a fresh Image; the Store does
not rebuild or compare a separate model identity.

Cancellation drains accepted work; invalidation hides a key while old readers
keep their lease. The owner updates the existing prefix and host charges when
storage changes; a compute-fence wait does not recount the Store.
Unposted allocation refusal skips caching; uncertain accepted ownership stays
retained. RAM transfer and the bound Store's disk round trip are wired.
`movement::Migration` joins the existing radix MoveOp to ObjectMove. A frame
stays hidden while both tier charges and actual extents are retained. Only the
same data/flush Step publishes the new physical descriptor; cancellation
restores the old ledger, and uncertainty retains both. Readback preserves the
Snapshot's ObjectId and semantic Version. The owner must retire the old GPU
mapping first and map the newly published RAM extent before model restore.
`Medium` retains one admitted writable queue and a pinned original Migration.
It lends that queue to one Store until data/flush and the exact readback reader
drain; another Store cannot poll, cancel or replace an accepted operation.
Its physical constructor opens an explicitly selected writable virtio cache
through the same canonical ObjectMemory. Boot probes the separately appended writable/FLUSH-capable volume after all
catalogued model/source disks. Each enabled Store sees the admitted disk budget;
boot lends the single queue round-robin to Stores with selected spill, pressure
or disk readback work. Candidate selection walks the registry once, starting
after the medium's last bound Store and including that Store last on wrap.
An idle queue can return to boot while its Store retains
disk Snapshots; canonical ObjectMemory owns their distinct physical extents.
The original prefix service tick drains migration before touching any RAM alias
or restoring a model. A pressure-selected unmap excludes new Store readers
across passes. Readback reservations are charged before completion.
Accepted I/O, selected MMU retirement, a pending disk reader or an uncertain pin
retains the queue. A queued disk restore cannot access its RAM alias before the
actual medium arrives and completes readback. `qwen35-prefix-disk-r1` records one
27B Snapshot's actual local-NVMe spill/readback and served prefix reuse across
park/reactivation. `c-native-prefix-8b-disk-r2` also records a second native
Store's served disk reuse. Flash and simultaneous multiple-Store disk-hit
evidence remain open.

`POST /modelos/control/prefix-spill/<instance or name>` selects one saved,
unleased RAM frame on a Ready, idle Instance offered writable capacity. Acceptance
only selects the original Move: MMU retirement, writes and flush still run
through the same owner. The optional functional request-file `spill_prefix`
asks `native-placement` to wait for the new committed RAM-to-disk record before
its ordinary park/reactivation and same-case request. An acknowledgement or
an older log record cannot stand in for the actual write/flush completion.
The subsequent readback and model restore need their own actual receipts.
Functional request files can name `cache_peers`, paths to other functional
request files selected against the same admitted text catalogue. Placement
completes every model's initial request, writes all Snapshots before any
readback, parks/reactivates each original Instance, then serves each again.
Each model's raw streams stay separate and refer to the same guest log.
Committed Move records identify the actual Instance as well as Snapshot Object
and version, so another Store's completion cannot satisfy the spill wait.
Committed Move records also include bytes, begin/commit clock values and elapsed
nanoseconds. This interval includes admission, data, flush and owner polling;
it excludes preceding MMU retirement and subsequent model restore. Rates from
these fields describe that interval, not raw device bandwidth or serving time.

Run scoped `engine::objects` and `memory::tier::prefix` CPU cases with the
kernel feature, plus `qwen_snapshot`/`flash_snapshot` via `models/Cargo.toml`.
CPU fixtures emulate transfer/MMU completion and prove no guest cache hit.
The existing boot `native-placement` scope checks actual transfer, park and
served reuse; capacity, reference differences and times remain observations.

A restoring admission needs owner service even when it has no compute Flight.
The production owner uses `needs_poll` to consume its pending/terminal receipt;
checking compute occupancy alone would leave the first cache hit waiting
forever. The CPU regressions drive `owner_loop::pass`, including cancellation,
rather than bypassing this boundary with a direct `poll_step` call.

Snapshot RAM remains retained independently of its temporary GPU view. After
SAVE/RESTORE's actual copy fence, the same Store clears native prepared borrows
and retires that view through the original MMU Step before completing its ticket.
The Snapshot Object, RAM pin, Version and radix Entry stay in place. A later
RESTORE remaps the same Object; distinct cached prefixes do not each keep an
idle GPU VA and page-table footprint. Cancellation joins any pending map before
retirement; uncertain ownership remains retained. This adds no tier or service loop.

Snapshot SAVE/RESTORE lists declare independent transfers: each Region uses a
frozen source and a disjoint destination in the private payload or restored
state. The common Mover pipelines those transfers after the first ordered
transfer and retains the one final SYS-flushing release, mapping retirement,
Snapshot pins and radix publication. Other Move lists retain their declared
ordering, including copies that consume earlier destinations.
