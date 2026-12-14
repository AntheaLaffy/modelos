# Native tensor activation

`Upload::new` consumes one original inherited Channel, borrowing each Body read's original RAM Object. `poll` uses the same private Space/MMU,
CAB5 builder, GpuDevice and whole Step to initialize weights/rotary in VRAM.
Native staging pieces already come from the header extent; their destination
is the piece offset minus that extent offset.
All reserved sources join the targets in one MMU slot batch beside disk reads,
including when some targets borrow RAM staging instead of allocating VRAM;
the final upload fence still waits for every disk load.
The native prefix fits the Instance share, or device capacity when uncapped, after
already owned VRAM, code and shader-local demand. Physical admission requests reclaim
when peers occupy that capacity; a zero placement budget keeps tensors in their RAM
staging. KV also falls back to RAM when
the remaining physical VRAM cannot hold it beside local storage and metadata.
mapping references are published once when that batch fences. Each COPY borrows
its payload directly from Body only after that piece's disk fence, without a
second source descriptor table. Source/destination PTE fences precede CE submission. Final SYS release and whole-Step identity
precede `tensor_parts` or channel hand-back. Partial and
unknown ownership is retained; no Drop frees or resets resources.
Completed native COPY sources remain in RAM for a fast park/wake while room
is sufficient. They do not count toward the mandatory RAM floor. When a peer
needs physical RAM, or can grow its expert cache only after reclaim, the
retained owner unmaps those sources and waits for their MMU fence before
releasing their duplicate RAM. Cache allocation stays bounded by physical
free RAM; prospective sizing includes reclaimable sources to request cleanup.
Tensor targets, including borrowed RAM tails, remain mapped for serving.
A later park of a Body whose duplicates were reclaimed returns its reader
through the existing eviction path; growth that keeps weights mapped can
still rejoin those targets without reconstructing the missing sources.

Depends on Body, the original ObjectMemory/VA broker, original MMU and GPU
transport. This is not module upload, KV/input initialization or Instance
Binding. Use canonical kernel-feature checks, the existing DMA/Step subset,
and the changed-source actual GPU boot; CPU mocks do not qualify hardware.


Graph expert-cache activation supplies its residency mappings to `Upload::new`.
Both formats share preparation of their charged metadata, command buffer and
command mapping. Their metadata regions use one ordered offset/alignment walk;
the retained Move list supplies its own appended count. Command sizing uses the shared `dma::batch_words` rule.
The native target allocations use the same ordered asks as
the owner's room query; graph mappings remain borrowed after the command slot.
Both formats use `poll`: it attaches one Mover, appends source Moves, and
observes their fences through the body's Step. Graph construction traverses the
retained banks once and binds their COPY lists together in charged storage.
Residency constructs staging parts with one directory iterator; Upload pairs
that same bank order with the trailing staging mappings instead of searching
and recounting the bank table for each source.
Those lists are submitted only after the model writes initial bank content;
the upload no longer rescans the directory for each bank COPY.
Native pieces whose disk and mapping fences have completed share one listed
Move per pass, including intersections across fragmented target extents. They
use the existing independent pipelined batch and one final SYS release instead
of a host submission/fence for each piece. Each payload/target intersection
writes a disjoint destination, including fragmented VRAM and retained-RAM wake.
The same slot mapping path handles the graph command and native sources.
The charged descriptor frame uses core Layout arrays and extensions.
Image Zero records use `zero_copies` from a reserved zero word after the command
batch and before its release word. The same Move list and completion cursor
clear retained RAM arenas or streamed VRAM targets in Image order. RAM arenas
borrow existing mappings; a bank without an alias uses a temporary mapping.
Temporary mappings drain through the existing source retirement path before the
record completes; subsequent payload writes wait for that completion.
Dense and program allocations precede cache placement; actual VRAM free/largest
extents minus the existing reserve determine its prefix. Body retains one RAM
staging chunk and any RAM-resident suffix. The same WeightReader fills each
chunk over the source disk's negotiated lanes. Only its exact completed disk
Steps allow the CE submission, and only that CE Step's identity and drainage
allow staging reuse. RAM suffix chunks need their disk fences only.

Ready cache slots are published after the complete stream. The first model
round copies program/dense banks as before, without a duplicate expert upload.
The inherited channel continues into graph Code. Resident retains Upload's
command/MMU ownership alongside Residency; park/unload/pressure retire it in
the existing reverse-stage order. Partial or unknown disk/CE work remains
owned on failure. The single staging backing remains with Body until its
aliases and all model readers retire. Runtime RAM-tier adoption can use all
of its existing chunk/address capacity, beside its unchanged RAM reserve;
it no longer relies on retaining a RAM mirror for each VRAM chunk.


The model's typed `CacheChunk`/`cache_slot_offset` geometry describes packed
resident payloads. Flash prepares immutable tables from the original Expert
formats, rounding individual blobs to 4K and chunk boundaries to 2MiB. Body's
three original disk parts and Walk's GPU group pointers share those offsets;
Image slot IDs and internal blob ABIs stay intact. The default model port
keeps fixed-stride layout. Runtime miss-tier slots still use their original
maximum stride; that separate pool has not been compacted by this change.

Packed chunk VAs also skip every original program/tensor/control alias and
both original driver windows. Physical byte compaction does not grant a
contiguous virtual aperture at the capture's cache base. Optional dense,
program and cache placement previews the actual remaining unique-Cubin code,
KV, local-storage and metadata allocations against the same physical range
ledger, in their construction order, preserving the existing 256MiB margin.
Already admitted native backing is included in current free VRAM. The same
charged graph Program table serves demand preview and Code construction.

Graph bank copies are ordinary Object Moves, using the same target intersections
as native pieces. Intersections stream directly from the fenced Mapping table
into charged COPY storage, without temporary target or Move lists. The completed
serial is Upload's completion state and clears on retirement.
The publisher's bank `keep_staging` bit retains Flash banks
for residency tables and Request restoration; Qwen weights and rotary clear it.
Only retained banks have permanent staging mappings. Other bank reads map one
source at a time, copy at their original bank offset, wait for Copy and MMU
retirement, then release their RAM backing. Cold loading preserves each bank's
continuous GPU alias, including banks larger than a RAM staging piece. Fast
park/wake reuses the resident banks without reading or uploading them again.

Native RAM weight tails use the existing mapped block Move when free VRAM
fits inside the current Instance share. Selection drains compute and prefix
work, transfers borrowed staging ownership to the tensor allocation, and copies
through a temporary alias before replacing the original VA. The original
Mapping stays pinned through COPY, replacement and alias retirement fences.
No heat sample or new timer is needed. A pending placement holds only its own
owner; other Ready owners can promote within their shares while activation
progresses. A park after staging ownership transferred uses the cold-reader path. Weight movement
is recorded as `ROLE_WEIGHT_BLOCK`; access-counter KV records stay separate.
Native admission sizes a finite share independently of transient free VRAM,
less its held objects and upcoming code/local allocations. The same physical
admission then requests reclaim before allocation. An uncapped activation uses
device capacity so temporary peer residency does not select a lasting RAM tail;
both keep the ordinary partial placement in RAM when the budget cannot fit all tensors.
