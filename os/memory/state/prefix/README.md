# Prefix state

The parent module holds the one exact-token radix, dependency keys, leases and
tier accounting. Snapshot contains no second cache or allocator. Its backing
is a charged Object from the same ObjectMemory used by every other Op. Flash
includes its positional KV pages, index pool and initialized page maps in that
Object. A frozen root survives its producing activation and follows the same
RAM/disk Move; restoration populates the writer's own bank before appending.

Snapshot preparation copies the immutable schema into the Object's prefix and
pins that Object. RESTORE pins the retained Snapshot Object directly before
moving the Snapshot into its Step ticket. Radix entries keep tier charges;
ObjectMemory remains the physical identity, without a second backing label.
SAVE publishes a ready descriptor only on the exact Engine
Step ticket, successful device completion and unchanged frozen Commit. RESTORE
requires the same logical Instance identity and exact retained schema. Neither
operation posts or polls a device or publishes a model Version itself.

The Store's StepTicket holds the Snapshot and its pin from preparation through
accepted-work drainage. One CompletedStep controls publication or restoration;
Snapshot neither caches completions nor converts device outcomes. SAVE failure
leaves no ready entry; RESTORE failure returns the same saved Snapshot. Cancellation
retains accepted readers until that ticket drains. A ready Snapshot still owns its
Object; radix readers and every mapping retire before Memory frees it.

Disk/RAM Moves use the existing Move and post/poll devices. The frame must be
back in RAM with its mapping and data fences complete before restoration.
Opaque provider/mapped C-vtables and their duplicate polling phases are deleted.
The Engine's charged radix/Snapshot ownership now serves real RAM reuse:
`c-native-prefix-ram-r2` saves/restores63 inputs /7225344 payload bytes across
park/reactivation and completes both original Requests exactly. Disk-tier
serving and actual disk store/readback remain unfinished.

The caller computes the backend frame layout from the model schema and passes
that exact `FrameLayout` to `Snapshot::prepare_save`. Memory retains its opaque
offsets, byte charge, schema and Version; it never calls a GPU frame encoder.
Version, backing-tier and lease checks remain in this same preparation path.

Selected append snapshots retain both the saved prefix Version and the
producing frozen Version. The model supplies the exact selection; Memory
checks lineage and final source stability without decoding model geometry.
The same radix can extend stable caller-owned node arenas. Invalidation hides
a key from new lookup in its Entry phase, including during SAVE or Move.
Accepted work and reader leases retain that Entry until fencing; completing
invalidated work cannot publish it again. Frames keep no separate valid flag.

MoveOp's typed begin/finish methods call the same radix implementation. Begin
blocks new readers and charges both backings. A real completed data/flush fence
commits destination accounting; fenced rollback restores the source. Unknown
physical ownership never calls finish. The Engine's migration leaf joins this
metadata to the original Disk ObjectMove without a second index or byte copy.

The Engine Store now retains the exact lookup reader across that disk Step,
blocks frame access while migration owns it, and reports a restored disk
source even after its frame is physically back in RAM. Its original mapping
retirement and RamBuffer pin handoff precede a spill. Readback remaps the same
Snapshot Object; it must not allocate a replacement with unrelated bytes.
Known admission refusal returns the original reader, while uncertain I/O
retains both owners. These Store paths have host queue/flush tests; binding
the physical cache medium into the serving owner's tick remains unfinished.
