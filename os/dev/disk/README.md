# Disk object moves

The Core imports this Rust module as `crate::disk`. A single `DiskDevice`
executes existing batched Step `Move` Ops through one `BlockQueue`.
Disk-to-RAM and RAM-to-disk share the same owner, chunking and completion path.

A write destination must validate as exclusively owned writable cache storage.
Immutable Image/source extent queues reject writes before accepting a Move.
Every data command retains its RAM source through completion; all writes then
require a queued flush. Only that terminal fence returns successful completion,
after which the Step can publish the object's new location. Unknown post/poll
ownership keeps both extents and the active command; a fenced I/O failure lets
the owner abort while preserving the original Object.

`ExtentQueue` translates immutable logical source extents and drains all
accepted reads, including out-of-order failures. It is deliberately read-only.
`RoleBlockQueue` binds reads, writes and queued flush to that same polled
transport. Only an explicit `cache-vdX` open grants cache write authority; it
requires an advertised writable, FLUSH-capable device. The dedicated device
is exclusive cache storage, never a promoted boot/Image/model input. The
transport accepts exact sector-aligned cache objects and rejects unaligned
writes before admission, without read/modify/write of neighboring sectors.
Virtio writes and flushes fence on their one-byte status, not read payload
length. Flush admission waits for prior commands to retire.

The existing boot NVMe Image partition remains read-only: it has no admitted
writable cache namespace. This binding and its CPU contracts do not establish
physical NVMe cache offload, peer-to-peer operation or a served prefix hit.


Focused check:
`cargo test --manifest-path serve/core/Cargo.toml --lib disk::`.
The adjacent fixtures verify byte round trips, delayed flush publication,
read-only rejection and uncertain ownership against the real ObjectMemory Move.
They establish transport contracts on CPU, not hardware or model output.

Run `python3 os/dev/disk/test_role_queue.py` for the C/Rust boundary fixture.
It compiles the production role queue and Rust adapter, emulates device DMA
and used-ring entries, and checks write/flush/read byte agreement, permission
and alignment rejection, and retention on malformed completions. It does not
access a physical disk.
