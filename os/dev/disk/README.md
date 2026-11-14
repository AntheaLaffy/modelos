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
`RoleBlockQueue` currently binds the existing polled read transport; its real
NVMe/virtio write/flush binding is unfinished. The generic write contract does
not establish physical cache offload or NVMe peer-to-peer operation.

Focused check:
`cargo test --manifest-path serve/core/Cargo.toml --lib disk::`.
The adjacent fixtures verify byte round trips, delayed flush publication,
read-only rejection and uncertain ownership against the real ObjectMemory Move.
They establish transport contracts on CPU, not hardware or model output.
