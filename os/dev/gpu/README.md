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
An original counter-2 wait keeps its first non-triggering arrival; a successor's
counter join keeps its DECREMENT. Original QMD bytes and final fences remain
owned through full Program retirement. Unsupported side effects are rejected
before any staging bytes change. This replaces the earlier path that launched
the now-ready wait kernel after its semaphore acquire.
