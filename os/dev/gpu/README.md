# GPU device mechanisms

`mod.rs` is the public module root. It owns command encoding and the exclusive
post/poll transport; callers supply mapped storage and hardware addresses.
There is no model, Request, scheduling policy or GPU kernel in this module.

- `channel` owns FIFO credits, direct GPFIFO doorbell publication and ticket retirement.
- `dma` encodes copy-engine transfers, device semaphore acquires and SYS releases.
- `launch` encodes compute descriptors and dependent launch chains.
- `transfer` retains native transfer leases until their exact ticket retires.

The native library imports this root and reexports its existing API names for
its callers. Its former mechanism source files are deleted, so types and
implementations have one owner. Rust checks are adjacent to the mechanisms;
the serving C fixtures link the same implementations. Hardware bring-up and
page-table code remain at their current ports until their owners move them.

The sampling-counter kernel argument builder stays with the native kernel
composition library; it is not a copy-engine device mechanism.
