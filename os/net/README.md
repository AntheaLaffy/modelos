# Net

The network stack the serving stage runs its transport on, and nothing more.
`stack.rs` owns smoltcp and the sockets; `nic` owns the device under them.
`bring_up` maps both over the one object pool and translates their result
codes onto the `Result` the serving stage already handles, so `server::serve`
stays testable without a device.

`Net` is the transport: `poll` advances the stack once, `flush` sends what the
stack has queued, `close` releases a slot. A caller decides nothing here; each
method is one call.

The module is the kernel build's, because it maps device BARs and polls real
rings. A lib test supplies its own transport.

Depends on `os/pci` (BARs and config space), `os/nic` (the device) and
`os/memory` (the pool the rings and buffers come from). Knows no model, Step,
Request or policy.
