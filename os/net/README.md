# Net

## What it is

The network stack the serving stage runs its transport on, and nothing more.
`stack.rs` owns smoltcp and the sockets; `nic` owns the device under them.
`bring_up` maps both over the one object pool and translates their result
codes onto the `Result` the serving stage already handles. The module is the
kernel build's, because it maps device BARs and polls real rings; a lib test
supplies its own transport.

## Public interface

`transport::{Transport, Flush}` - the two traits `server::serve` takes - and
`Net`, the implementation over the NIC: `poll` advances the stack once,
`flush` sends what it has queued, `close` releases a slot.

## Depends on

`os/pci` (BARs and config space), `os/nic` (the device) and `os/memory` (the
pool the rings and buffers come from). Knows no model, Step, Request or
policy.

## Test

`./modelos test unit`; `net/stack_tests.rs` runs the stack over a client NIC
the test supplies, with no device.

The single smoltcp interface grows its socket table from the serving owner's
Image demand. Its owned TCP buffers use the existing role allocator backed by
original ObjectMemory/pinned RAM regions. Growth moves Socket owners into the
larger table and updates handles without resetting the interface, connections,
sequence state, unread input or queued output. New listeners use the same port.
The real upstream-client CPU fixture checks pending input/output through growth.
The former fixed-layout NIC RAM arena and size helper are removed.
