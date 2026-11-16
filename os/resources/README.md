# Shared resource values

`resources` is the public value/trait interface used by Memory, devices and
execution. It defines Object identity, placement descriptions, Request work,
Ops, cross-device flags, exact Tickets and Completions, plus `Device::post/poll`.
A Busy post accepts nothing; an accepted post owes one exact completion.
The core and resource error classes keep their existing distinct meanings.

These values own no allocator, device, scheduler or model admission. Memory
constructs non-Copy Move plans after retaining backing, and checks its pending
Object/version before commit or cancellation; models cannot construct plans.
The caller-backed `Table` sizes metadata from charged storage. SourceExtent
is an immutable read projection, not IO or a physical-address grant.

Dependencies are only shared values, core atomics and caller storage. There is
no Engine or Memory implementation import here. Compile via `os/Cargo.toml`
and the canonical Cargo target. Existing Memory Move, Engine Step, prefix,
GPU and disk tests exercise the same type definitions and ownership paths.
CPU checks do not establish physical mapping, DMA or model arithmetic.

`Status` is the one shared Step-lifecycle value, consumed by model interfaces
without importing the scheduler for that type. The engine re-exports it for
its existing callers and remains the owner of Step construction/progression.
