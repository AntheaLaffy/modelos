# Versioned state

`Version`, `initialize`, `copy_version` and `commit_batch` are the canonical
state publication interface. `Commit(n_keep)` tracks consumed input history,
never generated output. The unused C ABI names are removed; existing Rust
validation/lineage semantics are preserved. Image schema/bank/Q8 decoding is
shared with the one GPU CopyPlan and prefix provider, not copied per model.

`kv::KvPool` owns one ObjectMemory KV allocation. Its private Request spans
reuse AddressReservations and real Object pins. `KvReservation::begin_write`
records one append Step without publishing Version. Explicit unsafe fenced
commit/abort calls publish or drain that same writer and preserve ownership
on refusal. This append-only path does not implement arbitrary GDN state,
COW prefix sharing, GPU initialization or a second cache/allocator.

`PoolSource` adapts admission/release to that same pool and ObjectMemory table;
it has no execution or polling callback. Initializing a fresh logical Version
requires a provider proof that the physical pool initialization already fenced.
Model adapters use the same public validation/whole-batch Commit ports; no
architecture-specific state publisher lives in Memory. Native stores these pins in its charged Inputs arena and publishes its original
canonical batch only after the matching Step drains.

Callers supply charged metadata and actual producing/reader/MMU/visibility
fences. Memory has no device polling loop. CPU `kv_reservations` and scoped
`memory::state` tests compile the sole OS crate under mtp-build/cargo; their
emulated fences do not qualify physical KV or native serving integration.
