# Provider-owned asynchronous prefix restore

This is a proposed common owner interface, not an implemented cache or a
256K capability. DMA owns Flash checkpoint regions, positional KV, transport,
private bank leases and tier placement. Codex owns the common Rust contract.
The legacy native `PrefixOp` and its fixed exact-key behavior remain available.

The current `Engine::prefix(PrefixOp, Work) -> Result<()>` in
`serve/core/src/objects.rs` completes restore synchronously. Admission compares
one fixed inline key, advances position immediately and increments a hit after
that call. A variable longest match and a pending copy cannot truthfully use
that transition. The Flash snapshot additionally contains running state, so
matching token IDs alone does not establish a usable positional-KV bank.

The new path should be optional Engine methods with default no-match behavior:

- `start_prefix_restore(work, prompt, sharing_scope)` returns no match, a
  provider-owned pending ticket, or completed restore with a consumed position.
- `poll_prefix_restore(ticket)` returns pending, terminal no-match, or restored
  consumed position. A successful consumed position is positive and less than
  the actual prompt length. Retaining at least the final row avoids inventing
  cached logits/sampling state when an entire prompt matches.
- `cancel_prefix_restore(ticket)` requests cancellation and keeps ownership
  until a terminal poll. Unknown completion/errors quarantine rather than
  free request backing under a possible copy.

The names/ABI are proposals; no unpublished symbol is promised to the C
provider yet. A pending ticket owns the loaded Image generation, request
reservation, immutable key storage, running checkpoint and actual positional
KV lineage/bank lease. The borrowed admission prompt slice is valid only for
start; the provider uses its already-owned reserve copy or owns any retained
exact key. Scope isolation remains mandatory; a cross-session key is reusable
only under the admitted sharing scope. No hashes or inline 128-by-256K arrays
are needed. Key and tier bytes must enter existing owner/accounting budgets.

Core adds a restoring Request state which does not enter any Step. Position
stays zero and skipped-token/hit counters stay unchanged while pending. Owner
progress includes that ticket as real work, avoiding indefinite idle HLT and
preventing automatic retirement/unload from escaping its dependencies. On a
completed restore Core validates the consumed bound, then publishes the new
position and hit/skip accounting together. On terminal no-match it schedules
the original request from zero. Cancellation does not release reservation,
bank, key, mappings or copy state before terminal completion.

The provider may report a hit only after all running-state, positional-KV,
fixup and mapping fences needed by the next Step complete. A selected source
manifest or a copied intermediate chunk is still a candidate. Flash's
consumed input position must be explicit: the last emitted token can still
await consumption. Native decode-launch preparation reuse is unrelated.

Publication is a separate follow-up: it begins only at an actual producing
Step fence, and must pin all source regions until the asynchronous save
completes. If a later Step would overwrite a source running-state/KV bank,
provider progress must temporarily prevent that Step. A provider cannot claim
independent asynchronous saving merely because it owns a destination. Cache
replacement retains old manifests while readers exist; tier admission and
uncertain cancellation retain ownership. Cache operation cancellation and
logical Request cancellation have separate terminal receipts.

Implementation should first add Rust state-machine tests with an asynchronous
fake provider: pending/miss/ready, unchanged counters before fence, cancellation,
stale ticket, bad consumed bound, busy placement/unload, scope and idle progress.
Then the C adapter should expose the same ticket/consumed-position contract and
DMA can connect its actual Flash checkpoint and KV manifest. Existing native
fixed-prefix tests must keep passing. The current Flash layout and rope remain
8192; large-context storage and correct execution are separate unfinished work.
