# 27B first-token host preparation, 2026-12-02

Source comparison: the 56.122 ms receipt ran `5a943415e`; this follow-up
started at `71b6afb34`. The earlier receipt and checks 46–48 are recorded
in `27b-first-token-20261202.md`. The task also supplies check 49's
63.924 ms for in128/out128. No benchmark settings or receipt numbers change.

## Repeated snapshot preparation

At `5a943415e`, `Store::advance` completed `Frame::mapped` before calling
`native.checkpoint`. At `6c38d32dc`, that call moved before mapping so that
a model could decline an optional copy without first acquiring GPU mapping
ownership. In `71b6afb34`, an unfinished MMU fence therefore re-enters both
checkpoint projection and encoding on every owner service poll.

For the 27B codec this regenerates the schema and region list, resolves the
reservation's mapped range and walks layer geometry. This work is independent
of MMU progress: the producing Flight freezes the same state until the copy
and mapping retire. The existing mapping allocation's `id` is assigned by
the first map reservation and retained through its fence. It can distinguish
the initial projection from later map polls without another flag or cache.
Projection still precedes the first map, preserving the optional-copy refusal
behavior. Restore projects again after the saved frame's prior mapping retires,
using the new destination's reservation. Cancellation and the original copy,
MMU, Snapshot and Flight fences keep their original owners.

`start_save` also already obtains the full committed checkpoint layout. When
the selected prefix is exactly that committed position, asking again for
`SavePrefix(position)` repeats that projection. The complete layout is reused
at that position, including the one-time fallback for a recurrent model that
cannot save an earlier prefix. Shorter projected prefixes still query the
model and retain the original capacity-halving behavior. The single-caller
selection helper is folded into `start_save`.

## Other first-token paths inspected

- The historical native target compiler and current retained hybrid Program
  differ. The current target, shifted prime draft and optional second draft
  retain the MTP state used by later decode. None is deleted in this change.
- Current metadata staging writes the actual target and accepted-length draft
  tables. Its shared zero source and per-Request KV index COPY already avoid
  full metadata snapshots for every variant.
- Current `Preparation::prepare_program_step`, `SlotLease::prepare_commands`
  and template binding already retain immutable commands in their slot;
  a prepared/current slot skips their full CPU restore. No second retained
  command path is introduced.
- Prefix RAM COPY remains between the zero-output first prefill Step and its
  successor. The existing 64-token checkpoint and its payload are preserved.
  The prior report records 156,180,480 payload bytes for that checkpoint.
- Per-owner-turn posted diagnostics are covered separately by `145dfb83f`.
  This change adds no resident timing or diagnostic code.

## Validation and device boundary

The existing dense and hybrid Snapshot tests now also compare `Save` with
`SavePrefix(current_position)`: complete layouts, schema bytes and Regions
must match. The hybrid cases include MTP, split-tier backing and capacity
growth. These are host tests with emulated hardware completion; they measure
no device latency.

Device request: the existing 27B in128/out128 and 0.6B short-request scenes,
using their original configurations, should record outputs, completion counts,
first-token time and the original prefix/COPY/MMU drainage behavior.
Before: README receipt 56.122 ms at `5a943415e`; check 48 68.528 ms at
`1c955df98`; task-provided check 49 63.924 ms. After: 未上设备.

At integration base `705cdb35d`, all four os/models host no-run configurations
and the actual bare-metal role build pass. Ordinary and kernel configurations
each run 19 prefix tests successfully. All 10 Snapshot test results match
the production baseline: five pass and five retain their original failures
(four hybrid shorter-prefix assertions and one dense pending-writer assertion).
There are no new failures. The added exact-position equality assertions pass,
including the cases that later encounter those existing assertions.
Verification logs and the per-test comparison are retained under
`coordinator/pod-agents/t-2101-27b-ttft/verification/` outside the source tree.
Production Rust changes by -10 lines, excluding tests.
