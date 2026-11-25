# os/server

## What it is

The HTTP/SSE server inside the Image: connection storage, head parsing, body
decoding, admission into an Instance, and the text path.

## Public interface

`server/mod.rs` exports `http` (request line and head, `Route`, `BODY_BYTES`),
`body` (`Request`, `decode`, `decode_words`, `align`, `MAX_REQUESTS`,
`MAGIC`, `VERSION`), `serve` (`Transport`, `accept`, `read`, `admit_body`,
`frame`), `admit` (`admit`), and `event` (the SSE frames a Step's completion
publishes).

- `serve::Transport` is the one seam to the network. The kernel build's
  implementation is `os::net` over the NIC ABI; a test supplies its own,
  so the same admission runs in both.
- The kernel prepares/adopts JSON through the original text component before
  Core decodes that exact wire and owns its prompts. An explicit generate
  ordinal selects that Instance, not the next registry entry. Admission pairs
  the resolved registry ID with that Instance and retains the ID in its
  connection through output release, including when the route used ordinal 0.
- `serve::body_range` gates admission using the parsed header extent and
  declared Content-Length. It selects that exact slice even when a TCP read
  also carries bytes of the next request. Partial bodies stay unadmitted.
- `body::decode` reads a body as words; a body follows a variable-length head,
  so it is **not** word-aligned and `body::align` copies it into caller words
  first. Both entry points stay.
- `admit(instance, session, now, requests, handles)` maps each decoded Request
  through `sched::admit` to `Instance::admit`, reporting the index of the one
  that was refused and keeping the ones already admitted.

Core's last successful Event contains the final token. Drain feeds that token
to the retained decoder, then emits its final JSON and the normal DONE/zero
chunk. Every SSE payload uses the one HTTP chunk encoder. The owner confirms
publication first. After the terminal frame is accepted and transport flush
succeeds, drain separately acknowledges the Request to release its input/KV
reservation. A failed flush or release retains that exact handle in the same
connection; it does not repeat the frame or let placement free live data.
A frame the transport takes only in part keeps its remainder on its
connection (`stage::Live::unsent`) and leaves before any later byte, so no
chunk is ever cut; the terminal releases its Request only after its own bytes
left. A stream that cannot go on whole (more than `serve::UNSENT_BYTES` owed,
or a frame that cannot be built) is written no more, its Requests are
cancelled, and its socket is reset once they release.

## Depends on

`os::engine` (Instance, `sched`), `os::net` (kernel build only).

## Test

```sh
cargo test --lib --manifest-path os/Cargo.toml server::
```

Lifecycle management uses `POST /modelos/control/park/<instance>`,
`POST /modelos/control/activate/<instance>` and
`GET /modelos/control/state/<instance>`. A reply reports the current numeric
Instance state and live Request count; command acceptance is not completion.
A refused command reports that same current accounting when its owner exists.
Parking needs drained
Request/output work. A generate for a Retained model starts its activation
while preserving the original buffered body. Replies remain frozen through
partial transport writes.

The original ObjectMemory-backed role allocator owns the HTTP input and
connection tables. Each socket retains a separate head/body span until
admission; parsing another connection cannot replace its bytes. Registered
Image batch and publication widths size the tables, including a waiting cohort
and the control port. Growth reserves all tables and grows the same NIC stack
before committing new logical sizes, retaining sessions, partial bodies and
terminal releases. Accepted socket indices select the same input and response.
CPU transport tests cover fragmented unequal bodies, accept order and growth.

A full Instance or private KV pool leaves a complete POST in `Adopt`. The
already charged per-socket input span retains its encoded wire and original
text decoder slot. Later owner passes restore that wire into shared scratch
and retry admission, without resending the POST, reparsing JSON or tokenizing
again. The same transport index, session and resolved Instance remain owned.
Only successful admission enters `Stream`; terminal transport release returns
the Request's actual KV reservation. The existing multi-row primitive still
reports an admitted prefix; the independent HTTP-client cohorts use one row
per POST. Server CPU cases cover refusal, release and later adoption, while
the actual-Image fixture runs 128 original-length reservations over a smaller
private pool with emulated math/MMU. Physical receipts qualify guest behaviour.

Each retained wire also records prompt plus output reservation demand. The
serving pass reports each waiting wire once; active Requests come from the
Instance's separate retained ledger. Capacity growth can stop new admission
while those old Requests and their output references drain, without reparsing
the pending JSON or changing the original POST.

Serving-table growth reserves the text component's decoder credits together
with connection/input/event storage and the existing network stack. This keeps
encoded waiters visible to the Image owner's KV-demand accounting beyond the
boot floor, without tokenizing again or allocating a second request table.
