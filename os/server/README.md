# os/server

## What it is

The HTTP/SSE server inside the Image: connection storage, head parsing, body
decoding, admission into an Instance, and the text path.

## Public interface

`server/mod.rs` exports the HTTP head parser and route types, the binary body
decoder, and the serving functions the owner calls to accept, read, admit
and drain connections. The head parser reads framing, the model name and the
optional scheduling headers in one pass. Route parsing propagates missing or
invalid operands to the single unknown-route result.
`GET /modelos_stats` publishes owner-core `cpu_cycles` and its
`cpu_cycle_mask`, observed online execution contexts as `threads`, and actual
external `interrupts`. Hardware observations absent on this platform remain
JSON null. `eval/perf.py` retains the starting snapshot and differences the
ending snapshot over scene traffic, recording the scopes in its receipt.
The native stats response drains deferred diagnostics after sampling these
counters, retaining final output timestamps before guest teardown.
The load generator's numeric `X-ModelOS-Request-Id` is retained with the first
parsed head time and logged at admission with the resolved Instance. It joins
client rows to owner submit/first/last output observations without matching
request order or transforming host and guest clocks.

- Serving calls the one `net::stack` directly, polling with the owner's
  round time. Tests supply the NIC ABI under a real client, so they run
  the same admission over real TCP.
- The kernel prepares/adopts JSON through the original text component before
  Core decodes that exact wire and owns its prompts. An explicit generate
  ordinal selects that Instance, not the next registry entry. Admission pairs
  the resolved registry ID with that Instance and retains the ID in its
  connection through output release, including when the route used ordinal 0.
- `serve::body_range` gates admission using the parsed header extent and
  declared Content-Length. It selects that exact slice even when a TCP read
  also carries bytes of the next request. Partial bodies stay unadmitted.
- `body::align` copies binary HTTP body bytes into the owner's shared words.
  Binary bodies remain in their original input span; admission does not write
  them back or move pipelined bytes. The text component emits the same word
  format. `body::decode` validates the complete request body before
  `serve::admit_body` submits rows in order to the Instance. A refusal retains
  the pending suffix on the connection. Encoding
replaces the body extent in that same connection; prompt lengths come from
the decoded slices, and refusal replies use the connection's retained Instance.

Core's last successful Event contains the final token. Drain feeds each token
to the retained decoder once; at the output budget it returns the final JSON
directly, followed by the normal DONE/zero
chunk. The decoder writes each SSE payload directly behind reserved HTTP
chunk headroom; the one chunk encoder fills its head and tail in place.
HTTP heads, chunk sizes and control JSON use the same bounded formatting buffer.
The owner confirms publication first. After the terminal frame is accepted and transport flush
succeeds, drain separately acknowledges the Request to release its input/KV
reservation. A failed flush or release retains that exact handle in the same
connection; it does not repeat the frame or let placement free live data.
With no outgoing bytes or terminal acknowledgement pending, drain returns to
the owner without polling TCP again; serving already advanced it before the Step.
Deferred admission records retain the complete-body and successful-admission
clock endpoints. Terminal flush records retain the framing and transport-poll
endpoints before release; these are owner-clock boundaries, not peer ACKs.
A frame the transport takes only in part keeps its remainder on its
connection (`stage::Connection::unsent`); `send_at` advances over accepted bytes
without shifting its tail, and the queue clears only when fully sent. Pending
bytes leave before any later byte, so no chunk is ever cut; the terminal
releases its Request only after its own bytes left. A stream that cannot go on whole (more than `serve::UNSENT_BYTES` owed,
or a frame that cannot be built) is written no more, its Requests are
cancelled, and its socket is reset once they release.

## Depends on

`os::engine` (Instance, `admit_paced`), `os::net` (kernel build only).

## Test

```sh
cargo test --lib --manifest-path os/Cargo.toml server::
```

Lifecycle management uses `POST /modelos/control/park/<instance>`,
`POST /modelos/control/activate/<instance>` and
`GET /modelos/control/state/<instance>`. A reply reports the current numeric
Instance state and live Request count; command acceptance is not completion.
A refused command reports that same current accounting when its owner exists.
Lifecycle replies read that accounting directly from the resolved Instance.
Class and VRAM-share routes resolve one registry entry, update its original
metadata and report it; stats traverse those same entries once in registry order.
Parking needs drained
Request/output work. A generate for a Retained model starts its activation
while preserving the original buffered body. Replies remain frozen through
partial transport writes and share the stream's pending-byte sender.

The original ObjectMemory-backed role allocator owns the HTTP input and
connection tables. Each socket owns its input and pending output buffers, including any next
request that arrived before the current one retired. Registered
Image batch and publication widths size the tables, including a waiting cohort
and the control port. Each capacity query walks the registry once, using each
ready Instance directly. Growth reserves all tables and grows the same NIC stack
before committing new logical sizes, retaining sessions, partial bodies and
terminal releases. Accepted socket indices select the same input and response.
CPU transport tests cover fragmented unequal bodies, accept order and growth.
A failed socket read retires that connection while the same pass keeps reading
the others. Resident on-time and undated admission rows keep their already
sorted local order without a quadratic suffix scan; missed deadlines and timed
wakes retain the cross-model positions and per-Instance deadline repair.
An accepted socket keeps its input buffer across polls with no incoming bytes;
idle reads skip head parsing, while restart presents retained next-request bytes once.
Request restart retains input and drained output capacity, moves pipelined bytes
in place and resets their actual received extent; connection retirement releases both buffers.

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

Training control uses `POST`, `GET` and `DELETE` on
`/modelos/control/training/<instance>`. Admission waits for the complete binary
body, then delegates to the original engine owner; replying never drives a GPU.
The retained Program and operand ABI, exclusive Instance lifetime and training
scope are documented in [the engine interface](../engine/README.md).
