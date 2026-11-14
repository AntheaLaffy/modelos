# The one role platform

`./modelos build` compiles these adapters with the one Linux-source role entry,
owner, object/Step core, polled NIC and smoltcp. CPU fixture and GPU service use
the same image. Historical adapters are under experiments/pre-one-system (since deleted).

## Optional regression counters

Drain Requests, then POST `/modelos_profile/reset`; reset rejects an in-flight
GPU/text Op. GET `/modelos_stats` after the complete HTTP/SSE stream. Profile
mode stays enabled until another reset or boot; default boot has it disabled.
These counters allocate no storage at runtime and do not select another profile.

- `profile_tokens` counts completed model output IDs; `profile_loops` counts owner rounds.
- `owner_ns` order: core poll, core post, text completion poll, TCP/NIC poll,
  TCP write, event/detokenization, receive/admission, flush, complete active
  owner round, idle HLT wait. The complete round contains the earlier stages;
  waiting is separate. Poll and post include device adapter CPU work.
- `engine_profile` retains the existing16-value version3 layout: version,
  prefill/decode calls, prefill/decode host wall intervals, metadata-copy CPU,
  output-read CPU, submission CPU, GPU-clock interval, valid clock samples,
  four unused values, prefill/decode GPU-clock intervals. GPU-clock samples
  bound post to CPU-observed completion; they are not pure kernel arithmetic.
- `text_profile` has9 values: calls, mailbox-post to helper entry, helper
  execution, helper completion to owner observation, synchronous role-command
  wall time, then existing tokenizer, detokenizer, envelope and request count.
  They are available only when `text_profile_available=1`. Text execution
  and the existing tokenizer/envelope intervals overlap. Helper is used for
  admission tokenization; detokenization runs on the owner.
- `ROLE_GPU_DISK` boot logs report read_ns and crc_ns separately. Read includes
  queue post/poll and virtio service; CRC validates the original disk bytes.

Counter resets and stats requests are outside the timed stream. Collection
uses the shared launcher/request/gate library; no new image, oracle or runner.
The pinned old control exposes profile reset/read via binary7373 ops8/7 and
its existing HTTP `/modelos_gateway_profile?op=1/2` for text/TCP CPU counters.
Mark unavailable control counters as unavailable; CPU time and wall time are
different boundaries. Raw snapshots stay outside Git.

## Worker role policy

The owner acquires an actually idle CPU for encoding and retains it while
parsed requests are queued. At a completed device Step or before owner idle,
it parks an unused helper; GPU-only work does not reserve a spinning helper
for the entire request. ROLE_CPU polls its mailbox, ROLE_IDLE uses the fenced
idle-entry handshake and HLT, and publication sends an IPI only to a parked
core. Production role changes have no synchronous serial trace; the same image's
CPU fixture retains its transition witness. A missing worker is admission
backpressure, not a connection abort.

The owner drains a bounded ready-output batch (up to `2 * OWNER_BATCH + 1`
event/write attempts, covering a token plus terminal event for each batch row)
without a TCP poll between its SSE writes. It then calls `mos_net_flush` once
if input/output or a completed Step made progress. An empty GPU busy-poll round
has no redundant explicit flush. Regular `mos_net_poll` still advances TCP
ACKs, retransmission, window/FIN state and NIC publication; ring/socket
backpressure and larger backlogs continue in subsequent owner rounds. Input
reads/parsing also drain at most `OWNER_CONNECTIONS` progress actions per round.
This is bounded cooperative device work, with no host tick or task scheduler.

After the existing optional profile reset, `profile_output_batches`,
`profile_events` and `profile_flushes` expose those application-level counts.
The flush counter counts explicit owner flush calls, not all NIC notifications
or the publication performed inside regular TCP polls. Counts include profile
control responses; they must not be described as one hardware kick per Step.
Default serving leaves these counters and component clocks disabled.


Encoder scratch and owner stream state now use separate instances of the same
AOT program. A CPU Op only prepares token rows without live Request IDs; after
its completion, the owner validates/adopts the wire and owns all decoder IDs.
Owner event/drop calls never access the encoder heap. WABT call-depth state is
also per instance, without native TLS; each context's mutable native descriptor
occupies separate cache lines. Shared entropy/clock callbacks use atomic pointer
publication. Initialization allocates the two bounded regions before serving.

`encode_overlap_events` and `encode_overlap_releases` count successful owner
operations while an encoding completion remains outstanding to the owner.
They describe this owner-observed interval, not an exact CPU instruction overlap.
The existing profile reset clears them; it still refuses a pending encode.
No serialized text cleanup queue remains. The encoding connection itself is
retained until its Op fences, including on EOF/timeout, as before.
