# Flash prompt StreamRing room

The 22:00Z RQ5-M1 run (`results/bench/20261214T220010Z-b92f1570e-modelos-g485.json`)
completes the 448-, 27,648- and 48,064-token requests with TTFT 3.3 s, 85.6 s
and 149.9 s (about 320 prompt tokens/s, linear in length). The 75,520- and
156,224-token requests reach the 180 s request timeout without a first
token, so `ttft_p99_ms` stays the only missing output. Engine counters are null
in that job, so the split between stages is not recorded.

Prompt Expert placement offers the PCIe path `room = 2 * GROUP` (32) blobs per
layer, although the StreamRing is sized as the larger of `GROUP` blobs and
half of the row/activation scratch, doubled. Every other routed Expert runs on
the CPU in eight-row batches. The ring therefore usually holds many more blobs
than the policy was allowed to fill.

The layout now records the whole blobs the ring holds (bounded by the Expert
count) and both the policy `room` and the COPY operand list bound use it. No
allocation changes; the CPU/PCIe split still follows the policy's PCIe share.

Host checks: default-stack `models --lib flash` (102), kernel-feature
`flash::runtime` (14), and the `x86_64-unknown-none` role release build pass.
No latency gain is claimed; the hourly device benchmark measures it.
