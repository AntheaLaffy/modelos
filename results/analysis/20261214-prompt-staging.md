# Prompt expert staging capacity

The [11:00 UTC RQ4 receipt](https://github.com/yunwei37/modelos/actions/runs/49270802354)
records a 940.669-second sample run with two missing latency outputs; all four
single-rate variants passed. The first prompt had 447 tokens. Later admissions
had 27,632, 48,031 and 75,476 tokens. The trace continues committing 512-token
prompt chunks, and its final source/compute pool counter is 692.215 seconds.
These counters identify substantial prompt work; they are not additive device timings.

The [RQ2 receipt](https://github.com/yunwei37/modelos/actions/runs/49137576164)
has no observed requests for sessions1/2. Sessions4 completed one request
(TTFT 6452.913 ms) and admitted a 95,948-token prompt. Both receipts report a
captured staging capacity of 16. They remain failing/incomplete measurements.

`CompositionLayout::new` reserves two intervals of at least sixteen maximum-size
expert blobs in `StreamRing`. `PromptBody::step` can publish 32 COPY operands,
but `FlashSlot::read_join` also applied the captured window's 16-entry cap to
prompts. This unnecessarily sent additional eligible groups to CPU execution.
Prompt admission now publishes the existing 32-entry capacity. The published
PCIe fraction, kept-source requirement and captured-window limit still apply.
No additional storage is allocated.

The existing request/bank regression checks prompt admission and proves that
its quota fits every layer's actual charged ring. Hardware latency gains and
completion of the missing requests require the scheduled device measurement;
host checks alone do not establish either result.
