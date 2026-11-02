# Pre-execution self-review

The experiment adds a real transport/ack boundary rather than counting another
console test. The full Linux receiver is a same-core/engine competing mechanism,
not an eager/reload strawman. Source preparation and GPU execution are identical;
receiver boot/network costs differ and must be decomposed rather than called a
throughput gain. Reconnect retries/ACK pacing affect measured client pause.
No old TCP connection is falsely called preserved: clients reconnect.

State must include actual emitted token cache and committed ACK count, because
GPU completion, sending and client receipt are different facts. Advance KV/cursor
before sending a token, preserve the result before network failure, and replay
unacknowledged results. Never recompute the lost token with an already advanced
KV position. Bind reconnect to generation and reject ahead/outdated ACK state.
The retained bitmap/queue guards remain in force; network address comes only from
static guest configuration. Trusted test-only six-slot profile is explicit.
Finite duplicate suppression does not imply durability or crash consistency.
