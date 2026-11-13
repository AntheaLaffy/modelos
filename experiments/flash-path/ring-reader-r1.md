# Release Flash ring slots at their last reader

Strata records each ring slot's `used` event immediately after
`gather_native_group` (`prefill.cpp:4610–4626` in the retained original
source). Its later MMQ products consume compact group buffers. ModelOS
previously required the whole group chain's D release before copying into
the corresponding half of its ring. That unnecessarily includes gate/up
MMQ, SwiGLU, activation quantization and down MMQ after the last ring read.

`e512e32d` adds a secondary one-word QMD release on the existing gather,
with a private RAM semaphore R at push-object offset368 and value group+1.
For group q>=2, CE waits on R=q-1, the actual gather of q-2, before replacing
that half. The first two halves require no reuse wait. All groups, including
resident-only prefixes, publish their reader sequence. Original D releases,
compute waits for copies C, and compact-group product ordering remain.
The source and destination objects and commands still live through both
channel tickets. R is reset only when starting a new fully retired run.

This uses NVIDIA QMDv5 `RELEASE_ENABLE(1)`, one-word structure, FE_SYSMEMBAR,
and semaphore1 address/payload fields. The existing native chain removes
release0 enable only; release1 survives. No GPU code, new kernel, additional
root launch, extra host wait or native-lane edit is needed. Serial diagnostics
retain a conservative D wait because they do not retain gather descriptors;
the compute-attached fallback keeps its existing sequencing.

Affected CPU checks pass: actual host secondary release through the actual
Rust QMD chain, high GPU address and payload, diagnostic tail preservation,
first two halves without reuse waits, later matching R values, serial D
fallback, per-prompt counter resets, CPU X/output H2D/Y dependencies and
both-ticket retirement. `ROLE_FLASH_PREFILL_RING` exposes gather releases
and CE reuse waits for actual execution. CPU checks establish encoding and
ordering, not GPU operation or speed.

The affected comparison is the immediately preceding functional parallel
path: 5/5 Requests, 640 tokens, TTFT p50 495.305725 ms, mean prompt
409.573717 ms. That version did not beat the earlier 421.694764 ms affected
VRAM-table scene. Parallel dispatch remains functional while this copy
mechanism is completed; the new scene is not a sweep or final c1/c4 pass.
