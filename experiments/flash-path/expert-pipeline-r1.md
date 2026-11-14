# Independent Expert copies on the existing CE path

The current prompt's Expert copy list reads stable RAM and writes distinct
slots of one ring half. Those transfers do not overwrite one another's
sources or destinations. Descriptor publication and CPU output copies have
different dependencies and continue to use the ordered encoder.

`df1efcdc` selects the existing `mos_native_dma_batch_pipelined_pushbuffer`
for dedicated-CE Expert batches. Only each data transfer's type changes from
non-pipelined2 to pipelined1. The same one final NONE+SYS semaphore release
publishes C, which compute acquires before gathering. R still protects the
q-2 gather reader before ring reuse. Source objects, mappings and commands
remain held through the existing dual-channel retirement. There is no new
kernel, public interface, GPU channel, extra post or host wait.

This is a current-path optimization to verify once, not a claim that the
older g155 experiment used another engine: it already used COPY(4), and its
pipelined arm was worse. Since then CPU automatic sharing, VRAM metadata
publication and the ring last-reader dependency changed. No mode, ring-size,
transfer-size or clock sweep is introduced. The current affected comparison
is QSA-r2, 439.404819 ms TTFT p50, not a historical best or final floor.

The actual segment CPU regression distinguishes pipelined Expert batches
from ordered publication and CPU joins, uses distinct ring destinations,
and retains first-half/R/serial fallback and both-ticket checks. Metric reset
checks pass. All five existing actual Rust DMA encoder tests pass, including
unchanged final SYS release, exact type-only packet changes and validation
before command publication. The complete image TU syntax check passes.
`ROLE_FLASH_PREFILL_CE pipelined_batches` records use in the next GPU scene.

A standing `ROLE_FLASH_RAM_MAPPING` line reports each Expert RAM bank's real
GPU mapping granule after its completed map. Allocations already request
2MiB alignment; this is observation, not a new admission rule or proof of
mapping-related speed. Raw scene results must establish actual execution,
request/output counts, timing and output differences. No GPU gain is claimed
before that scene; final c1/c4 remains after the implementation batch.
