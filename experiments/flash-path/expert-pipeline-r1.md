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


The affected scene completed on 2026-11-14, build #299, job
`/workspaces/modelos/jobs/bench-flash-expert-pipeline-r1`: 5/5 requests,
640 output tokens, independent oracle unavailable for all five. Dedicated
CE pipelined batches were 489/401/363/368/526 per prompt. All seven Expert
RAM banks actually mapped at 2,097,152-byte granules. The suspected small-page
fallback therefore does not explain this scene.

TTFT p50 was **438.709393 ms**, versus QSA-r2 **439.404819 ms**; TPOT p50
7.483504843 versus 8.376872378 ms. This one affected scene per change does
not demonstrate a prompt improvement. Mean prompt was 420.679069 ms, PLE
11.654715 ms, paired Expert GPU 195.551392 ms and wall 242.108870 ms;
wall-minus-GPU 46.557478 ms and remaining prompt-minus-PLE-minus-wall
166.915483 ms. These intervals include dependencies, copies and scheduling,
and are not pure kernel or CE bandwidth measurements. All 231 GPU/wall
pairs were valid; table publication remained 94,464 bytes x49 runs. Three
streams matched QSA-r2; two differed at 103 and84 positions,187/640 total.
This is an output comparison, not independent accuracy validation.

The implementation remains functional; no repeated arms or mapping change
is justified by these observations. The next missing attribution is time
inside a ready compute segment versus time waiting for its prerequisites.
Existing completion deltas fold both together. A segment diagnostic can
bracket the actual chain after its C/D acquires, using existing semaphore
methods and retaining both real tickets. Its instrumentation overhead must
remain separate from serving claims. The full standard c1/c4 confirmation
still waits until the implementation batch ends. Analysis and all raw data
remain under the lane and job directories.
