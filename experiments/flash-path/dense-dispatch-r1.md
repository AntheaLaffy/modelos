# Existing cuBLAS modules: dense dispatch parity

The VRAM grouping-table result leaves154.422ms outside PLE and paired
Expert wall regions. A retained capture audit finds65distinct360-byte
cuBLAS parameter/shape records, all with resolved parameters. The existing
BF16 and F16 module artifacts already contain196entries each; the current
ModelOS dispatcher selects only two tile descriptions and always uses K1.
No module or device code was compiled for this audit.

`f42acf4f` makes two bounded host dispatch changes using the same modules:

- Native QKV with `[T=141..159,N=10240,K=2560]` in the actual capture uses
  F16 `128x64_64x3`, **serial split-K2**: mode0, K slice1280, grid24×10×2,
  and a tile semaphore pointer at parameter byte48. ModelOS now selects
  two partitions when a large output's SM-wave occupancy improves to at
  least90%, retaining the generic path otherwise. On the captured shapes
  this reproduces that serial dispatch. It is not parallel split-K.
- The common GDN/QSA output projection `[N=2560,K=6144]` now uses existing
  F16 `64x64_64x6`, matching the capture, instead of choosing128x64 merely
  because N is divisible by128.

Each split launch reserves a separate zeroed tile-semaphore array in the
current RAM descriptor stage, before its argument bank/QMD. The same existing
stage-to-VRAM-list transfer publishes both descriptors and semaphore zeros,
before the existing LIST acquire permits compute. Storage stays private and
cannot be reused until the run retires. No extra DMA submission, host wait,
parallel reduction, GPU kernel, public API or model Image is introduced.
Stage capacity is checked before carving; failed reservations launch nothing.

The actual host function is compiled in a CPU regression and compared against
all five captured QKV parameter blocks byte for byte, substituting only actual
buffer addresses and documented unused padding. It verifies grid/shared
memory, unique semaphore lifetimes, zero initialization, insufficient capacity,
an unsplit larger-row case and the output tile. Timestamp reset/accounting
and publication/dependency regressions also pass. These establish encoding
and ownership, not actual GPU execution or performance; one affected profile0
standard scene follows.

`ROLE_FLASH_PREFILL_GEMM` reports serial-split launch and semaphore-byte counts
per prompt so the GPU run can confirm that the new path actually executes.
Different partitioning can change rounding; output IDs will be observed
alongside completion and timing, without an identical-token gate. More cuBLAS
choices, especially parallel split-K with its actual reduction module, remain
separate future work. This is not a claim to reproduce the entire cuBLAS
dispatcher for unobserved shapes.

The offline catalogue remains at
`/workspaces/.agent-state/lanes/ws/dma/strata-cutlass-catalog-r1.json`.
Its CPU ABI fixture, including exact raw source lines, is committed at
`serve/hw/fixtures/flash-cutlass-serial.json`.
