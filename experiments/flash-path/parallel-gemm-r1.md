# Captured parallel GEMM and cuBLAS reduction

The next dispatch piece reuses original cuBLAS binaries and changes only
host arguments and launch sequencing. No GPU code is authored or compiled.
The previous serial split experiment regressed and is disabled by default;
this path implements the distinct captured parallel algorithm.

`serve/offload/prefill-gemm.h` encodes the captured 360-byte Universal GEMM
and 224-byte cublasLt reduction arguments. Supported choices are the retained
three-row-tile family (129–192 token rows): BF16 N320/K10240 with 11 K parts,
BF16/F16 N512/K2560 with 7 parts, and F16 N640/K2560 with 5 parts. Other
shapes keep the existing dispatcher. This does not reproduce the library's
whole dispatcher or infer choices for larger four-client chunks.

The producer writes independent FP32 partials with beta zero. Its immediately
chained original reducer sums the parts and applies the operation's original
beta, including the low-half BF16 accumulation. The existing QMD dependency
chain orders producer, reduction and the next use of the private workspace;
existing final run fences protect descriptor/scalar storage. No extra host
wait or DMA post is introduced. Scalar alpha/beta are encoded both by value
and at valid GPU addresses in the same published descriptor stage; captured
CPU-stack addresses are never copied into the running GPU ABI.

A maximum 2,752,512-byte partial buffer is carved from the existing private
GPU work object for these shapes. It is reused only after the dependent
reduction. Capacity is checked before the producer; descriptor exhaustion
returns through the existing run-error/drain path. Per-prompt
`ROLE_FLASH_PREFILL_PARALLEL` reports completed producer/reducer encodings,
workspace capacity and cumulative partial-output bytes.

The module catalogue appends the two original K32 producer entries and exact
original reduction entry when the reduction binary is supplied. Old inputs
retain their previous catalogue and emit capability zero. The workspace's
canonical Flash input adds the retained original
`/workspaces/modelos/jobs/bench-strata-matched-clock-r1/strata-baseline/module-350-691.cubin`
(7,646,504 bytes, SM120; reducer text 13,824 bytes). The existing BF16/F16
modules remain the other two inputs. No source/model copy, boot image or
base is added. Input before/after receipts stay in the DMA lane directory.

The offline audit resolved all 21 arguments for 6,010 reducer records.
`serve/hw/fixtures/flash-cutlass-parallel.json` retains raw provenance for
20 producer and 45 reducer parameter variants. The actual host builders
match their bytes after substituting live addresses and unused padding.
`prefill-parallel-test.py` also checks actual producer/reducer order, beta,
valid scalar locations, insufficient workspace and unsupported-shape
fallback. Dense default/diagnostic ABI, metrics and publication dependencies
also pass their affected CPU checks. Implementation commits are
`93c1ac80` and `d131a8ec`.

These checks establish host encoding and lifetime, not GPU correctness or
speed. One ordinary PF0 five-request auto-share scene follows, using the
canonical single build and normal locks. Its result must show capability,
actual parallel counts, completion/token counts, timing and output differences.
The final standard c1/c4 measurement remains after the implementation batch.


The first submission was interrupted before building. At the next wake its
last phase remained `waiting_active_reader` (2026-11-13 10:49:47 UTC), with
no driver process, build log, job directory or completion marker. There is
therefore no GPU result to assess. Original r1 logs stay unchanged; a new
`parallel-gemm-r2` submission repeats the same implementation and affected
scene. The phase log alone does not establish why the process disappeared.


## r2 GPU execution and affected timing

The ordinary build ran 23:02:38–23:05:35 UTC and the affected scene ran
23:05:35–23:08:13. `bench-flash-parallel-gemm-r2` passes 5/5 Requests,
640 output tokens. All prompts encode 336 parallel GEMM/reductions with
2,752,512-byte workspace, 654,925,824–729,243,648 cumulative partial bytes.
Serial split counts are zero. Tables remain 86,272 bytes per run ×49.
All 231 GPU/Expert-wall pairs are valid, with zero invalid samples.

TTFT p50 is **495.305725 ms**, TPOT p50 **9.280778079 ms**, versus the
previous VRAM-table affected scene's 421.694764/7.898958819 ms. Mean prompt
is 409.573717 ms, PLE 14.986836 ms, paired Expert GPU interval 185.143443 ms,
paired wall minus GPU 45.146803 ms, remaining prompt region 164.296634 ms.
Expert wall and CPU work change materially, so there is no isolated GEMM
speed claim. These are single affected scenes, not the final c1/c4 result.
The exact oracle is unavailable for all five; per-position output differences
against the retained table-r2 streams are recorded in the DMA lane's new
`parallel-gemm-r2-output-comparison.json`. Raw results remain intact.

The next source difference is the ring's last-reader boundary. Strata
`prefill.cpp:4621–4625` records its ring-slot used event immediately after
the gather. ModelOS currently releases a segment only after gather **and**
gate/up, SwiGLU, activation quantization and down MMQ. Those products read
the compact group buffers, not the original ring. Requiring all of them
before copying into the ring is an unnecessary dependency. A distinct gather
completion semaphore can permit that copy while retaining the existing D
chain and group-buffer dependencies. Its gain remains unmeasured.
