# QSA step records in the existing metadata mirror

Strata fills each position's QSA step record in CPU storage, then uploads it
to `steps_dev` before its layer loop (`prefill.cpp:2932–2936`). The ModelOS
scores, tail scores, top-k and prompt-attention arguments still named
`p->host.va+p->steps` after grouping-table publication was fixed. Those
repeated GPU readers therefore still accessed host-mapped RAM.

`9053f269` moves the CPU `steps` array immediately after the bounds arrays
and includes it in the existing contiguous published prefix. QSA consumers
name `group_tables.va+steps`; CPU construction keeps its own RAM view.
The mirror becomes94,464 bytes per run, from86,272, and its allocation
98,304 bytes. At49 runs the published prefix is4,628,736 bytes per prompt,
401,408 bytes more than before. CPU-only counting/order and PLE data stay
after the prefix. The first four grouping arrays retain their offsets.

The same two ordered DMA transfers publish the descriptors and metadata,
with the same28-word command prefix and final LIST1 release. Every GPU
consumer still waits on LIST; both channel tickets retain the object lifetime.
No new DMA submission, host wait, device code or module is introduced.

The affected host fixture compiles the actual allocation layout and actual
`prefill_qsa` function. It checks that all four consumer classes point into
the VRAM prefix, including the second256-query batch and nonzero p0, and
that CPU construction retains correct per-position records. The publication,
CPU-join and dual-ticket lifetime fixture also passes. `ff8c6418` fixes only
the fixture's weight macro to consume the real layer argument. Complete
current image TU syntax passes with canonical flags (0.51 s).

These checks prove encoding and publication, not GPU operation or benefit.
The next ordinary five-request PF0 scene compares with reset-idle-r1:
TTFT p50 434.036154 ms, mean prompt413.447893 ms, remaining region outside
PLE and paired Expert wall170.220172 ms. Attention's historical completion
phase is an elapsed envelope, not a pure-kernel cost assigned to this table.
The final standard c1/c4 comparison remains after the implementation batch.


## First GPU submission: native boot failure before Flash

The r1 canonical build passes (#297,00:06:24–00:09:17 UTC). Its scene
fails00:09:17–00:09:26 at `ROLE_NATIVE_MODEL_INPUT_ERROR -22`, followed by
`ROLE_RUNTIME_ERROR`. There are no completed Requests, profile or QSA GPU
observations. This is a whole-job failure; no QSA gain/failure is inferred.
The raw job and all original outputs stay intact.

The new native presence probe read into `u8 page[512]` on the stack, while
the actual platform stream rejects destinations not aligned to512 bytes.
The native lane had already independently fixed it in `6f53f173` before
DMA's proposed one-line alignment edit, so DMA left that source unchanged.
Presence now opens/checks availability/closes without reading; activation
performs the real header read in its aligned owner RAM object.

The DMA-owned CPU regression exercises the actual presence function,
actual platform stream read and actual activation header poll. Both v2/v3
headers pass at64 caller stack offsets; presence does no I/O and activation
uses a correctly aligned4KiB destination. Initial fixture expectations
were updated for the concurrently landed repair and v3's complete table
space; no production input check was relaxed. Commits `5f21aa7e`,
`e61bc794`, `ad78837b` retain that test history.

A fresh `qsa-steps-r2` submission repeats the same QSA implementation and
ordinary affected scene after the native boot fix. This is recovery of an
unreached measurement, not another configuration or a parameter sweep.


The r2 build#298 passes00:17:53–00:20:45, including the native presence repair;
the scene passes00:20:45–00:22:09. All five Requests complete640 output tokens.
All five metadata-prefix receipts are94,464×49=4,628,736 bytes. All231
Expert/GPU-wall pairs are valid. Idle reset reuse and336 parallel GEMMs per
prompt remain. The exact oracle is unavailable for all five; raw output-ID
comparisons to reset-idle-r1 are retained in `qsa-steps-r2-analysis.json`.

HTTP TTFT p50 is439.404819 ms versus434.036154 ms before, TPOT8.376872378 ms
versus7.812140110 ms. No serving improvement is demonstrated by this one
affected scene. The extra GPU metadata table works; that does not establish
an isolated attention cost or a final c1/c4 number. Failed r1 remains a
native pre-request boot failure, separate from this actual QSA execution.
