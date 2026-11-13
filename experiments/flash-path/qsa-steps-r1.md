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
