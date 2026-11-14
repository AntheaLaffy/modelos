# Independent copy runlists

`bootstrap/replay.h` provisions COPY4 and COPY5 in the shared VAS. Each has its
own TSG, GPFIFO/USERD arena, error page, CAB5 object and work-submit token.
Returned tokens must identify distinct runlists, separate from compute. A
rejected allocation or shared runlist aborts production. There is no engine
sweep, guessed token or direct runlist-memory edit.

The GB202 RM default topology uses LCE4 for enhanced system-memory reads and
LCE5 for enhanced writes. The retained `dma-native-topology-r3` paired producer
actually allocated both on this card: COPY4 token `0x400d0003` selects runlist13,
COPY5 `0x400e0001` runlist14, and both compute channels select runlist0. Both
boots accepted LOW/HIGH compute interleave and CTA preemption controls. The
paired compiler admitted all four context records. Actual independent copy
execution, compute preemption progress and model-output agreement remain
separate consumer checks; allocation alone does not qualify them.

Record42's existing context ABI carries both copy contexts after the compute
pair. The producer, plan compiler, bootstrap loader and owner all use that same
layout. The owner selects a free copy context and acquires its exact lease;
concurrent owners can borrow the other context. A busy pool lends no context.
The existing three-context input remains readable during base replacement.

`mos_native_post` publishes GPFIFO, fences, publishes GPPut, fences and writes
the actual inherited doorbell token. `mos_native_poll` returns credit only
when the command's final SYS release matches its exact value. FIFO cursors,
wall time and a timeout are never completion evidence. Releasing a copy lease
also does not replace an ObjectMemory mapping fence.

The functional transport uses `copy-engine-linear.h`,
`copy-engine-transfer.h` and the native DMA command encoder. Preparation and
post/poll share the serving implementation. Read/write copies must keep source,
destination, descriptor, semaphore and channel leases alive until retirement.

Focused CPU checks:

```sh
python3 -m unittest bootstrap.test_copy_channels
cargo test --manifest-path serve/hw/runtime/Cargo.toml --test native_context
```

These execute the actual producer functions, channel selection and four-context
import against host/RM doubles. They check independent engine allocation,
shared-runlist rejection, partial allocation failure, pool contention, unique
queue pages/tokens and retained ownership. They are not a hardware copy probe
or reference-output qualification. Raw historical GPU measurements remain in
their original jobs and results; no timing campaign is needed for this landing.
