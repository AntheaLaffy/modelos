# Historical engine work

Historical engine tuning and standalone guest wrappers are in experiments/pre-one-system/serve/engine. Their prior results retain their original boundaries. Current work uses the one image and ./modelos test suites; frozen stock-Linux baseline workers remain under serve/perf and serve/core.


The canonical native provider in `native-owner.c` takes an explicit
`source_instance` on every stateful operation, including relocation and the
forward emitter callback. Program bindings, owned objects, request/KV slots,
metadata, command frames, tickets and profiling counters belong to that state.
The production dual-path adapter in `serve/core/engine.c` currently owns one
default state and keeps the existing ABI. The GPU channel remains a serialized
device lease; passing an Instance does not create a context or a new reservation.

The native-owner host test interleaves two independently allocated states with
the same request/slot IDs and different prompts and VA ranges. It checks device
lease contention, refusal to consume another state’s completion, partial-prefill
resumption, metadata and KV ownership, and independent release. Device arithmetic
and completion are mocked. This proves state separation inside the provider;
it does not qualify two distinct model Images, producer VA partitioning, the
Rust service registry or actual multi-model GPU activation.
