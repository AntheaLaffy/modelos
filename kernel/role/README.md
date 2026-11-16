# Role archive boundary

`runtime.rs` is the executable composition root. Its sole `start_kernel` symbol
passes the model factory into the OS entry. Mechanisms, allocator state and the
owner loop live in the OS; model semantics live in the model implementation.
There is no second object registry or execution loop here. `idle.patch` belongs
to the Linux entry/idle boundary.

The public build is `./modelos build`, preceded by `--dry-run`, with every output
under `/workspaces/core/mtp-build`. `--runtime-only` constructs the archive and
does not qualify a Linux link or boot. The receipt records actual source/diff.

Dependencies are `modelos-core` and `modelos-models`. GPU/model integration tests
live in `tests/`; real serving uses the unified boot job. A freestanding compile
or archive does not prove physical device execution or model arithmetic.
