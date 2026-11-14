# Role profile adapter

`runtime.rs` binds the freestanding profile to the shared OS modules. `gpu.rs`
and its modules adapt mapped GPU objects; they do not supply another engine.

`wait.rs` implements the single bounded CPU address wait. It accepts the exact
release value, arms UMONITOR, rechecks, and uses a future absolute TSC deadline
for UMWAIT. Every wake returns to the owner so other CPU and disk dependencies
can progress. Without WAITPKG it performs one pause. The owning channel poll,
not the wake itself, retires the Op and its operands.

Run `python3 kernel/role/test_wait.py` for the actual algorithm's race/budget
checks and a host execution of its CPU instructions. Prompt/Ple/CE integration
is covered by `python3 serve/hw/prefill-ple-test.py` and
`python3 serve/hw/prefill-disk-test.py`.

The instruction operands follow the [Intel instruction reference](https://cdrdv2-public.intel.com/782156/325383-sdm-vol-2abcd.pdf).
