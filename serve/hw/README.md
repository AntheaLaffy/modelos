# Device mechanisms

`m3/` owns the paired native bootstrap records, physical/MMU operations and
fault/counter buffers. `runtime/` supplies the owner memory/relocation ledger.
The command encoder and exact FIFO ticket API live in `../gpu-native/`; they
are shared by compute and copy owners, with direct GPFIFO/USERD doorbells.

Copy transports use `copy-engine-linear.h` and `copy-engine-transfer.h`.
They retain channel and ObjectMemory leases through the actual SYS release.
`../platform/restore.c` imports two compute contexts followed by up to two copy
contexts and lends an available copy context through the same exact-lease API.
See [COPY-ENGINE.md](COPY-ENGINE.md) for provisioning and functional evidence.

Run only the focused contract for the mechanism being changed. CPU tests do
not establish GPU execution or model-output equivalence. Hardware probes are
single functional checks; standard serving acceptance compares actual outputs
with the reference engine. Timing experiments are currently deferred.

The former timing-only expert/Flash copy probes and their private C batch
encoder are deleted. Serving uses the Rust native DMA batch encoder and the
actual transport above. Retained GPU jobs/results remain the evidence for
historical copy overlap; no runtime timing hook is needed to keep them.

Linear-copy progress and independent CE lease lifetime are now Rust in
`../gpu-native/src/transfer.rs`; the C headers retain only ABI declarations
and contracts. The owner-selected channel and platform's shared CE pool are
unchanged. `python3 serve/hw/transfer-test.py` exercises the adjacent C contracts against
that Rust service; `native-ce-relocation-test.py` also checks the actual native
owner relocation functions through full copy, MMU and residency publication.
