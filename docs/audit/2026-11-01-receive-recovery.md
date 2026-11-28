# Receive lifecycle and matched recovery audit — 2026-11-01

Local audit lane; America/Los_Angeles. This follows
[d9ee385](2026-11-01-controls-backend.md). CPU build/runtime inputs are frozen
at project `d9ee385`; K/L2/proposal review and the mechanical documentation
census cover `d902aa6`. Concurrent dirty trim/test work was preserved and is
not substituted for either snapshot. Only audit documentation/evidence changes.
No GPU or other agent was used. [Bounded evidence](../../results/archive/docs/audit/evidence/2026-11-01-receive-recovery.json)
contains source/build identities, actual output arrays, all nine failed
control probes, raw hashes, recovery statistics and archive checks.

**Open findings remain 0 high, 10 medium and 1 low.** A06 now has a real
end-to-end failure/control/recovery witness; it is not newly discovered or
closed. A13 persists in three more L2 capsules. A12's test-reference subdetail
remains closed. All other finding states remain as in the [index](README.md).

## A06: incomplete connections exhaust the control plane

The source contradicts the bounded transport/lifecycle requirements of design
§§3.1,4.3,6. `serve/serve_core.c:79-89` blocks until the requested receive
length arrives; lines322/341/361 consume header, budget and prompt without a
receive/idle deadline. Lines470-473 close new connections when the count
exceeds16. Line475 sets **send** timeout only. No admitted arena is required
to occupy these sixteen slots. The implementation is wrong at this boundary;
deferred C3 isolation does not remove the availability/lifecycle requirement.

A new four-task documented `serve/build.sh` build of public Linux
`805e7ba2d809bc1d2993153850cbc5ce9868345b` passes in **152 s**, including the
common entry audit. The fresh image is **1057792 bytes**, ELF **11251976**.
Its source files equal the repository's application copies as required by
the builder. A CPU-only guest uses **4096 MiB / four vCPUs**, loader weights,
kernel TCP and loopback forwarding, with no initrd/disk/GPU. The retained
flat weights are read-only inputs, not a newly exported checkpoint.

For each row below, fifteen held connections still permit a normal OP_STATS
reply. Adding the sixteenth causes every new OP_STATS connection at elapsed
1,10,30 seconds to receive EOF. All sixteen held sockets remain open with no
response. Closing one held socket immediately restores a valid stats reply
while the other fifteen remain. Closing all restores zero active/live/arena
and zero admitted/released counts.

| Held input per connection | Bytes sent | Probes with16 held | After closing one |
| --- | ---: | --- | --- |
| No header | 0 | 3/3 EOF | Valid OP_STATS |
| Incomplete header | 1 (`4d`) | 3/3 EOF | Valid OP_STATS |
| Valid SUBMIT header + budget, prompt omitted | 20 | 3/3 EOF | Valid OP_STATS |

The last payload is little-endian `(magic=0x31534f4d,op=1,id=82002,arg=128)`
followed by budget1. The incomplete-header case sends only the first byte of
the same wire format. Each of the nine failed query probes completes in
about0.8–2.1 ms: this is rejection of useful access while idle peers occupy
slots, rather than thirty seconds of query latency. The thirty-second
observation is a bounded witness, not a measurement of an infinite duration
or a proposed production timeout value. Source review establishes the
missing receive deadline.

After all controls, the **unchanged actual acceptance client** passes five
64-token arrays, four concurrent arrays and the cancelled fifth prefix,
100 extra requests and final **115 admitted /115 released**, zero active/live/
arena/user tasks. It completes in **133.776946 s**. The four workers progress
at CPL0/mm-none. QMP shutdown completes with QEMU exit0 and no remaining
socket. Normal correctness does not close the malformed/idle lifecycle defect.

Raw root: `/workspaces/build/audit/20261101-receive` in modelos-dev.
`lifecycle.py`, `receive-lifecycle.json`, `lifecycle.log`, original client
results, image/ELF/config and serial output are retained with SHA256.
The bounded receipt contains the actual five output arrays and concurrent/
cancel prefixes, independently compared again with the versioned reference.
This is fresh build/runtime acceptance with retained reference/model inputs;
it is not a new complete `tests/run.sh all` or fresh HF reference export.

Two audit setup errors remain explicit. A missing private venv mountpoint
stopped before guest creation. The next attempt invoked the documented
client before boot metadata/log creation; its cleanup parent timed out, so
the audit quit that **own CPU guest** through its retained QMP socket and
confirmed exit0. No A06 probe ran in that attempt. Full logs are preserved in
`attempt-start-race/`. The successful retry waits for boot metadata before
polling; product code and assertions were not changed. Both audit guests are
stopped, and neither exceeded4 GiB.

**Serve owner instruction:** bound incomplete/idle receive occupancy at the
node, safely reclaim unadmitted socket/domain storage on expiry, and preserve
admitted-work cancellation/drain/accounting. Demonstrate that useful control
and inference access recovers without the stalled peer cooperating. The owner
chooses the policy/implementation; this audit does not prescribe a30s limit.
**Test owner:** retain this negative/control/recovery acceptance boundary
alongside ordinary correctness; do not count a passing golden suite as A06
closure.

## Matched K1 recovery: all samples and bytes verify

At `9177223`, the committed `serve/gpu-kexec/analyze-linux.py` was rerun
CPU-only on all original raw directories in modelos-vfio. Its complete CSV
and stderr summary exactly match the committed files. Each raw result equals
its committed JSON; every nonempty excerpt line exists in the full console.
All **15 positive guests /120 exact successor token checks**, producer
prefixes, state identity/restore/release and the separate corrupted-state
rejection pass the analyzer. This is readback of other owners' GPU execution;
the audit started no GPU guest or device operation.

| Receiver profile | Emitted outputs | Pause median [min,max], seconds | n |
| --- | ---: | --- | ---: |
| Linux RAM root | 8 | 8.241970 [8.147155,8.255758] | 3 |
| Linux block root | 8 | 8.167172 [7.462823,9.274870] | 3 |
| ModelOS | 8 | 6.029823 [6.029425,6.143159] | 3 |
| Linux RAM root | 32 | 8.141374 [8.140449,8.279086] | 3 |
| ModelOS | 32 | 6.138477 [6.137936,6.233736] | 3 |

The observed lower Linux median divided by ModelOS at emitted8 is
**1.354463x**. All six ModelOS samples exceed5s. Linux also restores the same
KV/cursor without prefix replay. The negative control rejects state-FNV
before receiver CUDA initialization or a successor token. Host-monotonic
QUIESCE_BEGIN-to-first-correct-console-token includes actual kernel replacement;
100ms polling, preloaded-image boundary and unmeasured gateway delivery remain.

All **nine large artifacts** in the manifest, including both kernels, producer
initramfs, model/handoff disks, block-root disk, tiny initramfs, client and
region module, still exist and match length/SHA256. All seven adapter-source
records and the7252-byte analyzer agree with exact committed bytes. Public
source identities remain those named in `results/artifacts.json`; no fresh
stock-kernel build or GPU rerun is claimed by this audit.

The source/packaging control is appropriately bounded. Full-root unpack and
block-root I/O differ, boot/config/firmware/module/frontend choices still
differ, and the three-sample ranges overlap. The0.075s median packaging delta
is below the100ms marker polling interval. No total-pause improvement from
packaging alone, pure process/VM-abstraction benefit, C1/SLO goodput result,
full C2 or native mature-engine acceptance follows. These correct limits in
the owner report require no product rewrite.

## L2: source-bound static metadata replay

At `07610cd`, **no-virtual-proxy**, **sm-observe** and **sm-replay** add three
independent branches. All **nine logical binaries**, encoded/decoded gzip
hashes, boot hashes, counters and register-set digests independently verify.
Every observed register set has17739 offsets and zero counter overflow;
root-free markers pass. The branches must remain separate:

| Variant | CPU resources / GSP class allocations | RPC sends/replies | Meaning |
| --- | --- | --- | --- |
| no-virtual-proxy | 101 /63 | 199 /215 | Removes one unused workload NV70 proxy; RM VA-space implementation remains. |
| sm-observe | 102 /64 | 201 /217 | Compares the real native81952-byte response against a device-specific candidate; sends the query. |
| sm-replay | 102 /64 | 199 /215 | Replaces one control request/reply and its continuation;59 control opcodes/111 pairs remain. |

The stock `joint2` / `mapped8` tapes were re-read with the committed
loss-checking continuation parser. Both complete **81952-byte** response
parameters for0x20800a22 hash to
`281cd60c7490f258e1595c9750bda7982c620024835611c66effd31993bff59d`.
The native observer log reports all bytes equal and an initialized GPU UUID;
the replay log reports a170-SM/85-TPC result. Native payload snapshots were
not independently reconstructed by the audit; this part relies on the
hash-bound log and inspected observer/replayer source boundary.

Public `bf13e94d:src/nvidia/src/kernel/vgpu/l2-sm-order.h:202-215` rejects
virtual GPUs, null/wrong-size parameters and UUID mismatch. The corresponding
`rpc.c:10316-10323` rejects serialized format and goes through normal cleanup
without falling back to a hidden GSP query. These are inspected source guards,
not independently executed mismatching-GPU tests. No reset/bootstrap, generic
API, all-device compatibility or complete RM replacement is inferred.

The documented `JOBS=4 L2_NATIVE_BASE=<audit output>
serve/gpu-l2/build-native.sh sm-replay` also builds independently in **175s**,
with fresh kernel output and public Linux
`87c6adf32eb18c5f9179b80552935285d85953b8` / NVIDIA
`bf13e94d0e295dfdc81993420b5312d71dc2f772`, workload input`5d306454`.
The common entry audit passes. Retained compiler/source/driver caches and
firmware are prerequisites; firmware is bound read-only in a private namespace
at the configuration's fixed reference-root path. This is neither a virgin
host build nor the accepted run's exact binary. No GPU is invoked by the build.

**A13 remains medium:** `summarize-native.py:9-13` still puts family totals
under exact-looking names. New vmlinux exact/family data is636992/735968 for
no-virtual-proxy and637120/736096 for observer/replayer. Each difference is
98976 bytes of percpu data. The binaries agree with the claimed family totals;
the labels remain wrong for exact sections. L2 owns producer/capsule/prose
repair, preserving historical receipts. Identical199/215 totals in two
separate branches do not qualify a combined197/213 result.

Publication readback at94738a2 additionally verifies the full CPU all run
2026-11-01-015157Z-2575733 at projectd9ee385: Unit109.981022s,
Kernel272.349963s, Integration288.415718s.
All nine retained image/ELF/config hashes,17-patch expected/source tree and
actual output/cancel/115-balance checks pass. This is a separate complete run;
it is not composed from the audit connection experiment or older results.

Later publications502f1f2/bdf631f/33365d1 report composed L2 197/213, a watchdog
shutdown control and further matched CUDA/PyTorch controls. Their metadata and
finding-source delta were inspected; their new GPU datasets are outside the
frozen raw-acceptance scope here and remain unverified by this audit. The
earlier separate-branch table is historical, not a claim that a combined owner
result is still absent. The source delta does not fix A06 or section-family
labeling. Publication advancement does not enlarge independent acceptance or
the d902aa6 mechanical census.

## Remaining design and documentation boundaries

| Constraint | Current code/artifact and verdict |
| --- | --- |
| Ring0, no process/VM abstraction | `serve/serve_core.c:216-224`; new ELF/GDT/opcode audit and actual worker/task checks pass. Kernel tasks/page tables remain permitted mechanisms. |
| No libcuda/CUDA userspace, direct RM | Public `3751c479:src/nvidia/arch/nvalloc/unix/src/modelos-rm.c:8-49`; L2 archives/SM source/build retain built-in RM. Ordinary Linux K comparison is outside ModelOS entry, not a hidden helper. |
| Load-time compilation | `serve/gpu-l2/build-native.sh:61-81` and L1 builder remain offline. New metadata replay is not a mature execution-engine port or runtime JIT. Stock DPS/explicit-FP32 qualification remains separate from native execution. |
| Stable mappings / explicit privileged changes | Recorded direct-VA unmaps, new-resource K1 restoration and retained mapping/data identities remain consistent with §5.1. SM metadata replay adds no process mapping service. Full image/generation admission remains A03. |
| Image / Instance / Request / Job / Task | CPU `qwen.h:29-56` / `serve_core.c:42-63,346-434` implement immutable model/domain/arena work. A06 adds a measured control-lifecycle violation; A03/A05, complete generations/epochs, Rust core and real training Job/optimizer semantics remain. |
| C2 three-part split | New K comparison verifies retained data/reconstructed resources, with old/new GPU addresses and actual continuations. Live context is not adopted; K2 remains a negative and full C2/Job/multiple-request/gateway qualification remains absent. |
| Platform memory | RTX host/KV/device allocations and KHO manifests are explicit. No new GB10/arm64/native coherence/SMMU/unique-physical-page capacity acceptance exists. |

Protected operator/design content is unchanged from the previous complete
reading; the committed test plan and dirty owner edits were distinguished.
A10's stale consolidated-test/receiver-link/D1/isolation/status sentences in
the governing design remain wrong; updated proposals are not governing edits.
Only the coordinator may reconcile them. Fresh CPU PASS, bounded K1 pause and partial
L2 replay cannot be reverted or promoted merely to match stale status text.

At supplemental `d902aa6`, **1188 immutable inventory rows** match Git object
bytes/hashes, **1579 local Markdown links** resolve, and JSON parse errors are
zero. Of **1473 external URLs**,266 return HTTP200 and1207 are inaccessible;
unchanged URLs retain prior exact-URL HTTP cache results. Access failure is
not Git-object absence, and mechanical resolution is not semantic citation
validation. No tracked generated binary candidates were found. The one exact
patch/config duplicate is the K producer input and retained result witness.
Only2684 intermediates in the two completed audit builds were reclaimed
(409812456 logical bytes); final image/ELF/config hashes and full logs remain.

**A12 low remains:** besides the earlier throughput output-order and frozen
generator provenance issues, `docs/repo-layout.md:143` still calls
the latest published CPU checkpoint fifteen-patch when seventeen-patch results
are already verified; line140 retains a pending-combination warning
despite the separately published control-phase result. The owner should update
only the affected navigation/status sentences, preserving independent branch
and historical boundaries. No product/report bytes are moved by the audit.

## Precise handoffs

| Finding / owner | Paths and required outcome |
| --- | --- |
| A03 / serve | Public `init/modelos_l1/{launch,replay}.c`, image producers: validate the complete selected image/layout/platform/resource contract before live admission. |
| A05 / serve | Public `init/modelos_l1/probe.c`: preserve adapter/resource/storage ownership after recursive RM-free failure until safe recovery. |
| A06 / serve, test | `serve/serve_core.c`, `serve/client.py`, `tests/`: bound uncompleted/idle occupancy and verify expiry/access recovery plus normal cancellation/drain; preserve the three negative/control witnesses above. |
| A07 / perf | `serve/perf/bench.py`, `docs/perf/`: publish actual-submission TTFT with separate planned-arrival/dispatch measurements and migrate affected results. |
| A08 / perf | Same files: use half-open N/rate offered-window goodput, retain separately named drain throughput and recalculate affected values. |
| A09 / perf | `serve/perf/trace.py`, trace reports: clip every intersecting CPU/API interval before resource unions; preserve old/new results and attribution limits. |
| A10 / the coordinator | Protected `docs/design.md`: targeted current CPU/K1/L2/D1/deferred-C3 reconciliation; preserve C1/full-C2/native-GB10 and native-engine gates. |
| A12 / serve, perf, repo | `launch/parallel.py`, throughput recipe/freeze generator, `docs/repo-layout.md`: correct first-write prerequisites, committed generator provenance and identified status sentences. Test-reference subdetail remains closed. |
| A13 / l2 | `summarize-native.py`, result capsules and L2 report: distinguish exact sections/families and regenerate consistently. |
| A17 / serve | `probe-modelos.py`, accepted Graph/optim archives/manifests: retain exact accepted image/ELF/config/source/compiler and checked outputs, or explicit availability limits; new builds are separate artifacts. |
| A18 / serve, test | `launch/optim.cu`, native loader/page-selection qualification: independent logical oracle and a wrong-map/bypass control with semantically changed required output that fails. |
| Destination gates / trim, kexec, mega | Keep uncommitted candidates separate from public/tested pins; K comparison below5s/gateway/fullC2 and native selected mature-engine/SLO qualification still need owner evidence. Preserve the new matched Linux control and failed candidates. |

Messages use the existing supervisor filesystem queues for the nine named
owners in controller and both Workspaces. File delivery/readback is checked;
**agent consumption remains unverified**. No active lane was interrupted,
concurrently resumed or replaced, and the owner chooses its implementation route.
