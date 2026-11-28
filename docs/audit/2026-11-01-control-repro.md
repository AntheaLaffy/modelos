# CUDA control, protocol provenance and event-input audit — 2026-11-01

Local audit lane, America/Los_Angeles. Baseline258324e follows
[37febaa](2026-11-01-parallel-rm.md); source refresh4eddd01 adds canonical
kernel4c53bcc1, with publication refresh througha222426. [Bounded evidence](../../results/archive/docs/audit/evidence/2026-11-01-control-repro.json)
records exact checks and limitations. Current findings remain **0 high,
10 medium, 1 low open**. A07/A08 gain a working frozen-client implementation,
but the published perf source/results are not thereby corrected. A12 gains
two concrete reproduction/provenance details. No other agent was used;
only audit documentation was authored and no GPU was accessed.

## Same-arithmetic stock control

For ownerd2834fa the audit independently verifies all448 golden output IDs,
all696 unique case/position steps, summary means/medians/sums and the native
decomposition. The stock raw trace is65571600 bytes, SHA256
`95385d1e3bb7026573ba6aabfac07c42830e881af2d2a42b30862a40383275f4`;
598 ioctl call/return pairs match with zero reported capture gaps.
Checkpoints occur in the first two prefill steps; those steps are excluded
from decode summaries. No whole-buffer/instruction coverage claim follows.

| Stock CUDA subset | Steps | GPU body ms/step | Host wait ms/step | Median host submit microseconds |
| --- | ---: | ---: | ---: | ---: |
| Original five prompts, decode | 315 | 31.369464 | 31.381348 | 9.434 |
| 128/128, decode | 127 | 91.963288 | 91.975353 | 11.899 |
| 128/128, prefill | 128 | 34.666075 | 34.677833 | 9.2995 |

The earlier native Graph body is91.516236ms/step. These similarly slow body
times support the owner's inference that this implementation dominates the
gap. They do not establish an OS speedup: one pass, unlocked clocks, Linux
versions and request-path boundaries differ. The six-layer JSON correctly
leaves missing TCP/scheduling/fault/cold-upload measurements unknown. A
source-level absence of warm bulk weight/KV copies is not an exact PCIe-byte
measurement; command/token traffic remains present.

The stock receipt binds three retained named artifacts: cubin, reference
binary and initramfs. All three current bytes match their accepted hashes.
The audit regenerates the reference C source from immutable producer AST
transformations and versioned golden headers, then runs the documented gcc
subcommand in an isolated output directory. PASS0.115237s, gcc14.2.0; the
30952-byte executable is exactly SHA256
`ed91013bc602b9f1c24e5d8462ac411305631f7d7a039e27a82138a4e654ed33`.
The source is also byte-equal to the named accepted build. Full initramfs
packaging and GPU execution were not rerun. The ordinary cubin remains
`a59ea7c8…`, already independently reproduced in the prior audit.
A read-only A17 availability refresh finds mutable native image0b473de6…
matching none of the five frozen native run receipts checked. Native
image/ELF/config retention remains open; this successful stock
artifact binding does not replace those native artifacts.

## Frozen v2 client and A12 reproduction details

`serve/gpu-l1/throughput/protocol.py:15-56` separately computes first-token
minus actual client submission, scheduled-arrival latency and dispatch
delay, and uses the declared half-open N/rate arrival window for open-loop
goodput. A CPU-only counterexample independently verifies this behavior:
two requests at2/s, submission TTFT0.5/0.2s, window1s, goodput2requests/s
and4tokens/s, versus drain-inclusive0.8requests/s over2.5s. The client is
self-contained and no HTTP/GPU request was sent.

**A07/A08 remain medium, now partial.** At baseline258324e the frozen file
contains the correction, while committed `serve/perf/bench.py` still has its
original612adc0 formulas and no committed `serve/perf/metrics.py` exists.
No regenerated historical perf summaries/bounds are independently admitted
by this finding. A09's committed start-filter interval selection is also
unchanged. Preserve the distinction between a corrected future client and
the published measurements that still need migration.

**A12, low — serve/perf.** `throughput/freeze-protocol.py` hashes live source
files and records two transformations. The captured bench hash differs from
the committed bench hash; its metrics source is absent from the clean
checkout. Running the generator on archived committed inputs fails with
`FileNotFoundError: serve/perf/metrics.py`. The frozen client still works;
this is a regeneration/provenance limit, not an observed request failure.
Publish/identify the exact corrected source inputs or make the generator's
development-only prerequisite and frozen-artifact path explicit. Retain
the successful snapshot rather than silently replacing its provenance.

**A12, low — serve.** The new documented baseline recipe first runs
`parallel.py --out .../throughput/baseline`, but that producer writes
`qwen-gpu.h` before creating the directory (`parallel.py:112-120`). Its
directory creator is in the next `throughput/prepare-reference.py` command.
The audit reproduces that first-command failure with a valid compiler and
a fresh output stage. Make the complete fresh-stage recipe initialize its
output or express its precondition before the first writer. This extends
the earlier standalone-builder detail; the older native ordered
`launch/prepare.sh parallel` recipe remains separately valid.
`prepare-reference.py` also uses an absolute perf-sglang CUDA include path;
that dependency remains a prerequisite rather than a portable build claim.

## New canonical kernel and real CPU networking

Serving's public805e7ba2 pin and its build inputs are unchanged from the
prior four-component audit; their earlier builds are not repeated or
relabeled as new results. Canonical kernel4eddd01 does change source pin
to **4c53bcc1dbfc8f116e5aa8575247dc9e5b8ebac9**. It removes synthetic
uevent/Netlink input and public socket-control paths while retaining
internal kernel consumers. Public source steps are5c3f6d86/99201c68.

| New independent action | Result |
| --- | --- |
| `JOBS=4 LINUX_SRC=… BUILD_ROOT=… kernel/build.sh modelos-trim-cpu` | PASS62s; fresh public623616-byte image and complete entry audit PASS. |
| Official exporter, isolated Git indexes | All15 core and16 with-KHO patch bytes match the owner record. Trees are `15fcec011bfbb3a6af5d99e28091decd41ad7ea1` and `6bb6e07b8fa34eca4099f8b45918474a8b880b7a`. No worktree was altered by application. The shallow source initially refused missing ancestry; documented deepen64 supplied it, without exporting a root-sized patch. |
| `kernel/build-network.sh modelos-network` at4c53bcc1 | PASS228s; fresh984064-byte image, complete entry audit and forbidden-family checks pass. |
| Documented `kernel/test-network.py --build … --run-dir …` | PASS132s; one4096MiB/four-vCPU CPU-only guest, all5x64 outputs, concurrent/cancel prefixes and115/115 zero-live-resource balance match. QMP stop/QEMU exit0; guest is stopped. |

Audit raw dev root is `/workspaces/build/audit/20261101-continuity`.
An initial audit invocation incorrectly treated the experiment label
`modelos-serve-rebase-probe` as a `kernel/build.sh` config. It exited before
compilation/guest creation with “No configuration”. This was the audit's
wrong entry point, not a product failure. The corrected commands are the
existing ones in `docs/kernel-trim/serving-rebase.md`; they build the fork's
application and reuse the canonical client without editing product code.
The disposable symlink from that failed attempt was removed.

Both event-input cuts' six-profile arithmetic records independently match
their deltas. Each step's five bounded cold-boot logs check all four20-second
workers, return37 and QMP quit; its separate TCP outputs/cancel/balance and
two-boot KHO checksum markers match. The committed logs are bounded exports:
the original full-console hashes were not independently rehashed by this
check. RM-without-firmware profiles and CPU KHO markers establish no GPU
runtime or full C2 claim. The compiler/config differences explain why this
canonical network profile is not interchangeable with the default805e7ba2
serving image.

At the initial baseline, formal `tests/run.sh all` run
`2026-11-01-235622Z-2188959` at10ba9b05/13-patch eb321 passes independent
readback (Unit99.004958s, Kernel290.961163s, Integration279.857440s).
The later genuine15-patch run `2026-11-01-002819Z-2312034` at5529a4dc is
also independently checked: Unit114.418916s, Kernel272.241282s,
Integration261.742628s, all PASS. All nine retained hashes, full outputs,
cancel/balance gates and expected tree15fcec01 match. Source-only15 CPU
images remain644096 bytes, distinct from the full public623616-byte image.
The formal integration component still builds serving805e7ba2/1057792 bytes;
the audit's canonical GCC984064-byte runtime is a separate acceptance.
These are real separate runs, not a composite `all`.

**A12 test-reference detail found then closed.** At4eddd01,
`tests/kernel_series.py` lacked the available events record and its
`core.result_tree`/`patches` schema. Owner5529a4d adds both. The audit executes
the committed selector function with new15 and prior11/13 records, checks
exact hash-sequence/tree matching, and verifies the subsequent15-patch run's
expected tree against its independently reconstructed tree. This specific
test handoff is closed; A12's stage/protocol-provenance/migration details remain.

## Quote48 policy and candidate-engine limits

The coordinator's targeted `docs/design.md` section0 addition now requires
a qualified mature megakernel framework, or standard optimized kernels under
CUDA Graph, for the primary execution-engine comparison. Hand-written kernels
remain functional/minimum-size controls. This audit's exact C binary and
same-cubin timing verification do not promote the strict FP32 prototype into
an eligible primary engine. A10's other older status/C2/isolation conflicts
are not closed by this one policy addition.

Owner7c45baa records live Mirage source/dispatch investigation and candidate
builds without claiming new ModelOS/OS-speedup acceptance. The audit does not
rerun the90-branch remote scan or GPU tests. It independently recomputes the
published CPU reduction counterexample: the stated halving reduction loses
128 unique peaks out of384 positions, while256/512 and padded384 lose none.
This verifies the mathematical defect witness, not that it explains every
upstream BF16 model mismatch or qualifies any corrected engine. Successful
dispatch/build and exact-token/GPU/backend admission remain separate.

## Design conformance and remaining handoffs

| Constraint | Evidence and boundary |
| --- | --- |
| Ring0, no service process/VM abstraction | 4c53 `init/main.c:689,1546`, `init/modelos.c:66,118`; fresh C entry audit and canonical networking acceptance show kernel-only workers/mm-none and no user-entry roots. Internal kernel tasks/page tables remain. |
| No libcuda/CUDA userspace, direct RM |805e7ba2 `init/modelos_l1/launch.c:73-91`, driver3751 `modelos-rm.c:8-49`; prior native evidence unchanged. `launch/reference.c:29` libcuda is a full-Linux comparator, not ModelOS execution. |
| Load-time compilation | `parallel.py:112-120`, typed `launch.c:39-60`; prior entire cubin reproduction and new exact reference-binary regeneration. A03 complete selected-image/layout/platform admission is still open at805 `launch.c:143-147`. |
| Stable mappings, explicit privileged changes |805 `launch.c:39-60,73-91`, `parallel.py:64-72,99-107`; new event guards specialize unused inputs without creating a per-request userspace VM. |
| Image/Instance/Request/Job/Task | Current fixed fixture and C CPU request domains remain partial architecture. A05 `probe.c:110-112` failed-free ownership and A06 `serve_core.c:79-89,461-480` incomplete/idle connection lifetime remain. Complete Rust/Job semantics are not established. |
| C2 split | `serve/gpu-kexec/request-producer.c:15-22` publishes validated named retained RAM; the earlier native request-state artifacts distinguish data from reconstructed resources/live contexts. Prior real single-request KV/cursor evidence persists; CPU KHO and prepared Linux comparator do not complete multi-request/Job/live-context/5-s/gateway acceptance. |
| Platform memory | 805 `launch.c:143-148` explicitly uploads discrete-GPU weights and binds VRAM state. No native GB10/arm64/coherence/unique-physical-page or CPU-offload policy result follows from the quiet CUDA control. |
| OS attribution and deferred C3 | Same-cubin control supports a scoped explanation; quote48 requires the same qualified mature/standard optimized engine for primary comparisons. No whole-path same-SLO1.3x benefit or isolation acceptance is claimed. |

A10 governing-design inconsistencies, A13 exact/family section labels and
A17/A18 acceptance artifacts/page-selection control remain open. A18's
proposal/test-gate response remains credited. Source availability and
private HTTP limits remain explicit; bounded link/inventory results are
in the evidence. All1188 immutable inventory rows and1472 local Markdown links pass; no JSON parse errors. Of1459 external URLs,259 return HTTP200 and1200 are inaccessible. Request/cache and access limitations remain explicit. No existing closure is reopened without new evidence.

| Owning lane | Paths / precise outcome |
| --- | --- |
| serve | A03 full admission, A05 failed-free ownership, A06 bounded lifecycle; A17 exact native artifacts; A18 discriminating wrong-mapping control. A12 `launch/parallel.py`, `throughput/prepare-reference.py` and guide: make fresh-stage ordering/prerequisites executable. |
| perf / serve | A07/A08 `serve/perf/bench.py`, corrected metrics source/results and frozen provenance: publish/check the correction and migrate affected results. A09 `trace.py` interval clipping remains. Keep stock/native timing boundaries and unknown copy costs explicit. |
| test | `tests/kernel_series.py`: the selector/schema detail is closed by5529a4d, with prior11/13 compatibility checked. Preserve new15 formal acceptance, historical13 passes and standalone canonical network identity separately. |
| trim | `kernel/`, event reports: preserve tested/public source equivalence, config/compiler distinctions and full-console/artifact locations. New canonical profile acceptance is not default-serving-pin promotion. |
| l2 | A13 `summarize-native.py`/capsules/prose: exact versus family labels remain; previous19-variant and continuation-reassembly checks retain their snapshots. |
| kexec | Retain request-state and matched-Linux comparison provenance/pause boundaries; no new accepted comparison is inferred from prepared code. |
| repo | A12 navigation/provenance migration: keep per-pin image identities, original logs and immutable witnesses; generated source snapshots are not discarded as dead duplication. |
| the coordinator | Protected `docs/design.md`: targeted A10 reconciliation with current15 formal acceptance, canonical/default-serving distinctions, same-arithmetic control and remaining C2/C3/GB10 boundaries. |

Only audit paths are committed. Handoffs use existing supervisor queues;
file delivery/readback is distinct from agent consumption. Active writers,
dirty sources and other lanes' guests were preserved.

