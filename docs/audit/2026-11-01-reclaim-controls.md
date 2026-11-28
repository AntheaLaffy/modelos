# Public CPU closure, buddy reclaim and L2 controls audit — 2026-11-01

Local audit lane, America/Los_Angeles. Frozen project
91236bd9419af648355bdf0ec0804e9501b7ae83; previous snapshot90197e5.
This covers257 changed paths, including the124 paths deferred at the preceding
publication. [Machine evidence](../../results/archive/docs/audit/evidence/2026-11-01-reclaim-controls.json)
contains commands, actual arithmetic, source/artifact hashes and limits.
The [original statement matrix](2026-11-01-design-conformance.md) and
[successive source audit](2026-11-01-follow-up.md) remain the cumulative
baseline; this report updates changed boundaries, not unexecuted claims.

**0 HIGH / 13 MEDIUM / 1 LOW open. A02 closes.** No new product finding.
Protected operator/design files and capture.c/capture-elf.h are byte-identical
to90197e5. A21 remains the previously reproduced1152/1280-byte metadata
ambiguity. No GPU or other agent was used. The only guest started by this
audit is the official CPU harness's bounded guest sequence, each at most
4096MiB/four vCPUs. Reading VFIO artifacts did not acquire/use a GPU.

## Clean documented builds: A02 closed at exact public defaults

Command: JOBS=4 bash tests/run.sh all, from a clean committed project sandbox.
Run2026-11-01-064743Z-3324810 at91236bd completes **unit 133.890s PASS, kernel 302.594s PASS, integration 312.693s PASS**.
The harness invokes unchanged documented kernel/build.sh for C and Rust,
serve/build.sh, common final-ELF static audits and actual guest/client tests.
Kernel suite time includes both builds, audits and boots; integration time
includes serving build and runtime. Separate per-command elapsed times were
not instrumented and are unknown.

Kernel public pin c32c72bb350c2b291bf7e1928dfd46188e01a14e reconstructs
23 ordered source-only patches on pristine v6.18.57. The independently
produced tree is fcc8d67ccfc56129a5450ea0df855c8b82915804 and equals the
recorded tree. This source-only tree deliberately differs from the whole
fork: tools, documentation and unrelated payloads are outside that series.
Serving public pin d6deb5692e3ea5fe4d792997f3b6e262057b95a8 uses NVIDIA
3751c47901dccc668830e38f8970c06788a4e314. All four mirrored CPU inputs
qwen.h, qwen_fp.c, serve_core.c and Makefile.kernel equal their public
init/modelos_serve counterparts byte for byte. The old cmp failure is fixed;
its historical failure receipt remains valid for that old project revision.
All nine resulting C/Rust/serve ELF/image/config hashes were reread and
compared to the generated receipts. Static integration and fresh runtime
pass, including reference tokens, concurrency/cancel and balanced release.
Harness stop and console receipts are retained outside Git in raw_root.
This closes A02; CPU correctness does not establish C1 or full C2.

Separately, JOBS=4 bash serve/gpu-l1/build-modelos.sh completes in **204s**
with the same exact public serving/NVIDIA pins and its common entry audit.
This is the default L1 build, not a new native TCP performance run. Own
Linux/NVIDIA caches, documented PTXAS12.9.86 and retained firmware inputs
were exposed through private mount namespaces; output used the root
filesystem and final ELF/config/bzImage were copied to raw_root/l1-final.
The builder's absolute /workspaces paths remain an environment prerequisite;
no host/global source checkout was changed. No product build command was
patched. No clean kernel source was substituted with another lane's dirty tree.

Two earlier documented-command attempts hit shared-PVC ENOSPC:44s in setup,
and212s after a168.533s unit PASS while materializing the series checkout.
The second collector retained an empty kernel.json.partial and literal
traceback; that is a failed infrastructure attempt, not a successful kernel
result. A separate root-overlay attempt stopped before suites with Git's
--local hard-link Invalid cross-device link. All three attempts remain
explicit; the later complete run does not erase them.

Audit removed only its own inactive hash-matched model duplicates,
reproducible clean tracked source materializations, and old object/archive
intermediates. Three cleanup manifests identify exact targets/bytes; source
Git objects, dirty/staged/untracked work, final images/configs/ELFs and raw
logs were retained. No other lane path or GPU workspace cache was cleaned.
Free-space changes are shared-host observations, not exclusive byte-accounting
claims. The final complete run needed no command or product change.

## Buddy reclaim: source-free RAM, not control-plane adoption

The frozen analyzer exactly reproduces all of
serve/gpu-kexec/experiments/buddy/summary.json:178-224. All24 raw hashes,
raw request arrays, marker differences and five compressed2MiB snapshots
verify. Seven actual retained input artifacts on VFIO match recorded hashes.
There are17,920 comparisons, including8,960 newly submitted successor-kernel
outputs. The five owner-run16GiB guests are historical evidence; audit did
not start them. Three reclaim runs, one retain control and one corrupt
snapshot control retain their separate outcomes.

Reclaim returns13,678,497,792 /13,764,337,664 /13,756,080,128 bytes;
median13,756,080,128 (12.811GiB). Median remaining non-scratch reservation
is2,343,403,520 bytes (2.182GiB). All three allocate/fill/scan/free an8GiB
arena (4096 order9 blocks), with no bad/live blocks after successor requests.
Retain and corrupt controls cannot admit8GiB and return zero source pages.
Median quiesce-to-first completed successor64-output request is2.112740091s;
kexec-marker-to-completion is1.308321436s. The later scan/free is outside
that pause. Retained results have100ms polling resolution; no speedup or
OS-throughput claim follows from the controls' different work.

Exact tested source9d2e1a00ad851a756422c854b4ddda6708adaf3d:
arch/x86/kernel/machine_kexec_64.c:417-423 takes the allocation-free snapshot
after shutdown/stop-CPU with IRQs disabled; kernel/kexec_free_snapshot.c:27-47
walks actual zone buddy lists under trylocks, excluding PCP/in-use pages.
Receiver fbdace04e7494d0081c8fb28b841cfa46a401b94:
kernel/kexec_handover.c:1374-1426 validates format, bounds, checksum,
population, normal RAM and protected queue/DPS/new-kernel reservations,
then explicitly frees only accepted source-free runs before native page init.
init/modelos_buddy_arena.c:34-53 tests the8GiB arena;
init/modelos_dps.c:19-39 gates new requests and releases it afterward.
Exact source excerpts are retained in the machine evidence. Later integration
and forward-port commits are not relabeled as these tested binaries.

This is an explicit privileged memory-ownership change compatible with
§5.1's stable mappings discipline. Source-free RAM can be reclaimed;
source-in-use GPU/DMA resources still remain quarantined to VM exit. It does
not adopt the full ResourceServer/control plane, resume interrupted Requests,
or prove gateway/session/Job cleanup across reboot. Full C2 remains partial.
The five tiny compressed snapshots are intentional measurement inputs,
not accidentally tracked build outputs.

## L2: six archives, actual ELF unions and guarded scalar replay

All18 decoded artifacts and six boot/image bindings verify. Frozen
summarize-native.py reproduces every generated common field; dispatch-census
adds three explicit manual capsule annotations and the current script adds
an empty unsupported_handlers list. These differences are recorded, not
called whole-file equality. All six public driver commit objects exist.
Independent nm interval unions on the actual ELFs give:

| Variant | Named RM text bytes |
| --- | ---: |
| dispatch-census | 2,960,600 |
| metadata-handlers | 2,959,999 |
| fifo-replay | 2,960,078 |
| no-rats | 2,957,137 |
| device-min | 2,868,669 |
| channel-min | 2,864,912 |

Channel-min551aabb7411f6efff186f80fc4dfa126fabf4a62 removes13.695772% of
native0's3,319,550 named RM text bytes;86.304228% remains. Its image is
78,492,672 bytes, ELF110,653,144. See
serve/gpu-l2/results/channel-controls.json:1403-1415. This is a named-symbol
union, not total image or all-RM deletion. Counts retain101 CPU creations /
21 classes,62 class-allocate RPCs and17,739 register offsets. No RM-free
bootstrap or general handler removal follows.

The actual dispatch census sees18 calls/11 pairs; three of50 Subdevice
handlers execute in this workload. Metadata-handler pruning removes47
export references while preserving metadata. Device/channel metadata and
wrappers shrink only within the explicitly tested fixed workload.
Two stock tapes and fifo-wire yield21 matching request/reply pairs each,
16 selectors, all eight-byte parameter results2048. Independent frozen
fifo-capacity.py regeneration reproduces every numeric field including42
native wire records. The committed classification correctly qualifies full
coverage; the generator still emits its obsolete observer-incomplete prose
(A12 low generator/status subdetail). Older17-line API output remains a
separate unexplained diagnostic. FIFO replay guards UUID, physical/non-MIG
profile, exact layout and selector allowlist with no unknown-selector fallback.
It reduces traffic to179/195; optional crash-buffer removal reaches178/194,
with diagnosis/fault-recovery limits and unmeasured physical allocation savings.
These are device/profile contracts, not universal hardware constants.

A13 persists: serve/gpu-l2/summarize-native.py:9-13 computes section-family
sums while naming the keys as exact sections. No audit rewrite of L2 code.
Top-of-report device-min status also trails the later channel-min subsection;
A12 asks the owner to reconcile the scoped status, preserving old measurements.

## TCP numerics and design boundaries

Both fair-phases and persistent-net analyzers exactly regenerate their
checked JSON. Independent raw-array/event checks reproduce TTFT, nearest-rank
quantiles, inter-token intervals and offered-window SLO arithmetic. Persistent
TCP has192 timed requests/13,104 actual output IDs, plus320 golden,
260 concurrent/cancel and68 extra cancel/socket-reuse IDs:13,752 retained
actual IDs. Another100 one-token reuse outputs are established by source
assertions and guest aggregate accounting, yielding13,852 checked outputs
and304 balanced releases. The100 individual client vectors are not archived.
Four startup handshakes and192 pool acquisitions occur with no replacement.

B4 raw and SLO goodput both327.845576 /333.130331 /333.059669 tok/s.
All192 observed requests satisfy1s TTFT/50ms ITL. B4 p99 TTFT137.65–138.41ms;
reported maximum ITL and startup times have the separate boundaries in
docs/gpu-serve/l1.md:1567-1617. Initial pool setup lies outside warm inference;
this is not cold-start latency. The preceding fair-turn-only result retains
its own1.09668s tail. Native TCP source publication and this CPU default
PASS do not rerun those historical private-patch GPU measurements.

The inspected TCP trace archives contain receipts/client/logs, not the original
full build inputs. Availability of exact inputs elsewhere was not established
here. A17's previously missing final-public ELF remains missing; the fresh
204s default build is a separate artifact. Current freezer support alone does
not restore historical artifacts.

The cumulative implementation constraints retain their explicit scopes:
ring0/no process or guest-VM abstraction uses the real kernel workers and
static/runtime checks; test VMs are infrastructure. No-libcuda/no CUDA
userspace and direct RM submission retain the public L1 probe/launch paths,
not stock Linux baselines. Compilation remains pre-run/load preparation;
this audit does not promote traced CUDA userspace as ModelOS execution.
Stable request arenas and explicit privileged reclaim do not authorize
arbitrary remapping. Model Image/Instance/Request/Job/Task and C2's resource,
service,control-plane split retain the original matrix's implemented/partial
labels: balanced same-boot Request release is narrower than full Job recovery.
Cross-platform GPU-visible memory, queue bounds and fixed receiver guards
remain per-platform contracts; no native GB10 acceptance was added.

A06 remains at serve/serve_core.c:90-99,363-366,556: blocking pre-header
receive and16 connection slots survive persistent-session support. A21 source
is unchanged. A10 is partially repaired in README.md:52-66,187, but protected
design status remains unchanged and requires the coordinator's targeted update.
A07/A08/A09 refer to published perf tooling, not the corrected native v2
analyzers. Broader DPS/stock BF16 strict numerical failures and A18's weak
paged-KV negative control retain their exact previous scope.

## Repository consistency and owning instructions

All2,129 immutable Git inventory rows resolve to existing commit/path objects
and exact size/hash bytes. The frozen Markdown scan finds2,124 local links,
zero broken,2,460 external URLs:285 HTTP200 and2,175 inaccessible. External
exact-URL results use the prior bounded cache where available; inaccessible
is not proof of a broken link or semantic citation. No blanket claim is made
that every hash-like Markdown token is a commit or every historical report's
number was manually recomputed. This delta's targeted numerics above were.
No new compiled binary is tracked; only bounded snapshot measurements.
No stale product artifact was deleted from another owner's Git paths.

| ID | Owner / paths | Precise required outcome |
| --- | --- | --- |
| A03 MEDIUM | serve/L1; selected image producer, public launch.c/replay.c | Validate complete selected image/layout/platform/resource compatibility before live admission. |
| A05 MEDIUM | serve/L1; public init/modelos_l1/probe.c | Preserve resource/adapter ownership when recursive RM free fails. |
| A06 MEDIUM | serve; serve/serve_core.c:79-89 and transport loop | Bound stalled receive lifetimes/reclaim slots while preserving admitted drain/accounting; retain the16-slot negative. |
| A07 MEDIUM partial | perf; serve/perf/bench.py:98-136, docs/perf | Publish actual-submit TTFT and separate arrival/dispatch, migrating affected numbers. |
| A08 MEDIUM partial | perf; serve/perf/bench.py:203-239, docs/perf | Publish offered-window goodput with separate drain throughput. |
| A09 MEDIUM | perf; serve/perf/trace.py:24-43 | Clip every intersecting event before union accounting. |
| A10 MEDIUM partial | repo + the coordinator; README.md:52-66,187; protected docs/design.md:365-368,489-490,753-755,821-826 | Root README is substantially reconciled at91236bd. the coordinator must target-update protected design status from exact current CPU/K/L2 evidence; repo must refresh the newly completed public-default audit result, preserving historical and deferred/lifecycle boundaries. |
| A12 LOW partial | kexec/test/repo/serve/perf/kernels; K preload, frozen protocol and provenance paths | Keep missing preload durations unknown; publish exact required frozen protocol inputs/base-versus-working hashes. Refresh L2 top status to the scoped channel-min result and make fifo-capacity.py classification depend on complete wire coverage. Preserve closed subdetails. |
| A13 MEDIUM | l2; summarize-native.py:9-13; firmware-profile.json:16,1284,2585; results/doc | Publish exact sections and explicitly named family sums; migrate current and historical labels while retaining artifact identities. The exact-versus-family defect is unchanged at summarize-native.py:9-13; the old exact data636992 plus percpu98976 example remains historical. |
| A17 MEDIUM | serve; Graph/optim manifests/native archives; current l1-throughput-cache-recovery.json:7 | Retain exact accepted image/ELF/config/source/vectors before cleanup; current final-public bzImage/config verify but full vmlinux is unavailable. Preserve that limitation and keep any fresh build separate. |
| A18 MEDIUM partial | serve/test; paged-KV fixture/oracle | Retain a logical reference and a wrong-map/bypass control with changed required output that fails. |
| A19 MEDIUM | mega/trim; direct native-L1 receiver recipe/manifest | Bind that accepted modified receiver to an exact tested public revision/tree or prove public tree equivalence. |
| A20 MEDIUM | mega; optimization generator/runner/helpers/manifests | Publish exact tested script bytes and reproducible per-run source bindings; preserve historical hashes and excluded failures. |
| A21 MEDIUM | kernels; serve/kernels/capture-elf.h:65-73, capture.c | Bind metadata to the actual function/module or report ambiguity; same-name/same-signature1152/1280-byte cubins must not receive an arbitrary resource record. |

Each row is one precise outstanding finding instruction. A02 is closed by
matching sources and this audit's full CPU PASS; old failures remain historical.
The audit fixes its own index, status, evidence links and false current CPU
blocker. Owning lanes retain implementation choices. Queue delivery/readback
to the11 existing owners is verified separately from consumption, which is
unverified. No agent/session was started, restarted or replaced. Later
publication-parent changes are listed separately and receive no automatic
acceptance from this frozen snapshot.

Publication parent 00edabb2fc831de43b37690f3d818326a7e22884: 333 later paths are
listed in machine evidence as deferred. This includes any later fixes; the
91236bd source/build/numerical verdicts are not silently assigned to them.
