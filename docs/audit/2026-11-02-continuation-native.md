# Continuation, native production kernels and source provenance audit — 2026-11-02

Local audit lane. Frozen3179efb92dcddc9d4a615c75d0c9262da5c61b5e,
402 changed paths since91236bd, including changes deferred by the previous
publication. Work began November1; the completion date is November2 in
America/Los_Angeles. Raw directories retain their original20261101 names.
[Machine evidence](../../results/archive/docs/audit/evidence/2026-11-02-continuation-native.json) records
arithmetic, hashes, exact commands, failures and availability limits.

**0 HIGH /14 MEDIUM /1 LOW open. New A22; no whole finding closes.**
A02 remains closed at the exact unchanged default CPU inputs. No GPU,
guest or other agent was used this turn. All work here is CPU compilation,
file/source inspection and readback of owner-run artifacts. Protected files
were read and never edited. Later publication paths receive no automatic
acceptance from this frozen snapshot.

## A22 — MEDIUM: reused native source is mislabeled as the shared tree

The implementation contradicts its whole-source provenance field.
serve/kernels/build-native.sh:12-13 only creates the private source copy if
it does not already exist, ignoring .git. bind-native.py:188 then records
kernel_only_source_revision from /workspaces/src/linux-serve, while the
compiler actually reads /workspaces/kernels/linux. The two deliberately
modified launch/replay files are replaced atomically, which correctly breaks
their hard links; the rest of an existing copy is not validated or refreshed.
This is separate from A19's older mega receiver binding.

The actual native-copy binding at docs/kernels/native-copy-binding.json:558
advertises d6deb5692. The live private copy's
arch/x86/kernel/machine_kexec_64.c, net/core/sock_diag.c and init/Makefile
are byte-identical to older a2eec0ec and differ from d6deb5692. For example,
machine_kexec_64.c hashes63a1df50… in the private copy and old pin, versus
a1150a89… at the advertised pin. All three complete hashes and the wider
changed-file diagnostic subset are retained in machine evidence. This does
not infer every file's base from three samples, nor call the intentional
launch/replay patches defects.

A CPU-only witness executes the **unchanged first Python block** extracted
from the frozen build script twice in a private namespace. After the first
copy, it atomically changes one source file from generation1 to generation2,
modeling a source checkout. The second invocation leaves build generation1
while the source is generation2. Source and witness remain outside Git under
raw_root/reuse-witness. No copied inference implementation or GPU is involved.

A separate fresh public d6/3751 source build fails in6s because the ignored
drivers/modelos-nvidia link is absent. After creating that link only in audit
scratch, the same documented copy-fixture command fails in95s at final link:
sock_diag_register, sock_diag_unregister, sock_diag_register_inet_compat,
sock_diag_save_cookie, sock_diag_put_meminfo, __netlink_dump_start and
sock_diag_check_cookie are undefined. The inherited kept config enables
INET_DIAG against a fork that removed its user diagnostic implementation.
The old private a2 copy had hidden this compatibility boundary. Logs remain
under VFIO_raw_root/native-clean-build-missing-driver-link.log and
native-clean-build-diag-failure.log. This **does not reopen A02**: the normal
CPU/default L1 recipes already use compatible configs and remain unchanged.

The audit disabled INET_DIAG only in its own temporary output and attempted
an additional build; shared I/O pressure prevented build completion. That
retry exits143 after837s when stopped.
Only the positively identified audit-owned retry tree received SIGTERM;
uninterruptible I/O may defer delivery. No product code/config was changed.
A separate optional AOT cubin rerun likewise has no completed receipt and is
not counted as a successful new binary reproduction. Earlier EXDEV from the
audit's bind layout and missing files in its initial archive were corrected
and are explicitly audit setup failures, preceding the6s/95s product recipe
observations. Hard links require a suitable same-mount filesystem layout.

Kernels must establish the actual complete compiled tree, initialize its
build prerequisites and repair the documented clean build. The source field
is wrong as a whole-tree identity; measured binary/log hashes and the copied
operator's observed pass remain their own evidence. Do not relabel old binaries
as newly built public d6 images or infer that source mislabeling caused the
attention failure.

## Production reuse: exact copied code, bounded pass and retained failure

Six native attempts and their raw boot hashes verify: five attention failures,
one successful small-copy guest. The copy guest performs three launches,
each checking three32-element int64 vectors:96 words per launch,288 scalar
checks total. Three L1_PRODUCTION_COPY_PASS markers, CPL0/mm=none, normal
exit and unchanged device assignments support that bounded fixture. Actual
vectors are not individually archived; this is compiled conditional checking,
not independently reread output arrays. No native Qwen tokens or serving rate
are qualified by this operator fixture.

The actual loaded copy cubin e51b6b58… differs from the compiler-cache cubin;
its3968-byte executable text hashes2bbf0bef… . The attention loaded cubin
c609cd92… has52,608 text bytes hashing4b4ac7da… . Both driver/cache pairs and
actual text hashes were independently reread. The stock attention control
passes262,144 BF16 words equal to1 and reports runtime instruction bytes
unchanged; the native attention attempts retain Xid13/completion timeout.
Stack backing/production ABI remains a hypothesis, not a proved root cause.
See docs/kernels/NATIVE.md and native-attempts.json. A03 remains the complete
image/platform/resource-admission gap; A21's same-name metadata fallback is
unchanged. Neither is hidden by the small-copy positive control.

bash serve/kernels/prepare.sh plus provenance.py completes in12s in an
isolated output/init tree using retained compiler/CUPTI headers and public
source/license checks; all22 copied-source rows verify. No GPU API or guest is executed. Eight losslessly
compressed source logs verify against their logical bytes/hashes; compression
is not evidence loss. Stock capture/module identity and actual native model
acceptance remain separate. The native script's absolute paths, previously
prepared config, driver object and capture directory are real prerequisites,
not a clean stand-alone public-source build guarantee.

## Token-boundary C2: exact suffixes, not full service/control ownership

The frozen continuation analyzer exactly regenerates its complete summary.
All19 raw hash rows and10 actual retained input artifacts match. Seven owner
runs include six positives (three split8 and three split32) and one
checksummed-inconsistent cursor rejection before target GPU submission.
All19,172 comparisons verify:2,724 in the successor, of which1,968 are
actual resumed outputs and756 recomputation-control outputs. The corrupted
run has zero target chunks. Independent raw-array counts and six-request
prefix/next/suffix concatenation agree with the pinned reference.

Split8 kexec-marker→first checked resumed token median0.402988579s;
split32 median0.402764943s. Quiesce-marker medians are0.704311796s and
0.403024355s. These are100ms host-poll observations, not millisecond accuracy,
P99 or external streaming TTFT. Initial preparation/prefix computation and
image loading precede these markers; gateway reconnect is absent. Differences
in source quiesce polling cannot be attributed to KV size or OS structure.
Returned source-free memory ranges12.746–12.829GiB; old in-use GPU resources
remain pinned/quarantined. The prior8GiB arena experiment is separate and no
new raw bitmap capture is asserted for these guests.

Exact receiver7da29421d7fc2e3fe168e517c47641e91131891d is distinct from its
forward-port/integration versions; the combined integration was not tested.
The versioned request ABI independently equals the measured receiver bytes
(SHA256 d0cd077b…). The measured source9d2e1a00a, unchanged mature DPS math, start_pos adapter,
six64MiB request slots and separate recompute slot define the scope.
serve/gpu-kexec/continuation/request.h defines checked IDs, generations,
positions, emitted count, last token, budget and checksum; run/analyze code
validates the malformed cursor and actual suffixes. These are meaningful
Request-state semantics, not a full restartable Request ledger with cancel,
release, acknowledged streaming or a Rust Job implementation.

C2's design split remains **retained data / reconstructed execution resources /
continuously valid device context** (docs/history/design-2026-11-01.md§9.2). Live queue/KV
continuation supplies part of that evidence. Full control-plane import,
reusable GPU-resource lifecycle, IOMMU/gateway recovery, arbitrary crashes,
a second kexec and Job state remain unqualified. The analogous distinction
between data-plane, control-plane and external service recovery is additional;
it does not replace the design's three properties. Per-platform physical and
DMA contracts remain explicit; no native GB10 result is added.

## Numerical/performance consistency and A10

Twenty-four optimization result files were checked against short references
and timed outputs, retaining failed/empty timing candidates and excluding
instrumented profiles from eligible rates. The selected parallel-prefill-v3
median is740.884265630 tok/s,1.449304119 times511.2. The native-compatible
same-cubin Linux/ModelOS pair checks1792 actual IDs per side, with medians
546.169726006 and550.291586614 tok/s: observed+0.754684929%, not causal OS
benefit. The separate recorded Linux correctness run also checks1792 IDs.
A19/A20's tested receiver and exact script-publication boundaries remain.

A10 now has precise additional protected-design contradictions at
**docs/design.md:944-954**. Against CLC reference108.745728ms first output /
141.065952ms continuation, the41.604128 /130.339360ms optimized profile is
61.7418% /7.6040% faster. The written55.3% first-output drop and3.7% slower
continuation instead use the **static**92.970880 /125.688192ms baseline.
The optimization report correctly names static; the protected design mixes
CLC endpoints with static percentages. Its sentence that the engine “beats”
SGLang also contradicts740.884 <757.306, which remains about2.2% behind.
the coordinator must target-correct the protected sentences and stale status entries;
the audit changes no protected file and no raw measurements.

The selected ordinary tensor/SIMT control independently checks7920 IDs over
159 requests/53 input cases with exactly the frozen selected cubin. This is
GPU/body timing; it has no TCP/B4 service or whole-path OS comparison. The
new public d6 persistent TCP analyzer and raw event arithmetic verify304
balanced releases/13,852 checked outputs:13,752 actual archived IDs plus100
source-asserted/aggregate one-token reuse checks. All192 timed requests meet
the declared SLO; B4 raw/SLO rates are331.905227 /333.282070 /328.397514.
Warm pool setup/cold upload remain separate. Neither this nor DPS's engine
optimization establishes C1, the strongest-engine target, LoRA or energy.

Five new d6 permanent artifacts, including the full142,520,024-byte ELF,
95,843,328-byte image, config, empty source patch and identical selected
cubin, verify against metadata. Its common entry audit passes again on the
actual retained ELF. A17's current d6 availability improves; missing old
a2/Graph/optim artifacts remain historical and are not restored by this build.

## L2 and repository consistency

Twelve new archived variants/36 decoded binaries and public driver objects
verify. All common generated summary fields reproduce in an audit-only view;
manual capsule-only annotations remain distinguished. Independent actual-ELF
named-RM interval unions give client-min2,800,670, display-min2,854,409,
unqueried-controls-pinned2,724,087, observed-controls-pinned2,788,142 and
bif-replay-pinned2,724,239 bytes. The last removes17.933485% of native0's
3,319,550 bytes; the unqueried-only profile removes17.938064%. They are
separate checkpoints, not additive savings or percentages of the entire OS.
The BIF scalar removes one wire pair (177/193 total); object/mapping/firmware/
bootstrap and driver lifetime remain live. A13 section-family key labels are
unchanged at summarize-native.py:9-13.

The BIF wire evidence generator exactly regenerates its two stock controls
and native request/reply bytes. The FIFO classification source now conditions
its complete-coverage prose correctly, fixing that A12 subdetail. Fresh FIFO
regeneration fails because /workspaces/traces/l2/joint2/tape.bin and its
directory are unavailable; mapped8 and dma1 tapes remain. Earlier independent
successful FIFO checks remain historical. L2 must restore or repoint this
hash-bound input; no new successful rerun is invented from committed JSON.

All2348 immutable inventory commit/path/size/hash rows match Git bytes.
The frozen scan finds2316 local links with four missing anchors, at
README.md:63 (two), docs/repo-layout.md:126 and
serve/gpu-l2/results/README.md:84. Actual target headings now end in
“previous checkpoint” and “Reproduce the unqueried-controls checkpoint…”.
Repo/L2 own those callers; audit does not rewrite their files. Of2688 external
URLs,289 resolve HTTP200 and2399 are inaccessible, with bounded exact-URL
cache reuse. This is not a blanket semantic validation of every historical
citation or a claim that inaccessible URLs are broken. No compiled artifact
is added in the frozen delta; generated inventories, bounded measurements
and source copies retain their measured roles. Required imported source
attribution is preserved; no unowned dead product code was deleted.

The four requested default build entries and their source/config/helper inputs
are byte-identical to91236bd. Prior independently executed774s full CPU and
204s default L1 results therefore remain exact-input evidence; all nine CPU
artifact hashes were reread. No fresh default execution is implied this turn.
The later owner all-run065633Z atf645cc7 also reports unit124.061s,
kernel318.790s, integration287.645s PASS. Its dirty outer tree record does
not replace the harness's clean committed sandbox. A02 stays closed.

The cumulative [original statement matrix](2026-11-01-design-conformance.md)
and [source follow-up](2026-11-01-follow-up.md) retain code/line evidence for
ring0, deleted process/user VM service, direct RM/no libcuda, load-time code,
stable mappings with explicit privileged changes and the Image/Instance/
Request/Job/Task contract. This delta adds exact copied instructions and
bounded retained Request cursors; it does not complete Rust ownership,
full image admission, training or native GB10 memory accounting.

## Owning instructions and audit fixes

| ID | Owner / paths | Precise required outcome |
| --- | --- | --- |
| A03 MEDIUM | serve/L1; selected image producer, public launch.c/replay.c | Validate complete selected image/layout/platform/resource compatibility before live admission. |
| A05 MEDIUM | serve/L1; public init/modelos_l1/probe.c | Preserve resource/adapter ownership when recursive RM free fails. |
| A06 MEDIUM | serve; serve/serve_core.c:79-89 and transport loop | Bound stalled receive lifetimes/reclaim slots while preserving admitted drain/accounting; retain the16-slot negative. |
| A07 MEDIUM partial | perf; serve/perf/bench.py:98-136, docs/perf | Publish actual-submit TTFT and separate arrival/dispatch, migrating affected numbers. |
| A08 MEDIUM partial | perf; serve/perf/bench.py:203-239, docs/perf | Publish offered-window goodput with separate drain throughput. |
| A09 MEDIUM | perf; serve/perf/trace.py:24-43 | Clip every intersecting event before union accounting. |
| A10 MEDIUM partial | repo + the coordinator; README.md:52-66,187; protected docs/design.md:365-368,489-490,753-755,821-826 | the coordinator must reconcile protected status and docs/design.md:944-954: CLC-versus-static phase baselines are mixed, and740.884 is below757.306. Root README has advanced; preserve exact historical and C1/C2/C3 boundaries. |
| A12 LOW partial | kexec/test/repo/serve/perf/kernels; K preload, frozen protocol and provenance paths | Keep missing preload durations unknown and publish exact frozen protocol inputs. Repo/L2: repair four missing anchors at README.md:63, docs/repo-layout.md:126 and serve/gpu-l2/results/README.md:84; restore/repoint hash-bound joint2/tape.bin for FIFO regeneration. Coverage-dependent classification source is now fixed; full fresh FIFO replay is blocked by that missing input. |
| A13 MEDIUM | l2; summarize-native.py:9-13; firmware-profile.json:16,1284,2585; results/doc | Publish exact sections and explicitly named family sums; migrate current and historical labels while retaining artifact identities. The exact-versus-family defect is unchanged at summarize-native.py:9-13; the old exact data636992 plus percpu98976 example remains historical. |
| A17 MEDIUM | serve; Graph/optim manifests/native archives; current l1-throughput-cache-recovery.json:7 | Retain exact accepted image/ELF/config/source/vectors before cleanup. New d6 clean-public full ELF/config/image are verified; old a2/Graph/optim gaps remain historical. Extend the native fixture freezer and keep fresh builds separate. |
| A18 MEDIUM partial | serve/test; paged-KV fixture/oracle | Retain a logical reference and a wrong-map/bypass control with changed required output that fails. |
| A19 MEDIUM | mega/trim; direct native-L1 receiver recipe/manifest | Bind that accepted modified receiver to an exact tested public revision/tree or prove public tree equivalence. |
| A20 MEDIUM | mega; optimization generator/runner/helpers/manifests | Publish exact tested script bytes and reproducible per-run source bindings; preserve historical hashes and excluded failures. |
| A21 MEDIUM | kernels; serve/kernels/capture-elf.h:65-73, capture.c | Bind metadata to the actual function/module or report ambiguity; same-name/same-signature1152/1280-byte cubins must not receive an arbitrary resource record. |
| A22 MEDIUM | kernels; serve/kernels/build-native.sh:12-13, bind-native.py:188; docs/kernels/native-copy-binding.json:558 | Build from a validated clean/pinned source or verify the complete reused overlay; record the actual compiled tree and patch/config identities. Initialize the required driver link and compatible diagnostic config, demonstrate a clean documented build, and correct historical whole-tree revision labels without relabeling old binaries. |

Each row is an outstanding finding instruction. The audit fixes only its
index, evidence and status/claim scope. A22 belongs to kernels; raw failures
and accepted historical binary hashes are retained. Queue delivery/readback
to11 existing owners is distinct from consumption, which remains unverified.
No owner source/index/session, GPU lock, guest or storage was reset or cleaned.
The GPU workspace's measured I/O pressure delayed optional compile/readback;
its92.93% some/77.60% full avg10 is a real infrastructure boundary, not a
performance result or a reason to call an unfinished build successful.
