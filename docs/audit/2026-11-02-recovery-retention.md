# Recovery, artifact provenance and owned retention — 2026-11-02

This finishes the audit lane's [c9a58d2 checkpoint](2026-11-02-continuation-native.md)
after the coordinator's2026-11-02 19:30UTC route/disk note. The clean temporary
publication worktree is based on 82a14075899aacf3fb0d42e2143fcd79739b7d8b; the shared main checkout's dirty files
were not stashed, reset, rebased or edited. This is a targeted recovery update,
not acceptance of every lane change since the full3179efb audit.

[Bounded evidence](../../results/archive/docs/audit/evidence/2026-11-02-recovery-retention.json) includes receipt
readback, source and binary hashes, publication reachability, citation checks,
198 protected-file hashes and the coordinator's named deletion paths.
The inherited registry remains **0 high /14 medium /1 low**. No product-code
fix or new GPU/guest execution is claimed here.

## Finish the outstanding checkpoint

The previously uncollected continuation AOT receipt is now available:
exit0, **189.897553141s**, source SHA256
14eff1c1e202cc5d2a33c4d0dca7a34e05888fb0b568201348007bde579f71c9.
The original and independently regenerated152,440-byte cubins both reread as
f5f4e06fe26376d9931ceeac1608d27d0ce523e3fbec993c6716c4c0ca255988.
This verifies the earlier CPU regeneration; it was **not rerun during this
recovery**. The regenerated path remains separately named
/workspaces/logs/audit/20261101-continuation-native/continuation-rebuild.cubin;
the original is /workspaces/kexec/continuation/continuation.cubin. No regenerated
file is presented as an original, and no new GPU output is inferred.
The old report's pending observation is historical; this
readback is recorded separately. The cancelled native config retry remains its literal143/837s result.

The only lingering audit operation observed was a tail reader of its own
native-clean-build.log. Its PID/complete argv were matched before sending
SIGTERM; the log, build, other sessions and GPU guests were untouched.
The coordinator-described Tailscale control-plane outage is transport loss,
not a failed model/build result. ws.sh's existing Cloudflare fallback worked;
no Tailscale service, network, proxy or Pi route was changed. If that route
fails again, retain a checkpoint rather than changing host connectivity.

Both requested publication commits, test833e181 and kernela9b88d4, are already
ancestors of the remote main used for the publication worktree. They were not
cherry-picked or published a second time. The test092049Z run was read before
any new suite: it reports PASS at833e181 with JOBS4, guests4096MiB/four vCPUs,
unit115.999830s, kernel289.525626s, integration271.329831s. No suite was relaunched.
This is an owner receipt readback, not a fresh independent26-patch execution.

A22 is not closed by a9b88d4. Its copy-if-destination-missing source prefix is
still byte-identical to the CPU-reproduced stale-copy implementation. Publishing
a compiler-compatibility change does not validate the complete private source,
record its actual tree/config or fix the clean recipe's source/driver/config
prerequisites. Kernels owns that repair and its clean build. Native generated
Qwen tokens in the coordinator's copied-kernel checkpoint remain0; the bounded
copy operator and other independently implemented L1 engines are separate paths.

## Prune only uncited owned build intermediates

The shared dev volume was124/125GiB and audit occupied about59GiB at the initial
inventory. Before deleting, the census matched candidates against3546 repository
working files (including docs/tests/scripts and compressed textual logs) and
readable controller references. The controller pass attempted3972 files; three
concurrently locked brief files were not readable and are listed in evidence.
The repository inventory, exact path/canonical build aliases and explicitly
named object/command inputs were checked. Same-named files in other qualified
output trees were not treated as identical physical files.

Only recognized superseded kernel output directories under
/workspaces/build/audit were eligible. Source repositories, .git, models,
virtual environments, firmware, measured driver objects, vmlinux/bzImage/config,
vmlinux.o, piggy.o, vmlinux.unstripped, quoted inputs, cited paths and live
file/mount references were excluded. A second pass conservatively retained
named/cited temporary files. Every deletion required the same single-link
regular-file device/inode/size/mtime as the census. All active candidate roots
were absent immediately before deletion; no recursive directory delete was used.

The cleanup removes **52,431 files /6,103,474,031 logical bytes**:

| Removed class | Files |
| --- | ---: |
| Uncited generated command/dependency .cmd files | 41,527 |
| Uncited generated .o files | 10,811 |
| Temporary link/compression outputs | 93 |

Their recorded allocated blocks sum to6,222,766,080 bytes. Observed free space
was877,273,088 before and7,100,039,168 after. This is a shared volume; the
per-file totals and free-space snapshots are separate measurements. No
exclusive global causal claim is made about other writers or later disk use.

All **198 retained final ELF/image/config/firmware files**,7,593,499,770 bytes,
were SHA256-checked before and after and are unchanged. Cited intermediates
also remain. Source/Git/model/venv/firmware trees were not pruned, and the
/workspaces/build/tests area was not touched. The roots/counts and conservative
retentions are recorded in machine evidence.

The public [complete removal list](../../results/archive/docs/audit/evidence/2026-11-02-recovery-retention-removed.jsonl.gz)
has one exact path per row, with size/block and identity metadata; gzip is only
storage encoding. It has52,431 rows,1,196,470 compressed bytes and SHA256
fc766711921b29125703f510b7db4a32aeb649fa4bfad5fee24dbc5b684e8644.
Canonical raw census/manifests are retained under
/workspaces/build/audit/20261102-recovery. The temporary publication worktree
is removed after a successful normal push, as the coordinator requested.

## Coordinator-deleted originals: keep the provenance boundary

The coordinator explicitly reports removing the named originals on
**2026-11-02 without checking their citations**. This attribution supersedes
an unspecified cause for those exact missing paths. Missing raw inputs after
that deletion are artifact/prerequisite loss, not a product runtime failure:

- gpu-serve l1, l1-tcp-reproduce, launch, modelos-l1, modelos-l1-efi, reference,
  throughput under /workspaces/build/gpu-serve;
- L2 mapped1/2/3/7 and joint1/2 under /workspaces/traces/l2;
- L2 native fecs-map-only, golden-replay, no-cec0-class, raw-promote,
  watch-direct, watch-observe and watch-replay;
- perf ncu/uv-cache, megakernel dps-debug-prefill-tma, and the dev test sandbox
  /workspaces/build/tests/l1-cpu-source-sync-9483.

The evidence enumerates all24 full paths and the recovery readback. Some paths
have since been partially rebuilt; existence alone never establishes original
identity. No removed raw tree was back-filled or regenerated by this recovery.
Existing committed summaries, vectors/logs where published, original hashes
and prior audit readback records remain unchanged. They establish the scope of
the earlier observation; they do not enable a new read of bytes now removed.

A12's missing joint2/tape.bin is one known example: the original bytes were
removed by the coordinator on2026-11-02. The committed FIFO summary/hash and
our earlier successful actual-byte verification remain historical. A fresh
recording must be labeled regenerated and compared with its recorded hash;
a difference must be retained, not hidden. No new GPU recording is run here.
Likewise, A17's old shared-cache availability gaps are not evidence of a model
or replay fault. Audit/private namespace build aliases must be distinguished
from the physical shared caches: independently preserved audit copies remain
valid when their hashes verify, and a different fresh build does not restore
an original accepted ELF.

Six kept files were reread. Four match hashes recorded in docs/serve at 82a14075899aacf3fb0d42e2143fcd79739b7d8b;
for two, no matching hash was found in that current tree, so only their observed
current bytes are recorded. This is not a claim that no older historical
reference exists or that all cache contents survived.

| Kept file | Bytes | Comparison |
| --- | ---: | --- |
| kept-l1-tcp-reproduce-bzImage | 95867904 | matches recorded hash at report base |
| kept-l1-tcp-reproduce.config | 56143 | matches recorded hash at report base |
| kept-modelos-l1-bzImage | 81404928 | current hash only; original identity unverified |
| kept-modelos-l1-efi-bzImage | 95863808 | matches recorded hash at report base |
| kept-modelos-l1-efi.config | 56065 | matches recorded hash at report base |
| kept-modelos-l1.config | 44136 | current hash only; original identity unverified |

## Correct performance target and outstanding handoffs

The664.56 tok/s threshold was a coordinator-written stop condition, wrongly
attributed to the operator. The acceptance line remains at least1.3x the
**strongest eligible same-hardware baseline**, stating engine, TCP/HTTP boundary
or none, batch, precision and token/quality gate, with the governing SLO/step-time
contract. It is not1.3x an arbitrarily selected511.2 reference.

The740.884 observation is warm stock-Linux DPS, FP16 weights/activation, B1,
128/128 with no TCP/HTTP/tokenization. It passes the declared five short streams
and the recorded long warm/timed cases; that does not qualify the entire newer
serving corpus. It is below the recorded757.306 SGLang B1 point, whose local-HTTP,
BF16 and failed strict short FP32 gate are different boundaries. Neither rate
establishes the requested win. The native-compatible same-cubin550.29/546.17
pair has no TCP and only its checked six-case gate; its unlocked-clock,
sequential-boot difference is not causal OS benefit. No new performance
experiment is performed here, and the coordinator's stop threshold is not
back-filled as operator words.

Coordinator commit cde4638 repairs A10's phase-baseline arithmetic, false
beats-SGLang sentence and several status entries. Those subdetails are
acknowledged as repaired. A10 remains partial at this report base: protected
§8.2/§9.2/D2 (docs/design.md:492,493,590,829 at this base) still contain
zero-RM-removal/unimplemented replay and receiver-
link-failure statements that conflict with the documented earlier K/L2 results.
Only the coordinator may target-edit those sentences with their actual evidence/scope.

| Owner | Precise remaining instruction |
| --- | --- |
| kernels | A22: validate actual complete source/tree and config, initialize clean-build prerequisites and prove the documented build; preserve old binary identities. A21 metadata ambiguity and composed copied-kernel Qwen remain separate unqualified work. |
| coordinator/design | A10: retain the repaired phase/target attribution and reconcile the remaining protected K/L2/receiver statements with exact results; never substitute664.56 as the operator target. |
| repo/L2/serve/test | Label named deleted raw bytes as coordinator-removed on2026-11-02; preserve original committed summaries/hashes. If regenerating an input, freeze it under a distinct identity and compare hashes. Existing A12/A17 reproducibility gaps are not new product failures. |
| test | Keep cited finals/results; apply its own ownership/citation checks in /workspaces/build/tests. The092049Z PASS was read; do not launch a duplicate merely because the route was interrupted. |
| perf/mega | Retain engine/request/batch/precision/token-gate boundaries and correct any coordinator-stop attribution in owned reports. C1/full strongest-baseline acceptance remain unproved. |
| kexec/trim | Treat the recovered bit-identical AOT receipt as compile reproducibility only; preserve exact tested receiver/integration boundaries and C2's retained-data/resource/context distinction. |

The prior complete finding table remains in the
[full audit](2026-11-02-continuation-native.md#owning-instructions-and-audit-fixes).
This recovery adds no product finding, and does not certify all later product
changes. Existing controller/dev/VFIO queues receive the updated checkpoint;
file delivery/readback and actual agent consumption remain distinct.

Precommit upstream a0d971e44072af34f93c3b1de9607e0db84998fb: 103 later paths since the recovery
base are listed as unreviewed in evidence. Publication does not enlarge
that acceptance scope.
