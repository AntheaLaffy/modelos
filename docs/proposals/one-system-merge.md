# One-system merge: integration evidence

This is M5-before diagnostic evidence, not a final plan table. The Target OS
and its One system paragraph decide conflicts: retain the current owner/Step
API and dynamic model-object allocator; discard old fixed-layout/fixed-role
assumptions, generated kernel source copies and separate service profiles.
Coordinator-owned design documents are unchanged.

## First combined image

Source `3dc8e52a4ede8a2fce5e2489568464c267a7da5f`, Linux
`e7ba29c6a9e52e2784d791b3587aa2454c1adc24`, bzImage SHA-256
`24615d50afb1aab0883c2e4f74f88fd8ec47241ba10b995b8a7039370c992396`.
The runner additionally needs `87d1689` and `571e8a6` to recognize and configure
the frozen Linux-TCP comparator. Shared guest setup and baseline assets did not
change. The image reads MOSGPU01 from the polled virtio-blk disk, boots eight
changeable role cores, performs RM-free bring-up and serves text HTTP/SSE over
smoltcp and the polled NIC. CPU-only boots these same bits without passthrough;
its engine checks one recorded token fixture and performs no model arithmetic.

Both GPU sides passed all output IDs and final text: two complete requests at
each shape, 16,644 output IDs per side. Each 128-output request emitted at least
128 incremental SSE events plus the final event. Numbers below are medians of
two sequential requests, in milliseconds, without a throughput or SLO claim.
The comparator is the unchanged `/workspaces/hw/eval-image`.

| Input/output, batch | New TTFT | Old TTFT | New complete | Old complete |
|---|---:|---:|---:|---:|
| 128/128, B1 | 8.479 | 6.106 | 362.911 | 173.977 |
| 128/128, B64 | 58.493 | 54.216 | 546.682 | 359.271 |
| 64/1, B1 | 4.597 | 2.267 | 4.611 | 2.280 |
| 512/1, B1 | 7.851 | 5.095 | 7.866 | 5.110 |

Per-file mincore-cold, five alternating runs per side, 128/1 B1, first token
ID exact: QEMU spawn to first token median **14.610404991 s new / 37.299900713 s
old**. Guest resume to first token: **11.297576578 s / 5.787457633 s**. QEMU
loader time is included in the first boundary; these are not interchangeable
cold-start definitions. New warm request latency is worse; no OS speedup claim.

CPU-only: eight full fixture HTTP/SSE requests, 1,024 exact IDs and final text;
QEMU to first token 1.447767146 s. All eight cores accumulated zero host ticks
in the sampled one-second idle window; NMI printed and halted all eight. This
is an observed window, not a claim of zero CPU cost under every idle condition.
Raw evidence, including immutable inputs and launcher records, stays outside
Git: `/workspaces/modelos/jobs/merge-gpu-r5`. Conformance is in
`docs/conformance.md`; all 13 specified Linux symbols are absent (gone or
inlined under LTO), not independently proved absent by the symbol check.

## Remaining integration boundary

- Serve's B24/B48 and chunk/prefix qualified assets were separate recordings.
  The stopped full-family recording has paired program checkpoints but its
  final full request was interrupted. Recovering metadata does not qualify a
  128-token native request. The single-family asset and its new RM-free
  initialization capture still need their complete gates.
- Hw's canonical runtime PTE writer now has a single-owner C binding sharing
  the RAM `ObjectMemory`. Existing cubin/object/PTE tests cover the underlying
  implementation. Production Qwen mappings are inherited from bring-up; a
  verified reserved VRAM arena and VA interval must be supplied before the
  owner activates dynamic allocation/mapping. No live Qwen KV/expert move is
  claimed. SYS accesses can validate live RAM objects beyond boot arenas.
- Core's full Strata offload and multi-model activation remain M5 work. Their
  stock-Linux baseline harnesses stay; retired ModelOS service images do not.
- Repo owns the unified test framework/CI. The build contract and output
  manifest are recorded in `docs/handoff/build.md`; no second image/profile is
  needed for its CPU suite.

## Canonical restore and runtime API requalification

The later image uses Linux `63cb67e76c65b92935d6e9a92b8b9d2f295dc12b`,
bzImage `811ce03a4d7bf536dfc27e3cedf8eda424ad775f9d5ec8a8cb8849aaf36e2c8f`,
and immutable disk SHA-256
`37f76718a298a6468894f89149680cc8183a25573fa60d57610e3da56813939e`.
It retains the public runtime object/PTE API in the final linked image and
uses the canonical CPU restore adapter. Raw evidence is retained outside Git:
`/workspaces/modelos/jobs/merge-gpu-r6`. Both full GPU sides again passed all
16,644 IDs and final text, and CPU fixture passed 1,024 IDs/text. This remains
M5-before diagnostic qualification of the old B64 program family, with no
production VRAM relocation or combined B24/B48/prefix qualification.

| Input/output, batch | New complete ms | Old complete ms |
|---|---:|---:|
| 128/128, B1 | 364.326 | 172.889 |
| 128/128, B64 | 546.622 | 359.336 |
| 64/1, B1 | 4.683 | 2.347 |
| 512/1, B1 | 7.774 | 5.075 |

Cold, five alternating per-file-cold runs per side, first ID exact: QEMU spawn
medians **19.688800485 / 42.543551283 s** new/old; guest resume medians
**11.134731487 / 5.799711342 s**. Report both boundaries: the changed host/QEMU
pre-resume interval must not be represented as a change in ModelOS boot work.
CPU fixture QEMU-to-first-token was 1.400517602 s. Warm latency still loses.

Coordinator quotes 108–110 now govern: ModelOS boots directly with early boot
code retained from the Linux source. M6 replaces captured whole-program shape
selection with native launch construction after this merge and before M5;
none of these replay results claim that future implementation.

## Fresh-output / retired-source correctness check (2026-11-06)

Linux35784ffc adds the missing EFI libstub dependency for an empty output.
Fresh kernel `9b5670ab5215f0dc27e3197e89ab9f9e9d1dbb14633fc0f596adbbaaa382b819`
uses the same immutable disk37f76718. Shared short suite
`/workspaces/modelos/jobs/merge-gpu-final-r1/done.json` passed: CPU1024 direct
exact IDs/text plus280 exact compiled streams; GPU16644 exact IDs/final text
over the four required complete HTTP/SSE shapes. Eight idle vCPU host-tick
counters were zero in the sampled second; CPU NMI printed/halted eight cores.
GPU QEMU-to-first-token22.405177506s and resume-to-first-token11.185864379s
are single warm-file boot observations, not mincore-cold medians. No comparator
was rerun in this short correctness suite; the paired/cold rows above retain
their original image identities.

Coordinator's regression request takes priority over further retirement. Code
review found the role RAM memcpy is a byte loop, plus a synchronous synthetic
137-byte move/role cycle on each GPU Step, and only one queued event is drained
per network poll/flush. These are suspects, not measured causes. The first
isolated candidate changes only RAM memcpy to ERMS; MMIO copies, synthetic
work and event/helper policy remain unchanged so its effect can be measured.
The frozen comparator and all inputs required to rebuild it must be retained
until the new service matches it.

## Isolated RAM-copy candidate (2026-11-06)

Linux `631fdd289338685aa256da6fbcc706267bbf2362` changes only the
role RAM byte-loop memcpy to ERMS rep movsb; architecture MMIO remains
separate rep movsl. Kernel `ac7b2aad6f2c3cadaede737da8f9ed63e2783d340e529bba6945e3d0fa0ceeb4`.
Shared-runner evidence `/workspaces/modelos/jobs/merge-erms-r1` includes
CPU preflight, new GPU and the frozen control through its side=current worker.
Each GPU side passed16644 exact output IDs and final text. The following
medians are two sequential complete HTTP/SSE requests per shape, milliseconds:

| Input/output, batch | ERMS complete | Control complete | ERMS TPOT | Control TPOT |
|---|---:|---:|---:|---:|
| 128/128, B1 | 363.263 | 173.978 | 2.792 | 1.322 |
| 128/128, B64 | 549.938 | 358.772 | 3.848 | 2.402 |
| 64/1, B1 | 4.767 | 2.273 | n/a | n/a |
| 512/1, B1 | 7.675 | 5.232 | n/a | n/a |

Guest resume to first token11.250600684/5.936959017s new/control; QEMU
spawn17.020787654/13.979890639s. These are single warm-file observations,
not cold medians. RAM ERMS alone does not remove the regression; no causal
boot or warm benefit is established by this pair. Real PCI vendor10de after
both exits. The next isolated change excludes the synthetic137-byte CPU
move and role-cycle diagnostic from real GPU Step completions, while the
same image retains it for the no-GPU fixture and mandatory CPU acceptance.
Text helper code runs tokenization at admission only; detokenization runs
on the owner, so a per-token helper wake must not be assumed from the source.

## Synthetic Step work isolated (2026-11-06)

Source2f5c791 uses the same ERMS Linux631fdd and excludes only the synthetic
137-byte CPU move, worker role-cycle and its serial diagnostics from GPU Step
completion. CPU-only still executes the same role/move checks in the same image.
Shared-runner `merge-step-r1` and its side=current control both passed16644
exact IDs/final texts. Two sequential complete HTTP/SSE requests per shape:

| Shape | New complete ms | Control complete ms | New TPOT ms | Control TPOT ms |
|---|---:|---:|---:|---:|
| 128/128 B1 | 174.398 | 173.866 | 1.317 | 1.321 |
| 128/128 B64 | 356.413 | 358.881 | 2.365 | 2.402 |
| 64/1 B1 | 3.508 | 2.178 | n/a | n/a |
| 512/1 B1 | 6.136 | 5.215 | n/a | n/a |

Against the immediately preceding ERMS-only image, excluding this work reduced
B1 TPOT from2.792 to1.317ms. This isolates the main measured decode regression;
two requests are not a final performance table. Short-output latency remains
higher. Guest resume to first token12.419721158/5.920599234s new/control is a
single warm-file observation, not cold qualification. The new image reads its
payload from disk after resume, while the control uses QEMU's loader before
resume. Payload read-plus-CRC in the ERMS run was6.138752578s for2876921392B;
that combined counter does not yet isolate I/O from CRC.

The next image adds opt-in existing-counter collection only: owner stages,
GPU-clock post-to-observed-fence intervals, text counters and helper handoff
intervals. Default serving leaves timing disabled. These overlapping wall/CPU
intervals must not be summed as an exclusive causal decomposition. Boot logs
separately report disk-read and CRC time without changing disk bytes or checks.

## Source-built text, review fixes and compatible CRC (2026-11-06)

Kernel `a9c27c960fddad233f3d1e26cf6edb48c06b8cb9e2ff68ef1259da09c91be2ce`,
Linux41b22d4d0, sourcee11f2ee. Text AOT is now compiled from canonical sources
and its source/tool/object hashes are in build-done.json. The disk remains
37f76718. The same image passed the complete CPU suite including5% netem and
six bad/absent disks, and both GPU sides passed16644 exact IDs and final texts.
The reviewer source witnesses and test scope are recorded in handoff/reviews.md.
New eight-vCPU acceptance does not qualify alternate CPU topologies/features
or production Qwen object/PTE relocation.

Two sequential complete HTTP/SSE requests per shape; medians in milliseconds:

| Shape | New complete | Control complete |
|---|---:|---:|
| 128/128 B1 | 174.119 | 173.831 |
| 128/128 B64 | 356.427 | 358.454 |
| 64/1 B1 | 3.313 | 2.251 |
| 512/1 B1 | 6.042 | 5.167 |

Five alternating per-file mincore-cold starts per side: QEMU spawn to first
token medians11.665067914/37.778140926s new/control; guest resume medians
8.340750604/5.907336777s. First token IDs matched. The new payload is read
after guest resume; the control's QEMU loader runs before it. Both boundaries
are retained, with no final-table or causal OS speedup claim. Raw evidence:
`/workspaces/modelos/jobs/merge-review-gpu-r1/pair-done.json`.

For2876921392B of payload, the new five-cold-run boot-stage medians are
2.387181977s read and0.986697251s CRC. Before slicing-by-eight, two observed
CRC intervals were3.798/3.727s; all36 actual-source length/alignment probes
match zlib's IEEE checksum. This measures CRC work separately and does not
attribute all cold-start change to it. Remaining short-request overhead is
measured synchronous worker role commands; cold resume remains above control.

## Per-request component observations before the review bundle

`merge-profile-r1/profile-r2-done.json` passed both full exact sides on the
previous9c226a72 image, after the synthetic Step work was excluded. Instrumentation
was opt-in; the intervals below overlap and have different clock boundaries.
B1 decode GPU-clock post-to-observed-fence averages were about1.318/1.320ms
per Step new/control. New helper role-command wall time was1.02–1.23ms per
admission, while mailbox-post-to-entry was4–86us and completion-to-owner
observation about0.5–1us. The helper encodes admission text; detokenization
runs on the owner. This points to synchronous role transitions/serial traces
for the remaining short-request gap, not per-token helper wake or GPU arithmetic.

For the two B1 requests, new owner active-round totals were165.267/164.791ms;
TCP/NIC poll23.952/29.628ms, send14.462/12.783ms, event/detokenization
13.721/12.865ms, and flush21.884/28.094ms. Much of this polling runs while
the GPU works: these totals must not be added to GPU time. Actual tokenizer
intervals were1.494/0.363ms; the second reflects warmed algorithm caches.
The old control's gateway measured3.966/2.634ms task CPU time, including
1.221/1.150ms TCP and0.407/0.414ms detokenizer CPU. Its separate core
CPU accounting includes synchronous GPU waiting and is not an exclusive split.
The repo review records old compiled-generator QEMU+same-Tgid-vhost aggregate
CPU costs separately; none of the request latencies or per-vCPU idle counters above
are relabelled as those cost measurements.


## Active CPU worker and admission trace fix

Source f61a590 and Linux1f1f4ded8, kernel4d5e2357, keep ROLE_CPU workers polling
between Ops, use a fenced idle-entry handshake and send an IPI only to a parked
core. The text adapter acquires an actually idle core, retains it while encodes
are queued, then explicitly parks it at the owner fence or before quiet sleep.
It does not keep a helper spinning for a GPU-only request. Production role
commands no longer print synchronous serial diagnostics; the CPU fixture keeps
the role witnesses. These are rev-os-10 and rev-serve-8 fixes.

Shared full CPU acceptance (loss5%, six malformed/absent disk cases) passed;
all eight idle vCPU tick counters were zero and NMI printed/halted eight cores.
Both full GPU sides passed16644 exact IDs/final texts. Two complete sequential
HTTP/SSE requests per shape, median milliseconds, default profiling disabled:

| Shape | New complete | Control complete |
|---|---:|---:|
| 128/128 B1 | 173.260 | 173.980 |
| 128/128 B64 | 355.344 | 359.076 |
| 64/1 B1 | 2.119 | 2.382 |
| 512/1 B1 | 5.033 | 5.252 |

Evidence: `/workspaces/modelos/jobs/merge-worker-cpu-r1` and
`/workspaces/modelos/jobs/merge-worker-gpu-r1`. Vendor10de after both GPU exits.
All four warm request medians now match or improve on this control pair; two
requests are diagnostic, not a final performance/SLO table. The earlier counter
pair measured1.02–1.23ms of synchronous role-command/serial time per admission,
while helper mailbox wake was4–86us. This isolated fix removes the measured
short-request regression. No new cold pair was run for this worker policy;
resume remains behind control and disk/restore work must still be reduced.
Keep the frozen control and its rebuilding sources until that boundary passes.


## Isolated WC allocation-copy pair

Source f621405, Linux1f1f4ded8, kernel e9d59317 switches only canonical
allocation-memory copies to aligned rep movsq, preserving architecture helpers
for narrow/unaligned ends and existing publication fences. Register MMIO and
frozen control code are unchanged. Actual-source33536-range bounds/alignment
checks, full CPU loss/negative-image gates and both16644-ID/final-text GPU gates
pass. Two complete requests per shape, median milliseconds:

| Shape | New complete | Control complete |
|---|---:|---:|
| 128/128 B1 | 172.960 | 173.429 |
| 128/128 B64 | 355.810 | 359.260 |
| 64/1 B1 | 2.131 | 2.093 |
| 512/1 B1 | 5.026 | 5.230 |

Five alternating per-file-cold128/1 B1 starts, first ID exact: QEMU spawn to
first token medians12.026818551/38.641344444s new/control; guest resume to first
token8.379382290/5.936698465s. New payload2876921392 bytes: read2.394068266s,
CRC0.986805704s, each a five-run median. No material cold benefit is established
by this copy change; resume still trails control. Eight idle vCPU counters are
zero in the sampled second; vendor10de after GPU exits. Evidence stays outside
Git in merge-wc-cpu-r1 and merge-wc-gpu-r1 under the shared job directory.
The next isolated candidate increases bounded disk DMA request size, retaining
CRC verification and the existing timeout/reset ownership rule. No final scene
or OS speedup claim is made, and control/rebuild inputs stay pinned.


## Isolated bounded disk-read pair

Source6c61ad3, Linux1f1f4ded8, kerneld1a20c73 replaces the Image's duplicate
64KiB request loop with the shared polled reader. It negotiates SIZE_MAX and
uses a single contiguous data descriptor capped at1MiB and the device limit;
unaligned object slices retain their64KiB bounce storage. CRC, fence validation
and timeout/reset ownership are preserved. The frozen device/setup is unchanged.
Full CPU loss/negative-image acceptance and both16644-ID/final-text GPU gates
pass. Two sequential complete HTTP/SSE requests per shape, median milliseconds:

| Shape | New complete | Control complete |
|---|---:|---:|
| 128/128 B1 | 173.019 | 173.811 |
| 128/128 B64 | 355.607 | 358.841 |
| 64/1 B1 | 2.133 | 2.168 |
| 512/1 B1 | 5.472 | 5.151 |

Five alternating per-file-cold128/1 B1 starts, first ID exact: QEMU spawn to
first-token medians9.580030581/38.755554590s new/control; guest resume to first
token6.269632343/5.782546799s. New2876921392-byte payload read median0.427216926s,
CRC0.986610593s; preceding WC candidate read2.394068266s with the same CRC.
Larger bounded reads reduce the measured read phase. Resume still trails by
about0.487s, and512/1 is slower in this two-sample pair; no completion claim or
final performance/SLO inference follows. Eight sampled idle vCPU counters are
zero; vendor10de after exits. Evidence: merge-disk-cpu-r1/merge-disk-gpu-r1 in
the shared job directory. Next optimize compatible IEEE CRC while retaining
fallback/verification, then re-pair before retiring control/rebuild sources.


## Checked IEEE PCLMUL pair

Sourceb21b0f8 and Linux6636bb507 reuse the existing SSE polynomial fold and
its generated IEEE constants. Kernel2e6d17a8 checks PCLMULQDQ, SSSE3 and SSE4.1;
short buffers or unsupported CPUs retain slicing-by-eight. The role core owns
its enabled FPU without Linux task/FPU switching. All36 migrated host CRC
geometries match zlib, using the actual Image caller and built assembly.
Full CPU loss/negative-image acceptance and both16644-ID/final-text GPU sides
pass. Two complete sequential HTTP/SSE requests per shape, median milliseconds:

| Shape | New complete | Control complete |
|---|---:|---:|
| 128/128 B1 | 173.127 | 173.840 |
| 128/128 B64 | 355.681 | 358.985 |
| 64/1 B1 | 2.139 | 2.165 |
| 512/1 B1 | 5.248 | 5.122 |

Five alternating per-file-cold128/1 B1 starts, first ID exact: QEMU spawn to
first-token medians8.658723942/39.370435862s new/control; guest resume to first
token5.347515864/5.781880305s. New2876921392-byte payload: read0.428387294s,
CRC0.102118408s, each a five-run median. The previous larger-read candidate
had CRC0.986610593s. The measured resume regression is now removed in this
pair, without dropping verification or moving work before the resume boundary.
512/1 remains0.126ms slower in the two-request warm pair; it does not prove
complete request parity or a final performance/SLO result. Continue the bounded
owner event/send drain and once-per-Step flush before retiring control sources.
Eight sampled idle vCPU counters are zero; vendor10de after exits. Raw evidence
remains in merge-crc-cpu-r1/merge-crc-gpu-r1 under the shared job directory.


## Bounded owner drain and symmetric warm pair

Sourcec948ee6, Linux6636bb507, kernel944d1172 drains ready input in at most128
progress actions, then posts the next GPU Step before draining at most129
ready event/write pairs. One explicit TCP flush follows a nonempty batch or
other progress; normal TCP polls continue ACK/timer/window/NIC work. Socket
backpressure and larger backlogs continue on later rounds. Default profiling
is disabled. Full CPU loss/negative/idle/NMI acceptance and the canonical GPU
16644-ID/final-text gate pass.

To resolve the two-sample short-output uncertainty, a temporary counter/sample
adapter invokes the unchanged frozen shared job.guest/job.request/oracle. Each
side executes40 default complete requests (five repeats of each of the eight
original cases, ten samples per shape), all before four separately profiled
requests. Each side checks91542 exact output IDs and final texts in44 requests;
the shared guest's representative eight-case counter remains16644 and is not
relabeled as the total. Default median complete HTTP/SSE latency, milliseconds:

| Shape | New, n=10 | Control, n=10 |
|---|---:|---:|
| 128/128 B1 | 169.920 | 171.270 |
| 128/128 B64 | 351.251 | 355.080 |
| 64/1 B1 | 1.899 | 2.029 |
| 512/1 B1 | 4.745 | 4.815 |

All four warm medians now match or improve on control in this symmetric pair.
These are pre-M5 diagnostics, not final SLO or OS-speedup evidence. The previous
CRC image's five-cold resume pair5.348/5.782s retains its own binary identity;
no cold result is transferred to this owner binary. Control and rebuilding
inputs remain preserved through review and final integration qualification.

Separate profiled B1: GPU decode clock interval167.502ms/127 Steps new versus
167.896ms/127 control. New owner active-round wall162.543ms overlaps GPU work;
its stages include net poll26.250ms, send17.711ms, event15.533ms and explicit
flush0.265ms. Those intervals must not be summed as an exclusive decomposition.
The old engine/gateway counters are CPU time with different boundaries, including
busy GPU wait in the engine; gateway TCP1.312ms and detokenizer0.385ms therefore
cannot be called equivalent owner-wall stages. New AOT detokenizer time0.150ms.
B64 profiles contain8256 SSE events in316 nonempty output batches and323 explicit
owner flushes, including request/control traffic and socket backpressure. These
are neither128 flushes exactly nor the total NIC notifications: regular polls
also publish. Default shape medians above precede all profiling clock activation.
Evidence: merge-drain-cpu-r1 and merge-drain-gpu-r1 under the shared job directory;
raw measure-*-requests.jsonl records all40 default and4 profile samples per side.


## Borrowed SSE serializer (rev-serve-10)

Source34b8eb9, Linux6636bb507, kernel8dec75f6, textAOT0eeed46d compiles typed
borrowed IDs/text directly through a slice-backed Cursor into the existing
bridge buffer. It removes intermediate JSON Value/Vec ownership, retaining
cumulative snapshots, JSON escaping, null/length/abort terminal fields and
explicit Request drop. No dependency version changed; serde1.0.229 was already
locked transitively. Offline check, strict Clippy and formatting pass.

Full CPU loss/negative-image and canonical GPU gates pass. Same shared symmetric
measurement protocol as the preceding drain candidate:40 default requests then
4 separately profiled requests per side,91542 exact IDs/final texts each.
Default median complete HTTP/SSE latency (ten requests per shape), milliseconds:

| Shape | New | Control |
|---|---:|---:|
| 128/128 B1 | 169.792 | 171.117 |
| 128/128 B64 | 351.167 | 355.103 |
| 64/1 B1 | 2.000 | 2.142 |
| 512/1 B1 | 4.824 | 4.931 |

Separately profiled B64 text envelope time is10.574575ms versus17.216824ms in
the preceding drain candidate; GPU work overlaps this component, so this is
not an equal wall-throughput gain. B64 has8256 events and320 explicit flushes,
including control/input/backpressure; normal polls also publish to the NIC.
No cold number is transferred to this changed AOT binary. Encoder and events
still share one serialized instance; rev-serve-11 remains open. Evidence stays
in merge-json-cpu-r1/merge-json-gpu-r1 under the shared job directory. All counts
and medians are pre-M5 diagnostics, with no final performance/SLO claim.

## Encoder storage isolation (rev-serve-11, 2026-11-06)

Source `d477c966ff9abbf20f5c61e587a6c587723cf2ed`, Linux6636bb507;
kernel `cedeaea12f12806f118303aa543cd4c51d93310ba0429ea1cf18108fb8e87ff8`,
disk `a44ecf7b1d8c32cfac730e7623fdb67f046a1191b317e92f924ef92257f0c826`.
One compiled text program has separate encoder and owner storage, including
Wasm call-depth guards. Encoding creates no Request IDs; the owner validates
and adopts the complete wire batch after the CPU fence. It can serialize
existing streams and release their IDs while another prompt encodes. Two
initially placed linear arenas consume 1 GiB total, with 8 MiB total tables;
this changes initial placement, not the frozen 32-GiB guest or a second image.

`merge-isolate-cpu-r1` passes full CPU acceptance at 5% loss and all six bad/
absent disk cases. `merge-isolate-gpu-r1` passes the canonical16644-ID/final-text
GPU gate. Additional measurements use the same frozen guest/request/oracle:
40 default and4 profile complete requests per side, plus two new-side requests
reusing the existing512/1 and B64 cases. New/control check99735/91542 exact IDs
and final texts. The concurrent case observes2 owner events and1 release while
encoder completion is outstanding; all802 admissions are released. This is
owner-visible overlap, not a measurement of simultaneous CPU instruction time.

| Input/output, batch | New complete ms | Control complete ms |
|---|---:|---:|
| 128/128, B1 | 170.024660 | 171.097282 |
| 128/128, B64 | 350.677142 | 355.213957 |
| 64/1, B1 | 1.914666 | 2.032663 |
| 512/1, B1 | 4.879417 | 4.796252 |

Ten default samples per shape; all precede profiling. The512/1 median still
trails by0.083165ms, so this is not an all-shape performance victory. Separate
profile requests are not added to those medians and their overlapping CPU/GPU
counters are not an exclusive wall-time decomposition.

Five alternating mincore-cold starts per side, exact first ID: QEMU spawn to
first token medians8.860588048/38.418952965s; guest resume to first token
5.477677297/5.925097964s new/control. These cold results belong to this binary.
Eight vCPU host counters remain zero during the observed idle window. Text
is4988589 bytes, RM0; all13 requested Linux symbols are absent with the LTO
caveat. The pinned control and its rebuilding sources remain preserved.

## Bounded PTE transfer qualification (rev-os-11)

Source `d0a0d4d809d92633f1ee5be5da1ddf2ddc2ebe4f`, Linux6636bb507,
kernel `98d35fec60acff5e1d4188c39e747648bbd6a9b421b0a1f0ff7604d6f36b7d2a`;
same isolated-text disk a44ecf7b. Four existing Rust memory/fence tests, strict
kernel-feature Clippy and canonical build pass. Actual C range functions in a
host register/window model preserve the selector across a64-KiB boundary,
reject bad bounds and zero one table in one transfer. Twenty-one actual Rust
public-API geometries check exact map/unmap values across leaf boundaries and
bounded directory-walk counts. These are not GPU placement qualification.

`merge-pte-cpu-r1` passes full5%-loss and six negative/absent-image cases;
`merge-pte-gpu-r1` passes the16644-ID/final-text canonical GPU gate. Extra
measurements check432615/424422 output IDs and final texts new/control, with
200 default complete requests,4 separately profiled requests per side, plus2
new-side existing-case overlap requests. No new model or baseline is added.

| Input/output, batch | New complete ms | Control complete ms |
|---|---:|---:|
| 128/128, B1 | 169.842330 | 170.990703 |
| 128/128, B64 | 351.537071 | 355.686196 |
| 64/1, B1 | 1.840597 | 1.898534 |
| 512/1, B1 | 4.712197 | 4.839326 |

Fifty default samples per shape precede all profiling. All four medians are
no slower in this pair; this does not attribute a warm speedup to the dormant
PTE path. Five alternating mincore-cold starts per side check the first ID:
QEMU spawn medians8.909521604/38.232616940s, guest resume medians
5.591031919/5.761237090s. Text4990173B, RM0; requested Linux symbols absent
with the LTO caveat. Production Qwen still needs a producer-reserved VRAM/VA
arena before the shared allocator/PTE owner can perform live placement.

## KV row reuse, actual write invalidation (rev-serve-9)

Sourcec33f97a, Linux6636bb507, kernel
`6bf4b19c6779ca3808e7b79a808ea83e20a005d8ba9ee4ea48a4e3318b32ca20`,
same diska44ecf7b. The first candidate passed exact correctness but its reuse
counter was zero: all17 programs have nonresident command pages, which says
nothing about whether VRAM KV inputs were overwritten. It is superseded by
actual allocation/range-overlap invalidation from the host restore path.

`merge-indices-cpu-r2` full5%-loss/negative-image checks and
`merge-indices-gpu-r2` canonical16644-ID/final-text GPU gate pass. Separate
measurements check432615/424422 exact output IDs and final texts new/control,
including200 default and4 profile complete requests per side plus2 existing-case
new-side overlap requests. The profiled128/128 B1 writes2040 index bytes and
reuses193032, versus195072 written/0 reused in the first candidate. No exclusive
wall-time or GPU-time gain is inferred from those work counters.

| Input/output, batch | New complete ms | Control complete ms |
|---|---:|---:|
| 128/128, B1 | 169.572046 | 170.999614 |
| 128/128, B64 | 351.864889 | 356.561680 |
| 64/1, B1 | 1.784993 | 1.875113 |
| 512/1, B1 | 4.627505 | 4.814842 |

Fifty default requests per shape before profiling. Five alternating mincore-cold
starts per side, first ID exact: QEMU spawn medians11.085400292/39.413947347s;
guest resume medians5.534772074/5.914153891s new/control. All four warm medians
and the resume median are no slower in this diagnostic pair. Host probes check
both index widths, prefix/membership changes and actual write invalidation;
shifted compact rows still require publication under the captured attention ABI.

The82 retired controller/native-image sources are preserved intact in
`experiments/pre-one-system/`; the current capture hook no longer runs a second
Linux binary-gateway service. Frozen stock-Linux workers/settings and the pinned
control artifact remain unchanged. M6's local loader/module handoff at ee22c8b
still needs the explicit producer-owned VRAM/VA arena and idle compute-channel
handoff (rev-os-9); no native GPU launch is claimed by these captured-program gates.


## Producer-owned native objects and combined PLE image

Qualified source `15097b81`, Linux6636bb507, kernel5c65b7c6 and disk67e60164
combine the explicit64-MiB VRAM/low-VA reservation, object/PTE owner, exclusive
completion-fenced channel handoff, native cubin/QMD submission and the existing
mailbox/PLE CPU components. No free-looking VRAM or fake GPGet writeback is
used. GPU release fences return serial FIFO credit. Shared SYS_COH RAM uses
uncached VER3 PCF1 so CPU rewrites of recycled backing cannot reuse stale GPU
L2 data; VRAM stays cached. The preceding cached-RAM candidate executed both
kernels but failed the unchanged byte gate in the first256-byte input-reuse
region. The corrected image passes all12288 production attention bytes against
the identical CUDA cubin at uncaptured B3, plus source-compiled affine1739 words,
input/guard checks and all mapping/work retirement fences.

`trim-native-owner-r7` passes unit, build, full CPU5%-loss/negative-Image
acceptance, Qwen16644 exact IDs/final texts and the two native kernels. Its
separate shared-launcher pair retains the earlier measurement boundary:200
default complete HTTP/SSE requests per side (50 per shape),4 separately profiled
requests per side and2 existing-case overlap requests on the new side. All
432615/424422 new/control IDs and final texts pass. The profiling requests are
excluded from default medians; owner CPU stages overlap GPU execution and must
not be added to GPU time. Raw counters remain in the job receipts.

| Input/output, batch | New complete ms | Control complete ms |
|---|---:|---:|
|128/128, B1|169.488508|170.636189|
|128/128, B64|351.753367|355.994320|
|64/1, B1|1.814596|1.883374|
|512/1, B1|4.681391|4.777484|

Five alternating mincore-cold boots per side check the first ID. Resume-to-first
token medians are5.927738527/5.934246118s new/control; QEMU-spawn medians are
10.772631776/93.775017566s. The latter includes launch/loader and storage
conditions during the Workspace migration, so it is not an OS-only startup
gain. All four warm medians and resume are no slower in this pair; the small
resume difference is not evidence of a meaningful speedup. All6 additional
new-image boots pass the exact native comparison again. Parent-owned snapshots
are removed when the pair ends; results, source/input hashes and the qualified
ELF/map/receipt remain. Frozen control artifacts and baseline settings stay.

This closes the disconnected VRAM-owner activation finding at a bounded
component level. It does not implement full native Qwen, arbitrary-shape Step
composition, live KV/expert relocation, the full offload128-output oracle/pair
or many-model activation. Qwen still uses captured programs. Those full M6/M5
exit tests and final scenes remain required; none is inferred from this pair.

Bring-up observation correction (2026-11-06): repeated read aggregation had
inferred exact-value waits for GB100's CPU interrupt leaf4 and PRAMIN aperture
selector. `dev_vm.h` defines the first as an asynchronous pending bitmap;
`intr_cpu_tu102.c` uses it to select handlers, and `kern_bus_gb100.c` defines
the second as an aperture selector/readback. A pending bit disappearing is not
a failed MMU completion. Two repeated cold-boot failures reached leaf4 with
`0x08000000` instead of historical `0x08008000`; stock CUDA health passed after
the now-local-NVMe failure. The compiler now retains these as observations.
The canonical derived plan removes only those two inferred polls, preserving
all literal reads, writes, GSP messages, placement and actual MMU-trigger fences.
Its parent remains pinned as historical evidence. The raw producer captures
were lost with the pod scratch; the checked derivation is from the surviving
hash-pinned typed plan, not a claim to have repeated capture. New full-image
CPU/GPU and cold-start validation are required before qualification.


## One-main integration after local-NVMe recovery

Qualified serving source is `f8b104bd6e6e2ae51a908ab4b299a9c6002ce001`,
Linux `93d7dcd773100c1aed2e92c5627912756c823da3`, kernel SHA-256
`3263b81d08af4a07b91c84161a6d14eb8a8b35fd0329101526f7a33341116b6e`,
disk `67062e6ef5345fc0bc4dc942f6be88cb1e9325b20cd206f73951dd6c5888cd7f`.
The M6, M5, environment and UEFI/NVMe handoffs are merged into main. Cited
commits and historical heads have immutable archive tags; no superseded lane
provides a maintained serving build or test entry. The stock CUDA relocation
health guest passed before GPU work resumed. Temporary audit/job snapshots
remain evidence, not separate system implementations.

The local-disk regression was not resolved by changing the clock or setup.
The existing single Move now batches disjoint physical reads, and its owner
polls it during GPU bring-up. Register-only setup packets are checked at their
actual GPFIFO-reachable bytes before deferring the initial full restore;
unknown setup retains the conservative path. The remaining restore zeros only
the complement of the snapshot chunks, preserving ordered overlapping writes.
Native acceptance still computes and checks inputs/guards/releases before
readiness. Small immutable CPU receipt objects replace raw serial hex dumps;
the same suite reads their actual RAM bytes via QMP after timed requests and
compares every byte with the independent CUDA output. All GPU resources still
retire through their fences. The observed native-acceptance interval changed
from237.001ms to36.733ms in these diagnostic boots, not an exclusive kernel
execution speedup.

`trim-one-main-r8` passes canonical unit, build, full CPU acceptance with5%
loss and malformed/no-disk cases, Qwen16644 exact IDs/final texts and all three
native component gates. The B3 stage2 output is12288 bytes and the fresh B5
WMMA output2560 bytes, plus guards; WMMA also matches the independent CPU dot
products. An earlier same-session EFI/NVMe CPU gate passed the merged adapter.
The following complete-request medians use50 default batch requests per shape,
with profiling disabled;4 separately profiled requests and2 existing-case
overlap requests are excluded. New/control checked totals are432615/424422
IDs with final text.

| Input/output, batch | New complete ms | Frozen control complete ms |
|---|---:|---:|
|128/128, B1|169.828983|170.932046|
|128/128, B64|351.716461|355.958276|
|64/1, B1|1.827082|1.893797|
|512/1, B1|4.753498|4.813069|

Five per-file mincore-cold new-image boots all check the first ID and native
bytes. Resume-to-first-token median is5.859664231s against5.919855233s control;
QEMU-spawn-to-first-token is11.566635439/34.430229363s. Control numbers come
from unchanged pinned files in the same recovered host/QEMU session, rather
than another control run for every fix. Loader/storage time is part of the
spawn boundary, so the latter is not an OS-exclusive gain. These are bounded
pre-M5 diagnostics, not final workload/SLO tables or a meaningful60ms startup
speedup claim. Raw files, immutable source/input receipts and profiles are
under `/workspaces/modelos/jobs/trim-one-main-r8`; parent snapshots were removed
at completion. The fixed control and its rebuilding source remain preserved.

Full native Qwen decode/prefill remains the next item. Parameter constructors
cover15 decode entries/371 original calls at CPU ABI level, but only the
affine/stage2/WMMA components have native hardware qualification. Program
residency, semantic model-object binding, real fault-symbol handling, live
uncaptured Step composition and its full oracle gates remain required. The
existing producer now emits named weight/constant/KV storage declarations;
older captures lacking them are not silently native-ready. Full portable
bootstrap, live KV/weight movement, M5 offload/many-model gates and the rest of
the ordered goal are unfinished.
