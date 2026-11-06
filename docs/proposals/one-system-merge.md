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
