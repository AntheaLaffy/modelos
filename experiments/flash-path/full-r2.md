# Flash standard confirmation r2

The unchanged PF_MEASURE=0 standard scenes completed on 2026-11-14 after
PLE overlap, ordered placement batching and the bounded disk-input path.
The canonical build replaces the same Image/base; actual guest RAM is32GiB.

| Standard scene | Completed | Median first token | Median TPOT | Aggregate output |
|---|---:|---:|---:|---:|
| flash-sharegpt-1client |5/5,640tokens|360.220513ms|8.049368969ms|not the c4 boundary|
| flash-sharegpt-4clients |4/4,512tokens|941.275745ms|32.567385583ms|100.834300tok/s|

C4 uses512tokens /5.077637252s from nominal due to last completion.
The prior full confirmation was435.903418ms c1 and101.363826tok/s c4.
The213ms and147.70tok/s targets remain unmet. C1 dispatch is qualified
(p999=96.618us); c4 is not (152.513us). Independent token oracle is
unavailable for all5/4Requests. Completion is not an accuracy result.
Raw jobs: `/workspaces/modelos/jobs/bench-flash-full-r2-c1` and
`/workspaces/modelos/jobs/bench-flash-full-r2-c4`, including done.json,
guest/eval-boot.log, profile and Request receipts. Lane analysis is retained
at `/workspaces/.agent-state/lanes/ws/dma/disk-and-full-r1-analysis.json`.

PLE overlap actually progressed on pending first-route GPU tickets in every
prompt. C1's complete PLE-job span averages12.867638ms, with4.720267ms
remaining at the host join. C4's two grouped prefills average19.671671ms
whole-job span and8.901211ms remaining join. These overlapping intervals
are not additive savings or an attribution of the entire c1 improvement.
All231c1 and92c4 paired Expert GPU/wall samples are valid; invalid counts
are zero. No unconditional clock-RPC receipt appears in these PF0 runs.

Placement batching reduced c4 posts to1037 for5694pair exchanges, maximum
20pairs in a batch. Previously5685pairs used5685posts. Host placement-DMA
elapsed732.240155ms versus753.024775ms is a small change despite the much
smaller post count; it includes polling/owner time, not just GPU activity.
Each direction still moves11,613,388,800B. C4's slot decode records4.094264s
Step time,2.030955s router wait,0.704117s Expert CPU work and0.741093s policy
time; nested/overlapping counters must not be summed as independent costs.
These results give no aggregate throughput gain from batching.

Outputs and adaptive routes differ:161/640c1 token positions and323/512c4
positions differ from fullr1. Two c1 sequences are identical; none of c4
are. C4 still has56/90/50/79unique IDs, rather than the historical degenerate
2/4/4/22 workload behind the old24.96ms/token number. CPU-share decisions,
routes and numerical histories prevent clean single-change attribution.

## The nominal24GiB scene actually used32GiB

`bench-flash-disk-stream-r1-24g` completed5/5/640, median426.248457ms, but
it did not exercise NVMe streaming. Requested RAM is24576MiB while both the
build's required memory and actual guest/launcher.json are32768MiB.
Expert RAM is24,583,577,600B; every prompt reports zero disk Experts,
source bytes, split groups and disk wait. This is a normal resident-path
result, not a24GiB disk-offload result or proof that the new path ran.

Two interfaces silently raised explicit memory: image/boot_memory.py applies
a32GiB floor plus a4GiB margin to requested sizes; eval/guest.py independently
applies max(32768,role_memory_mib). The respective native/eval owners have the
exact affected repair requests. Explicit requested memory should reach the
guest unchanged if the actual occupied boot physical ranges fit; an input
that cannot contain those bytes must fail explicitly. Unrequested legacy
defaults stay separate. The fixed arenas alone reach21GiB+8MiB; all occupied
segments still require the actual byte-fit calculation.

After those owned repairs, repeat only the same fixed24GiB affected scene,
record actual launcher RAM and actual source bytes. Do not repeat these
healthy standard full scenes for a parameter-plumbing repair. The bounded
disk path's CPU ownership tests remain evidence; its GPU disk path remains
unexercised by this attempt. All original raw evidence is retained.

Native boot-memory repair a06663a0 now honors explicit requested RAM. The
actual highest boot input is the kind5fixture at24GiB+5,644,800B (sector
rounded), above the arenas noted earlier. Q35 remaps the2GiB PCI hole: a
24GiB guest has a26GiB physical top, so that input fits without gaining
extra RAM. The32GiB guest's observed high-RAM Object at0x87fffff00 confirms
the34GiB physical top. Native affected CPU geometry tests pass; the eval
launcher must independently honor explicit RAM and name its existing q35
max-ram-below-4g=2G layout before the fixed24GiB guest can exercise NVMe.

Advisor audit027f9991 subsequently withdraws the47garbled historical jobs,
including24.96ms/token. It is not a valid c4 regression target. The retained
output differences above explain the workload distinction; they are not a
claim that new rows match Strata. Flash owns reporting that direct agreement.
The Strata213ms/147.70tok/s table is warm/decode based: cold first-occurrence
HTTP is about234ms, and its whole-span c4 throughput about138.8tok/s. Compare
the100.834300 whole-span value on the same basis. No newly inferred cold
floor or exact-output qualification is claimed for these existing jobs.
