# Keep the direct GEMM path as the normal dispatcher

The original parallel CUTLASS producer and cuBLAS reducer execute correctly,
but their affected scene did not demonstrate a serving gain: historical
parallel-r2 TTFT495.306ms versus grouping-r2 421.695ms, with CPU sharing,
traffic and other state differences. This is not a clean isolated kernel
A/B. Subsequent work retained336 parallel GEMMs per short prompt while
repairing cache and dependency handling. The latest affected PF0 baseline
is resident-chain-r1,373.418838ms; no full c1/c4 claim has been made.

Normal host dispatch now uses the existing direct CUTLASS fallback, with
`MOS_PREFILL_PARALLEL_DISPATCH=0`. The captured producer/reducer implementation
and binary capability remain available for explicit diagnosis with value1;
no original kernel, ABI or precision is changed. This follows the existing
serial-dispatch retirement after its unsuccessful affected scene. No GPU
mode sweep or repeated old arms is planned.

With direct dispatch, the private parallel partial workspace is not allocated,
no partial outputs/scalars/reducer launches are emitted, and the same beta0/
beta1 operation reaches the original direct path. The image still carries
its original optional module catalogue; native model binding and text work
remain with the native lane. This change touches only offload host dispatch
and its CPU fixture.

The actual dispatcher fixture checks its production default even when the
binary capability is present, including beta1, unchanged staging and zero
parallel counters. It also keeps the20 captured producer/45 reducer ABI and
ordering checks with diagnostic dispatch enabled. The ordinary direct
CUTLASS ABI fixture covers the actual fallback. One affected PF0 scene will
check the resulting launch/workspace counters and serving results; no gain
is inferred before it. Final standard c1/c4 remains after this batch.

The next canonical build uses the peers' existing `mtp-many-inputs.json`.
Its Flash catalogue, offload assets and GPU path match `mtp-flash-inputs.json`
exactly; only native inputs differ (two original v3 model disks instead of
the singular legacy0.6B disk). This preserves the shared two-disk publication
while running the same Flash scene. That publication is not heterogeneous
execution readiness; native catalogue/Rust/text adoption is still pending.


After push, actual dispatcher tests pass both the default direct path and
retained diagnostic producer/reducer path, with all captured ABI checks.
The first default fixture compile exposed an unused shared argument helper;
ea1ce442 retains its reference and the final checks pass. Actual direct
CUTLASS dispatcher fixtures pass, and full image TU syntax passes. Driver
AST and official existing-scene dry-run pass. No build object was mutated
by these CPU checks. The next detached build uses the existing two-disk
inputs under the normal writer/GPU locks; no time-window takeover or mixed
execution claim accompanies the Flash affected scene.


The first attempt failed at kernel link, before any guest or request:
`undefined symbol: mos_instance_model_name`, called from the new native text
routing path. No `bench-flash-direct-gemm-r1` job directory was created.
Its build/phase/stdout logs remain in the DMA lane, along with the new
`direct-gemm-r1-failure.json`; there is no GEMM latency/output result.

Peer commit21b7f834 already fixes the missing Rust partial-link root, and
replaces the new freestanding `strcpy` call with the guarded `memcpy`.
Inspection confirms the public C ABI remains rooted alongside
`mos_instance_text`, and name copying retains its bounded owned buffer.
The actual posted-name CPU fixture passes1 test in0.083s after the fix.
No duplicate repair or peer-file edit was needed. The same affected scene
will retry as direct-gemm-r2 with the same two-disk input and PF0 settings;
this is recovery from a pre-guest integration failure, not another timing arm.


Recovery r2 linked and booted, then failed during Flash warmup before any
measured complete Request. A confirmed whole-disk RAM reservation bug
counted17.83GB for the two parked streamed native inputs, leaving9.38GB
Expert RAM and forcing disk-route cache shortages. This is resource
accounting, not a demonstrated GEMM arithmetic regression or latency.
The narrow shared platform fix and actual CPU checks are in
[the RAM budget report](activation-ram-budget-r1.md), commit d473709a.
Original r2 job/logs stay; r3 retries the same affected scene after repair.


Recovery r3 (`/workspaces/modelos/jobs/bench-flash-direct-gemm-r3`) completed
5/5 requests/640 tokens; independent oracle unavailable5. All230 paired
GPU/wall observations valid; parallel_gemms/workspace/partial bytes0 on every
prompt. TTFT p50 **469.272069ms**, p99 795.357804ms, TPOT9.644806433ms,
versus the prior affected resident-chain p50 **373.418838ms**, TPOT8.341479740ms.
Different native input/budget state and CPU sharing prevent isolated GEMM
attribution. The second prompt included89.517016ms PLE and a large CPU EMA
spike; no claim that every millisecond is GPU compute. Existing clock
receipts and pinned20-vCPU launcher data do not establish low GPU clocks
or guest oversubscription as the cause. No repeat mode campaign.

Mean prompt487.497381ms,PLE27.294818,pairedGPU209.197184,
pairedwall268.173805,wall-minusGPU58.976621,remainder192.028759ms.
These are elapsed partitions, not pure kernels. Output differences versus
resident-chain: [{'case': 'sg5-0', 'different': 0}, {'case': 'sg5-1', 'different': 103}, {'case': 'sg5-2', 'different': 0}, {'case': 'sg5-3', 'different': 4}, {'case': 'sg5-4', 'different': 76}]; no independent accuracy validation. Lane derived
analysis `direct-gemm-r3-analysis.json` and all raw inputs/logs remain.

The retirement did not improve serving. Restore the previously functional
parallel default rather than retaining the slower affected configuration;
this is not a causal speedup claim or another old timing arm. Finish this
implementation batch with the requested standard c1/c4 confirmation once,
using the shared two-disk input and repaired RAM budget. The full result
will be the current official boundary even if the goal remains unmet.
