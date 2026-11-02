# C2: qualified DPS request continuation across kexec

Selected claim: design C2, validated instance/request data survive planned kernel
handoff, with separate retained device-context evidence. Role: supporting.
The prior DPS tests start new requests after kexec; old single-CTA functional
request continuation does not qualify the mature engine. Prior buddy evidence
already establishes capacity reuse and is reused, not rerun as a contribution.

Question: can six parked requests with distinct KV arenas and explicit emitted
count/next position/last token resume correctly on the qualified DPS/TMA backend,
without replaying their prompts? A positive result closes that request-state gap;
a negative localizes a real backend or transfer boundary. Neither makes a C1 OS
throughput claim. The stronger ultimate comparison is a same-backend Linux live
upgrade/full external service recovery; that requires another receiver/frontend
integration and is not implied here. This is a stronger runnable expansion than
another whole-instance boot, bitmap control or tuning the unchanged scalar core.

Use the existing upstream DPS attention/GEMM/scheduler unchanged. Necessary queue
adapters expose its native start_pos, six 64MiB scratch slots, and a non-mutating
GPU probe. Six source prefixes retain KV; a versioned manifest carries each
slot/cursor/budget/last-token and source completion serial. The new kernel validates
all fields and queue fencing before issuing commands. All old non-scratch in-use
RAM is retained and prior validated buddy-free transfer remains enabled.

Integrated matrix: split 8 and 32 outputs, three independent guests each. Each
runs the same six cases: five original 64-output prompts plus pinned 128/128.
Before handoff, four full Linux rounds qualify the modified adapter, then verify split/next/suffix continuation on Linux and park
six prefixes. In ModelOS get one resumed token from every request, finish every
suffix, and compare the concatenated request exactly against the independent HF
FP32 reference. Fresh slot 6 recomputes each prompt through output split+1 as a
component ablation for the next-token work. Its identical-DPS numerical result
is checked. It is not a Linux/SOTA main baseline or a separate scientific claim.
One malformed-cursor control keeps a valid checksum but inconsistent position;
receiver must reject before new GPU commands. Images/weights/cubins fixed across
all cells; flags select split and corruption. First real split8 guest is preflight
and remains in N=3 if valid. At most three real preflight attempts; preserve all.

Metrics: actual continuation IDs and requests, per-command wall/GPU nanoseconds,
handoff total pause and kexec-to-first-valid-resumed-token, free/retained RAM,
all costs and exact timing boundaries. Host markers have 100ms resolution; no
streaming external TCP TTFT/ITL, SLO, energy or OS throughput lead is claimed.
A bounded quiescent token boundary is used, not arbitrary crash/mid-tile recovery.
No source computation or hidden userspace survives after kernel-only entry.

Run python3 serve/gpu-kexec/continuation/run.py --split 8 --output NEW_PATH;
repeat split32 and repetitions, plus --corrupt-cursor once. Each controller wraps
itself in flock /workspaces/gpu.lock. 16GiB/4CPU, builds -j4; release between runs,
stop on vendor0xffff. Raw artifacts /workspaces/kexec/continuation and owned
experiment path. Kernel changes small separate public-fork commits. Do not edit
other lanes/protected design docs. Self-review only because user forbids agents.
