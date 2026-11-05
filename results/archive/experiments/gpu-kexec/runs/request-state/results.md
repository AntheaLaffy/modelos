# GPU-generated request state across K1

ModelOS continues a GPU-generated Qwen3-0.6B request after normal context
teardown and kexec. It restores a pointer-free FP32 arena and cursor into a
fresh, zeroed GPU allocation at a different VA. All 12 positive guests return
the next 8 reference tokens exactly; damaged state rejects before inference.
This establishes request-data continuity, not live-context adoption or a
faster-than-Linux serving result.

## Method and retained state

The [plan](plan.md) compares restore with serial prefix replay, using one
unchanged persistent cubin and target image. Each producer computes the
prefix on GPU, checks every emitted token, stops the persistent kernel,
synchronizes, copies actual state to host RAM, and closes the CUDA context.
Model/code, both named regions and the successor kexec image were prepared
**before the old request started**. Immutable preparation is outside the
pause interval; mutable snapshot/publication and normal shutdown are inside.
Both modes incur the same preparation and snapshot work.

The named `modelos-image` region retains 1,192,235,008 bytes of BF16 weights,
94,208 bytes of code and the earlier manifest. The second named region,
`modelos-request`, reserves 64 MiB. Its 4,096-byte header holds version/layout,
arena size/capacity, model/code identity, state/header FNV, request/instance
generations, consumed input history, emitted IDs, position and next token.
Old GPU VA is diagnostic only. The remainder is 58,782,728 bytes of actual
FP32 q_state and KV, including unused capacity 256; file size 58,786,824 bytes.
Valid KV is only 7.22/12.47 MiB at positions 33/57. This implementation copies
the full capacity, not compact active extents. FNV detects accidental
corruption; this is not untrusted-checkpoint authentication.

Linux registers named RAM and finalizes KHO before loading the successor.
After quiescence a guest module validates and publishes the mutable record,
writing magic last. KHO carries physical ranges/data; ModelOS finds them with
`reserve_mem_find_by_name`. Processes, CUDA contexts, RM objects, GPU mappings,
queues/QMD and live GSP state are not imported. NVIDIA shuts down normally.
ModelOS reboots GSP, reconstructs RM resources, validates payloads and zeroes
a new device arena. It then copies retained state or recomputes saved input
history. Source VA0x7f9dd4000000 becomes0x60000000; no saved GPU pointer is used.

Case 0 has 26 prompt tokens. After 8/32 outputs, 33/57 inputs have been consumed;
saved next input is output 7/31. The receiver checks outputs 8..15 or 32..39.
Restore issues 8 GPU steps. Replay issues 33/57 prefix steps plus 8 new steps,
41/65 total. This checks the checkpoint boundary without duplicate/skip.

## Measurements and controls

Each cell has 3 separate guests, in the [recorded order](results/runs.json).
Each holds the shared GPU lock; 16 GiB RAM, 4 vCPU, KVM, MTRR/PAT enabled,
nokaslr, same 5090. All exits retain vendor 0x10de and vfio-pci bindings.
No failed positive run was omitted; the first restore8 preflight is block 1.
The corruption control is an expected rejection, not a positive sample.

Primary pause is host-monotonic QUIESCE_BEGIN to the first correct new token:
GPU stop/sync, D2H/checksum/file, context teardown, publication, kexec,
GSP/RM reconstruction, validation/copies and one new step. Console polling
is 100 ms; these are functional timings, not a tail-latency study.

| Emitted | Action | Pause median [min,max], s | Pre-kexec to token median, s | Successor GPU steps |
| ---: | --- | ---: | ---: | ---: |
| 8 | restore | 6.024 [5.935,6.135] | 5.824 | 8 |
| 8 | serial replay | 39.233 [39.145,39.394] | 39.032 | 41 |
| 32 | restore | 6.234 [6.027,6.246] | 6.033 | 8 |
| 32 | serial replay | 65.969 [65.914,66.175] | 65.769 | 65 |

Restore snapshot medians are 58.5/59.4 ms, including D2H/file/checksum before
context release. Zeroing plus restoring the full arena takes 5.33/4.69 ms.
Target-boot-to-token medians are 5.155/5.215 s. Full pause **misses the 5 s target
in every restore sample**. Network reconnection/gateway delivery is unmeasured
and could increase pause. Earlier corrected cold first-token 32.982 s starts
from QEMU spawn and a new request; it is not a matched recovery baseline.

See [all 12 samples](results/samples.csv), [analysis](results/summary.txt) and
[evidence index](results/README.md). The analyzer independently checks two
native QMP physical-RAM dumps: header/full-state FNV, layout, input history,
cursor and emitted IDs. Dumps occur after all new tokens and release, outside
the pause. SHA256 hashes are in the manifest; large bytes stay on the PVC.
The negative control flips one state byte after publication and observes
`KEXEC_REQUEST_REJECT reason=state-fnv`, with no successor request token or
persistent inference launch.

All positive runs check 8 new tokens (96 total), producer prefix outputs,
kho_boot=1, CPL0/mm=none, PID1 mm=none, persistent-kernel drain/release and RM
free. Config retains MODELOS_KERNEL_ONLY, receiver-only KHO and MTRR/PAT;
MULTIUSER and ELF/script loading stay disabled. The successor has no initramfs
or user init. Only the producer uses full Linux/CUDA.

## Reproduction and provenance

Provision the kernels, firmware, 615.78.08 sources/package, BusyBox, kexec-tools,
offline PTXAS and frozen model described in [the lane report](../../../../../../docs/gpu-serve/kexec.md).
Builds use 4 jobs, private trees only. A checkout at another revision fails
explicitly; inspect the owned tree instead of resetting another lane.
Use a fresh output directory; the wrapper refuses to overwrite samples.

```sh
export KEXEC_REQUEST_DIR=/workspaces/kexec/request-state-new
bash serve/gpu-kexec/request-state.sh build
bash serve/gpu-kexec/request-state.sh run
python3 serve/gpu-kexec/analyze-request.py "$KEXEC_REQUEST_DIR"
```

Exact tested public Linux commit:
[effd7a9450f6b75a9addda1aa70779662c58aff7](https://github.com/yunwei37/linux/commit/effd7a9450f6b75a9addda1aa70779662c58aff7),
tree d46d1c63a0f158fab75c2977a25de6bfd3f27c79. Its three-file change adds the
request ABI, validation and restore/replay. The shared-branch forward-port is
[bdf93d6f4feb0aa7512c4172b57251832ac92fdc](https://github.com/yunwei37/linux/commit/bdf93d6f4feb0aa7512c4172b57251832ac92fdc).
Tree-preserving merge
[7753ce7de17420629a6cb431547a952400939236](https://github.com/yunwei37/linux/commit/7753ce7de17420629a6cb431547a952400939236)
makes the measured revision reachable through the public branch without
changing the integrated tree or rewriting history. The latest parallel/TCP
combination is not runtime-qualified here. NVIDIA remains 3751c479; no driver
change is needed. Compiler/reference inputs remain ModelOS 1f5df47, with the
same 55-register, 1,028-byte-shared cubin as before. Measured target size is
95,466,496 bytes; [manifest](results/artifacts.json) records full pins/hashes.

The complete public-pinned build/module/pack recipe also passes a fresh
restore8 acceptance, excluded from the12 timing samples. Its 8 tokens match,
drain/free succeeds, and full pause is 6.049 s. See the rebuilt-default JSON/log
and artifact record. Kernel build metadata changes image hashes; a
byte-identical kernel rebuild is not claimed.

## Interpretation and next acceptance boundary

State retention removes prefix recomputation in this implementation. The
control uses slow one-CTA serial prefill on the correctness backend. It does
not compare with optimized prefill, Linux checkpointing or mature engines;
pause ratios are not OS performance claims. A matched optimized Linux backend,
gateway delivery, longer/more requests and confidence/tail evidence remain
necessary for C2. C1 throughput/SLO evidence is outside this experiment.

Next integrate the qualified optimized cubin/layout, retain active KV plus
cursor, and compare both systems at the same complete recovery boundary.
This needs a versioned exporter/importer for that layout. Multiple requests,
in-flight cancellation/budget, repeated generations, duplicate suppression
and exactly-once gateway semantics are not implemented. This C prototype is
not the planned Rust-owned request-domain core. K2's WPR2 negative is unchanged.

Self-review: bytes come from GPU execution, new allocation is zeroed and its
VA differs; 8/41/65 acknowledgements distinguish restore from replay. Headers,
history and independent dumps supplement tokens. Weaknesses: single prompt,
3 repetitions, full-arena copy, polling resolution and serial control.
No independent review is claimed; the brief forbids additional agents.
