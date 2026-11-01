# Cache-state attribution: measured result

Run status: valid, all 12 planned guests completed. A separate rebuilt-default
cold acceptance also passes and is excluded from performance statistics. Hypothesis: supported for
the frozen 6.18.57/615.78.08 Qwen3-0.6B workload. Research value: supporting
control repair and a mechanism boundary, not an independent OS contribution.

The original cold/warm disparity came from cache initialization: the trimmed
receiver inherited a WC-capable PAT table only after Linux preparation. Linux
normal MTRR/PAT setup makes cold and K1 establish the same WC mapping.

| Receiver | Entry | N | Destination PAT / enabled | Copy median [min,max], ms | Host first token, median s | Target first token, median s |
| --- | --- | ---: | --- | ---: | ---: | ---: |
| Original | cold | 3 | 7 UC-minus / 0 | 50566.671 [50558.088,50567.754] | 84.147 | 80.840 |
| Original | k1 | 3 | 1 WC / 0 | 65.017 [62.692,66.249] | 30.556 | 29.820 |
| MTRR/PAT enabled | cold | 3 | 1 WC / 1 | 64.696 [60.762,64.878] | 32.982 | 29.654 |
| MTRR/PAT enabled | k1 | 3 | 1 WC / 1 | 61.534 [59.287,62.544] | 30.497 | 29.720 |

All twelve source mappings are WB(type 6). Original cold uses PAT MSR
`0007040600070406`, PTE slot 2, and WC encoding 0x10(UC-minus fallback).
Original K1 has pat_enabled=0 but inherits `0407050600070106`, selects slot 1
WC and encoding 0x8. Both fixed paths program that WC-capable table with
pat_enabled=1. The observed MTRR default-type MSR remains 0xc06(WB default).
pat_enabled is the Linux support flag; hardware still interprets PTE cache
bits through its PAT MSR. The intervention is the coupled MTRR/PAT
configuration, not a separately
identified effect of each Kconfig symbol.

Primary intervals surround the unchanged real 1,192,235,008-byte memcpy_toio
loop and its final write barrier. They include cond_resched and measure CPU
copy/submission time, not independently measured DMA-engine or PCIe peak
bandwidth. Every later GPU result checks token 59039 against the frozen CPU
reference; the persistent launch executes 26 prompt steps, acknowledges release
and RM free succeeds. ModelOS then reports CPL 0, PID-1 mm=none and four workers.

## Interpretation and paper decision

The previously observed 85.32/30.43-s startup contrast is not evidence of a
kexec architecture advantage. Correctly configured cold is now 32.982 s versus
K1 at 30.497 s, with intentionally different host boundaries: cold begins at
QEMU spawn, K1 immediately before kexec. The matched target-boot first-token
times are29.654s and 29.720 s. Full QEMU-spawn to token for fixed K1, including
its Linux preparation, is 39.741 s; it is 32.982 s for fixed cold. No whole-startup
superiority is supported. Weights-ready to token is 25.705 s on both fixed paths.
GPU compute/prefill is therefore unchanged and still dominates this prototype.

Use MTRR/PAT-enabled cold and Linux controls in future C2/C1 evaluations.
Keep K1 retained bytes distinct from resumed Requests: this engine reruns the
whole prompt and preserves no KV/cursor. It does not establish the design’s
planned-handoff resumed-token target. The next consequential C2 comparison
needs retained request KV/cursor versus this repaired reload control, using
the same qualified faster backend. Tuned Linux already initializes PAT; this
repair cannot substantiate a ModelOS advantage over tuned Linux or an SLO
goodput claim. No user-space/process-VM feature was required for the fix.

## Cost, provenance and reproducibility

Host CPU: Intel(R) Core(TM) Ultra 9 285K; RTX 5090 passthrough, QEMU `QEMU emulator version 10.0.13 (Debian 1:10.0.13+ds-0+deb13u1)`.
Four vCPUs/16 GiB per guest, KVM, one shared GPU, no host tuning or frequency
locking. Three alternating blocks per cell; report all samples and min/max,
not population confidence or P99 estimates. Cold and warm prior hardware state
still differ. Optional VFIO BAR DMA-map warnings remain in excerpts; checked
execution passes, but this does not qualify a future copy-engine path.

Fixed versus original image: bzImage 95,458,304 -> 95,470,592 bytes(+12,288).
ELF text +11,104, data +31,924, BSS -32,768 bytes. Section-layout totals can move
padding between data/BSS; no memory-savings claim follows. The resolved config
delta is MTRR=y, X86_PAT=y, ARCH_USES_PG_ARCH_2=y, sanitizer disabled.
PROC_FS, DEBUG_FS, user executable/initramfs support remain disabled. An ELF
scan finds zero __x64_sys_, __ia32_sys_, entry_SYSCALL_64 or do_execve symbols.

See [plan and deviations](plan.md), [every sample](results/samples.csv),
[artifact/source hashes](results/artifacts.json), [config delta](results/config-diff.txt)
and [bounded raw results](results/runs/). Full immutable console logs remain
under /workspaces/kexec/pat-transfer/matrix/. Preflights are retained separately
under [preflight](results/preflight/) and are not repetitions. The first fixed
preflight rejected its payload (0x25); its exact bad bytes were not captured.
Physical KASLR with fixed loader input was an uncontrolled fixture risk, not
a proven cause of that failure. All final comparisons use nokaslr on both
producer and successor, with complete payload validation unchanged. All12
then pass. Temporary manifest printf debugging is absent from final images.

Both frozen images use source tree 9e372985ca0cc0d7eb8f66a69aaadfc9f89ec27f,
reproduced from Linux 1761a80d plus public diagnostic commit 22ca1337e. The
NVIDIA target is 3751c479; producer instrumentation is 84953c21 on upstream
615.78.08. Replay/compiler inputs are pinned to ModelOS 1f5df47; offline
recompilation produces the byte-identical bcab0f48… cubin. Generated-header
declaration order was not retained for bit rebuilding; the recipe now fixes
PYTHONHASHSEED=0. No bit-reproducible-kernel claim is made.

After provisioning the existing producer/artifact prerequisites in the owner
report, reproduce the integrated comparison without touching another lane:

```sh
bash serve/gpu-kexec/pat-transfer.sh build
bash serve/gpu-kexec/pat-transfer.sh run
python3 serve/gpu-kexec/analyze-pat.py /workspaces/kexec/pat-transfer/matrix
```

Each guest independently holds flock /workspaces/gpu.lock through cleanup
and vendor inspection, releasing it before the next. All12 QEMU processes
exit 0, final release/RM free succeeds, every post-exit GPU vendor is 0x10de
and all four PCI functions remain vfio-pci. No host recovery was attempted.
