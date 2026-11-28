# Selected DPS engine survives kexec with its original TMA helper

The kernel-only receiver runs the qualified Qwen DPS whole-request engine on its
TMA/mbarrier path after Linux → ModelOS kexec. Source libcuda resolves the real
device-helper relocation at load time. ModelOS reuses the resident GPU code,
weights, mappings and executor without running libcuda or reconstructing RM.
It then issues **new whole requests**. This is live Model Instance data-plane
continuity, not continuation of an interrupted Request or RM lifecycle adoption.

All six independent guests passed: **21,504 generated-token comparisons**, of
which **10,752 execute after kexec**. Each OS phase runs the original five full
64-output streams plus 128/128, four rounds: 24 requests / 1792 tokens. Both
128-output source shutdown probes pass in every guest. All arrays are independently
reparsed against the existing HF FP32 references; the repetitive long case alone
is insufficient for qualification. No GPU sample was excluded.

## Matched results

Rates divide 128 generated tokens by full warm request wall time at B1, 128 input /
128 output, including input/command staging and copying IDs to the CPU. They
exclude serial logging, tokenization, networking, boot and loading. The first of
four repeats is warmup; table entries are medians of three independent guest
medians. Ranges are guest medians, not confidence intervals. GPU globaltimer spans
the framework/body/barriers; wall minus GPU time is not pure OS overhead.

| Same cubin on both OSes | Linux tok/s [range] | ModelOS tok/s [range] | ModelOS/Linux |
|---|---:|---:|---:|
| DPS TMA/mbarrier, atomic resident queue | 447.042 [446.190,447.527] | 447.036 [446.581,447.071] | 0.999986x |
| DPS emulated copy/barriers, atomic resident queue | 351.767 [351.702,352.015] | 352.050 [351.914,352.206] | 1.000804x |

TMA/emulated is **1.269807x on ModelOS** and **1.270847x on Linux**. The roughly
27% gain is a compatibility/copy-and-barrier path gain, **not an OS speedup**.
It does not meet the design's 1.3x best-system target. Clocks were not locked;
OS phases are sequential within each guest. Copy variants are interleaved across
three blocks. These observations do not establish a sub-percent causal OS effect.

The earlier [native DPS port](../../../../../../docs/megakernel/native.md) could not
resolve `__cuda_syscall_cp_async_bulk_unicast` and used emulated copy. Its
357.607/360.061 results and the original upstream auto/CLC 511.241 measurement
are context, not matched rows here. Both present variants retain upstream math,
task graph and whole-request fusion but use **atomic scheduling** in a reused
170-CTA grid. CLC's one-CTA-per-tile launch is a different configuration. This
does not close the remaining gap to original CLC DPS or prior SGLang 757 tok/s.

## Mechanism, ownership and timing

A thin system-acquire/release command loop wraps the qualified DPS request adapter.
All 170 CTAs run the unchanged numerical body; the existing grid barrier publishes
completion. Both builds use 320 threads/CTA, 81,920 dynamic shared bytes, 168
registers, no stack/spills, B1 and 256-token context. The emulated build selects
the upstream older-GPU copy/barrier path with the native port's architecture guard
patch. This changes copy **and barriers**, not only one memcpy instruction.

The TMA ELF contains a genuine unresolved constant-bank-4 helper relocation; the
emulated ELF does not (`build-*/relocations.txt`). Full-stack libcuda resolves it
once in old Linux. Its GPU code/mappings stay live while no old CPU process or
CUDA runtime executes after handoff. This avoids implementing an unqualified
builtin resolver in the native L1 loader.

The source benchmarks 24 requests, parks, and publishes queue GPA/serial in a
checksummed named 1 MiB `modelos-dps` KHO region. After masking GPU MSI/MSI-X it
repeats and verifies the last 128/128 request. A syscore callback repeats it again
after device shutdown. Existing NVIDIA keep-shutdown and generic PCI keep-master
options retain DMA continuity. The receiver rejects a failed probe, unexpected
serial, unparked queue, invalid descriptor or non-reserved queue page before
submitting. Its first command is 27, following acknowledged source serial 26.

`CONFIG_MODELOS_KEXEC_DPS` reuses the previous early KHO scratch/RAM quarantine.
The target has no NVIDIA driver, user init, initramfs or libcuda; logs show CPL 0
and `mm=none`. It has **1 GiB scratch** and quarantines **16,099,483,648 bytes
(about 14.994 GiB)** of the 16 GiB guest. All old DMA/control pages remain pinned
until VM exit. RM allocation/free, cancellation/reuse, interrupt-service import
and bare-metal IOMMU adoption remain unimplemented. Old CPU metadata can remain
as inert bytes; no old CPU pointers are imported or dereferenced.

| Copy path | kexec marker → first completed new request, median [range] s | Quiescence → first completed new request, median [range] s |
|---|---:|---:|
| TMA | 0.703 [0.703,0.704] | 1.507 [1.406,1.808] |
| Emulated | 0.804 [0.804,0.906] | 1.810 [1.308,2.009] |

Host marker polling has **100 ms resolution**. Completion delivers a whole new
64-output request, not streaming TTFT or an interrupted Request's resumed token.
Pause includes descriptor publication, a source file-poll delay up to one second,
both 128-output probes and receiver execution. Initial Linux boot, driver/model
preparation, source benchmarking and image preloading precede quiescence and are
excluded. Image-preload markers are retained separately; a sub-100ms duration is
unresolved, not zero. There is no gateway/reconnect measurement. These numbers
are not full C2 service acceptance or a like-for-like speedup over the previous
3.715s interrupted-request continuation experiment.

## Reproduce and inspect

Exact tested [Linux fork](https://github.com/yunwei37/linux) receiver:
`f8f3a768102d7026a9cea1c0c4983bae60e095b2`. This one small commit adds the optional
consumer and shares the quarantine guard. Source Linux remains
`da5b2dac1d57cd45ca7e0f4f0d51e3f24edc359b`; NVIDIA shutdown instrumentation remains
`84953c21eafc8daa24fa341caa9627a98789aaaf`. Forward port `f5150a74a` and
tree-preserving merge `ed1878f5c70df5f60dcb6ed60a21a5ab93b1db56` publish the tested
ancestry on `modelos/v6.18.57` without replacing newer work. The newer integrated
tree is not a separately measured image.

DPS upstream is `5bb05f54c1339a8d1ccc8968ca2278772f38b120`; the typed wrapper is
pinned at ModelOS `f6c17b61a0afd60097dbff1b121c9bb0e530bbb9`. FP16 image SHA256 is
`191b151da365da620a5e553dcf2ec8ea87bcd9e7af9c02505ec69cfd4cffbef0`; its known
non-lossless conversion is unchanged. `inputs.json` records all input/oracle
identities. Tested source contents are pinned above; build labels may contain
`-dirty` because the source was committed after building. Raw artifacts stay in
`/workspaces/kexec/dps/`; Linux trees, weights and kernel images are not committed.

Prepare the old full-Linux root, instrumented modules, 6.18.57 preparer, CUDA 13
and FP16 image using the preceding resident/megakernel instructions. Use this
lane's private Linux tree at the tested receiver pin. The builder merges the
small fragment over the qualified resident config, builds at -j4, and checks
shared ABI/reference headers against source.

```sh
cd /workspaces/repository
bash serve/gpu-kexec/dps/build.sh
result=/workspaces/kexec/dps-repro-$(date -u +%Y%m%dT%H%M%SZ)
for cell in 'tma tma-1' 'emulated emulated-1' 'emulated emulated-2' 'tma tma-2' 'tma tma-3' 'emulated emulated-3'; do
 read -r mode name <<< "$cell"
 python3 serve/gpu-kexec/dps/run.py "$mode" --output "$result/$name" || break
done
python3 serve/gpu-kexec/dps/analyze.py "$result" > "$result/summary.json"
```

Every GPU invocation automatically execs `flock /workspaces/gpu.lock`, releases
it between guests, limits guests to 16 GiB/4 CPUs/420 seconds, checks vendor after
exit and records the stop marker on `0xffff`. All six exited normally with vendor
`0x10de`; no own guest remains. No host binding/reset or cluster changes occurred.
A preparatory module indentation error was repaired before any GPU execution;
the first real preflight passed and is tma-1, with no oracle/comparison change.
[Plan](plan.md), [self-review](plan-review.md), [review](result-review.md),
[measurements](summary.json), raw logs/configs and SHA256 records are retained.

## Next decision

The selected-engine continuity prerequisite is met for this bounded instance
path, including TMA helper execution. The main costs now are 15 GiB conservative
RAM quarantine and absent RM reclamation. Prefer a measured inventory/selective
retention of actual GPU DMA pages next, keeping this qualified DPS workload.
Engine optimization continues in its owning lane. Best-system C1 still needs a
tuned same-backend external serving comparison; these OS ratios do not support it.

Proposed targeted update for coordinator: retain the fresh-RM WPR2 failure, and add
qualified resident DPS/TMA data-plane continuity separately in Section 8/13.
This does not complete RM lifecycle adoption or C2 service acceptance.
