# Native reuse: one copied operator passes; attention and serving do not

**Status: partial.** There is no composed copied-kernel Qwen serving path, no native 320/320 token qualification, and no native serving tok/s result. The production copy operator below really runs in the kernel-only guest; the production attention fixture fails. These are separate results.

| Experiment | Result | Checked output |
| --- | --- | --- |
| SGLang `_small_copy_kernel`, exact loaded cubin | PASS, three native repetitions | 3 independent 32-element int64 vectors per repetition; all 96 words equal `3*i+7` |
| SGLang 128-token attention `_fwd_kernel`, exact loaded cubin | FAIL: Xid 13, completion timeout `0x65` | No successful native attention output |
| Same attention binary/input under stock CUDA | PASS | 262,144 BF16 words equal exactly 1 |
| Complete native Qwen serving | Not implemented/qualified | 0 verified Qwen tokens; tok/s `unknown` |

## Exact binary identity

Passing copy binary: `e51b6b5828220e7a7bf8bda6211b92d9e985f909a4dab17076127bad71a4c65b`; executable text: `2bbf0beffe6f35a249ebbbe00d141adc56d79bc7c82c7e59e8b05dc016a30ce8`. Source is the verbatim installed SGLang `sglang/kernels/ops/memory/small_copy.py`. Its captured 64-bit specialization is bound directly; no kernel source or instruction is patched. Full ABI and buffers: [native-copy-binding.json](native-copy-binding.json).

Attention binary: `c609cd92cead2f539d3e2e4b380ccbfe6d05b754d89fd5db0d1fde6b2d367000`; text: `4b4ac7dab9c084f35e9fb4096c2cf78c50a185df19ae167a9e870b26b8ba2f04`. The compiler-produced cubin has a different hash. In the stock control `20261102T062124Z-fixture`, the captured SGLang copy kernel reads back the actual GPU instruction allocation: all 52,608 bytes exactly match the extracted attention text (zero differing bytes). See [stock control runtime ABI](results/20261102T062124Z-fixture/runtime-abi.json). This excludes a hidden driver text rewrite as the explanation of the native failure.

Both native fixtures boot the private L1 kernel directly, without an initrd, filesystem, CUDA userspace or libcuda. Boot evidence records `L1_RM_CONTEXT cpl=0 mm=none`, three `L1_PRODUCTION_COPY_PASS` lines for the passing control, worker `mm=none`, and `pid1_mm=none`. The existing recorded RM resource bring-up creates the channel and mappings; the copied instructions are submitted through the native FIFO/QMD path. No stock CUDA process is inside this guest.

The passing copy submission elapsed times are 190,166 / 8,858 / 8,760 ns. They include the fixture's host submission/wait and first-launch effects. They are not Qwen tokens, GPU kernel-only times, or serving throughput. The [passing boot log](native-copy-boot.log) and [result manifest](native-copy-result.json) retain image/config hashes, entry audit, exact launch binding and device checks.

## What was fixed and what remains unresolved

The initial host arena expansion overlapped the recorded error-buffer VA. The private overlay moves host memory to `0x4000000` and uses 4 MiB for attention (2 MiB for the copy control). The independent local allocation is moved to `0x10000000`; the first 2 MiB retain commands/code and the remaining area backs shader-local memory. All modifications are loader/resource changes, with explicit [launch](../../serve/kernels/native-launch.patch), [memory](../../serve/kernels/native-memory.patch) and [VA-plan](../../serve/kernels/native-plan.patch) diffs. The shared L1 source tree is not edited.

The actual attention ELF reports a 24-byte stack frame. Existing L1 code had explicitly zeroed the QMD local-memory sizes. The stock record gives high-size shifted4=100, per-TPC non-throttled size `0x4b0000`, and method `0x2ec` value `0x55`; the overlay uses these observations and a 512 MiB local allocation. It also uses the production QMD resource template instead of the smoke kernel's resource settings. The [NVIDIA QMD declaration](https://raw.githubusercontent.com/NVIDIA/open-gpu-doc/master/classes/compute/clcec0qmd.h) and [compute-method declaration](https://raw.githubusercontent.com/NVIDIA/open-gpu-doc/master/classes/compute/clcec0.h) define these fields.

These changes **do not make attention pass**. The initial native run reported out-of-range local-address exceptions; subsequent recorded resource variants still report Xid 13 and timeout. A stack-backing/production-ABI defect remains a hypothesis, not a proven final root cause. The non-spilling production copy control passes through the same loader. No kernel rewrite, reduced-precision substitution or successful full-model claim is used to conceal this boundary.

An intermediate suspicion about cbuf0 `0x358` was disproved by reading the actual runtime bank: stock also sets it to zero. Treating that uniform descriptor value as an allocated pointer caused a separate stock inspection failure; that attempt is retained as failed. CUDA memcpy rejects driver-owned constant/code allocation pointers, so the final successful inspection reuses the captured SGLang small-copy binary. These diagnostic failures are not native Qwen inference results.

Every native attempt is indexed in [native-attempts.json](native-attempts.json), including before/after device checks. Raw logs and ELF/PTX remain under `/workspaces/kernels/`. The final attention failure is retained in [native-prefill-result.json](native-prefill-result.json) and [native-prefill-boot.log](native-prefill-boot.log). All owned guests exited and released `gpu.lock`; no run ended with vendor `0xffff`.

## Reproduction and acceptance boundary

After source extraction and `prepare.sh`, build and run each private fixture separately:

```sh
bash serve/kernels/build-native.sh
flock /workspaces/gpu.lock python3 serve/kernels/native-guest.py
MODELOS_KERNEL_FIXTURE=copy bash serve/kernels/build-native.sh
flock /workspaces/gpu.lock python3 serve/kernels/native-guest.py
flock /workspaces/gpu.lock python3 serve/kernels/guest.py fixture
```

The stock fixture explicitly reads `native-prefill-binding.json`, so selecting the native copy fixture cannot silently retarget it. Build tools stay in the builder. Every GPU guest requires the shared lock and refuses the stop marker or vendor `0xffff`.

The strict full-model numerical contract also remains unresolved independently of the loader: the unchanged BF16 SGLang engine already fails three of five CPU/FP32 short streams, while four long streams match 512/512 IDs. See [BASELINE.md](BASELINE.md). Changing the reference or changing precision/compiled arithmetic would define a different experiment. No such change is authorized or made here. The six-layer ModelOS-vs-SGLang comparison consequently remains [partial/unknown](BREAKDOWN.md).
