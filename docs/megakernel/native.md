# DPS whole-request native replay

This page retains the original engine's historical 8-GiB OS pair. Operator 49's
optimized 24-GiB matched pair is [reported separately](optimization/native.md):
Linux 546.170, ModelOS 550.292 tok/s; exact 1792/1792 tokens on both.


This is a qualified L1 port of the faster of the fully qualified engines at
the time of integration. Framework qualification is in [README.md](README.md);
the pairing checker and complete timings are in [paired-results.json](paired-results.json).

The selected upstream is
[Qwen DPS](https://github.com/emmanuelalo52/Qwen3-0.6B-megakernel-RTX-5090/tree/5bb05f54c1339a8d1ccc8968ca2278772f38b120).
It executes prefill, all decode steps, head argmax and generated-token feedback
inside **one GPU request launch**. The adapter retains this fusion, FP16 math,
and original task/scheduler implementation. It uses atomic scheduling rather
than CLC, a 256-token context and B1. No B16 implementation is supplied.

## Why a compatibility path is required

The stock SM120 TMA version builds an unresolved constant-bank-4 device-builtin
relocation, `__cuda_syscall_cp_async_bulk_unicast`. Stock libcuda supplies it.
The L1 loader cannot resolve this builtin; that unresolved cubin was not
submitted in the native guest.

[The two-line architecture patch](../../experiments/megakernel/dps-sm120-native-copy.patch)
selects the framework's **existing older-GPU emulated copy/barrier path** and
disables its CLC feature on SM120. The compiler handles the resulting device
code normally; no instruction bytes or PTX are rewritten, no SM100 cubin is
used, and no new GEMM/attention implementation was written for this port.

`prepare-dps-l1.py --native-copy` converts the upstream global entry into an
inline device function and adds the four-pointer typed L1 wrapper. Each
request still runs one 170-CTA, 320-thread grid, with 81,920 allocated dynamic
shared bytes (81,664 required). It uses 118 registers and has no stack/spills.
The whole request completes before the QMD release semaphore is acknowledged.

The compiled entry also has a 52-byte immutable per-entry constant-bank-2
jump table. [The native source patch](../../experiments/megakernel/linux-constant2.patch)
copies it into the existing bounded VRAM code/constant pool and binds it as
a typed bank-2 resource. Addresses are newly allocated; recorded device
addresses are not reused. Bank 0 remains the launch ABI. Other banks are
disabled. A DPS-only consumer verifies every generated token in kernel context.

Only the private source export `/workspaces/megakernel/linux` is patched.
The shared Linux and NVIDIA source checkouts, protected design documents,
and other lanes' sources are untouched. The source export is Linux commit
`805e7ba2d809bc1d2993153850cbc5ce9868345b`; the native NVIDIA source is
`3751c47901dccc668830e38f8970c06788a4e314`.

## Precision and image

The checkpoint remains Qwen3-0.6B revision
`c1899de289a04d12100db370d81485cdf75e47ca`. The conversion to FP16 follows
the upstream DPS loader, including FP16 RoPE. It is **not lossless**:
98,215 tiny weight values change, with maximum absolute error
2.9802322387695312e-8. The original DPS result's phrase "converted exactly"
was inaccurate; the measured tokens remain checked, and the raw result is
retained with this correction. The native image has an explicit reserved-header
FP16 tag and [a manifest/hash](native/fp16-image.json). No BF16 image is
silently reinterpreted as FP16.

## Recorded launch and acceptance

The ordinary stock driver records all six requests (five original 64-output
streams plus 128/128), repeated four times. All **1792/1792** generated IDs
match the CPU/FP32 reference. The QMD is materialized at first execution, so
normalization uses the witnessed `dps-request-complete` phase rather than
the earlier graph-upload phase. [The normalized one-node graph](native/graph.json)
contains its actual grid/block/shared/register geometry and cubin hash.

The kernel-only guest independently passes the same 24 requests and
1792 comparisons:
`L1_DPS_PASS cases=6 repeats=4 tokens=1792 requests=24 cpl=0 mm=none no_libcuda=1`.
The native boot has no initrd, user process, libcuda or stock driver runtime.
The log records `L1_RM_CONTEXT cpl=0 mm=none`. The
[final ELF audit](native/entry-audit.json) finds no user-entry symbols or CPU
syscall-return instructions and zero default user GDT entries. This is a
static audit plus observed kernel-context evidence, not a hardware transition counter.

[Stock recording](dps-request-native-reference-result.json),
[unrecorded Linux timing](dps-request-linux-timing-result.json),
[native acceptance](l1-parallel-dps-request-r0-result.json),
[native log](l1-parallel-dps-request-r0.log) are retained separately.
The existing probe's field name `parallel_pass` is reused for the DPS gate;
unrelated false gate fields are not failed DPS checks. Both stock and native
timing guests use 4 vCPUs and 8 GiB. PCI vendor stayed `0x10de`, VFIO ownership
was preserved, and the lock was released between guests.

## Same engine on both OSes

| Configuration | 128/128 B1 output token/s | Token check |
|---|---:|---|
| Original Linux DPS auto/CLC, original TMA copy | 511.241 | five 64-token streams + timed 128-token outputs |
| Linux, port-compatible cubin, no recorder | 357.607 | 1792/1792 |
| ModelOS, **identical** port-compatible cubin | 360.061 | 1792/1792 |

All rates include prefill and complete generated-ID delivery, exclude cold
boot/loading/tokenization/networking, and use three repeats after warmup.
The cubin SHA256 is
`ceb6c01effa2562cea605c9e64b4b8fbffeddedc2e629d64fda8baef229c02fa`.

The observed native/Linux ratio is **1.00686x**, or +0.686%. GPU globaltimer
spans nearly the entire request on both systems. The clocks were not locked,
and the boots were sequential rather than randomized thermal trials:
**this does not establish a causal OS speedup**. The approximately 30% loss
against original DPS Linux is a compatibility/ABI/configuration cost visible
on Linux too, not an OS cost. No isolated breakdown of copy versus scheduling
versus adapter cost is claimed.

The previous 7.98 tok/s ModelOS prototype, SGLang's established 757 tok/s,
and this port differ in kernels/engine/precision. A roughly 45x change from
7.98 to 360.06 is therefore not a 45x OS benefit. DPS has not beaten SGLang.
The other candidates have no ModelOS pair; their OS contribution is unknown.

## Reproduce in the retained Workspace

The existing L1 stock reference root, CUDA 13, checkpoint, native driver
build prerequisites and pinned source objects must be present. Keep raw
artifacts in this lane's PVC directory. Never launch an unresolved TMA cubin
with the native loader.

```sh
cd /workspaces/repository
python3 serve/megakernel/prepare-fp16.py
python3 serve/megakernel/prepare-dps-l1.py --native-copy
python3 serve/megakernel/prepare-record.py --native-copy

flock /workspaces/gpu.lock python3 serve/megakernel/record-l1.py \
  --build /workspaces/megakernel/dps-l1-native \
  --reference-root /workspaces/megakernel/dps-l1-native/root \
  --name dps-request-native-reference --workload parallel --timeout 900 --record-full \
  --expect 'DPS_REFERENCE_PASS cases=6 repeats=4 tokens=1792 requests=24' \
  --workspace-readonly
# Set raw to the recorder's reported raw_directory.
python3 serve/megakernel/normalize-l1.py "$raw/events.bin" \
  /workspaces/megakernel/dps-l1-native/parallel.cubin "$raw/boot.log" \
  /workspaces/megakernel/dps-l1-native/graph.json --qwen \
  --entries qwen_dps_request --phase dps-request-complete

# A private source export is required; do not modify the shared source tree.
# git -C /workspaces/src/linux-serve archive 805e7ba2d809bc1d2993153850cbc5ce9868345b \
#   | tar -x -C /workspaces/megakernel/linux
bash serve/megakernel/build-native.sh
flock /workspaces/gpu.lock env L1_KERNEL_BUILD=/workspaces/megakernel/native \
  L1_GATE=parallel L1_UEFI=1 L1_RUN_TAG=dps-request-r0 L1_TIMEOUT=900 \
  python3 serve/megakernel/probe-native.py

flock /workspaces/gpu.lock python3 serve/megakernel/record-l1.py \
  --build /workspaces/megakernel/dps-l1-native \
  --reference-root /workspaces/megakernel/dps-l1-native/root \
  --name dps-request-linux-timing --workload parallel --timeout 900 \
  --expect 'DPS_REFERENCE_PASS cases=6 repeats=4 tokens=1792 requests=24' \
  --workspace-readonly
python3 serve/megakernel/analyze-native.py
```

The checker independently parses every retained output array against the
original golden files, checks all manifests and cubin identities, then computes
the paired medians. Raw recorder events, cubins, source export, model image
and build output remain under `/workspaces/megakernel/`; small public evidence
is under this directory. This is warm B1 GPU request replay, not TCP serving,
multi-request batching or arbitrary model support.
