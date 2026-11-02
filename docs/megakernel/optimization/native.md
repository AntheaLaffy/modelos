# Optimized DPS native gate (operator 49)

The selected engine is static DPS plus layer-major prefill, upstream
`5bb05f54c1339a8d1ccc8968ca2278772f38b120`, FP16, model/checkpoint unchanged.
The stock Torch engine qualifies at 740.884 tok/s. Its native-compatible
four-pointer cubin uses the upstream emulated copy/barrier backend to avoid
the unsupported bank-4 TMA device builtin. This adaptation is also tested on
Linux; its cost is not charged to ModelOS.

All three gates independently check six CPU/FP32 reference cases, four
passes (warmup plus three measured), 24 requests and **1792/1792 tokens**:

| Gate, 4 vCPU / 24 GiB | Median 128/128 B1 output tok/s |
|---|---:|
| Linux with full L1 recording (correctness only) | 546.280 |
| Linux with recorder disabled | **546.170** |
| ModelOS kernel-only, same cubin and model image | **550.292** |

The eligible OS ratio is 550.292/546.170 = **1.007547**, an observed +0.755%.
GPU globaltimer spans nearly the complete request on both OSes. Sequential
boots with unlocked clocks do not establish a causal OS advantage. The
740.884-to-546.170 compatibility-path reduction is 26.3%, also present on
Linux. The engine optimization is 1.4493x on the same stock OS; the OS delta
is a separate matched-binary comparison.

ModelOS runtime emits `L1_RM_CONTEXT cpl=0 mm=none` and
`L1_DPS_PASS cases=6 repeats=4 tokens=1792 requests=24 cpl=0 mm=none no_libcuda=1`.
The native QEMU command has no initrd. Recorded resources initialize the
GPU through the established L1 bring-up; one recorded graph node launches
the whole request, with no user process or libcuda in the native guest.
The final ELF entry audit has no user entry symbols, no CPU syscall/return
instructions and zeroed default user GDT entries. Kernel IRET for IRQ/NMI
return remains; this is a static audit plus runtime markers, not a hardware
transition counter.

Cubin SHA256:
`ad2d7c716c0ba0996066528a4cd6df8fdc47948a69ef5527375d828f0360a321`.
Configuration: 170 physical SMs, 170 resident CTAs, 320 threads/CTA,
81,920 allocated dynamic shared bytes, two 32,768-byte weight stages,
one scheduler stage, static scheduling, CLC off, cluster 1, 126 registers,
zero stack/spills, FP16, context capacity 256, B1. The stock Torch engine
uses TMA and a different binary. B4/B16 is not implemented: the operator's
1.3x stop threshold was reached during B1 kernel optimization.

Evidence: [independently checked pair and every request](native-paired-results.json),
[compiler](native/compiler.json), [one-node graph](native/graph.json),
[final ELF audit](native/entry-audit.json), [artifact hashes](native/artifacts.json).
The raw stock logs/manifests are `../dps-optimized-{native-reference,linux-timing}-*`;
the native log/manifest are `../l1-parallel-dps-optimized-r0*`.
Every guest held `/workspaces/gpu.lock`, released it on teardown, and retained
vendor `0x10de` and VFIO ownership. No new GPU experiment remains running.

## Reproduce in the retained Workspace

Keep the pinned upstream checkout unchanged and use the isolated selected
engine directory below. CUDA 13, the existing stock root, the FP16 model
image, driver build objects, the private Linux source export at
`805e7ba2d809bc1d2993153850cbc5ce9868345b` and its previous frozen unused core
image header are retained under this lane's `/workspaces/megakernel/`.
[Artifact hashes](native/artifacts.json) identify that header and all final
binaries. The driver source is pinned to
`3751c47901dccc668830e38f8970c06788a4e314`. Do not build in another lane's
shared Linux source tree. All compilation is outside the GPU lock.

```sh
cd /workspaces/repository
python3 serve/megakernel/prepare-dps-l1.py --native-copy \
  --engine-dir /workspaces/megakernel/optimization/sources/parallel-prefill-v3 \
  --out /workspaces/megakernel/dps-optimized-native --sched static
python3 serve/megakernel/prepare-record.py \
  --build /workspaces/megakernel/dps-optimized-native

flock /workspaces/gpu.lock env MEGAKERNEL_GUEST_MIB=24576 \
  python3 serve/megakernel/record-l1.py \
  --build /workspaces/megakernel/dps-optimized-native \
  --reference-root /workspaces/megakernel/dps-optimized-native/root \
  --name dps-optimized-native-reference --workload parallel --timeout 180 \
  --record-full \
  --expect 'DPS_REFERENCE_PASS cases=6 repeats=4 tokens=1792 requests=24' \
  --workspace-readonly
# Set raw to the recorder's reported raw_directory.
python3 serve/megakernel/normalize-l1.py "$raw/events.bin" \
  /workspaces/megakernel/dps-optimized-native/parallel.cubin "$raw/boot.log" \
  /workspaces/megakernel/dps-optimized-native/graph.json --qwen \
  --entries qwen_dps_request --phase dps-request-complete
MEGAKERNEL_L1_BUILD=/workspaces/megakernel/dps-optimized-native \
  bash serve/megakernel/build-native.sh

flock /workspaces/gpu.lock env MEGAKERNEL_GUEST_MIB=24576 \
  python3 serve/megakernel/record-l1.py \
  --build /workspaces/megakernel/dps-optimized-native \
  --reference-root /workspaces/megakernel/dps-optimized-native/root \
  --name dps-optimized-linux-timing --workload parallel --timeout 180 \
  --expect 'DPS_REFERENCE_PASS cases=6 repeats=4 tokens=1792 requests=24' \
  --workspace-readonly

flock /workspaces/gpu.lock env \
  MEGAKERNEL_L1_BUILD=/workspaces/megakernel/dps-optimized-native \
  L1_KERNEL_BUILD=/workspaces/megakernel/native L1_GUEST_MIB=24576 \
  L1_GATE=parallel L1_UEFI=1 L1_RUN_TAG=dps-optimized-r0 L1_TIMEOUT=180 \
  python3 serve/megakernel/probe-native.py
python3 serve/megakernel/analyze-native.py --optimized \
  --engine-result /workspaces/megakernel/optimization/results/parallel-prefill-v3/result.json
```

The recorded run is correctness-only; its rate is never used for the OS
comparison. The analyzer parses every output ID against the original goldens,
checks both OS guest shapes, all manifest gates, cubin and final-image hashes,
then takes the three uninstrumented timed medians. The GPU phase/profile
builds and mapped debugging cubins are excluded from both eligible numbers.
