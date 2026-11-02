# Completed-run self-review

- Run status: valid within the declared warm B1/256-token instance boundary.
- Tested hypothesis: supported. Real TMA-helper GPU code and a 170-CTA DPS executor
  survive the kernel switch, serve new correct requests, and avoid the emulated
  compatibility path. This does not test interrupted Request continuation.
- Research value: supporting C2 and selected-engine evidence, not a C1 headline.
- Paper impact: additional bounded C2 evidence and compatibility-cost attribution.
- Next decision: keep the qualified DPS workload; investigate selective retention
  of actual GPU DMA pages and the still-missing lifecycle instead of claiming
  superiority from small same-engine OS timing differences.

All six planned guests terminate. The first actual TMA preflight is included,
no GPU samples are excluded, and both variants have three independent guests in
predeclared interleaved order. Preparatory compilation failed once before any
GPU run; fixing indentation changed no benchmark/oracle. Raw arrays for all 288
request executions are reparsed independently against the two existing HF FP32
reference files: 21,504 comparisons, including 10,752 in the receiver. Both
128-ID source probes pass in all guests. Source/target images, cubins per mode,
initrd, numerical semantics and geometry are consistent across the intended
pairs. Readelf proves the TMA helper relocation exists only in the TMA build.

Linux itself shows the same approximately 27% compatibility-path gain. That
independent control prevents attribution to ModelOS. Copy and barrier backends
change together; their individual contributions are not isolated. Original CLC
DPS is not a matched baseline and no SGLang speedup is established. GPU clocks
were not locked, the OS phases are sequential, and N=3 ranges are descriptive,
not strong statistical uncertainty or a tail-SLO result. The same-TMA OS ratio
is effectively one and is retained as a negative performance result.

Warm request timing ends after CPU output-ID copying and excludes serial logging;
GPU time includes framework/barrier work. Handoff time includes source file-poll
jitter and two full probe requests, excludes earlier initialization/preload and
network reconnect, and delivers a new whole request. It cannot replace the
previous interrupted-request recovery metric or claim the complete design's
5s serving boundary. Polling makes sub-100ms differences unresolved.

The target still has CPL0/mm-none and no init/initramfs/libcuda/NVIDIA driver.
About 15GiB of old RAM, the old GPU mappings and context remain quarantined until
VM exit. Safe page reclamation, new RM resources, repeated kernel upgrades,
external requests, cancellation, IOMMU adoption and reliability are untested.
No lifecycle/production acceptance is inferred. Every GPU invocation used the
shared lock, all six guests exited and vendor stayed 0x10de. There were no host,
cluster or other-lane source changes. Review is not independent: the user
explicitly disallows other agents; no external reviewer is claimed.
