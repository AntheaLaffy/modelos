# DPS optimization (operator quote 49)

Optimize the pinned qualified DPS engine in place. Upstream stays at
`5bb05f54c1339a8d1ccc8968ca2278772f38b120`; no source or precision switch
replaces the reference. The operator target is 1.3 times 511.2, or
**664.56 output token/s** at 128 input / 128 output, B1.

Each experiment changes one named parameter relative to its recorded parent.
Every eligible result must independently pass all 320 short-reference tokens,
a warm 128/128 output, and all three timed 128-token outputs. Rates include
prefill and generated-ID delivery. All stock guests use **4 vCPU, 24 GiB,
Linux 6.12.113 and NVIDIA 615.78.08**, and hold the GPU flock for exactly
one experiment. Compilation is outside the GPU lock. No cross-batch
extrapolation is allowed.

The first fresh reference is **511.898 tok/s**, all numerical gates pass.
Configuration: 170 physical SMs, CLC enabled, 320 threads/CTA (8 compute,
1 load, 1 scheduler warp), 81,664 shared bytes, 32,768-byte stages,
2 weight stages, 1 scheduler stage, cluster size 1, FP16.
The three timing repeats, all IDs, extension/source hashes and actual launch
mode/grid are retained in [the result](reference/result.json); the
[guest manifest](reference/manifest.json) retains the actual machine shape,
PCI ownership and script hashes. The 0.14% difference from the previous
511.2 baseline is not an accepted optimization.

Launch/configuration experiments precede kernel work; kernel work precedes
batching unless the cumulative target is met. The full outcome table, winning
patches, phase attribution and a new identical-cubin native OS pair will be
added as their gates finish. The historical port's 8-GiB OS pair remains
separate and is not reused as a new optimized-engine measurement.

Only `serve/megakernel/`, `docs/megakernel/` and this lane's external PVC
directory are changed. Protected design/operator documents and other lanes'
dirty work remain untouched. No subagents are used.
