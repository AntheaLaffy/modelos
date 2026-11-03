# Artifact availability after the coordinator cleanup

Checked on **2026-11-02 UTC**, `yunwei356/modelos-vfio` / g485. This is an
availability record, not another performance result.

The coordinator reports deleting `/workspaces/build/perf/ncu` and
`/workspaces/build/perf/uv-cache` on 2026-11-02. Both are absent. The former
was the Nsight Compute installation used by historical commands; the latter
was a package/download cache. Existing committed CSV, logs, summaries, hashes
and frozen command/source records remain the evidence for their original runs.
An old command's tool path is no longer runnable without reinstalling the
pinned tool. No recreated tool/cache is represented as the original bytes.

The coordinator also removed GPU-service reference/build trees used when
constructing older performance guest roots. This resume uses the already
prepared performance guest root/initrd and does not regenerate those trees.
`/tmp/modelos-perf/nsys` and the performance lane's frozen
`/tmp/modelos-perf/native-current/bzImage` remain present. The frozen image is
the versioned prototype used by the earlier prefill comparison; a fresh SHA256
check matched `e8b440575e2e5a64568f5fc19493a7b940df19e365a64fc4fc3079876e411113`; it is not
acceptance of the kernels lane's newly copied production-kernel path.

No cited performance raw bytes were deliberately removed by this lane during
the resume. Full source/profile paths are retained in each run manifest.
If a later availability check finds a cited original missing, retain its
committed summary/hash and identify the loss; do not back-fill that run with a
regenerated capture.

The new coordinator instruction forbids deleting cited assets. Therefore the
completed BF16 input, quantized weights, private model disks and cited traces
are retained. Temporary guest servers terminate through the harness cleanup
path and each guest releases `/workspaces/gpu.lock`. Retaining these cited
inputs is intentional; it is not an unfinished cache-pruning step.
