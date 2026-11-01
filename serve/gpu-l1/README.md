# L1 generated replay inputs

Inventory snapshot: `7e71dd5ebc9a`. **3 files, 2,161,194 bytes**.
Sizes and SHA256 values describe committed Git blobs, not resident memory or
PVC files. The content commit identifies the last change to each blob; it is
not necessarily the experiment's source revision. See [the owner report](../../docs/gpu-serve/l1.md)
for source pins, exact commands, environment, acceptance boundaries and cleanup.
Original artifact bytes and producer paths are unchanged. Full build logs and
unbounded dumps are owner-reviewed externalization candidates, not new Git inputs.

`normalized-candidate.json` retains unresolved opaque calls and explicitly
sets `replay_ready=false`. It is generated audit output for owner review,
not the accepted CUDA replay contract. `workload-image.json` supplies the small
accepted workload-specific payload/relocation input. Raw witnesses, compiled
GPU binaries, models and trace archives stay outside Git. Executable tools
and accepted-profile configs remain alongside these inputs.

The newer [resource trace format](trace-format.md) defines symbolic slots and
operations for the bounded table interpreter. The [fresh layout matrix](../../docs/gpu-serve/l1-replay-matrix.json)
checks 320/320 tokens in each of two configurations; this does not qualify
arbitrary CUDA applications or a mature parallel backend.

| Artifact | Bytes | SHA256 | Content commit | Purpose |
| --- | ---: | --- | --- | --- |
| [normalized-candidate.json](normalized-candidate.json) | 2,147,282 | `dbb849caaabafd6a0547b876e862b61757f32d381d998fb33386bcc3bf45b778` | `7d68c6e` | Incomplete ioctl audit candidate; replay_ready=false |
| [resource-trace.json](resource-trace.json) | 6,955 | `449d6c5f838d42c647f32a56996211840885b1a7ff5b26e8872b8a46136b587c` | `7e71dd5` | Accepted symbolic RM resource-table contract; see trace-format.md |
| [workload-image.json](workload-image.json) | 6,957 | `33518dfc557612f055c830bfcc59bc3365f5509a951234444619a8c714a6bef2` | `7e71dd5` | Extracted workload payload/template input to the resource trace |
