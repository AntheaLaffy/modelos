# L1 generated replay inputs

Inventory snapshot: `2198e7fbc662`. **2 files, 2,153,583 bytes**.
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

| Artifact | Bytes | SHA256 | Content commit | Purpose |
| --- | ---: | --- | --- | --- |
| [normalized-candidate.json](normalized-candidate.json) | 2,147,282 | `dbb849caaabafd6a0547b876e862b61757f32d381d998fb33386bcc3bf45b778` | `7d68c6e` | Incomplete generated ioctl audit candidate; replay_ready=false, not the accepted workload plan |
| [workload-image.json](workload-image.json) | 6,301 | `76e6ca31305e75ba05803177a932cd8d708cdee6982b9c56fd0f2efa64e667e2` | `7d68c6e` | Accepted workload-specific payload/relocation input; trace and cubin hashes inside |
