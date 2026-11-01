# CPU serving evidence

Inventory snapshot: `2198e7fbc662`. **6 files, 67,897 bytes**.
Sizes and SHA256 values describe committed Git blobs, not resident memory or
PVC files. The content commit identifies the last change to each blob; it is
not necessarily the experiment's source revision. See [the owner report](README.md)
for source pins, exact commands, environment, acceptance boundaries and cleanup.
Original artifact bytes and producer paths are unchanged. Full build logs and
unbounded dumps are owner-reviewed externalization candidates, not new Git inputs.

These are the original serving-lane records. The independent later
[CPU test summary](../test-results/2026-10-31-summary.md) reports functional
success but a retained-user-code static failure in the serving image.

| Artifact | Bytes | SHA256 | Content commit | Purpose |
| --- | ---: | --- | --- | --- |
| [boot.log](boot.log) | 38,255 | `942b424f09e52a6a48497339450c7e166d4449878873e797a2ed352d10077b3e` | `b39876a` | Guest serial boot and lifecycle output |
| [config-diff.txt](config-diff.txt) | 5,353 | `9d129698910fb45d49062d5406aa1ef3bdb0aa681c804f5088c5017e28ae9dd4` | `b39876a` | Measurement/config/source inventory table |
| [host-check.json](host-check.json) | 857 | `f5f0e7893cae5c6be5630d2e5ffb1270ac7b4aaf6b524b2502b38fd9905d58bf` | `b4581a0` | Host-engine numerical/token comparison |
| [reference.json](reference.json) | 10,051 | `5c8d7a5deca23806ac6fd88007797f55a9ee49f7f14752ad2316dae845414c06` | `e792f8a` | Pinned model/token reference and hashes |
| [results.json](results.json) | 12,118 | `fd2da9ad695d072333a581b48f00c41191199cee072fb3d22e989ad1fd0be551` | `b39876a` | Run manifest, observed checks and artifact/lifecycle metadata |
| [tests.log](tests.log) | 1,263 | `d6569499c3fdef3b7f2ee9ec4a91159e26ead3a60fd07b6bad334af674912a3e` | `b39876a` | Retained command, diagnostic or lifecycle log |
