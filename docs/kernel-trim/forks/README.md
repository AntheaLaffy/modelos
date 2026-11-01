# Fork publication and NV-test evidence

Inventory snapshot: `2198e7fbc662`. **8 files, 72,110 bytes**.
Sizes and SHA256 values describe committed Git blobs, not resident memory or
PVC files. The content commit identifies the last change to each blob; it is
not necessarily the experiment's source revision. See [the owner report](../README.md)
for source pins, exact commands, environment, acceptance boundaries and cleanup.
Original artifact bytes and producer paths are unchanged. Full build logs and
unbounded dumps are owner-reviewed externalization candidates, not new Git inputs.


| Artifact | Bytes | SHA256 | Content commit | Purpose |
| --- | ---: | --- | --- | --- |
| [nvtest-build.log](https://github.com/yunwei37/modelos/blob/25528007fcfd6cb0b9f433de5c0c0f49445760e3/docs/kernel-trim/forks/nvtest-build.log) | 5,903 | `2baad790866b459abfd94e6e9e08ac00b8ac867a4c549c117b21aae74138bdca` | `2552800` | Compiler/build output; full-log externalization candidate |
| [nvtest-default-boot.log](https://github.com/yunwei37/modelos/blob/25528007fcfd6cb0b9f433de5c0c0f49445760e3/docs/kernel-trim/forks/nvtest-default-boot.log) | 13,854 | `0201879bb563e80c7cad8b5aaaf09bfbd128b3b2a08b53b9698d7efbeb756cb1` | `2552800` | Guest serial boot and lifecycle output |
| [nvtest-entry.json](https://github.com/yunwei37/modelos/blob/25528007fcfd6cb0b9f433de5c0c0f49445760e3/docs/kernel-trim/forks/nvtest-entry.json) | 389 | `295e69f37f36e80372e977639d0cb90a1630e038f977061094965ac1c5f8d1f4` | `2552800` | Static source/ELF audit record |
| [nvtest-measure.json](https://github.com/yunwei37/modelos/blob/25528007fcfd6cb0b9f433de5c0c0f49445760e3/docs/kernel-trim/forks/nvtest-measure.json) | 766 | `431ccbbf1b5eee9ba8b267717682a4a14442657581a0f5bdf236d0a99a8276e2` | `2552800` | Image sizes/hashes and detailed symbol/source measurements |
| [nvtest-no-gpu-boot.log](https://github.com/yunwei37/modelos/blob/25528007fcfd6cb0b9f433de5c0c0f49445760e3/docs/kernel-trim/forks/nvtest-no-gpu-boot.log) | 14,056 | `db28adf3dded2434a94f152c9f1427e472995c84e5d531267d660562974bc55a` | `2552800` | Guest serial boot and lifecycle output |
| [nvtest-runner-dry-run.json](https://github.com/yunwei37/modelos/blob/25528007fcfd6cb0b9f433de5c0c0f49445760e3/docs/kernel-trim/forks/nvtest-runner-dry-run.json) | 918 | `d3f4ed88d712eaed3c2e5ca356b473ba53edf3fe10dd24c17d295288684d2d8a` | `2552800` | Structured observed run/audit record; inspect fields for scope |
| [publication-boot.log](https://github.com/yunwei37/modelos/blob/dc0955ffb2e4d3646463a196e7b5037fc42075bc/docs/kernel-trim/forks/publication-boot.log) | 13,874 | `31f5a50a58af1e7ebf0220440f851900ed0e39ce7612346a6b249cecb1d730fa` | `dc0955f` | Guest serial boot and lifecycle output |
| [publication-build.log](https://github.com/yunwei37/modelos/blob/dc0955ffb2e4d3646463a196e7b5037fc42075bc/docs/kernel-trim/forks/publication-build.log) | 22,350 | `26e6f141d23eeb2fef284e9dd62a9180875e5863211ace09112fca15059ea89a` | `dc0955f` | Compiler/build output; full-log externalization candidate |
