# Kexec reproduction configuration inventory

Inventory snapshot: `5b971ea7ea3a`. **2 files, 192,439 bytes**.
Bytes and SHA256 describe Git blobs; links are immutable. A content commit
identifies the last blob change, not necessarily the experiment's source pin.
The [owner report](../../../docs/gpu-serve/kexec.md) and run manifests retain
commands, versions, environment, actual verdicts and cleanup. Failed startup,
protocol-only records and partial captures are not accepted benchmark results.
Full generated logs/dumps are owner-reviewed externalization candidates;
curated manifests, required configs and source inputs remain reproducible.
No artifact bytes, generators, guests or source trees were changed here.

| Artifact | Bytes | SHA256 | Content commit | Purpose |
| --- | ---: | --- | --- | --- |
| [gpu-receiver.config](https://github.com/yunwei37/modelos/blob/1f5df47c1b16c89f4f55799efc80861da7d4c821/serve/gpu-kexec/configs/gpu-receiver.config) | 45,447 | `cfdcc8e542372892027ec93684846dcb5c0f2b12e841e54c61f8dc39398df352` | `1f5df47` | Resolved reproduction configuration; retained input, not a compiled binary |
| [stock-producer.config](https://github.com/yunwei37/modelos/blob/41ae219bd093a982ff0bacd4314c131a6e828343/serve/gpu-kexec/configs/stock-producer.config) | 146,992 | `fb4a06e6c1399f513f966a923a4f5596f8649a96f88002f9dec1aeaa8fa5532c` | `41ae219` | Resolved reproduction configuration; retained input, not a compiled binary |
