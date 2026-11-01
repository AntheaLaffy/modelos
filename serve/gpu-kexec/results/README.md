# Kexec/KHO result inventory

Inventory snapshot: `2198e7fbc662`. **7 files, 218,369 bytes**.
Sizes and SHA256 values describe committed Git blobs, not resident memory or
PVC files. The content commit identifies the last change to each blob; it is
not necessarily the experiment's source revision. See [the owner report](../../../docs/gpu-serve/kexec.md)
for source pins, exact commands, environment, acceptance boundaries and cleanup.
Original artifact bytes and producer paths are unchanged. Full build logs and
unbounded dumps are owner-reviewed externalization candidates, not new Git inputs.

Stock-to-stock 2-MiB RAM continuity passed; the ModelOS receiver link failed.
These records do not establish GPU handoff or a measured GSP adoption error.
Resolved config snapshots are reproduction evidence, not compiled binaries.

| Artifact | Bytes | SHA256 | Content commit | Purpose |
| --- | ---: | --- | --- | --- |
| [modelos-build-result.json](modelos-build-result.json) | 1,010 | `ebf5e5e2ef1a7ef0cf99b432f06d29f94a741def82b292975f1680e93782e29d` | `81fedaa` | Run manifest, observed checks and artifact/lifecycle metadata |
| [modelos-link-errors.log](modelos-link-errors.log) | 3,606 | `ac7af14c8c4128713c782dc8df399b96ee2845fd42220bf99c511fec5e20007e` | `81fedaa` | Retained command, diagnostic or lifecycle log |
| [modelos.config](modelos.config) | 44,054 | `71572dc41aae38c13ef4c88997279c7f8346f42f6ac4710f4656b852c4830678` | `81fedaa` | Resolved configuration snapshot; preserve for reproduction |
| [ram-excerpt.log](ram-excerpt.log) | 322 | `cd18dd5c98addbe542de5b675722676c5cef65dbb29c559a643e5b115b20afcf` | `bae301e` | Retained command, diagnostic or lifecycle log |
| [ram-result.json](ram-result.json) | 303 | `cadeb4dc8cc09a3e1d63f7ef7f25e3dee2a907a2727761eab428fef61fda78dc` | `bae301e` | Run manifest, observed checks and artifact/lifecycle metadata |
| [source-audit.json](source-audit.json) | 22,082 | `f52c4d84f51c8ed1cbf4987ecd0eae5a99d5d4b0a42aa07b145d18afedf9b5cb` | `bae301e` | Static source/ELF audit record |
| [stock.config](stock.config) | 146,992 | `fb4a06e6c1399f513f966a923a4f5596f8649a96f88002f9dec1aeaa8fa5532c` | `bae301e` | Resolved configuration snapshot; preserve for reproduction |
