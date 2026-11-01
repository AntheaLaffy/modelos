# Kexec/KHO result inventory

Inventory snapshot: `ee3e2d33ff0b`. **10 files, 219,841 bytes**.
Sizes and SHA256 values describe committed Git blobs, not resident memory or
PVC files. The content commit identifies the last change to each blob; it is
not necessarily the experiment's source revision. See [the owner report](../../../docs/gpu-serve/kexec.md)
for source pins, exact commands, environment, acceptance boundaries and cleanup.
Original artifact bytes and producer paths are unchanged. Full build logs and
unbounded dumps are owner-reviewed externalization candidates, not new Git inputs.

Stock-to-stock and later stock-to-trimmed-receiver 2-MiB RAM continuity passed.
The original full-producer-config link failures are historical. The newer
[receiver result](receiver-20261101/result.json) records the accepted receive-only
path. These records do not establish GPU handoff or a measured GSP adoption error.
Resolved config snapshots are reproduction evidence, not compiled binaries.

| Artifact | Bytes | SHA256 | Content commit | Purpose |
| --- | ---: | --- | --- | --- |
| [modelos-build-result.json](modelos-build-result.json) | 1,010 | `ebf5e5e2ef1a7ef0cf99b432f06d29f94a741def82b292975f1680e93782e29d` | `81fedaa` | Historical config/run/source record; preserve its original boundary |
| [modelos-link-errors.log](modelos-link-errors.log) | 3,606 | `ac7af14c8c4128713c782dc8df399b96ee2845fd42220bf99c511fec5e20007e` | `81fedaa` | Historical config/run/source record; preserve its original boundary |
| [modelos.config](modelos.config) | 44,054 | `71572dc41aae38c13ef4c88997279c7f8346f42f6ac4710f4656b852c4830678` | `81fedaa` | Historical config/run/source record; preserve its original boundary |
| [ram-excerpt.log](ram-excerpt.log) | 322 | `cd18dd5c98addbe542de5b675722676c5cef65dbb29c559a643e5b115b20afcf` | `bae301e` | Historical config/run/source record; preserve its original boundary |
| [ram-result.json](ram-result.json) | 303 | `cadeb4dc8cc09a3e1d63f7ef7f25e3dee2a907a2727761eab428fef61fda78dc` | `bae301e` | Historical config/run/source record; preserve its original boundary |
| [boot-excerpt.log](receiver-20261101/boot-excerpt.log) | 494 | `d9005193c2e795e41c5367fc4f111f60dcf8fe0dde101984e9eb7b830c1a94e0` | `70ca1a1` | New receive-only RAM handover evidence |
| [config-diff.txt](receiver-20261101/config-diff.txt) | 84 | `06e505229f317c931806e34e5dd183af0fb34692da0e74b27fd4920e943fb523` | `70ca1a1` | New receive-only RAM handover evidence |
| [result.json](receiver-20261101/result.json) | 894 | `a2a8c939e25dbae7d37e964ab61c61075a4df6189566868da8e98384a033c0e8` | `70ca1a1` | New receive-only RAM handover evidence |
| [source-audit.json](source-audit.json) | 22,082 | `f52c4d84f51c8ed1cbf4987ecd0eae5a99d5d4b0a42aa07b145d18afedf9b5cb` | `bae301e` | Historical config/run/source record; preserve its original boundary |
| [stock.config](stock.config) | 146,992 | `fb4a06e6c1399f513f966a923a4f5596f8649a96f88002f9dec1aeaa8fa5532c` | `bae301e` | Historical config/run/source record; preserve its original boundary |
