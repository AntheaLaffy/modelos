# L2 diagnostic and hybrid replay evidence

Inventory snapshot: `258324ed9335`. **23 files, 1,074,830 bytes**.
Bytes and SHA256 describe Git blobs; links are immutable. A content commit
identifies the last blob change, not necessarily the experiment's source pin.
The [owner report](../../../docs/gpu-serve/l2.md) and run manifests retain
commands, versions, environment, actual verdicts and cleanup. Failed startup,
protocol-only records and partial captures are not accepted benchmark results.
Full generated logs/dumps are owner-reviewed externalization candidates;
curated manifests, required configs and source inputs remain reproducible.
No artifact bytes, generators, guests or source trees were changed here.

The newer [context/catalog and watchdog report](../../../docs/gpu-serve/l2.md#continuation-static-pruning-and-bootstrap-objects)
records CPU compute/golden-object replacement, fixed-workload catalog pruning
and explicit watchdog 2D execution. The automatic-heartbeat timeout remains a
negative admission, despite its legacy raw `pass=true`; missing counts are null.
These steps retain RM bootstrap, context allocation and transport and do not
qualify full RM-free initialization. Dense histograms and full bloat reports
remain owner-reviewed externalization candidates; per-tag raw images/logs and
source/hash provenance stay in the existing PVC archives described by the owner.

The [combined three-context result](../../../docs/gpu-serve/l2.md#continuation-all-cpu-graphics-shadows-replaced)
retains the GPU objects while removing their CPU construction shadows. The
[named RM-text inventory](../../../docs/gpu-serve/l2.md#what-fraction-of-rm-is-replaced)
counts a union of attributed function ranges; its 6.96% reduction is not a
fraction of the whole driver. Promotion-layout comparison covers 1,896 bytes
of sent packets, not the complete trace. Observed matching addresses remain
dynamic and must be rebuilt from current state.

The [later class-linkage removal](../../../docs/gpu-serve/l2.md#continuation-removing-the-cpu-graphics-code-dependency)
removes the impossible CPU graphics class/constructor after specializing legacy
vGPU bookkeeping and debugger RTTI paths. This fixed catalog loses legacy
vGPU support; it is not a general-driver improvement. Its final named-text
comparison removes 247,274 bytes (7.45%) versus `native0`; this uses a different
baseline from the earlier 6.96% catalog-only comparison above. The public-pin
6-GiB/2-vCPU cold run matches linked section sizes and the register set, not
identical full ELF bytes. Exploratory Git-index tree labels do not establish
the unstaged build source; use the published commits and actual binary hashes.

The [complete stock control-stream classification](../../../docs/gpu-serve/l2.md#continuation-classifying-the-complete-control-stream)
compares 211 sends/replies across 93 opcodes in each loss-checked tape. The
historical 99.38% first-envelope request equality and the complete reassembled
99.42% equality are byte-stability observations, not fractions of RM removed;
runtime handles remain dynamic even when equal. Three unresolved
SDK names stay numeric. The initially queued doorbell/FECS variants now pass
independently, as described below; their combined variant is still pending.

The [direct-doorbell/explicit-FECS results](../../../docs/gpu-serve/l2.md#continuation-direct-doorbell-and-explicit-fecs-ownership)
are independent variants. Direct BAR0 mapping removes the C661 CPU allocation
and follows the current channel token; the changed BAR base/handle is observed
rather than replayed as a constant. The FECS variant retains real backing/map
and context teardown while bypassing the log-preparation bundle. Both pass
cubin, explicit watchdog 2D and root free; neither removes RM bootstrap or
the 64 GSP allocations. Their combination has no verdict at this snapshot.

The [complete control-message comparison](../../../docs/gpu-serve/l2.md#continuation-classifying-the-complete-control-stream)
now reconstructs function71 continuations by direction, consecutive sequence
and declared length. Each direction compares 257,205 bytes including the
control envelopes; changed-byte totals remain 1,496 requests/1,413 replies.
The earlier 240,693-byte first-envelope result is historical, not a full-message
classification. Missing, out-of-sequence and oversized continuations reject.

| Artifact | Bytes | SHA256 | Content commit | Purpose |
| --- | ---: | --- | --- | --- |
| [bloat-census-split.txt](https://github.com/yunwei37/modelos/blob/97a107ec7de2605f3635659d58825b5fa84e73b7/serve/gpu-l2/results/bloat-census-split.txt) | 430 | `3698483896ac274f0aa3909b528fb6ab9eaf478d9579ee2d5149298f7c1c4050` | `97a107e` | Variant-specific source/measurement or literal result; preserve its baseline |
| [bloat-native0-nonames.txt](https://github.com/yunwei37/modelos/blob/230c4bccd2106036d0e6c05b5e7ba5afc1d35002/serve/gpu-l2/results/bloat-native0-nonames.txt) | 759 | `39a96d55416394dd29f58489c931e4c44cb1ed3cba232e62bf1a1e0846b66fc0` | `230c4bc` | Variant-specific source/measurement or literal result; preserve its baseline |
| [bootstrap-objects.json](https://github.com/yunwei37/modelos/blob/36328b4c64461c31441a2ee6eba07908e8e34ea3/serve/gpu-l2/results/bootstrap-objects.json) | 58,983 | `b994e08b519f42c603ee847764c71ed5fec899a7e200c62af40748ff5ea71ae4` | `36328b4` | Variant-specific source/measurement or literal result; preserve its baseline |
| [catalog-bloat.txt](https://github.com/yunwei37/modelos/blob/85abe7844b18454e6e59a2f70e302565378bfb45/serve/gpu-l2/results/catalog-bloat.txt) | 223,992 | `d754205dd51b1db37e228ed9a499a6ca55aad5fac86116b59402549d5f18fbf2` | `85abe78` | Variant-specific source/measurement or literal result; preserve its baseline |
| [catalog-specialization.json](https://github.com/yunwei37/modelos/blob/85abe7844b18454e6e59a2f70e302565378bfb45/serve/gpu-l2/results/catalog-specialization.json) | 16,881 | `241fa09187f3aa54d1e6692fe590bd7a26aef76f272ed513426f3570c04aaa70` | `85abe78` | Variant-specific source/measurement or literal result; preserve its baseline |
| [compute-mmio-bloat.txt](https://github.com/yunwei37/modelos/blob/85abe7844b18454e6e59a2f70e302565378bfb45/serve/gpu-l2/results/compute-mmio-bloat.txt) | 497 | `e9ae0bf9df16514d44955749003bec56b6dab7c6e8c73735528031ecbb229609` | `85abe78` | Variant-specific source/measurement or literal result; preserve its baseline |
| [context-and-catalog.json](https://github.com/yunwei37/modelos/blob/85abe7844b18454e6e59a2f70e302565378bfb45/serve/gpu-l2/results/context-and-catalog.json) | 140,349 | `6ef1483ca501d444106a07f5938a05c654e3f7656cd647f596f2ab186a0d9652` | `85abe78` | Variant-specific source/measurement or literal result; preserve its baseline |
| [context-removal.json](https://github.com/yunwei37/modelos/blob/b1d92051d2d90f02f2ef8e2e447cfee8708a74fc/serve/gpu-l2/results/context-removal.json) | 50,552 | `4eb2c5cf4a53ac704a061cc6a07934d741bc845f01a33a77a9fd639a6c0f102d` | `b1d9205` | Variant-specific source/measurement or literal result; preserve its baseline |
| [continuation.json](https://github.com/yunwei37/modelos/blob/97a107ec7de2605f3635659d58825b5fa84e73b7/serve/gpu-l2/results/continuation.json) | 87,566 | `f54e1a2886155338d4f32795aebb450ad064c10a569d867cf5714a8bf6043cfd` | `97a107e` | Variant-specific source/measurement or literal result; preserve its baseline |
| [control-classification.json](https://github.com/yunwei37/modelos/blob/8c55f81dc2da78f8b36c8d3436e1813daf31bf7b/serve/gpu-l2/results/control-classification.json) | 157,401 | `04b0b0011e6b5c9cdb8b6467dc1866761011ccf5134f1d5784bf7c8fa1235c9f` | `8c55f81` | Stock control opcode/byte classification; distinct from native RM-removal evidence |
| [direct-bar0-bloat.txt](https://github.com/yunwei37/modelos/blob/489648660f3eb07c1b1cf19700b0c7695cd04b51/serve/gpu-l2/results/direct-bar0-bloat.txt) | 302 | `b17c559345bc0a50e073639da12737fa75c2af52a78bd524f27cabb32766b0dc` | `4896486` | Independent doorbell/FECS variant: source, size or actual runtime/cleanup evidence |
| [doorbell-and-fecs.json](https://github.com/yunwei37/modelos/blob/489648660f3eb07c1b1cf19700b0c7695cd04b51/serve/gpu-l2/results/doorbell-and-fecs.json) | 39,981 | `54b2ca74002ce54c50a13531a658d4be9c61461d1b2a5f749e1aacef7543a621` | `4896486` | Independent doorbell/FECS variant: source, size or actual runtime/cleanup evidence |
| [doorbell-context-classification.json](https://github.com/yunwei37/modelos/blob/489648660f3eb07c1b1cf19700b0c7695cd04b51/serve/gpu-l2/results/doorbell-context-classification.json) | 4,862 | `94c911e7a7f62947f4d6ed8245d693c0509f1c5be2e14ad5ed11f8a60c774804` | `4896486` | Independent doorbell/FECS variant: source, size or actual runtime/cleanup evidence |
| [final-context-classification.json](https://github.com/yunwei37/modelos/blob/157738e1c56a9025cf9135c9d935e020c5437ff7/serve/gpu-l2/results/final-context-classification.json) | 5,287 | `f0d0f5563e4cb9af7d8e38dd0db0a000d5a37f9999b33f6dd67f851524df9295` | `157738e` | Variant-specific source/measurement or literal result; preserve its baseline |
| [final-rm-code-inventory.json](https://github.com/yunwei37/modelos/blob/157738e1c56a9025cf9135c9d935e020c5437ff7/serve/gpu-l2/results/final-rm-code-inventory.json) | 4,467 | `bfd7cd6cc47fd8fa8194adb612d6bbbe76c5ba0c725aa0dbb01c1f496803d8f5` | `157738e` | Variant-specific source/measurement or literal result; preserve its baseline |
| [graphics-code-removal.json](https://github.com/yunwei37/modelos/blob/157738e1c56a9025cf9135c9d935e020c5437ff7/serve/gpu-l2/results/graphics-code-removal.json) | 69,752 | `0c64e936d9dd94fc38d25b0fe3a4c1e37d79dbe3eaa444899a5e23268650daf7` | `157738e` | Variant-specific source/measurement or literal result; preserve its baseline |
| [native-context-classification.json](https://github.com/yunwei37/modelos/blob/36328b4c64461c31441a2ee6eba07908e8e34ea3/serve/gpu-l2/results/native-context-classification.json) | 4,689 | `461fb8f0775e0f53ef1865ce1c6f24f64d334bec2e1409cf0371bc340199c5ea` | `36328b4` | Variant-specific source/measurement or literal result; preserve its baseline |
| [no-gr-catalog-bloat.txt](https://github.com/yunwei37/modelos/blob/157738e1c56a9025cf9135c9d935e020c5437ff7/serve/gpu-l2/results/no-gr-catalog-bloat.txt) | 497 | `3f5a60a2c0d006081e8f866657a3614d543c282e1b3047f10026a6d72f4503ef` | `157738e` | Variant-specific source/measurement or literal result; preserve its baseline |
| [no-gr-rtti-bloat.txt](https://github.com/yunwei37/modelos/blob/157738e1c56a9025cf9135c9d935e020c5437ff7/serve/gpu-l2/results/no-gr-rtti-bloat.txt) | 6,995 | `1e47b25e0e53d691a7aa0fd5cd71c214e8dc4665408cbfac1a2f992d2c0e3e1e` | `157738e` | Variant-specific source/measurement or literal result; preserve its baseline |
| [no-log-map-bloat.txt](https://github.com/yunwei37/modelos/blob/489648660f3eb07c1b1cf19700b0c7695cd04b51/serve/gpu-l2/results/no-log-map-bloat.txt) | 764 | `a5cbcd50512fae330842501041940d7eaba5daefc95fce9ad15e3b2cdc4dfe0d` | `4896486` | Independent doorbell/FECS variant: source, size or actual runtime/cleanup evidence |
| [no-vgpu-gr-bloat.txt](https://github.com/yunwei37/modelos/blob/157738e1c56a9025cf9135c9d935e020c5437ff7/serve/gpu-l2/results/no-vgpu-gr-bloat.txt) | 954 | `f11d088eede5632e3a8edf35b4e4c5e314caeb6cf2b13b628a6217581c4648b9` | `157738e` | Variant-specific source/measurement or literal result; preserve its baseline |
| [register-offsets.txt](https://github.com/yunwei37/modelos/blob/97a107ec7de2605f3635659d58825b5fa84e73b7/serve/gpu-l2/results/register-offsets.txt) | 195,129 | `b441f940ad89dd4f9ad3da394de4ea7cfec8855f0c4df8a964f20ffaebc939c4` | `97a107e` | Variant-specific source/measurement or literal result; preserve its baseline |
| [rm-code-inventory.json](https://github.com/yunwei37/modelos/blob/36328b4c64461c31441a2ee6eba07908e8e34ea3/serve/gpu-l2/results/rm-code-inventory.json) | 3,741 | `a644a3f392f03799030e82cbbf812276aa3569fe9cc06d739515f9192c6c8546` | `36328b4` | Variant-specific source/measurement or literal result; preserve its baseline |
