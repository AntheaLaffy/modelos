# L2 diagnostic and hybrid replay evidence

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
independently, as described below; their initial independent verdicts are historical. Later accepted composition is described below.

The [direct-doorbell/explicit-FECS results](../../../docs/gpu-serve/l2.md#continuation-direct-doorbell-and-explicit-fecs-ownership)
are independent variants. Direct BAR0 mapping removes the C661 CPU allocation
and follows the current channel token; the changed BAR base/handle is observed
rather than replayed as a constant. The FECS variant retains real backing/map
and context teardown while bypassing the log-preparation bundle. Both pass
cubin, explicit watchdog 2D and root free; neither removes RM bootstrap or
the 64 GSP allocations. Later [composition and firmware profiles](../../../docs/gpu-serve/l2.md#earlier-checked-composition-bounded-transport-and-remaining-rm)
now pass the fixed cubin/2D/root-free lifecycle. The GA10x profile retains
101 ResourceServer creations / 21 classes and 62 function-103 allocations;
2,960,469 bytes of named RM text remain (10.82% reduction). Firmware selection
saves 16,674,816 compressed image bytes, separately from RM text. The
[actual dispatch census](../../../docs/gpu-serve/l2.md#actual-cpu-dispatch-census-dispatch-census)
observes 18 CPU handler invocations / 11 pairs; metadata lookups are a distinct
count. RM-free bootstrap and reusable control-plane ownership remain open.

The [complete control-message comparison](../../../docs/gpu-serve/l2.md#continuation-classifying-the-complete-control-stream)
now reconstructs function71 continuations by direction, consecutive sequence
and declared length. Each direction compares 257,205 bytes including the
control envelopes; changed-byte totals remain 1,496 requests/1,413 replies.
The earlier 240,693-byte first-envelope result is historical, not a full-message
classification. Missing, out-of-sequence and oversized continuations reject.

Inventory snapshot: `c960d7b5c8f0`. **37 files, 1,717,785 bytes**.
Sizes are logical Git blob bytes. SHA256 and content commits identify immutable
records, not necessarily the experimental source pin. The owner report retains
commands, source/config pins, literal verdicts and cleanup. Raw build products,
models and trace archives remain outside Git; full logs and dense measurements
are owner-reviewed externalization candidates. No artifact bytes were changed.

The [metadata-only handler profile](../../../docs/gpu-serve/l2.md#actual-cpu-dispatch-census-dispatch-census)
removes 47 CPU export wrappers while retaining their metadata. Fixed lifecycle
checks pass; named RM text is 2,959,999 bytes (10.83% below native0). FIFO
API observer replies initially covered 17 of 21 wire replies. The later
wire-boundary observer qualifies all 21 paired transactions and 42 messages
without overflow. The old diagnostic cause remains unknown; no FIFO RPC
is removed solely on these observations.

| Artifact | Bytes | SHA256 | Content commit | Purpose |
| --- | ---: | --- | --- | --- |
| [bloat-census-split.txt](https://github.com/yunwei37/modelos/blob/97a107ec7de2605f3635659d58825b5fa84e73b7/serve/gpu-l2/results/bloat-census-split.txt) | 430 | `3698483896ac274f0aa3909b528fb6ab9eaf478d9579ee2d5149298f7c1c4050` | `97a107e` | Pinned input, configuration, observation or exact-run receipt; use the owner verdict |
| [bloat-native0-nonames.txt](https://github.com/yunwei37/modelos/blob/230c4bccd2106036d0e6c05b5e7ba5afc1d35002/serve/gpu-l2/results/bloat-native0-nonames.txt) | 759 | `39a96d55416394dd29f58489c931e4c44cb1ed3cba232e62bf1a1e0846b66fc0` | `230c4bc` | Pinned input, configuration, observation or exact-run receipt; use the owner verdict |
| [bootstrap-objects.json](https://github.com/yunwei37/modelos/blob/36328b4c64461c31441a2ee6eba07908e8e34ea3/serve/gpu-l2/results/bootstrap-objects.json) | 58,983 | `b994e08b519f42c603ee847764c71ed5fec899a7e200c62af40748ff5ea71ae4` | `36328b4` | Pinned input, configuration, observation or exact-run receipt; use the owner verdict |
| [catalog-bloat.txt](https://github.com/yunwei37/modelos/blob/85abe7844b18454e6e59a2f70e302565378bfb45/serve/gpu-l2/results/catalog-bloat.txt) | 223,992 | `d754205dd51b1db37e228ed9a499a6ca55aad5fac86116b59402549d5f18fbf2` | `85abe78` | Pinned input, configuration, observation or exact-run receipt; use the owner verdict |
| [catalog-specialization.json](https://github.com/yunwei37/modelos/blob/85abe7844b18454e6e59a2f70e302565378bfb45/serve/gpu-l2/results/catalog-specialization.json) | 16,881 | `241fa09187f3aa54d1e6692fe590bd7a26aef76f272ed513426f3570c04aaa70` | `85abe78` | Pinned input, configuration, observation or exact-run receipt; use the owner verdict |
| [compute-mmio-bloat.txt](https://github.com/yunwei37/modelos/blob/85abe7844b18454e6e59a2f70e302565378bfb45/serve/gpu-l2/results/compute-mmio-bloat.txt) | 497 | `e9ae0bf9df16514d44955749003bec56b6dab7c6e8c73735528031ecbb229609` | `85abe78` | Pinned input, configuration, observation or exact-run receipt; use the owner verdict |
| [context-and-catalog.json](https://github.com/yunwei37/modelos/blob/85abe7844b18454e6e59a2f70e302565378bfb45/serve/gpu-l2/results/context-and-catalog.json) | 140,349 | `6ef1483ca501d444106a07f5938a05c654e3f7656cd647f596f2ab186a0d9652` | `85abe78` | Pinned input, configuration, observation or exact-run receipt; use the owner verdict |
| [context-removal.json](https://github.com/yunwei37/modelos/blob/b1d92051d2d90f02f2ef8e2e447cfee8708a74fc/serve/gpu-l2/results/context-removal.json) | 50,552 | `4eb2c5cf4a53ac704a061cc6a07934d741bc845f01a33a77a9fd639a6c0f102d` | `b1d9205` | Pinned input, configuration, observation or exact-run receipt; use the owner verdict |
| [continuation.json](https://github.com/yunwei37/modelos/blob/97a107ec7de2605f3635659d58825b5fa84e73b7/serve/gpu-l2/results/continuation.json) | 87,566 | `f54e1a2886155338d4f32795aebb450ad064c10a569d867cf5714a8bf6043cfd` | `97a107e` | Pinned input, configuration, observation or exact-run receipt; use the owner verdict |
| [control-classification.json](https://github.com/yunwei37/modelos/blob/8c55f81dc2da78f8b36c8d3436e1813daf31bf7b/serve/gpu-l2/results/control-classification.json) | 157,401 | `04b0b0011e6b5c9cdb8b6467dc1866761011ccf5134f1d5784bf7c8fa1235c9f` | `8c55f81` | Pinned input, configuration, observation or exact-run receipt; use the owner verdict |
| [control-methods.json](https://github.com/yunwei37/modelos/blob/403a63e38fb2fdadb4e89d3a9781b5b6ce2d245e/serve/gpu-l2/results/control-methods.json) | 67,769 | `3f9822f2b086b81b3431bf8fa6def8c9a3171a22518e39f62891a7d1d4988846` | `403a63e` | Pinned input, configuration, observation or exact-run receipt; use the owner verdict |
| [control-phase.json](https://github.com/yunwei37/modelos/blob/67746d1507e71d5d3c3398ccde031ad2b2c57139/serve/gpu-l2/results/control-phase.json) | 46,968 | `1c340c9eaf417d1fbac544569278eea4038d1f044a4aed1bc4a888c39dcc2646` | `67746d1` | Pinned input, configuration, observation or exact-run receipt; use the owner verdict |
| [direct-bar0-bloat.txt](https://github.com/yunwei37/modelos/blob/489648660f3eb07c1b1cf19700b0c7695cd04b51/serve/gpu-l2/results/direct-bar0-bloat.txt) | 302 | `b17c559345bc0a50e073639da12737fa75c2af52a78bd524f27cabb32766b0dc` | `4896486` | Pinned input, configuration, observation or exact-run receipt; use the owner verdict |
| [dispatch-census.json](https://github.com/yunwei37/modelos/blob/4a4edda1b23eb19e5e6ff0ae368809c40f865471/serve/gpu-l2/results/dispatch-census.json) | 28,142 | `f7610aeeeb574b439fa9f401a851860d58dc019bc17b82bd87074f50c6070005` | `4a4edda` | Pinned input, configuration, observation or exact-run receipt; use the owner verdict |
| [doorbell-and-fecs.json](https://github.com/yunwei37/modelos/blob/489648660f3eb07c1b1cf19700b0c7695cd04b51/serve/gpu-l2/results/doorbell-and-fecs.json) | 39,981 | `54b2ca74002ce54c50a13531a658d4be9c61461d1b2a5f749e1aacef7543a621` | `4896486` | Pinned input, configuration, observation or exact-run receipt; use the owner verdict |
| [doorbell-context-classification.json](https://github.com/yunwei37/modelos/blob/489648660f3eb07c1b1cf19700b0c7695cd04b51/serve/gpu-l2/results/doorbell-context-classification.json) | 4,862 | `94c911e7a7f62947f4d6ed8245d693c0509f1c5be2e14ad5ed11f8a60c774804` | `4896486` | Pinned input, configuration, observation or exact-run receipt; use the owner verdict |
| [final-context-classification.json](https://github.com/yunwei37/modelos/blob/157738e1c56a9025cf9135c9d935e020c5437ff7/serve/gpu-l2/results/final-context-classification.json) | 5,287 | `f0d0f5563e4cb9af7d8e38dd0db0a000d5a37f9999b33f6dd67f851524df9295` | `157738e` | Pinned input, configuration, observation or exact-run receipt; use the owner verdict |
| [final-rm-code-inventory.json](https://github.com/yunwei37/modelos/blob/157738e1c56a9025cf9135c9d935e020c5437ff7/serve/gpu-l2/results/final-rm-code-inventory.json) | 4,467 | `bfd7cd6cc47fd8fa8194adb612d6bbbe76c5ba0c725aa0dbb01c1f496803d8f5` | `157738e` | Pinned input, configuration, observation or exact-run receipt; use the owner verdict |
| [firmware-profile.json](https://github.com/yunwei37/modelos/blob/403a63e38fb2fdadb4e89d3a9781b5b6ce2d245e/serve/gpu-l2/results/firmware-profile.json) | 92,880 | `8c62530fd77e8c555be6737cac8697c1d16dd69749930656188c6809889dfd73` | `403a63e` | Pinned input, configuration, observation or exact-run receipt; use the owner verdict |
| [graphics-code-removal.json](https://github.com/yunwei37/modelos/blob/157738e1c56a9025cf9135c9d935e020c5437ff7/serve/gpu-l2/results/graphics-code-removal.json) | 69,752 | `0c64e936d9dd94fc38d25b0fe3a4c1e37d79dbe3eaa444899a5e23268650daf7` | `157738e` | Pinned input, configuration, observation or exact-run receipt; use the owner verdict |
| [memory-ownership.json](https://github.com/yunwei37/modelos/blob/67746d1507e71d5d3c3398ccde031ad2b2c57139/serve/gpu-l2/results/memory-ownership.json) | 60,546 | `25b4d534c89c7f1e85899eb8dbc23e2cf8ba33f3f05396ec7246eb381f617515` | `67746d1` | Pinned input, configuration, observation or exact-run receipt; use the owner verdict |
| [mmio-classification.json](https://github.com/yunwei37/modelos/blob/67746d1507e71d5d3c3398ccde031ad2b2c57139/serve/gpu-l2/results/mmio-classification.json) | 14,736 | `92db731e416d4a169380f428f0a7089c04baa06317bd5d02dd78578794959319` | `67746d1` | Pinned input, configuration, observation or exact-run receipt; use the owner verdict |
| [native-context-classification.json](https://github.com/yunwei37/modelos/blob/36328b4c64461c31441a2ee6eba07908e8e34ea3/serve/gpu-l2/results/native-context-classification.json) | 4,689 | `461fb8f0775e0f53ef1865ce1c6f24f64d334bec2e1409cf0371bc340199c5ea` | `36328b4` | Pinned input, configuration, observation or exact-run receipt; use the owner verdict |
| [no-gr-catalog-bloat.txt](https://github.com/yunwei37/modelos/blob/157738e1c56a9025cf9135c9d935e020c5437ff7/serve/gpu-l2/results/no-gr-catalog-bloat.txt) | 497 | `3f5a60a2c0d006081e8f866657a3614d543c282e1b3047f10026a6d72f4503ef` | `157738e` | Pinned input, configuration, observation or exact-run receipt; use the owner verdict |
| [no-gr-rtti-bloat.txt](https://github.com/yunwei37/modelos/blob/157738e1c56a9025cf9135c9d935e020c5437ff7/serve/gpu-l2/results/no-gr-rtti-bloat.txt) | 6,995 | `1e47b25e0e53d691a7aa0fd5cd71c214e8dc4665408cbfac1a2f992d2c0e3e1e` | `157738e` | Pinned input, configuration, observation or exact-run receipt; use the owner verdict |
| [no-log-map-bloat.txt](https://github.com/yunwei37/modelos/blob/489648660f3eb07c1b1cf19700b0c7695cd04b51/serve/gpu-l2/results/no-log-map-bloat.txt) | 764 | `a5cbcd50512fae330842501041940d7eaba5daefc95fce9ad15e3b2cdc4dfe0d` | `4896486` | Pinned input, configuration, observation or exact-run receipt; use the owner verdict |
| [no-usermode-class-inventory.json](https://github.com/yunwei37/modelos/blob/67746d1507e71d5d3c3398ccde031ad2b2c57139/serve/gpu-l2/results/no-usermode-class-inventory.json) | 4,481 | `889509571a5761a589aad1fc5a5152bef26fb828e9a3ae53d042ebdcbe0bfacd` | `67746d1` | Pinned input, configuration, observation or exact-run receipt; use the owner verdict |
| [no-vgpu-gr-bloat.txt](https://github.com/yunwei37/modelos/blob/157738e1c56a9025cf9135c9d935e020c5437ff7/serve/gpu-l2/results/no-vgpu-gr-bloat.txt) | 954 | `f11d088eede5632e3a8edf35b4e4c5e314caeb6cf2b13b628a6217581c4648b9` | `157738e` | Pinned input, configuration, observation or exact-run receipt; use the owner verdict |
| [register-offsets.txt](https://github.com/yunwei37/modelos/blob/97a107ec7de2605f3635659d58825b5fa84e73b7/serve/gpu-l2/results/register-offsets.txt) | 195,129 | `b441f940ad89dd4f9ad3da394de4ea7cfec8855f0c4df8a964f20ffaebc939c4` | `97a107e` | Pinned input, configuration, observation or exact-run receipt; use the owner verdict |
| [remaining-rm.json](https://github.com/yunwei37/modelos/blob/403a63e38fb2fdadb4e89d3a9781b5b6ce2d245e/serve/gpu-l2/results/remaining-rm.json) | 11,368 | `4be10b2b640324a3c71026d67d24f56a35c209378b852136163c760ba04d75b5` | `403a63e` | Pinned input, configuration, observation or exact-run receipt; use the owner verdict |
| [replay-checkpoint.json](https://github.com/yunwei37/modelos/blob/502f1f2fb6d69eb829e02164c335787572741f3b/serve/gpu-l2/results/replay-checkpoint.json) | 54,830 | `15c93604c3db47a3fbd8b082986706e2c400af8417c2c9758cd6ddaa9fd44be8` | `502f1f2` | Pinned input, configuration, observation or exact-run receipt; use the owner verdict |
| [rm-code-inventory.json](https://github.com/yunwei37/modelos/blob/36328b4c64461c31441a2ee6eba07908e8e34ea3/serve/gpu-l2/results/rm-code-inventory.json) | 3,741 | `a644a3f392f03799030e82cbbf812276aa3569fe9cc06d739515f9192c6c8546` | `36328b4` | Pinned input, configuration, observation or exact-run receipt; use the owner verdict |
| [static-metadata-observation.json](https://github.com/yunwei37/modelos/blob/502f1f2fb6d69eb829e02164c335787572741f3b/serve/gpu-l2/results/static-metadata-observation.json) | 78,714 | `1a88dd94752adbf1b5a1619cf72883333d950a0e74caaa2998cff0fd9c407e8a` | `502f1f2` | Pinned input, configuration, observation or exact-run receipt; use the owner verdict |
| [watchdog-lifecycle.json](https://github.com/yunwei37/modelos/blob/544b171536675d9a3788da01883412dd195db740/serve/gpu-l2/results/watchdog-lifecycle.json) | 124,797 | `dd2e9e4b27ddf8706e7d44d3cf82173003f5dc99aa4d20cd6a82e36ad2fd0bba` | `544b171` | Pinned input, configuration, observation or exact-run receipt; use the owner verdict |
| [control-handlers.json](https://github.com/yunwei37/modelos/blob/8f4212548a68b654a3228bcfe7661315761d5886/serve/gpu-l2/results/control-handlers.json) | 34,557 | `f8f174cd08c8912f845b622a105cf907ea4e51e0dd4b6586087d22011797373f` | `8f42125` | Actual handler-removal or explicitly partial FIFO observer result |
| [fifo-capacity-observation.json](https://github.com/yunwei37/modelos/blob/8f4212548a68b654a3228bcfe7661315761d5886/serve/gpu-l2/results/fifo-capacity-observation.json) | 5,646 | `a48534004b35bc7e4b634dc62d4056da6c08225912084c00bd63b3ef3566023e` | `8f42125` | Actual handler-removal or explicitly partial FIFO observer result |
| [fifo-capacity-wire.json](https://github.com/yunwei37/modelos/blob/92220eb2ebd67645d37841de89ecb25ba039ec0b/serve/gpu-l2/results/fifo-capacity-wire.json) | 17,521 | `d5dedf90d396e86a54af495e8ed15f25e84311be84e89fc7cf36109f9620b165` | `92220eb` | Complete bounded wire qualification; old diagnostic cause unknown, no FIFO removal |
