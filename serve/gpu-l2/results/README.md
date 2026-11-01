# L2 diagnostic and hybrid replay evidence

Inventory snapshot: `bc60a93622b7`. **12 files, 783,568 bytes**.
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

| Artifact | Bytes | SHA256 | Content commit | Purpose |
| --- | ---: | --- | --- | --- |
| [bloat-census-split.txt](https://github.com/yunwei37/modelos/blob/97a107ec7de2605f3635659d58825b5fa84e73b7/serve/gpu-l2/results/bloat-census-split.txt) | 430 | `3698483896ac274f0aa3909b528fb6ab9eaf478d9579ee2d5149298f7c1c4050` | `97a107e` | Retained measurement or verdict; preserve variant and section definitions |
| [bloat-native0-nonames.txt](https://github.com/yunwei37/modelos/blob/230c4bccd2106036d0e6c05b5e7ba5afc1d35002/serve/gpu-l2/results/bloat-native0-nonames.txt) | 759 | `39a96d55416394dd29f58489c931e4c44cb1ed3cba232e62bf1a1e0846b66fc0` | `230c4bc` | Retained measurement or verdict; preserve variant and section definitions |
| [bootstrap-objects.json](https://github.com/yunwei37/modelos/blob/36328b4c64461c31441a2ee6eba07908e8e34ea3/serve/gpu-l2/results/bootstrap-objects.json) | 58,983 | `b994e08b519f42c603ee847764c71ed5fec899a7e200c62af40748ff5ea71ae4` | `36328b4` | Retained measurement or verdict; preserve variant and section definitions |
| [catalog-bloat.txt](https://github.com/yunwei37/modelos/blob/85abe7844b18454e6e59a2f70e302565378bfb45/serve/gpu-l2/results/catalog-bloat.txt) | 223,992 | `d754205dd51b1db37e228ed9a499a6ca55aad5fac86116b59402549d5f18fbf2` | `85abe78` | Retained measurement or verdict; preserve variant and section definitions |
| [catalog-specialization.json](https://github.com/yunwei37/modelos/blob/85abe7844b18454e6e59a2f70e302565378bfb45/serve/gpu-l2/results/catalog-specialization.json) | 16,881 | `241fa09187f3aa54d1e6692fe590bd7a26aef76f272ed513426f3570c04aaa70` | `85abe78` | Retained measurement or verdict; preserve variant and section definitions |
| [compute-mmio-bloat.txt](https://github.com/yunwei37/modelos/blob/85abe7844b18454e6e59a2f70e302565378bfb45/serve/gpu-l2/results/compute-mmio-bloat.txt) | 497 | `e9ae0bf9df16514d44955749003bec56b6dab7c6e8c73735528031ecbb229609` | `85abe78` | Retained measurement or verdict; preserve variant and section definitions |
| [context-and-catalog.json](https://github.com/yunwei37/modelos/blob/85abe7844b18454e6e59a2f70e302565378bfb45/serve/gpu-l2/results/context-and-catalog.json) | 140,349 | `6ef1483ca501d444106a07f5938a05c654e3f7656cd647f596f2ab186a0d9652` | `85abe78` | Retained measurement or verdict; preserve variant and section definitions |
| [context-removal.json](https://github.com/yunwei37/modelos/blob/b1d92051d2d90f02f2ef8e2e447cfee8708a74fc/serve/gpu-l2/results/context-removal.json) | 50,552 | `4eb2c5cf4a53ac704a061cc6a07934d741bc845f01a33a77a9fd639a6c0f102d` | `b1d9205` | Retained measurement or verdict; preserve variant and section definitions |
| [continuation.json](https://github.com/yunwei37/modelos/blob/97a107ec7de2605f3635659d58825b5fa84e73b7/serve/gpu-l2/results/continuation.json) | 87,566 | `f54e1a2886155338d4f32795aebb450ad064c10a569d867cf5714a8bf6043cfd` | `97a107e` | Retained measurement or verdict; preserve variant and section definitions |
| [native-context-classification.json](https://github.com/yunwei37/modelos/blob/36328b4c64461c31441a2ee6eba07908e8e34ea3/serve/gpu-l2/results/native-context-classification.json) | 4,689 | `461fb8f0775e0f53ef1865ce1c6f24f64d334bec2e1409cf0371bc340199c5ea` | `36328b4` | Retained measurement or verdict; preserve variant and section definitions |
| [register-offsets.txt](https://github.com/yunwei37/modelos/blob/97a107ec7de2605f3635659d58825b5fa84e73b7/serve/gpu-l2/results/register-offsets.txt) | 195,129 | `b441f940ad89dd4f9ad3da394de4ea7cfec8855f0c4df8a964f20ffaebc939c4` | `97a107e` | Retained measurement or verdict; preserve variant and section definitions |
| [rm-code-inventory.json](https://github.com/yunwei37/modelos/blob/36328b4c64461c31441a2ee6eba07908e8e34ea3/serve/gpu-l2/results/rm-code-inventory.json) | 3,741 | `a644a3f392f03799030e82cbbf812276aa3569fe9cc06d739515f9192c6c8546` | `36328b4` | Retained measurement or verdict; preserve variant and section definitions |
