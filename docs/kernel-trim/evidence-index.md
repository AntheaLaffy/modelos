# Kernel evidence navigation

Inventory snapshot: `2198e7fbc662`. **6 files, 25,631 bytes**.
Sizes and SHA256 values describe committed Git blobs, not resident memory or
PVC files. The content commit identifies the last change to each blob; it is
not necessarily the experiment's source revision. See [the owner report](README.md)
for source pins, exact commands, environment, acceptance boundaries and cleanup.
Original artifact bytes and producer paths are unchanged. Full build logs and
unbounded dumps are owner-reviewed externalization candidates, not new Git inputs.

The larger checkpoint directories have independent inventories:
[trim](trim/evidence-index.md), [boot/build logs](logs/README.md) and
[fork publication/NV-test](forks/README.md). The rows below cover the aggregate
measurement table and the smaller source/config inventory directory.

The [minimal KHO receiver inventory](kho/README.md) covers the earlier real
RAM-only warm handover and its separate control/receiver/test artifacts. The
[new network checkpoint inventory](net/README.md) covers the later TCP/source
cuts, six measured profiles and post-removal warm test. Its [owner report](network.md)
keeps source equivalence and the pending opt-in GPU test explicit.

| Artifact | Bytes | SHA256 | Content commit | Purpose |
| --- | ---: | --- | --- | --- |
| [bloat-baseline-modelos.txt](https://github.com/yunwei37/modelos/blob/f6b5ddbef199c5473376ba5a23ab0f6c17127119/docs/kernel-trim/inventory/bloat-baseline-modelos.txt) | 1,176 | `c95e399495f3a4d98c84d60cf2a8a56e1b5da7fe321ae5b8944ea7a0f49d01b5` | `f6b5ddb` | Full generated symbol-size comparison |
| [gpu-config-diff.txt](https://github.com/yunwei37/modelos/blob/bea5264868ccac178b211b2e34e0e75e76b606b1/docs/kernel-trim/inventory/gpu-config-diff.txt) | 784 | `77fa1f84879e5f86b813a70952da765cadba0f898e0ba59d9ed535e5c51d60f1` | `bea5264` | Measurement/config/source inventory table |
| [modelos-objects.tsv](https://github.com/yunwei37/modelos/blob/f6b5ddbef199c5473376ba5a23ab0f6c17127119/docs/kernel-trim/inventory/modelos-objects.tsv) | 422 | `39b68bd955c9214a06c8a6e05be54dde6d9ca617a3110ed35df67f0c03c16b0d` | `f6b5ddb` | Measurement/config/source inventory table |
| [modelos-sections.txt](https://github.com/yunwei37/modelos/blob/f6b5ddbef199c5473376ba5a23ab0f6c17127119/docs/kernel-trim/inventory/modelos-sections.txt) | 1,690 | `d35ec8a932d4d23f572a852f7d542cd02dee2d1523ddd55b003877a42e2743a0` | `f6b5ddb` | Measurement/config/source inventory table |
| [nvidia-imports.txt](https://github.com/yunwei37/modelos/blob/bea5264868ccac178b211b2e34e0e75e76b606b1/docs/kernel-trim/inventory/nvidia-imports.txt) | 20,267 | `ee60e7fa4e4b4e04478f103de14f91fa44943bfa4adba92c0b48f341fdbe7b5b` | `bea5264` | Measurement/config/source inventory table |
| [measurements.tsv](https://github.com/yunwei37/modelos/blob/3e2e2c4c10458ac6a3b202b3d225fbf6254dd5c6/docs/kernel-trim/measurements.tsv) | 1,292 | `062682987f09fe1d9033b415838c8389b8f420ca8e50a7e00be2b21187074fcd` | `3e2e2c4` | Measurement/config/source inventory table |
