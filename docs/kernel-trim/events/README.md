# Event-input and Netlink source-cut evidence

The [owner report](../events.md) records two cuts, retained internal Netlink,
thermal and TCP consumers, six-profile builds, cold/warm VM checks and real
CPU Qwen service acceptance after each cut. Linux `4c53bcc1` and NVIDIA
`194190ef` are the tested rebuild pins; fifteen core patches (sixteen with
KHO) apply to v6.18.57. Source-only exports and full-fork images are distinct.

C/Rust bzImages remain 623,616 bytes; CPU TCP is 984,064 bytes and checks
320/320 tokens, concurrency/cancellation and 115/115 balanced releases.
KHO costs 4 KiB compressed in both CPU and RM at this checkpoint. No GPU
hardware test or performance improvement follows from these CPU results.
Keep the input/control stages and public-pin reproduction separate. Raw
build outputs/ELFs stay outside Git; owners decide externalization of full
logs or dense measurements without losing hashes and bounded results.

Inventory snapshot: `79a9c09d7c22`. **21 files, 117,751 bytes**.
Logical sizes and SHA256 identify immutable Git blobs. The content commit is
the last change to that blob, not necessarily the tested source revision.

| Artifact | Bytes | SHA256 | Content commit | Purpose |
| --- | ---: | --- | --- | --- |
| [attribute-and-ops-references.json](https://github.com/yunwei37/modelos/blob/4eddd015a7a25bd9bd0115fed9fd4a8a8d9dca3d/docs/kernel-trim/events/attribute-and-ops-references.json) | 2,671 | `2954b7258731a94ae25011d4fc94e07c69e2ecf4a949c474a1a8a418772f94ef` | `4eddd01` | Per-stage source/consumer/size/VM/service or publication record |
| [before-consumers.json](https://github.com/yunwei37/modelos/blob/4eddd015a7a25bd9bd0115fed9fd4a8a8d9dca3d/docs/kernel-trim/events/before-consumers.json) | 1,538 | `a8017d0fd8711b649f4ec27717b0787c1fe3c0fb961b0aab7faca8e13b6cbd28` | `4eddd01` | Per-stage source/consumer/size/VM/service or publication record |
| [control/bloat.txt](https://github.com/yunwei37/modelos/blob/4eddd015a7a25bd9bd0115fed9fd4a8a8d9dca3d/docs/kernel-trim/events/control/bloat.txt) | 7,492 | `27c240a63cc1725735c9f265e416ce0035a75f0ab674bac259961161211c0add` | `4eddd01` | Per-stage source/consumer/size/VM/service or publication record |
| [control/cold-boots.log](https://github.com/yunwei37/modelos/blob/4eddd015a7a25bd9bd0115fed9fd4a8a8d9dca3d/docs/kernel-trim/events/control/cold-boots.log) | 6,139 | `d8f0c894ee0e588bfc87d521b572741a1cc13b8575324313d1b30ed96a4bd835` | `4eddd01` | Per-stage source/consumer/size/VM/service or publication record |
| [control/serve-client.json](https://github.com/yunwei37/modelos/blob/4eddd015a7a25bd9bd0115fed9fd4a8a8d9dca3d/docs/kernel-trim/events/control/serve-client.json) | 11,315 | `d10e2b1aad8e691d57df5d6240ab459313f69caa3500153e2a61503884e3f457` | `4eddd01` | Per-stage source/consumer/size/VM/service or publication record |
| [control/serve-run.json](https://github.com/yunwei37/modelos/blob/4eddd015a7a25bd9bd0115fed9fd4a8a8d9dca3d/docs/kernel-trim/events/control/serve-run.json) | 1,605 | `122259bbc135e74256a38764704eba0c6dc283b09a7694226356a323929b7d7b` | `4eddd01` | Per-stage source/consumer/size/VM/service or publication record |
| [control/validation.json](https://github.com/yunwei37/modelos/blob/4eddd015a7a25bd9bd0115fed9fd4a8a8d9dca3d/docs/kernel-trim/events/control/validation.json) | 3,974 | `19facb969f6e4ca61cb8376929c3d7687692a38c8616503eda50cfb97225a9a0` | `4eddd01` | Per-stage source/consumer/size/VM/service or publication record |
| [control/warm-kho.log](https://github.com/yunwei37/modelos/blob/4eddd015a7a25bd9bd0115fed9fd4a8a8d9dca3d/docs/kernel-trim/events/control/warm-kho.log) | 842 | `2e6baed55b61d8fac61162791c58cda0e663a77ff22b5824621bc0cbdace3255` | `4eddd01` | Per-stage source/consumer/size/VM/service or publication record |
| [input/bloat.txt](https://github.com/yunwei37/modelos/blob/4eddd015a7a25bd9bd0115fed9fd4a8a8d9dca3d/docs/kernel-trim/events/input/bloat.txt) | 3,877 | `48eff84b586dceba5d1dc180bba586d9ff56fc971ffefd5f73a14515db2df0a7` | `4eddd01` | Per-stage source/consumer/size/VM/service or publication record |
| [input/cold-boots.log](https://github.com/yunwei37/modelos/blob/4eddd015a7a25bd9bd0115fed9fd4a8a8d9dca3d/docs/kernel-trim/events/input/cold-boots.log) | 6,134 | `2f03594052aba27d127ed2413df1514eef10a62643f0a584a40a31a0fd65a9d3` | `4eddd01` | Per-stage source/consumer/size/VM/service or publication record |
| [input/serve-client.json](https://github.com/yunwei37/modelos/blob/4eddd015a7a25bd9bd0115fed9fd4a8a8d9dca3d/docs/kernel-trim/events/input/serve-client.json) | 11,310 | `7259383f56bb332b8a4ad7646ec8ba122a1f1588bd5798bbe6b503123f069d24` | `4eddd01` | Per-stage source/consumer/size/VM/service or publication record |
| [input/serve-run.json](https://github.com/yunwei37/modelos/blob/4eddd015a7a25bd9bd0115fed9fd4a8a8d9dca3d/docs/kernel-trim/events/input/serve-run.json) | 1,587 | `dd83e432c2920abbdfdf0d263ef6924faf4592063194676b3992978be326160a` | `4eddd01` | Per-stage source/consumer/size/VM/service or publication record |
| [input/validation.json](https://github.com/yunwei37/modelos/blob/4eddd015a7a25bd9bd0115fed9fd4a8a8d9dca3d/docs/kernel-trim/events/input/validation.json) | 3,974 | `7a74eda2bd73ab4a2edc5dbc4e0beac80db348937fe03b5f3c1aa94d0513e5de` | `4eddd01` | Per-stage source/consumer/size/VM/service or publication record |
| [input/warm-kho.log](https://github.com/yunwei37/modelos/blob/4eddd015a7a25bd9bd0115fed9fd4a8a8d9dca3d/docs/kernel-trim/events/input/warm-kho.log) | 841 | `2f3cf50dbf920212e57248edca0914291332142092c23ee34faba973a18728c4` | `4eddd01` | Per-stage source/consumer/size/VM/service or publication record |
| [normal-controls.json](https://github.com/yunwei37/modelos/blob/4eddd015a7a25bd9bd0115fed9fd4a8a8d9dca3d/docs/kernel-trim/events/normal-controls.json) | 495 | `0323df14f68a9bfec8021bbd191f6901093e7359504bc07f8223e83eed285aae` | `4eddd01` | Per-stage source/consumer/size/VM/service or publication record |
| [public-cpu-boot.log](https://github.com/yunwei37/modelos/blob/4eddd015a7a25bd9bd0115fed9fd4a8a8d9dca3d/docs/kernel-trim/events/public-cpu-boot.log) | 1,258 | `66f702a9d204ec978d8001811bf4546ba8a985a6bafd950333c65ac0d07a80b7` | `4eddd01` | Per-stage source/consumer/size/VM/service or publication record |
| [public-cpu.json](https://github.com/yunwei37/modelos/blob/4eddd015a7a25bd9bd0115fed9fd4a8a8d9dca3d/docs/kernel-trim/events/public-cpu.json) | 1,093 | `8d1da943d92a0fbcbc207da3d65c0793015673eb4fdb02b47d64eb919ac96b92` | `4eddd01` | Per-stage source/consumer/size/VM/service or publication record |
| [publication.json](https://github.com/yunwei37/modelos/blob/4eddd015a7a25bd9bd0115fed9fd4a8a8d9dca3d/docs/kernel-trim/events/publication.json) | 2,504 | `8316cbf5fbe2f09f5ad7f68f12354eee6423100c1c2ebc3a30ebd9ebbc36748e` | `4eddd01` | Per-stage source/consumer/size/VM/service or publication record |
| [remaining-controls.json](https://github.com/yunwei37/modelos/blob/4eddd015a7a25bd9bd0115fed9fd4a8a8d9dca3d/docs/kernel-trim/events/remaining-controls.json) | 745 | `23feaadbcd8197e221ab5a1657eaa69c0793e46b21b8653cc1a0f0a0d1ee1cf5` | `4eddd01` | Per-stage source/consumer/size/VM/service or publication record |
| [series-application.json](https://github.com/yunwei37/modelos/blob/4eddd015a7a25bd9bd0115fed9fd4a8a8d9dca3d/docs/kernel-trim/events/series-application.json) | 4,864 | `996d8159b32b7588998a1bec3db8c0042f2f5da4cfb603a75f97b54b36a18721` | `4eddd01` | Per-stage source/consumer/size/VM/service or publication record |
| [summary.json](https://github.com/yunwei37/modelos/blob/4eddd015a7a25bd9bd0115fed9fd4a8a8d9dca3d/docs/kernel-trim/events/summary.json) | 43,493 | `c658b1a596315a80ee0e6689744488bb486c1d33764f911464867dc7ebbe590d` | `4eddd01` | Per-stage source/consumer/size/VM/service or publication record |
