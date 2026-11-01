# Historical kernel boot and build logs

Inventory snapshot: `2198e7fbc662`. **8 files, 97,895 bytes**.
Sizes and SHA256 values describe committed Git blobs, not resident memory or
PVC files. The content commit identifies the last change to each blob; it is
not necessarily the experiment's source revision. See [the owner report](../README.md)
for source pins, exact commands, environment, acceptance boundaries and cleanup.
Original artifact bytes and producer paths are unchanged. Full build logs and
unbounded dumps are owner-reviewed externalization candidates, not new Git inputs.


| Artifact | Bytes | SHA256 | Content commit | Purpose |
| --- | ---: | --- | --- | --- |
| [baseline-kvm.log](baseline-kvm.log) | 24,161 | `a6c81984b22472c1b1302e809fc2eb28830c3a1fae5ea6c8c383e92bf4cbbcc6` | `34a2c2a` | Guest serial boot and lifecycle output |
| [modelos-gpu-kvm.log](modelos-gpu-kvm.log) | 14,686 | `8afd297aa18fe1198285d6edc0a3e8e9d7b86b5702f56c96e5aa4356f690c711` | `bea5264` | Guest serial boot and lifecycle output |
| [modelos-kvm.log](modelos-kvm.log) | 14,675 | `48ae98aa96577911443252cdf02f5c6d826744d3a566a73e82b2237ca22de82d` | `a6c417d` | Guest serial boot and lifecycle output |
| [modelos-rust-kvm.log](modelos-rust-kvm.log) | 14,901 | `f4574b54fef2fffd4fc914fcb30acb4d3c223204156175207d127b4233d88dc3` | `aa79ec2` | Guest serial boot and lifecycle output |
| [nvidia-build.log](nvidia-build.log) | 1,538 | `7dfad9ec7852a4260ff1ab1b60bb2c555b74e1bc0e6728d0f13ed24601e7653f` | `bea5264` | Compiler/build output; full-log externalization candidate |
| [nvidia-dependencies.log](nvidia-dependencies.log) | 1,895 | `81453a7ce5fd53b2e348e364bb22bf1201e632247ca3fe1e3d94fbdf65195a91` | `bea5264` | Retained command, diagnostic or lifecycle log |
| [tiny-kvm.log](tiny-kvm.log) | 14,964 | `7f3945d47e6de300f75dfc5bf003bd92d5167ab6b90f22048877980e12f462b3` | `eb84f9b` | Guest serial boot and lifecycle output |
| [tiny-one-cpu-kvm.log](tiny-one-cpu-kvm.log) | 11,075 | `b096ff3f7ce6788683b68498e06439b70d41a0f0343be1ee29ad553b101ef2c7` | `eb84f9b` | Guest serial boot and lifecycle output |
