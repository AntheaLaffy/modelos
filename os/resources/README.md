# Shared resource values

`resources` defines ObjectId, Range, Location, Tier, SourceExtent and resource
errors, plus the caller-backed Table used for dynamic metadata. Memory and
device mechanisms import these shared values; neither layer owns another
copy of their identities or allocates through this module.

The public interface is `os/resources/mod.rs` and `Table`. Counts and storage
come from the admitted Image or the caller's charged Object, not fixed model
or Request arrays. SourceExtent is shared by the Image decoder and the existing
disk ExtentQueue; it does not perform IO or treat logical offsets as physical.

Compile through `os/Cargo.toml`. Scoped `image_sources`, GPU and disk Cargo tests
exercise consumers with CARGO_TARGET_DIR=/workspaces/core/mtp-build/cargo.
CPU value/metadata checks do not establish physical mapping or DMA completion.
