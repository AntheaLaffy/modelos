# Firmware Image partition

`gpt::Header::parse(...).image(entries)` is the one metadata interface from the
original primary GPT to the unique ModelOS Image extent. Declared array length
and stride determine caller-charged storage. Header/array CRC, actual namespace
capacity, all used ranges, duplicate GUIDs and overlaps are checked before any
Image payload read. A refusal never falls back to interpreting MBR as Image.

Depends on the shared incremental Image CRC32 and resource values. The runtime
reader uses `Partition::translate` for bounded metadata and its same immutable
`SourceExtent` with the existing disk Move path. No filesystem or second driver.
Run the `image_partition` and existing `boot_memory` Cargo tests in the sole
canonical target. CPU metadata tests do not qualify NVMe or a real guest boot.
