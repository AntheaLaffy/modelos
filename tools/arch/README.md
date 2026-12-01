# Architecture graph tools

`modelos-arch-host dump <q27|q27-prompt|flash> <output-dir> [rows]` builds the
graph of a real hybrid Image (`MODELOS_QWEN35_IMAGE`) or of the Flash parts file
(`MODELOS_FLASH_PARTS`) with the production writer and stores its bytes and a
JSON description. It runs on the host, without a GPU.

```bash
export CARGO_TARGET_DIR=/local-nvme/lane-targets/<name>
export MODELOS_QWEN35_IMAGE=/local-nvme/model-disks/qwen3.8-27b-nvfp4/image.bin
cargo build --release --manifest-path tools/arch/Cargo.toml
$CARGO_TARGET_DIR/release/modelos-arch-host dump q27 <output-dir> 1
```
