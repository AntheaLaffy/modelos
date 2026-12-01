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

`modelos-arch-host dense-graph <image.bin> <out>` writes the dense `modelos.arch`
record of an Image from its directory's geometry. `publish.py` then publishes a
new Image that carries it (and later records) beside the source Image's banks:

```bash
PYTHONPATH=. python3 tools/arch/publish.py SOURCE_DIR OUTPUT_DIR modelos.arch=<out>
```

The graph stores structure only: stages, operands, ports. Each round supplies
its rows, requests and outputs through `Graph::with_facts`.

The hybrid graph holds every stage variant in one record. `arch::segment` names
the segments and `arch::mask(prompt, mtp, sample)` selects the ones a round
visits; the template key carries that mask. Buffer order is the fixed
`Buffer::ALL` order, and each round's workspace extents arrive as facts.
Publish the 27B record with `dump q27 <dir> 1`, then `publish.py` as above.

`modelos-arch-host dense-recipe <out>` writes the `modelos.recipe` record of the
BF16 matrix family: the WMMA, tensor-op, split-K and GEMV launch frames, the
library's candidate entries and the work-rule selector. `with_records` in
`publish.py` adds it, with the graph record, to every dense Image it publishes.
