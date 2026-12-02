# Architecture graph tools

`modelos-arch-host dump <q27|q27-prompt|flash> <output-dir> [rows]` exports the
graph of a real hybrid Image (`MODELOS_QWEN35_IMAGE`) or the declared graph in
the Flash parts file (`MODELOS_FLASH_PARTS`), with a JSON description. It runs
on the host, without a GPU.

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

`flash.py` declares Flash's buffers, ports and stage selectors as data in the
same MOSARC01 format. The Image builder writes the records into its directory:
prompt at index 0, the two hidden-normalization E-9 forms (prefix/full) at 1–4,
native prelude at 5, head at 6, then three records per layer (GDN without/with
solo Commit, QSA). After the attention records come one FFN record per layer,
one attention-HC record per layer, then PLE and accepted-prefix Commit. Thus
FFN starts at `7 + 3 * layers`, HC at `7 + 4 * layers`, PLE at
`7 + 5 * layers`, and Commit follows PLE. An inapplicable attention form has
no record bytes. Native
prelude replaces its row-capacity fact; E-9 replaces its capacity, quantized
extent, stream count and unit-count facts. Its topology remains in the Image.

All architecture ports use the existing buffer, weight, state, Live, fact and
constant operand kinds. The launch-frame format in `recipe.rs` has no Flash
entry catalogue or host Join/Expert-group callback protocol; those operations
retain their original vocabulary/ABI lowering. `flash.py` declares their ports
without adding a second graph walker or launch interpreter. The host fixture
helper in `tests/support/flash_image.py` declares the same graphs in memory,
leaving their opaque banks and original files untouched.

The hybrid graph holds every stage variant in one record. `arch::segment` names
the segments and `arch::mask(prompt, mtp, sample)` selects the ones a round
visits; the template key carries that mask. Buffer order is the fixed
`Buffer::ALL` order, and each round's workspace extents arrive as facts.
Publish the 27B record with `dump q27 <dir> 1`, then `publish.py` as above.

`modelos-arch-host dense-recipe <out>` writes the `modelos.recipe` record of the
BF16 matrix family: the WMMA, tensor-op, split-K and GEMV launch frames, the
library's candidate entries and the work-rule selector. `with_records` in
`publish.py` adds it, with the graph record, to every dense Image it publishes.
