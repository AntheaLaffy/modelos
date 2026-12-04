# Architecture graph tools

`modelos-arch-host dump <q27|q27-prompt|flash> <output-dir> [rows]` exports the
graph of a real hybrid Image (`MODELOS_QWEN35_IMAGE`) or the declared graph in
the Flash parts file (`MODELOS_FLASH_PARTS`), with a JSON description. It runs
on the host, without a GPU.

```bash
CARGO_BUILD_JOBS=4 cargo run --release --manifest-path tools/arch/Cargo.toml -- records \
  /local-nvme/model-disks/qwen3.8-27b-nvfp4-image-v2/image.bin <output-dir>
```

`modelos-arch-host dense-graph <image.bin> <out>` writes the dense `modelos.arch`
record of an Image from its directory's geometry. `publish.py` replaces the
named record in that Image's directory, preserving the original bank offsets:

```bash
PYTHONPATH=. python3 tools/arch/publish.py IMAGE_DIR IMAGE_DIR modelos.arch=<out>
```

The graph stores stages, operands, ports and supported physical shapes. Each round supplies
its rows, requests and outputs through `Graph::with_facts`.

`flash.py` declares Flash's buffers, ports and stage selectors as data in the
same MOSARC01 format. `encoder.py` passes these declarations to the host
`encode` command through JSON; Rust's graph Writer serializes all architectures,
including their shape appendix. Flash supplies launch and copy counts, and the
shared `StagingLayout::for_launches` computes their hardware capacities.
Flash prefill declares at most 512 rows per Step; scratch, recipe tiles and
preparation storage use that declaration rather than the capture's row arena.
The original prompt metadata and captured window templates retain their sizes.
The host executable is built once per Python process and held open while Cargo slots are
reused. Native record publication prepares this same compiler before taking
Image write leases; Flash refresh reuses it without another build inside those
leases. The unit entry prepares and exports `MODELOS_ARCH_COMPILER` before
starting Cargo tests, so their fixture subprocesses reuse its retained executable
without requesting another build slot. Direct Cargo tests can use the same variable.
The Image builder writes the records into its directory:
prompt at index 0, the two hidden-normalization E-9 forms (prefix/full) at 1–4,
native prelude at 5, head writing the shared target IDs at 6, then two connected
HC/attention/FFN graphs per layer (without/with solo GDN Commit). A QSA layer
uses its first record for both modes; its second record is empty. Layer graph
facts declare combined, injection, Expert input, route IDs, route weights,
then GDN QKV/convolved/gate/beta/Z/value or QSA index-key/snapshot ports.
PLE starts at `7 + 2 * layers`, followed by accepted-prefix Commit. Native
MTP adds FFN, rest, front, forward and forward-with-dense-ID-setup records at
`9 + 2 * layers` through `13 + 2 * layers`. These graphs already share their
workspace ports. Facts 0–3 are units, dense capacity, attention scratch floats
and output slot; fact 4 names the counter buffer in the final graph. Remaining
facts name combined and front buffers for inspection. Runtime
borrows these final graphs without appending stages or rebinding graph ports.
Native
prelude replaces its row-capacity fact; E-9 replaces its capacity, quantized
extent, stream count and unit-count facts. Its topology remains in the Image.

Two Program records, `14 + 2 * layers` (prompt) and `15 + 2 * layers`
(window), declare complete Program recipes. Each recipe record names a bound
fragment, its inclusive layer interval and its segment bit mask. The OS
`compose_program` follows that order and expands repeated bindings. Window
inputs, layers, the PLE insertion, head, acceptance, Commit and native MTP are
ordered here; prompt E-9 setup precedes its repeated batches. Flash supplies
actual frames, banks and ABI bindings. Capture imports the original target
Program and uses the same declared MTP suffix. Missing MTP catalogue entries
reserve their five positions even for Images without a drafter.

All architecture ports use the existing buffer, weight, state, Live, fact and
constant operand kinds. The final catalogue record, `16 + 2 * layers`, carries a MOSRCP01 launch
recipe. Prompt GDN projection order is in the graph; its convolution branches,
2048-row scan tiles, recurrence, normalization and state writes are in this recipe.
Prompt PLE's 128-row tiles, conversion, four BF16 projection launches,
normalizations, gate, broadcast, convolution and history advance are declared
here with their original ABI frames. Flash resolves retained operands and
the declared state-pointer offsets; OS Recipe evaluates these frames for the common recorder.
Native window PLE declares its batch projections and eight ordered row launches
in the same recipe; Rust binds retained weights, row addresses and bank relocations.
Other Flash ABI layouts supply scalar widths and values to shared Recipe
parameter frames, including by-value row tables and their original padding.
Join and Expert grouping keep their existing vocabulary and host callbacks.
`flash.py` declares their ports without a second graph walker or interpreter. The host fixture
helper in `tests/support/flash_image.py` declares the same graphs in memory,
leaving their opaque banks and original files untouched.

The hybrid graph holds every stage variant in one record. `arch::segment` names
the segments and `arch::mask(prompt, mtp, sample)` selects the ones a round
visits; the template key carries that mask. Buffer order is the fixed
contiguous `Buffer` discriminant order. Buffer dimensions are Image data; facts
0–6 hold sample rows, chunks, prompt rows, prompt head rows, attention splits,
semaphore bytes and MTP workspace bytes. `Graph::layout` places the arena for
both model views and composition.
Hybrid Recipe resource inputs are graph operands: weights name Image tensor ordinals,
Live ports name the bound metadata/state tables, and buffers name the shared arena.
Only runtime scalar facts remain named Recipe inputs. Graph header word 7 stores
the stage operand capacity in its low byte (zero denotes 16), and the trailing
shape appendix length in u32 words in the upper bits. Each shape has seven u32s:
class ID, batch slots, candidate count, descriptor bytes, push words, kernel count
and pass count,
followed by `(pass ID, rows, segment mask)` u32 triples. Staging fields use a
zero-byte constant bank; loading adds the actual aligned bank stride per kernel.
Dense, hybrid and Flash producers publish these declarations with their graph;
the runtime retains no per-family shape arrays or layer-count capacity formulas.
Publish hybrid `modelos.arch`, `modelos.recipe`, `modelos.program` and
`modelos.qwen3_5` together through `with_records` in `publish.py`.
Hybrid publication names the existing PyTorch rank-three index-select in its
shared original module extent as `state/promote`. Its Recipe selects the
accepted convolution and recurrence across all GDN layers, plus true hidden,
with three launches, retaining the State layout and original kernel bytes.
Hybrid prefill target and shifted MTP priming passes advertise the maximum
prompt rows already reserved by the scratch layout (2,048 for the 27B). The
GDN chunk length is a kernel recurrence tile, not the Step row budget. Decode
keeps its existing 16-row target and 64-row prime capacity.
The complete Hybrid Step order is `modelos.program`, generated by
`hybrid-program <image.bin> <out>` and expanded by OS `compose_program`.
Its facts 0–3 declare the GDN chunk, convolution tile and decode/prompt attention
tiles. The publisher reads the retained compiled records; indexed gathers and
promotion use the recipe's program tags, grid policy and source-stride field.
Each single-request draft binds attention indices to its Request's mapped input
slice; the target keeps its packed table without a draft index COPY fragment.
The paired publication retains source metadata before running the compiler;
standalone exporters read that same retained source input.

`modelos-arch-host dense-recipe <image.bin> <out>` writes the `modelos.recipe` record of the
BF16 matrix family: the WMMA, tensor-op, split-K and GEMV launch frames, the
library's candidate entries and the work-rule selector. `with_records` in
`publish.py` adds it, with the graph record, to every dense Image it publishes.

Dense recipe publication resolves model-shaped attention compiler resources from
the selected Image directory. Pinned attention entries retain their original ABI
resources, and shape-dependent GEMV/norm resources stay in their launch frames.
Dense recording uses only the published recipe for shared storage.

The canonical builder republishes the current native graph, recipe and Program
records under its existing exclusive build leases before reading the Image.
It derives record bytes and compiles the role/text archives under a separate
writer lease, without exclusive artifact leases during Cargo queue waits.
`records(pairs, env)` yields the generated bytes; publication and final linking
then acquire the artifact leases. The prior boot receipt stays until that phase.
It also regenerates the Flash architecture catalogue in the existing cold-parts
file. Original tensor and program payload bytes retain their offsets; only
metadata changes. Retained capture banks must first be explicitly published with
`python3 -m kernels.capture publish SOURCE_DIR --output OUTPUT_DIR --catalog models/catalog/qwen3.8-27b-nvfp4.toml`
into the version-2 Image directory; evaluation and record export read only that
format. The current directory format is published even when record bytes match. This keeps the
Image's declared preparation shapes paired with the runtime that consumes them,
including on a runner whose model disks predate a graph format change.

`modelos-arch-host records <image.bin> <output-dir>` derives the paired native
records in one host invocation: `arch.bin`, `recipe.bin`, and the hybrid
`program.bin` and the compact hybrid `qwen3_5.bin`. The publisher runs that command before replacing any records, using the canonical
build's `cargo` directory and the same optimization level (2) as the role.
Switching native Images reuses that one host executable rather than compiling
it again in a rotating host-test directory.

In-place publication holds the existing GPU lease only while writing the Image
and manifest, excluding active guests that reference the immutable inode.
Record derivation and equal-record reuse do not hold that lease.

The Flash cold-parts refresh and host fixtures share `directory_footer`: the
original encoder declares graph and fresh State records over unchanged payload
bytes. Refresh replaces the prior State suffix in place and keeps one Image.

The `records` command accepts consecutive Image/output-directory pairs. A build
refreshes every selected native Image in one host invocation, retaining the same
per-Image records and in-place publication.

Flash prompt version 8 stores each role's dispatchable Registry ordinal beside
its module and symbol. Native directory version 2 stores that ordinal in each
program record, skipping callable-only entries. Publication and activation use
the same order, so Flash and Hybrid recording index the retained entries directly.
Republish the Image metadata when changing from the earlier versions.

Hybrid deployment metadata version 4 retains tensor views, layer kinds and MTP
bindings. `hybrid-source.bin` is the retained publication input beside the Image;
it holds the original template and specialization records for subsequent builds.
Publication replaces the private metadata in the sole Image and clears its former
template/specialization tail. The runtime accepts only the deployed schema and
reads launch policy from Recipe/Program. Raw captures and input generation stay.
