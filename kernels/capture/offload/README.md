# Original-engine Image tools

These build-time tools describe the original Flash Programs and state, and
prepare source captures for the shared ModelOS Image. They retain original
kernel payloads and typed ABI metadata.

context_capture.py runs the annotated reference engine with explicit context
and slot capacities. context_recorder.py rebuilds the existing host interposer
atomically, using the canonical executable-ownership port from
serve/core/strata-model-memory.c. Ownership follows the running ELF file,
including a renamed or linked engine, while shared-library allocations stay
outside that model classification.

Run python3 serve/core/strata-model-memory-test.py for that host ABI check.
A successful rebuild or ownership check does not establish complete capture
coverage or ModelOS output agreement. Missing source-write coverage still
fails the capture; failed recordings are retained.

source_annotations.py annotates the original Prefill mapped grouping allocation
in the existing annotated source tree. Its ids range is written by the GPU;
slot, src and bounds are CPU inputs. The ranges are separate, including when
they share a page. This closes an omitted source annotation without widening
the recorder's device-output mask to neighboring CPU state. Run
python3 -m unittest tools.offload.test_source_annotations for the host ABI check.

Apply with python3 tools/offload/source_annotations.py <annotated-source>,
then rebuild that existing original engine before capturing again. A successful
host annotation check alone does not establish complete capture coverage.

The same annotation tool publishes each PLE gather's successful CPU output at
the actual gather return, before the original upload. It records only the
current chunk's rows in the selected double buffer, including asynchronous
prefetch; it does not classify the surrounding allocation as device output.

source_layout.py owns the original Q8 observation ABI and generates its C
binding. The source annotation publishes actual logical pages, physical slots,
mode, geometry, pool addresses, index state, host pools and residency-map
operands after successful QSA initialization. The recorder emits metadata
event 61; capture_state retains these as q8_layouts. Page table contents stay
in the indexed checkpoint. No identity map, slot capacity or allocator extent
is inferred from rope/zero-bank size. Missing descriptors remain missing in
older recordings. Run python3 -m unittest tools.offload.test_source_layout.

link_programs.py relocates only source compute submissions with QMDs and their
completion. Independent QMD-free transport submissions remain explicit
external_publications pointing into the retained frames payload. They are
dynamic data moves owned by the existing transport, not static compute
Program instructions. No source command evidence is dropped or replayed as
a second offload path. Run python3 -m unittest tools.offload.test_link_programs.

checkpoint_layout.py binds the observed Q8 descriptors to one exact source
checkpoint and copies only its indexed page-table entries into a source atlas.
Pool lengths use the observed slot/page/head geometry. Concrete mappings are
checked; elastic capacity holes remain explicit. The page map may be nonidentity.
It is the initial source map, not a live residency mirror or a committed
snapshot. Main/draft selection belongs to the original Program operands.
Run python3 -m unittest tools.offload.test_checkpoint_layout.

program_family.controls is the single control-block materializer, also usable
before a new capture's model-data layout is assembled. It reads actual indexed
Program parameter blocks and takes allocation attributes from that same final
checkpoint. The family assembler calls it rather than maintaining another
control writer. Run python3 -m unittest tools.offload.test_program_controls.

checkpoint_state.py binds the original window/draft Program operands to that
same capture's Q8 atlas, forming one running + main + draft checkpoint layout.
GDN stride comes from its original commit kernel, model dimensions from the
source protocol, and PLE uses the pinned nine-row history ABI. Main indexer
pointers must match their own positional pool. The draft has no semantic
indexer state. Selection never relies on allocation order, and cross-capture
layouts fail. The v2 layout also retains each original GPU page_table VA,
checked against the Program, so Memory can plan its actual table readback.
Initial page maps stay initial; this does not publish a Commit
or a restored prefix receipt. Run python3 -m unittest tools.offload.test_checkpoint_state.


initial_sources.py builds initialized model data from one exact source
checkpoint. It unions the source-owned intervals by actual Memory handle and
retains every full GPU alias. The latest original Expert residency observations
identify the separate Expert backings; those do not become duplicate immutable
Tensor banks. Zero pages remain zero spans. Original file-page annotations map
to the admitted source catalogue's logical and physical extents; only raw owned
bytes enter raw.bin. The recorded page indices remain the provenance for every
interval. Missing owned pages, foreign file records, ambiguous ownership and
partial GPU aliases fail rather than creating initialized padding.

The existing strata_data producer consumes this same manifest. program_family
now requires data, live ports, streams, Programs and banks to name the same
source checkpoint/run. Its allocation-order sibling Placement and sibling-state
argument are deleted. Existing raw inputs and earlier derived artifacts stay;
a new output directory is required. Failed partial raw output is retained and
has no published image.json. No full model scan, new capture or content digest
is used. The original config.json and capture-config.json forms share one
explicit source_arguments reader; ambiguous configurations fail.

Run python3 -m unittest tools.offload.test_initial_sources
tools.offload.test_program_controls for the indexed raw/file/zero, actual Image
data-admission and source-identity checks. These do not establish a complete
MTP prompt family, GPU state restore, prefix hit or ModelOS long-context output.


prefill_state.OriginalPrograms is the single original-kernel/CB parameter
reader used by both state and live-binding producers. It retains parsed
parameter layouts alongside values and rejects missing parameter bytes
instead of replacing them with zero. The existing descriptor extraction uses
this same reader.

live_bindings.py identifies the original nine-argument doorbell residency ABI,
checks every window's complete layer rows against the original protocol, and
binds their output pointers through the existing named-host-role validator.
The residency table must occupy an initialized model interval. Its address is
not moved from another recording. Same-source file/run metadata is required;
the family assembler preserves these per-window proof records. Run
python3 -m unittest tools.offload.test_live_bindings for missing rows,
discontinuous tables, foreign ABI and unowned host ports. The retained original
main/draft descriptor fixture also exercises the actual shared decoder.
This is operand/ownership metadata; it does not prove SASS equivalence, GPU
execution or the presence of an MTP prompt Program.


The same checkpoint_state assembler also admits a bounded resident view from
an exact initialized-data manifest:

python3 tools/offload/checkpoint_state.py --manifest data/image.json --prefill prefill-state.json --output checkpoint

This form reads the original append/indexer/MTP operands and the same GGUF
geometry reader used by Models. Its bound is the recorded model context, not
a claim about the host allocator's full capacity. Every K/V/scale/table and
running-state byte must be model-owned and physically disjoint at that source
checkpoint; the actual indexed PTEs must map injectively within the declared
view. Relocated sibling manifests, foreign captures, missing ownership, bad
PTEs and overlapping views fail before publication. It emits no fabricated
host Q8 observation, owner pointer, rotation flag or observation sequence.
The selected provenance says bounded-owned-view. The observed-capacity atlas
input remains supported by the same assembler, and both produce the same
State wire and use the same runtime planner, copy and prefix cache.

Run python3 -m unittest tools.offload.test_checkpoint_state for both source
forms and their failure boundaries. These checks admit source descriptors;
the activation owner must still read current GPU maps and fence every later
snapshot before publishing a cache entry.
