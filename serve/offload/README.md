# Offload on the Step engine

`mailbox.rs` is the core CPU Device port over the booted role cores.
`native.rs` binds it to `role_cpu_post`/`role_cpu_done`; it retains descriptors
through their acquire/release fence, drains failed kernels, and quarantines
uncertain mailbox ownership. Workers keep the FPU enabled from boot.
`mailbox.h` exposes the production row callback binding. The serialized owner
passes a shared role boundary and changes worker count between drained phases.

`cpu-runtime.c` supplies the production dispatcher ABI and the admitted expert
catalogue. Dispatcher and PLE arithmetic come from the unchanged reference
source. Targeted mailbox, Expert and PLE checks live beside these components;
the serving boot no longer runs embedded layer-47 or PLE fixture probes.

`image-moves.rs` activates payload objects through DiskDevice Moves in the
shared ObjectMemory. Source and destination stay reserved through the actual
fence; only then is RAM placement visible. The boot loader validates each
payload's CRC before admitting its catalogue. Its existing kind-5 payload still
carries the retained fixture bytes beside the catalogue for disk compatibility;
those bytes and the original evidence remain intact. They are not executed as
part of activation. Full serving output is checked through `./modelos test smoke`.

`oracle.py` packages the existing stock Linux/Strata runtime and joins the
canonical `gpu --config` adapter as `offload_oracle`. It acquires the independent
original-worker 128/128 C1 token/text reference before the same-image regression;
it is untimed source-reference acquisition, not another baseline or VM runner.
The shared launcher retains the offload CPU/RAM/NIC/disk policy. Submission pins
and privately snapshots both the runtime bundle and original raw pack, then the
existing job cleanup removes large disposable snapshots. The original pack and
global Strata job script are never written. Only the job's result share is writable.

The local timing pack now belongs under `/workspaces`, not the evicted pod's
`/var/tmp`. Reference preparation accepts `--immutable-disk` as an explicit
producer promise of no host writes while queued/running. The existing unified
queue then refers to the fixed immutable pack path in its submission,
uses its fixed immutable path read-only, named with the producer commit.
Mutable inputs remain separate;
large mutable inputs require a real reflink or fail before a physical copy.

Model-object disk reads now have a source-extent transport under the same
DiskDevice/Move Step. It translates admitted logical object intervals into
bounded physical reads on one selected device, including noncontiguous extents.
The complete object is checked for gaps, overflow and foreign source domains
before accepting the Step. Extent boundaries preserve the data completion;
backpressure keeps the descriptor, and an uncertain transport retains ownership.
The existing Image bridge uses an explicitly capacity-bounded identity extent,
so these checks are on the canonical boot/read path. Host tests cover a real
ObjectMemory Move through two noncontiguous extents, wrong-device rejection
before DMA, retained state and distinct fenced versus uncertain errors. This
is transport/component progress, not full offload forward qualification.

The Image Move bridge retains separate bootstrap and timing-pack source
namespaces across fenced device rebinding. `mos_offload_image_bind_view` copies
the immutable extent table and its producer identity into owner metadata;
the source identity, geometry and table cannot change after admission. A
parked Move cannot be posted through a different source. Logical offsets are
contiguous within a view, while physical fragments stay on the selected device.
The existing bootstrap binding keeps its identity mapping. These are object
locations under the same Move port, not new block-device owners or paths.
Actual-source host coverage parks a bootstrap Move, reads a fragmented timing
view, rejects identity/table changes, then returns to finish the original Move.
The canonical NVMe metadata adapter also passes CPU/UEFI acceptance with a
separate read-only timing disk; that fixture is not the full production pack.
The canonical build now appends a pinned `MOSCAT01` source catalog to its
existing offload metadata object. `catalog.py` translates the producer's source
extents and GGUF inventory into bounded integer object keys, typed shapes and
logical slices. Six opaque source intervals remain explicitly untyped; they do
not claim a tensor layout for the packed dense/draft blobs. The C consumer
validates geometry, complete extent coverage and sorted unique identities before
publishing a borrowed view. The containing Image retains and verifies these
metadata bytes. No filesystem or captured GPU address is used by the consumer.

When this same image boots from the additional NVMe adapter with the original
timing pack, its source check reopens that sole serialized port after GPU payload
prefetch fences. It resolves the actual production PLE tensor by key, hashes one
retained token on the CPU worker, and reads/dequantizes its16 rows through the
same Move/CPU Steps. Raw rows and10240 decoded bytes must match the independent
source-engine fixture before serving starts. Single-disk boots leave that source
unopened; the existing4096-byte two-device selector fixture does not pretend to
be the production pack. This source check is a component diagnostic. Full
offload forward, load-driven expert placement and second-model activation still
require their own gates.

The timing-pack check also resolves gate/up/down tensor slices for the two
retained layer47 CPU experts. Typed geometry is checked against the original
expert format before any Move. Six source Moves feed fenced CPU copies into
one admitted Expert object; all5324800 input bytes must equal the independent
retained expert inputs. The production dispatcher now activates each expert
on its first routed RAM lookup, with three Move-to-CPU copies; it publishes
that backing only after all three fences. A second routed phase reuses the
resident object without additional source reads. Both phases check102400
output bytes against the independent oracle, then release the source object.
Its scratch arena is reused only after the previous dispatch has stopped its
row workers. The pack gate requires both activations and resident hits. This
is a bounded demand-placement component; full offload Requests and hot-expert
GPU placement still need their own gates.

The existing `gpu --config` native capability accepts an optional
`native_kernel.context.source_pack` with the fixed `disk` path, producer commit and an explicit
`immutable: true` producer promise. The pinned context manifest must carry the
same `source_catalog` disk identity/capacity. Submission hardlinks the pack and
reuses the queued canonical ESP, kernel and complete Image, including both GPU
providers. No second boot disk is packaged for the source check. The older context manifest still admits
the source catalog and numerical reference; its diagnostic disk is not the
runtime Image for this gate. Readiness and channel-inheritance checks follow
the canonical bootstrap, and the model corpus explicitly selects native Steps;
execution uses the frozen offload profile and the shared launcher. It verifies
all inputs before/after the guest and requires the actual pack source marker.
The same guest then runs the small-model native gates. These gates remain
distinct from a full offload forward; small-profile performance pairing is
rejected for this component configuration. The sole queue removes its owned
hardlink and small boot artifact at termination.

`mos_offload_image_reserve_typed` preserves the shared tensor/KV/expert/gradient/
program kind through cold-object activation. The legacy Image reservation still
selects program objects. Neither entry creates another memory owner or Move.


The dedicated native input now starts as a parked disk object. Its serialized
owner posts the existing Move-to-CPU graph, with CRC on the coordinator core;
RAM residency is published only after both Ops fence. `post_cpu` exposes that
same graph without blocking its owner. Native loading still drives this graph
during activation, then owns separate program/weight objects. After uploads
and the temporary source mapping fence, it returns the input lease and frees
that source RAM. A later acquisition can restore the pinned disk segment into
page-aligned Program backing. A rejected CRC publishes no resident input;
failed or pending users keep their reservations. The captured bootstrap stays
resident because replay/resume still reads it. The source-pack GPU gate checks
park/restore/release ordering and the exact RAM delta independently of tokens.
This Image lifetime is groundwork for model activation; it does not by itself
qualify a second model or full IQ3S forward.

## Prompt and speculative window staging

`sequence.h` ports Strata's prompt-tail and greedy-window rules as spans for
one Step engine. Conditioning consumes all prompt tokens except the last in
Image-sized chunks. The last token becomes row0 of the first verification
window. A window consumes the last emitted token plus MTP drafts; the first
mismatch ends the accepted prefix, and the target model still emits its next
token. Request output and context budgets bound commit and emission.

`mos_strata_instance_start` borrows the Request's immutable token span through
retirement, using its Image capacity instead of a fixed8-token copy. A
`step.verify` descriptor selects its prefix only after the actual forward
MODEL/CPU fences and before the commit publication. Prompt chunks commit all
rows. PLE staging uses bounded scratch gathers, while only committed rows
advance the live token history. The host Instance test exercises12rows with
an early rejection and confirms only2rows commit; this is protocol evidence,
not GPU arithmetic or a throughput result.

The canonical production row object also includes `mos_mtp_stage` and
`mos_mtp_prompt_stage`. Their record construction comes directly from the
pinned Strata `MtpDrafter` source. `mos_mtp_inputs` names actual mapped views,
byte extents, heads, context and row capacity. Catch-up stages only the accepted
prefix, then the draft chain's cell positions. It performs no GPU arithmetic
and supplies no synthetic completion. The native draft graph and residual/KV
bindings must be supplied by the Model's owned Image before this becomes an
end-to-end MTP path; the current host receipts do not qualify that path.

The serving owner now calls the span API itself. Prefill quantum takes rows
from the Request-held prompt up to the Image capacity, stopping before the
final prompt token. Multi-row Model work selects the prefill source and both
of its actual publications/counters; the final prompt token is one row and
returns the first generated prediction. The output API returns a model-owned
view of the committed rows. MODEL counter sorting no longer dictates the
forward/commit order: before the second publication, the owner joins the
first publication's observed MODEL release and all CPU windows. Context
commands are composed into bounded owned storage, without the old256-word
stack buffer and copy. The per-Step64-QMD diagnostic rewriting is removed.

## Program family and the draft head

`tools/offload/program_family.py` assembles one capture's Programs for the
Image: windows of 1, 6 and 8 rows, the draft head's prompt pass (1, 6 and 8
rows) and draft rounds (1, 4 and 6 rows), with the driver controls and program
banks they read. The data manifest of a sibling capture of the same engine and
pack is placed at this capture's addresses by pairing the two captures' GPU
mappings in allocation order; its pack, raw and zero sources stay as they are.
`serve/image/strata_graphs.py` renders every template with its kind and rows.
The Model runs the template of a kind with the fewest rows that holds a Step;
extra rows repeat the last token at the following positions and stay
uncommitted, like rejected drafts.

`serve/core/engine.c` runs Strata's loop (generate.cpp). Each prompt window is
followed by the draft head's prompt pass. The last prompt token is a one-row
window, followed by a draft round. Every later window verifies the last
emitted token plus the drafts, commits the accepted prefix and the target's
next token, and one draft round (MtpDrafter::draft from the accepted row)
proposes the next drafts. Committed outputs go out one per decode Step.


### State versions

The model owner captures initialized GDN, PLE history and indexer running state
once into an immutable Object. New Requests restore that version through
checkpoint-image's existing batched CE transport and real Image pin. Restore
also repairs the moving pooled spare and publishes CPU previous-token state
only after the native fence. Positional KV validity is its committed position;
old cells outside it are not cleared or made valid. The full-bank ZERO-span
reset and idle reset have been removed. Prefix versions and disk placement
will use this same transport; they are not yet serving features.

Focused transport check: python3 os/dev/gpu/tests/test_checkpoint.py --image.

The same Rust state planner (../../os/mem/state/checkpoint.rs) packs the running state, every
main QSA paged Q8 pool and the draft pool into one canonical checkpoint.
A nonzero version requires all of them. It uses the actual physical page maps
for each save/restore; offsets remain logical and do not depend on placement.
Cross-layer aliases and a missing draft layout fail before output. The moving
indexer spare is restored from DEAD, after the completed pooled rows.
The initialized-version owner now uses this planner at position0. Nonzero
serving snapshots still need the admitted main/draft descriptors and Commit
receipt; this planner does not by itself publish a prefix hit.
Focused check: python3 serve/offload/checkpoint-state-test.py exercises a
complete cross-map CPU roundtrip including draft scales and untouched cells.

### Device rendezvous encoding

All prompt external waits use the Rust native encoder's circular GEQ acquire
with SWITCH_TSG. CAB5 SYS timestamp releases and QMDv5 secondary releases are
also encoded in `../../os/dev/gpu/dma.rs`; the former C command emitters have
been deleted. An occupied secondary reader release cannot be overwritten.
The existing disk terminal-tail and CPU-result joins retain their real fences.

The six prompt measurement modes, serial per-kernel waits, skipped-copy mode,
load-time copy benchmark and diagnostic stamp buffers are removed. Activation
and requests execute their serving work only. Raw prior measurements stay in
jobs and results. Per-layer host routing still needs the device-driven Step
replacement; removing diagnostic code does not establish that replacement.

Focused functional checks: `prefill-share-commands-test.py` links the real Rust
ABI to the actual owner command functions and checks CPU X -> H2D/Y -> combine,
independent Expert CE waits and terminal-tail retirement.
`prefill-ring-release-test.py` checks exact QMD reader preservation through the
Rust encoder and native chaining. Both tests live beside the serving code;
neither boots a GPU or measures speed.

Checkpoint Move submission/poll/cancel now lives in the same Rust runtime,
os/dev/gpu/checkpoint.rs; its former C state machine and serving-local Rust path are deleted.
It retains the first non-pipelined drain and uses the existing independent
DMA batch encoder for its successors, after validating that
every checkpoint copy has independent writes, retaining one final SYS release.
A failed poll retains the exact ticket; cancellation drains posted work.
An unknown post cannot release the Image or the source/destination objects.

The checkpoint Image-pin adapter is also Rust and shares that same state
machine. It validates every source and restore mirror against the live Data
Image, pins its real Objects/maps through the CE fence, and unpins only EMPTY
or DONE jobs. Source retirement, unknown completion and cancellation are
covered by the existing real Data Image/Rust-channel fixture.

The Flash append adapter now calls the Rust `program` builder; its C layout,
rebind, QMD chaining and cache-policy implementation have been deleted.
`prefill-program-test.py` links the actual adapter to the Rust ABI and checks
original-sized parameters, root/dependent cache flags and error retention.
The existing `bind_ns` aggregate now covers the complete append operation.
This replaces the descriptor builder; the remaining host route/walk schedule
still needs replacement by one device-driven Step.

Committed CPU state uses the Rust version record in ../../os/mem/state/commit.rs.
It records consumed input position, committed PLE history, epoch and lineage
validity. Single windows, accepted speculative rows, chunked/multi prompts and
slot banks publish through the same batched Commit after their full producing
fences. PLE gathers mutate scratch history only. Reset, parking, bank remapping
and clone transfer that same version record after the respective data fence;
the separate slot_hist/slot_history arrays are deleted.
A discontinuous padded-bank write marks lineage invalid for prefix publication.
This does not prove an inactive-row GPU mask or a positional/draft snapshot.
Focused checks are cargo test --manifest-path serve/gpu-native/Cargo.toml
--lib state::tests, and the adjacent instance-test.c fixture linked by the existing
FrameworkReview test. The latter holds PLE output before the graph release and
checks that committed single/slot histories remain unchanged until that fence.

The CPU window service now lives in `../../os/engine/window.rs`, linked once through the core
runtime. The old C state machine and separately compiled window object are
removed. It retains the existing mapped-word, asynchronous input, CPU child
and PLE fences; a failed or foreign parent ticket cannot free borrowed inputs.
Adjacent `window_tests.c` and the existing Graph/Instance fixtures link this
actual Rust ABI. This is the CPU side of the current window; the prompt host
route/walk replacement remains incomplete.

`../../os/engine/graph.rs` likewise owns Program publication and retirement in Rust; the C
Graph state machine/object are deleted. Publication backpressure retains the
prepared patch data, and retirement joins native tails, the full CPU service
and independent MODEL counters. The existing Graph/Instance fixtures link
both Rust modules and exercise these same boundaries.


Checkpoint operands use the Image's generation-bearing mapped region lookup,
which validates actual Object extent/residency without requiring a RAM CPU
address. The stricter CPU view API remains RAM-only. This distinction matters
after activation Moves state banks to VRAM: CE SAVE/RESTORE uses the same Image
pin across its fence and must not reject a valid VRAM source for lacking a CPU
mapping. The adjacent checkpoint-image fixture exercises both contracts.


Each prompt Run retires at a terminal SYS release after its final compute or
route endpoint and its optional activation readback. The GPU acquires the
readback semaphore before that release; the former host readback spin and
second copy-channel wait are removed. CPU Expert tasks run before the owner
waits for this receipt, so they can release the Run's input dependency. A
copy-channel ticket is retired once after the full Run fence; a contradictory
pending result retains ownership. Disk flushes use the same completion rule.
The main prompt route/walk still submits per layer and remains to be replaced
by device-driven grouping and split decisions. The adjacent handoff and share
command checks cover this completion protocol, not output arithmetic.


Prompt publication uses two available copy-engine leases on their independent
runlists: one publishes descriptors and grouping tables with the LIST release,
and the other streams Expert/ring copies with C releases. The compute stream
joins LIST, C and optional H readback before its single terminal Run receipt.
A descriptor-only Run does not consume Expert-channel FIFO credit. When only
one copy channel is available, the same descriptor publication precedes its
Expert transfers there. Every ticket survives a later publication error;
lease return waits for all credits, and uncertain initialization stays owned.
The adjacent channel and command fixtures cover these lifetime boundaries.

The immutable checkpoint wire format is encoded by
`../image/checkpoint.py` and decoded once by the production Rust checkpoint
module. `MOSCKPT1` version 2 has a 96-byte little-endian header, 40-byte running
QSA records and 88-byte positional pool records. Initial CPU-map payload views
use relative offsets; each pool also retains its original GPU page-table VA.
Version 1 is rejected by the current runtime; retained historical artifacts stay.
The header carries context, explicit typed geometry and total section bytes.
Initial-only schemas have no positional records or page maps. Full schemas
carry every main pool followed by the original draft pool and exact initial
page maps. These maps describe initialized placement; a running provider must
supply its current authoritative maps before saving a later version.

`mos_checkpoint_schema_info` checks section bounds and running geometry;
`mos_checkpoint_schema_bind` additionally decodes private Q8 scratch and
validates the full planner contract. Its resulting layout borrows both the
immutable Image bytes and scratch through every use. Only successful binding
publishes the output; failed private staging may be overwritten. Neither
operation allocates, copies payload, advances Commit nor establishes a cache
hit. `python3 serve/offload/checkpoint-schema-test.py` exercises the actual
Python encoder, Rust implementation and C ABI, including nonidentity maps and
failure publication boundaries.

Image root version8 carries the checkpoint schema as a checked immutable extent
in its model payload. The producer creates the initialized running descriptor
from original Program operands and typed GGUF dimensions. Initial restoration
borrows and binds that schema, then uses the same canonical planner/copy path.
The former C reconstruction from compiled prompt constants is removed.
`python3 serve/offload/state-image-test.py` calls the actual provider header
through the actual Image and Memory implementations, including missing,
context-mismatched and corrupt descriptors. This still does not establish
nonzero snapshot publication or prefix reuse.

The schema workspace API sizes decoded pool and initial Region arrays after
the existing charged owner prefix, with checked alignment and overflow.
The provider allocates that entire tail in its existing owner Object and uses
its actual capacities. Fixed arrays sized by the compiled QSA count are
removed; model state dimensions now come from the admitted schema. These
tables are metadata, not another state payload or allocator.

The prompt route chains the original Strata `fused::count_kernel` after its
router. Counts are initialized through LIST and written in VRAM. The existing
Run readback copies the per-Expert counters and any CPU-share activations at
one H fence before END; it adds no owner wait. The old CPU histogram over
routed IDs is removed. The current host Expert ordering and CPU split still remain and prevent
this from being a complete device-driven prompt.

`python3 serve/offload/prefill-route-test.py` executes the production route
encoder and count admission checks. `prefill-share-commands-test.py` covers
count-only and count-plus-HMIX readback through the real Run terminal join.
These host checks do not replace the GPU smoke's output ratios.

The original `fused::place_kernel` now consumes published per-Expert fill
positions and produces the slot table in VRAM and source row IDs in coherent
RAM. The CPU loop that permuted each routed ID is removed. The slot table is
outside the LIST publication prefix, so later disk-flush epochs preserve its
GPU-written contents; it has no host shadow. Each CPU Expert worker acquires
the placement QMD's exact generation through a SYS release before gathering
its source rows. CPU cost samples begin at the first ready worker in each
wave; input waits remain in full wall accounting and are excluded from the
CPU throughput EMA. That generation survives descriptor Run resets. The owner
adds no post or wait for this dependency. The existing per-layer owner
route/walk and host Expert selection are still pending replacement.

The new operation role changes catalogue ordinals. Prompt wire version 4
rejects earlier catalogues rather than interpreting an old optional GEMM role
as placement. Opaque module bytes and the outer Image root remain unchanged.
The route fixture checks the saved cubin's original 80-byte placement ABI and
actual encoder, the QSA workspace fixture checks repeated publication against
a nonzero device slot, and the handoff fixture executes the actual CPU gather
with poisoned source rows until its exact device generation arrives.

Prompt Expert operands use one Engine epoch borrow per main prompt chunk.
Every possible Expert placement is frozen before embedding and routing, so
future device decisions see the same source operands as their consumers.
Keys and epochs occupy charged Instance scratch, seeded at activation.
Intermediate layer Runs and disk flushes preserve the borrow; only the final
main chunk fence and both copy receipts release it, before the separate MTP
draft Op. Failed posts/timeouts retain inputs until actual drain; epoch
mismatches retain uncertain leases. Per-layer pin/close bookkeeping and raw
C reader loops are removed. Metadata pins do not fabricate usage observations;
Select's existing acquire keeps its explicit observation.

Expert products use one global row numbering through GU, H/Hq and D. Each
layer first gathers/executes its GU planes, quantizes the complete GPU row
prefix once, then gathers/executes D. The former per-group H quantization,
sliced D destinations and relative bounds are deleted. Hq is addressed with
the complete row capacity even when CPU rows form an unused tail. Ring
reader sequences continue across both passes and disk-flush epochs.
RAM transfers cover only the selected gate/up or down byte ranges; each
weight plane crosses once. Typed disk inputs currently restore the whole
blob per pass, retaining their existing staging and fence contract. Host
Expert ordering, CPU split and per-layer owner submissions remain pending;
this global layout removes host row0/row-count operands from each product
before the device grouping/whole-Program replacement.

CPU Expert choice is composed in `models/flash/decision.rs` from original
opaque modules. Placement eligibility and the take policy are published
before routing; the GPU produces the stable fewest-token split and its row
budget. The single H/END readback includes split flags and streamed count.
`prefill_moe_walk` consumes those records and retains the existing CPU task
and Expert-copy interfaces; its CPU selection algorithm has been removed.

The routing Program also composes stable resident/streamed/CPU row order,
compact bounds and original guarded token placement in `decision_rows.rs`.
Counts and CPU flags select data through original gather/copy/scan modules;
no new device code is generated. Order, bounds and source rows retire at the
same H/END receipt. Their host shadows preserve later descriptor publication.
The owner validates these descriptors and makes no row partition or prefix
sum. CPU workers begin with fenced rows, so the old GROUP generation release
and worker GPU-ready polling loop are deleted. Previous CPU readers finish
through the existing X join before the next route may overwrite source rows.
Per-layer owner submissions remain for the later whole-Program replacement.
