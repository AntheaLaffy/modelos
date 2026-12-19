# Flash model builders

Capture and composition both publish Live v8: slot ranges, a numeric window,
a named draft input extent and append records. Empty records declare absent operands.

The adapter reads the selected Image's prompt, tensor, Live, routing and state
records. Image admission checks the fixed PLE, MTP HC and combine geometry once.
Weight parsing retains the admitted Geometry for direct reads. Optional MTP
selection binds the selected record to its original kernel ABI; empty head slots
remain absent without comparing other head tensors. Mapping references and their
count are installed and cleared together.
The serving owner emits worker failure diagnostics after collecting the CPU
completion. Worker progress stays in the existing atomic fields.
Program builders lower original embedding, PLE, HC, GDN, QSA, Rows
and Expert operations into the shared GPU recorder. Prompt GDN projection order
is declared in the Image graph; convolution selection, recurrence tiles and state
writes use its launch recipe. Prompt QSA, MTP attention and subset-head tail,
shared/combine, native QSA and MMVQ stages lower directly in the vocabulary.
Native GDN, PLE, MTP experts/head and banked Commit take their original
parameter frames, launch order and selection predicates from the Image recipe.
Embedding, broadcast, E-9 identity/add and native HC reads/writes take their
launches and parameter frames from the Image recipe. Rust resolves their
weight and buffer bindings; resident planning stays at its Join boundary. Dense MMQ
tile selection, stream-k geometry and split-K fixup use the Image recipe and
original prompt-table order, without an intermediate selection or Expert adapter. Commit roles select their buffer
directly from the parsed layer ports, without a second mapped-input enum.
Prompt, E-9 and native HC reads/output use Image launch recipes and operand bindings.
HC host tests compare captured parameter bytes at their ABI offsets directly.
Native QSA normalization, index append/scores, snapshot, KV append, attention
chunks/merge, FWHT, gate and TopK also take their parameter frames and launch
geometry from the Image. Retained sources and bank relocations stay with the
recorder bindings; TopK retains its cluster launch. Index and KV append consume
bank iterators directly; the vocabulary emits banked score/TopK after all appends.
QSA recording resolves only the pools consumed by its emitted kernels. Index
append keeps its own tail and block-position mappings and their ownership.
Image recipes emit the Registry's opaque roles directly; recorders do not decode
Flash kernel numbers or pack state offsets into roles. State and row operands
declare their existing Program bindings, which the recipe carries into Sequence
relocations. Other builders resolve the same role bytes from their admitted catalogue. Activation binds full
Program sources, including the module extent and original symbol, in that same order.
`models/flash/programs.py` fixes
vocabulary ordinals before variable MMQ rows. Recording launches that Entry directly.
CUTLASS BF16/F16 projections evaluate one Image matrix frame with caller geometry,
row strides and accumulation. Rust binds the original Registry entry into the common
OS Step; the Image recipe selects each quantized format's original dequantizer. State and row patches
and cluster geometry stay attached at the shared Sequence recording point.
H/X dependencies and the
final Channel fence remain distinct results of the original Step.
Prompt and native layer graphs declare the Expert input COPY and H publication
before shared work; group-table and X waits remain in the recorder.
Activation enumerates each published ordinal once in first-occurrence order,
then appends callable imports. Its context retains these Program sources while
Body borrows them for its charged Program table.

Prompt, E-9 and native prelude/attention/FFN/PLE/head/Commit graphs are immutable Image
directory records produced by `tools/arch/flash.py`. Activation borrows the
prompt graph, including its window, prefill and slots shape declarations.
Storage covers the logical prompt budget and declared native execution rows.
Those records supply pass row limits, batch slots and command staging capacity;
Code contributes the bound constant-bank stride. The Image's prompt/window recipes declare complete fragment order,
layer ranges and segment masks: inputs, body layers, PLE, head, acceptance,
Commit and MTP. The OS `compose_program` expands those records over Flash's
actual frame and bank bindings; Flash has no private Part list or graph driver.
E-9 binds capacity and unit-count facts to its recorded template.
Model initialization parses the prompt/window recipes and four immutable E-9 declarations once; prompt
chunks and recordings attach their changing facts to those retained views.
Each native layer record already connects HC, GDN/QSA and FFN, with its
owner buffer ports in the graph facts. GDN declares both Commit variants;
QSA shares one graph. The head includes its output copy. Activation retains
borrowed Image graph views and the existing OS composer lowers them directly.
Execution sizing retains capacity-based offsets for both native layer graph forms,
PLE and the head; subsequent windows supply actual rows without repacking their arenas. The head
overwrites active target rows; CPU acceptance seeds overwrite their selected cells.
MMQ quantized storage sizing rejects zero rows and overflow; Recipe evaluates
its original launch ABI.
PLE row preparation borrows the charged destination slice and rejects excess rows.
Expert catalogue parsing bounds each Image record array. Model binding resolves
source keys once into each layer's Format and three CachePart declarations;
activation fills, RAM seeds and serving reads only add the Expert offset.
Both producers write Expert v3 Initial records: 12-byte flags, slot and preferred
rank declarations, without allocation addresses or per-layer PCIe tables.
Captured flags and slots name placement; disk-only records keep slot -1.
Cache placement reads these records directly. Candidates remain unfilled
until the activation owner completes their transfers. Captured backing still
requires packed cache chunks to avoid the Image's original aliases and windows.
The catalogue supplies the activation's packed chunks and slot offsets directly;
the largest blob's large-page period bounds each chunk's payload.

The public interface is `Model::{parse, loads, bind_slot}`, the Program builders
and routed CPU Expert execution in the OS backend. Prompt grouping spends its
existing PCIe blob quota on the most-routed eligible sources, breaking equal-row
ties by Expert ID. It reuses grouping scratch before writing ascending GPU/CPU
groups and preserves each group's original pair order. Bank binding requires retained
Object leases and actual fenced Mappings; nominal addresses grant no copy or Commit proof. Operand and Live
flag addresses use the OS retained-range resolver, including contiguous Mapping
extents. Full Flash GPU
forward and activation/serving remain unfinished.

Dependencies are OS Image views, Memory schema/Object/Mapping ports, GPU
Program recording and the Engine Step/CPU queue contract. The CPU layer uses
original recorded routing and Image-derived Expert formats over the production
backend, including the same owner port over per-AP rings. No model-owned
allocator, transport or replacement arithmetic lives here.

Run `flash_binding`, `flash_validate`, `flash_linear` and `flash_mmq` through
`models/Cargo.toml`. CPU command/schema cases emulate device completion.
The retained no-GPU AP receipt covers three final-layer windows and all seven
workers, not router arithmetic, every-layer execution or full Flash serving.
See `docs/reports/cpu-experts.md` for those exact boundaries.

`state` retains Flash GDN, QSA and PLE geometry in `Shape`. Model loading
parses the same Image state declarations for captured and composed Programs.
Activation computes one static `StateLayout` and demand tail at binding; state
charging, metadata initialization and composition reuse those results.
The composition producer declares unplaced pool/table spans alongside `Shape`;
activation places those spans and constructs one `StateFrame` with the same reset
COPY descriptors used for retained Image banks. State reads borrow the current
frame's `Shape`, with resolved addresses after placement; the owned fresh declaration
retains its offsets. Fresh declarations append the
bank stride, table stride and Bank rows to the schema; the high address bit marks
metadata offsets until placement. Resident declarations retain their Image VAs. Getters and checkpoint planning
read these retained records directly and emit Memory Regions plus opaque workspace sizes. Access
counter slices use the charged row count and execution bank count as their stride.
One reset plan shares immutable payloads across banks and uses `zero_copies` for
zero ranges and COPY capacity. Native State offsets are independent of unplaced
Tensor aliases: only resident declarations overlay captured payloads on reset
regions. Native running state stays zero; page maps use their declared payload.
State binding fills nonzero declarations after the
activation owner clears coherent metadata once.
Reset initializes running state and page maps; append produces Q8/scales and
pooled rows before their readers, without resetting their full capacity.
Composition finish borrows the host Mapping retained by activation; its
initialization frame holds only the CPU bytes and layout.
Composition clears that host frame once; input graph initialization reuses its zeroed slice.
State descriptors supply no Commit or copy fence.
Fresh state derives its fixed page-rounded heads from the Image's recurrent,
PLE history and index reset regions. Main/draft Q8, scales and pooled append
payloads keep their full bank VA but gain backing through the existing GPU fault owner.
Bank operands retain that reserved range through their Step; a Snapshot
restore backs its destination spans before COPY posts. N-gram lookup and
dequantization keep the existing coherent input buffer and CPU semaphore.
Its GPU alias maps that same initialized backing on first read, then remains
mapped until the activation drains and retires. `no-demand-paging` backs the
whole state and uses the original coherent input mapping. The RQ3 Flash
faults off/on scenes select these two settings with identical request data.
Memory retains Versions, Objects and Step tickets;
the GPU copy planner consumes the declared Regions. Run the `flash_validate`
and `flash_snapshot` model integration targets for the selected Image tests.

Model metadata, routing, forward and checkpoint planners return the shared
Rust `Error`/`Result`. Invalid Image records and missing source roles are
`Invalid`, insufficient caller storage is `Capacity`, and failed retained
page-map comparison or downstream composition is `Engine`. The Image parser
still has its own legacy status format; it is converted at its model boundary.
No integer status escapes a Flash
planner. Page-table and kernel `i32` data
retain their wire representation.

Fully resident composed windows keep routed Expert results in the idle VRAM
staging region through combine, before E-9 reuses it, and place their
device-written group tables there too. Resident prompts publish H
with the route COPY and omit the CPU input mirror. Native FFN shared and routed
Experts consume one plain Q8_1 input, produced once by the shared quantizer.

A prompt chunk's routing tables are built on the host from the route
readback (`walk/prompt.rs`, Strata's prefill grouping). Its GPU Expert results
stay in one charged VRAM span through combine. CPU Experts write the host
tail; the same leased COPY device uploads only that tail before the layer's
completion flag. Pending upload polls retain the completed source work.

Grouping admits GPU route IDs once and retains source, offset and count rows.
GPU rows are counted while writing offsets, in each producer's existing order.
Join policy publishes available sources, the PCIe fraction and staging quota;
Probe prepares grouped routed misses; Scan prepares the complete layer
source dictionary, including keys without routed rows. Both use the same
capacity-bounded source batches and work board. Kept PCIe sources use the
leased COPY device and StreamRing beside the retained Program's compute.
Adaptive Probe reads these counts to keep routed outgoing slots untouched.
Decode usage accumulates the same grouped counts without rereading route IDs.
Probe tail skip visits each missed Expert's grouped original pairs, retaining router
ranks and weights without renormalization.
Prompt and window CPU Experts share the same work board and per-AP scratch;
its entries name a source batch, leaving kept PCIe sources to the GPU. Each
Expert's three landed parts release its CPU rows while later reads continue;
unrouted Scan keys prepare sources without arithmetic. The walk drains both
CPU readers and source writers before reusing entries, slots or row tables.
Workers claim the original eight-row CPU batches independently after each
Expert source lands. A long Expert can use several workers without changing
its batch boundaries, pair order, output intervals or singleton selection.
The source ready word retains the next batch and the final claim bit; the board
counts every batch completion before its source slots can be reused. Scan keys
without rows still take one drainage credit. The existing source quiet fence
retains all accepted disk writers.
CPU Experts consume grouped intervals directly through the OS backend.
Quantization reads the routed input rows and the down kernel writes `ymiss`
directly; only quantized rows and hidden activations use per-worker scratch.
The walk derives CPU layouts and checks capabilities at binding. Each batch
borrows that admitted layout and retains its complete group's singleton choice.
Residency coverage changes with the owner's slot replacements, so native
windows read the maintained count rather than scanning the dictionary. Join
reads kept sources from the tier owner's fenced GPU address publication;
resident Experts need no probe and source lookups do not rescan Mappings.
Source assignment and release use the retained atomic slots directly. Per-entry
readiness permits streaming; the original quiet fence retains I/O drainage.
Owner keep handling shares one pool count.
Flash declares Expert geometry within C7's room and adopts the resulting
original chunk/table pins together with its reader. Prompt retirement only
collects completion; the activation resource owner handles pool growth.
Prompt groups read resident blob addresses from the fenced slot and its cache
offset; checkpoint Regions use the retained BankBinding's projection directly.

Activation publishes the retained operand Mapping list. Pool changes replace
it at the existing Step boundary after prior readers drain; rounds borrow the
list directly. Its charged capacity counts kernel entries and the three callable
imports: entries sharing an ELF module still retain separate references. Internal
frame views use their allocated geometry, and prompt recording resolves the
shared mixed-buffer layout once for all layers. E-9 batch capacity follows the
reusable scratch and remaining needed rows. Its residual is buffer zero and needs only its declared byte count. Cache hits write
only E-9 row records, bounds and COPY inputs; batch operand views are built
only when recording a new Program. Graph facts are shared across its batches.
Prompt staging stores only next-token IDs; each E-9 batch prepares its own step
and position words. Native MTP fronts and tails borrow one ten-tensor mapping
array local to recording.
Runtime, state and live layouts share `state::allocation::Span` (`offset`/`bytes`)
and `array`. Runtime appends align parts to 256 bytes; state and live appends
retain each part's alignment.

Round preparation consumes the Planner's frozen target and draft pass rows.
Prompt and native windows share layer/flag initialization, the GPU Step node
and one worker's PLE/seq/flag handshake. The prompt worker drives its reset
and layer COPY; windows retain their prelude Move. PROMPT and ROUND select
their layer work inside that worker. Layer progress resets after drainage; workers
and helpers share the full owner Step ID and its completion record. Helper ring
indices and ROUND layer counts use `rows.first`, leaving the ID intact in `args`.
Prompt bodies and all E-9 batches share one retained compute Program. Slots
and known-input windows append their MTP fronts to the body recording, with
separate bounds, position and bank bindings for each row. The head
publishes sampled IDs into the next-input token cells with GPU copies. Solo speculative
windows retain catch-up fronts and every draft in the same body Program.
The Image recipe orders MTP fronts and drafts over their retained operand
views. The original indexed-copy kernel reads GPU keep−1 to select the first draft's
raw residual, token, step and rotary positions. Drafts chain on device into
separate proposal cells, after one declared counter-reset Move. The MTP layout uses the
composition layout's MMQ fixup size for its own separate scratch allocation. No CPU keep
read or second compute submission separates the body and drafts. The fixed
front slots cover the declared target rows; attention reads only positions
below its selected step, and the draft chain overwrites its future KV slots.

Window acceptance uses the same OS `speculation::Greedy` recorder as Qwen.
The original SGLang kernel writes the accepted count, and Strata's unchanged
indexed-copy kernel selects the keep/keep-1/positions record before Commit,
with the original `dst, src, stride, index, n` ABI. The source record stride
is capacity + 2 cells; the copy length is active rows + 2 cells.
The original indexed-copy kernel selects each draft seed from a fixed table:
known next tokens occupy its second half and head-produced IDs its first.
Changing seed origin changes the row selector, preserving the recorded Program.
The window retains all chain tables and seed Mappings through its GPU fence;
no verdict CPU Op, head flag or release flag remains. Return IDs/counts are
admitted when the owner retires the GPU work.

Native prompt catalogues append the original SGLang greedy-chain verifier
from the canonical `speculation/greedy.cubin`, before the final NVIDIA
function-provider modules. Existing role IDs remain in place. Both int32 and
int64 target variants come from the same unchanged upstream template.

The runtime holds its model, composition, native frame, resident sources,
worker context and recording storage directly from activation. Device and
COPY channel ownership move out after their real readers drain. A Step borrows
COPY for a nonempty prelude or prompt nonresident groups, including a CPU-only tail.
The slot takes its request capacity from the retained execution layout at construction.
Activation lends the original runtime directly as `&mut dyn Runtime`.

At admission every Request reserves prompt plus output capacity through C5's
`KvPool`, retaining its backing pins, Version and writer in `KvReservation`.
The original kernel ABI requires a context-sized bank, so the pool rounds each
span to that granule and the adapter projects its logical start into a bank.
C7 retains the same whole state backing. `Work.handle.slot` selects a disjoint
slice of the charged token bank; release returns the reservation to that pool.
Captured and composed Programs share these owners. Linux vendor activation
binds the same pool over its original state allocation after its sync fence.
Builders append GPU, COPY and CPU worker Ops directly to the owner's open Step;
the Program ticket seals it without a temporary node array or copy.
Admission writes the prompt prefix; publication initializes each following token.
Prompt chunks, solo windows and banked batches share one Commit/publication
loop. The owner delivers already committed answers before batch planning.
Preparation retains the planned groups and known prompt answers for every round,
including solo windows; prompt chunks create their group there once. Reset and
publication use that same bank/reset ownership, and a solo tail supplies only
its accepted length and draft results. The loop admits all returned tokens
before committing any bank, then publishes
answers and draft metadata. The Request's reservation supplies its committed
position and the canonical Commit item. Seal claims its writer after preparation
succeeds; that writer hides uncommitted output until the Step drains. Fresh state
remains unpublished through reset and compute; successful retirement initializes
its empty Version before Commit. Fenced Store restore adopts the copied Version
into that same reservation. No bank occupancy scan or separate Version array remains.
Execution failures reset the Instance after accepted work drains, without
per-round recovery snapshots. Store SAVE/RESTORE remains the checkpoint path.
Commit selection chooses each layer's graph and fixed offsets; actual rows determine buffer lengths.
Internal views slice their retained Mappings directly; bank metadata writes
and pointer access return their values without a fallible adapter. Bank row slices
and mapped-i32 copies use the layout's declared offsets and element counts. QSA index,
KV and attention calls consume each exact group view without slicing it again.
Native port aliases use their initialized argument-frame offsets.

Flash controller passes use the same `activation::preparation::Preparation`
as Qwen. Binding reads state addresses directly from the round's bank projection
at contiguous Program ports for each row's state ranges and five row values;
there is no private row-value bit encoding. Program keys omit the redundant first-group
width and MTP front bitmap; the remaining group widths distinguish the original
MMVF ABIs and PLE/recurrence command topology.
The original charged template capacity is one shared arena; distinct
geometries remain available until the idle owner reclaims that arena. While a
Step runs, the other charged slot holds candidate rows, the selected bank,
draft geometry and immutable Program source. It preserves the preceding Step's
unpublished bank without touching its inputs, worker flags or state. The shared
Step ticket retains its slot through drainage. After predecessor Commit, seal
patches returned tokens/history and binds shared operands, workers and writers;
continuation passes reuse their Step's slot after its preceding GPU fence.
Retiring the native frame drops the shared preparation after its readers drain.

Flash graph configuration defaults to `producer: "composition"`. A captured
package can select `producer: "captured"` for exact solo-window templates in
bank zero. Prompt chunks, banked batches and unavailable captured shapes use
composition. Both producers feed the same Preparation slot, Program binding,
Step and Join. Captured head IDs enter the existing readback and GPU acceptance;
the declared window residual feeds native MTP, and the GPU-selected Commit
record feeds the original captured suffix in that same Program.
Activation selects each captured window template by row count and binds its
immutable wait Mappings in the existing native frame. Steps borrow those records
and refresh only the prelude ready flag. The captured adapter passes the
retained template to `Sequence::import_captured`;
the Image declares the output/Commit insertion QMD (or the tail for a single
row), and the shared recorder owns rank ordering and worker waits. The producer
names the original Commit kernels; runtime constants are never scanned. Flash retains only
its input/output and Commit binding, without a private QMD replay loop.
Captured Live records use v6 with a named drafter input (empty when absent)
and an append list (empty without captured appends). Native declarations use v7;
the captured v4/v5 alternatives are removed.

Both producers bind every bank's reset descriptors once into `StateFrame`.
State resets recurrence, PLE history and the main index state, including
its pooled rows. Main and draft Q8 codes/scales are written by append before
attention reads their selected positions, so reset leaves them untouched.
Each Step copies its selected banks' descriptors into the charged prelude list.
The original COPY device runs the complete list under one fence, and the same Step's compute waits for that release. COPY
command and operand capacity covers every bank's complete reset, including long
contexts; no reset phase or owner continuation interprets Image records.
Captured table payloads come from the immutable Image into
the charged argument frame before execution; no first-round table backup or
CPU reset of running state remains.

The compiled Join policy publishes its destinations over each full Expert
dictionary before the Step, borrowing resident and kept mapped RAM source facts
through the same policy Context as adaptive placement, and using
pending adaptive priorities. Workers validate routed IDs and read this table;
they do not rebuild eligibility dictionaries or select a default policy after
a GPU doorbell. A loaded policy continues to own its published destinations.
Flash reports useful progress and physical body/MTP rows to the common C4
planner, which chooses mandatory progress before proposal widths. Preparation
consumes the frozen physical target rows and writes their token/position table
once. Prefill, decode and slot rounds share one charged NativeInputFrame for
tokens, PositionRows, QSA position planes and PLE row IDs/output. Prefill keeps
its MTP next-token records and coherent position ABI; window Programs upload
the same row metadata through their original prelude. Window inputs reuse
the prefill arena prefix after the previous Step drains. A single
ready long prompt can retain its wider prefill shape while other Requests own
separate state banks; a new prompt selects an unoccupied bank.

Flash operations record into the shared Sequence and seal their relocation
manifest with finish_template. State-pointer declarations carry their known device
or metadata range ordinal, so recording patches the selected range directly.
The common binder patches worker and COPY flags from the charged frame on every
binding, including cached replays.
Recording selects GroupPlan entries by their existing layer array position.
Activation binds the frame's fixed layer flags and references once;
subsequent Steps update only the prelude and captured dependency tail.
Fragment bindings use one bank-group slice, including a single bank at row zero,
and carry actual geometry, arena addresses and the frame's existing layout offsets.
The composer resolves buffer sizes through the same Graph API as the frames,
without placing the arena again. Runtime Work stays with the owner. E-9 and native
MTP stage only kernel row records, without a second retained Work copy.
Record staging uses admitted tokens, selected batches and parsed head counts
directly; the native and E-9 writers do not repeat admission checks.
The prelude flag starts at zero. Programs without prelude copies acquire zero;
nonempty preludes acquire one after the original COPY device completes.
The owner declares the prelude once as a Move on the same Step. After its
fence releases layer 0, the prompt worker encodes and posts each layer's COPY
list through the retained Mover and exclusive lease. It collects the original
device completion before publishing `flag_a`; its CPU Op covers those copies.
The worker publishes its first CPU source batch and helper board before waiting
for that COPY, so source reads and helpers progress beside the transfer. It
collects that same batch after COPY without issuing it again. Layers with no
selected PCIe sources publish their tables without posting an empty COPY.
Captured grouping leaves the original miss list in place when none or all of
its sources are selected, and partitions only a mixed CPU/PCIe share. Helpers claim
landed sources rather than waiting behind an earlier unfinished read; the
existing board fence keeps every claim with its original row view. A source failure
still drains accepted COPY before closing the layer's rendezvous.
Failed completions close their rendezvous; worker failures also release the
remaining layer flags. The Step keeps its failed result and original fences.
The original Step retains the lease, sources, commands and flags through
worker, COPY and compute drainage. Reset and layer lists use the same
`CopyOperands` records and actual lengths, without per-layer Move nodes.

Miss assignment and release load only the published `count` prefix; the
request and completion release/acquire protocol still orders its cells.
Workers observe source failure at the start of each turn and before arithmetic,
permitting only landed sources or draining failed entries without arithmetic. Ready-word
acquires, exclusive claims and the final source failure/drain fence stay intact.

Source owners publish residency on slot replacement and kept GPU eligibility
on keep, mapping and return. Placement and Join copy these current facts;
returning kept inputs updates eligibility before the batch-specific Join.

Flash retains the activation's actual runlist queue ID across its runtime binding.

Store SAVE freezes running state, committed positional KV pages, index pools
and page tables in the Snapshot's single charged Object under its Version.
Windowed E-9 starts at the prompt's final window plus its original 64-cell margin.
When it skips an early prefix, that prefix has no reusable draft window, so SAVE
starts after the prompt completes. Snapshots retain all main KV and only the
last window plus that margin of draft KV, rounded to complete physical pages.
RESTORE uses the same packed regions; skipped draft pages are never copied.
That complete root survives bank reuse, activation retirement and tier Moves.
RESTORE copies it into any unoccupied private bank; subsequent Steps append
there without sharing writable pages or copying the retained prefix. No CPU
token-history dictionary selects a restore bank. Native PLE preparation
consumes each predecessor pair once. Prompt E-9 metadata is prepared once before either
replay or recording, and a cold recording reuses those prepared batch views.
E-9 COPY operands use the frame's charged batch scratch on recording and replay.
E-9 token and residual COPY operands bind through the common Program manifest
in the same charged frame. Native MTP keeps its fixed frame COPY operands;
only E-9's per-Step COPY values become binding ports. Its shape records active widths and capacity;
source offsets stay in binding data. Exact tails keep their original row count.

The common binder keeps coherent command bytes at binding. Recording a new
shape clears the slot record first, including when compilation stops early;
a separate descriptor upload still becomes current only at its Step fence.

Native row filling consumes the Planner's admitted input intervals and row budget.
Input frames borrow their constructed storage geometry. Captured state reset
resolves each VRAM range's staging source once before building its copy record.

Request admission checks token IDs once, including the signed kernel ABI limit.
Flash row preparation consumes the admitted sequence and frozen row interval
without rescanning tokens or repeating prompt limits.

PLE source service reads only a Step's selected rows. IQ4_NL decoding calls
the unchanged ggml CPU routine; it and ngram hashing are covered by host tests.
Each owner poll lands available completions and posts on free lanes once;
pending Expert reads retain their assignments until a later poll completes them.
PLE uses this same owner path for RAM allocation, Move planning and disk polling.
Prompt and round workers only observe its release/acquire completion signals;
they never borrow the owner allocator or the shared source queue.
Prompt workers use the scratch size and alignment charged by the composition layout.

Activation binds seq/flag CPU aliases, captured PLE output, device error and
residency to their retained RAM ports or Image staging. The native frame, runtime
and workers borrow these same aliases without reconstructing CPU views from GPU
addresses. Step posting and completion retain their acquire/release operations.
Each Image page-map record checks its own offset, length and alignment against the file at parsing.
GPU operand resolution uses the OS retained Mapping view. Both Program producers
declare storage geometry and bank rows in State; Image parsing and fresh state binding
retain that bank view. Choosing a bank only selects from the admitted view.

The activation factory selects the fixed context layout, then parses the admitted
Directory once when binding the model. Immutable
initializer and module reads use its original file offsets over retained data;
Flash's tables and Request reset payloads remain resident under `keep_staging`.

While the current Step runs, the owner prepares successor candidates, row
capacities, window input/COPY views, bank-row bindings and the shape key in its
next binding slot. It retains available native Program references for both Join
outcomes. Seal selects the published Join outcome, stages final tokens and shared
worker/COPY records, and acquires writer ownership. A missing shape uses the
original recorder. Binding reuses commands already materialized in that slot.

Flash declares its immutable Program templates and leased writable command slots
through the shared preparation layout. C7 allocates, maps and retains those
backings and hands their aliases to the activation context. Preparation writes
the completed plan and binding metadata to the lease's extra CPU alias; seal and
retirement borrow its groups through the same Step lease. Publication uses the accepted keep locally
without rewriting the planned row count. QSA Commit prepares layer geometry,
gamma and rotary values once before its bank-row loop. State initialization
also counts access regions in its single visit. Worker ports
borrow one retained flag array, with captured ports kept in declaration order.
Descriptor uploads
use C7's CPU source and VRAM destination; window, MTP, worker and output data
remain in the model argument/workspace frame. Retirement drops the runtime
and preparation views before C7 releases their backing Objects.

Flash and Qwen use the same `TemplateKey` cache in the shared preparation frame.
C7 retains native command sources through wake; fresh bindings and writable slots
supply current metadata/KV addresses. QSA cos/sin fields use the existing argument
ports alongside bank and row values.
Preparation selects the Native or Vendor image and creates missing Vendor entries;
the Vendor still selects and patches its executable graph. Original kernel widths,
MTP parts and captured graphs distinguish recordings.
Native Request partitions and banks are binding data. PLE projects the whole row
matrix once; its history chain, GDN convolution, QSA appends/attention and banked
Commit use fixed row launches. Convolution patches the group base and local index.
One GDN recurrence reads fixed Groups entries, with zero widths between group starts.
QSA norm/FWHT and TopK cover the whole row matrix; one ScoreRows table selects
per-row state after all appends. The first row retains each group's initial tail.
Banked Commit records live at group-start rows; other rows have zero keep and
no QSA tail restore. Solo acceptance still selects its one GPU-produced record.
Original convolution and Commit ABIs cannot read a row table within one launch;
the fixed row schedule binds their existing scalar and pointer fields instead.
COPY source offsets, tokens, positions and worker flags stay in binding data.
Retaining another shape preserves each slot's existing materialized commands;
only selecting a different source or recording into that slot replaces them.

Flash weights use v6 and prompt catalogues use v8 only. Both capture and composition
encode weight operands as Tensor tags and offsets; activation retains the
original Mapping slice until its readers drain. Binding stores that slice
without rereading every weight or state record. Parsing bounds each weight,
source and block table once and retains state and rotary records; indexed reads
reuse those admitted tables. The prompt always carries
its native table header, even when the table is empty. Each MMVQ shape records
the selected entry, argument layout and grid/block from the original row result;
serving reads these facts directly, including generic small-block input depths.

Expert and PLE reads lend retained RAM Objects and payload offsets to the common
disk Move path. Packed Expert slots leave sector padding outside each payload;
overlapping parts are submitted serially until their original node fences. PLE
rows are sorted in the charged frame by hash row, retaining each original output
index. Equal rows share one disk read and one original dequantization; completion
copies the decoded values to their distinct outputs before reusing that reader
lane. The same grouping serves prompt chunks and decode windows, with no cache
across Steps. PLE reads retain independent small RAM destinations until drainage. Activation
reserves these destinations during source preparation, before optional pool
mappings consume allocation records; serving reuses them without allocating.

Native MTP borrows its complete connected graph from the Image architecture
catalogue, including dense-ID setup, E-9 front/cache, attention, resident FFN
and head. Activation retains only the four dynamic facts and a parsed view;
it does not serialize or assemble graph fragments. The publisher declares the
shared workspace and counter port together with the graph.

Request admission borrows its context-sized sequence directly from the pinned
argument frame until release/detach. Program preparation publishes its NativeBatch
row table and immutable binding metadata in its leased slot for every round.
Captured and composed windows consume the same NativeInputFrame token, step
and position records. Window position planes use the declared window capacity;
prompt planes use prompt capacity in the same charged storage after drainage.
Activation retains each capacity's plane layout and Image graph view in the
charged input frame. Row filling updates active data and row parameters while
reusing that capacity's fixed buffer offsets.
The Image declares the three original mapped-input QMDs and their CB0 pointer
parameters. Import binds those pointers directly, using ordinary descriptor
relocation, without intermediate copies into captured Live input ports. Native Live work
ports reserve no duplicate token, step or position payloads.
Captured head/Commit insertion and the final completion fence stay unchanged.

PCIe placement reads the retained Channel's completed upload rate. `PcieAuto`
keeps its Strata CPU-pool refinement; a single-request captured window consumes
its share when that exact row template exists. Native windows without a second
expert group retain their CPU assignment. Non-greedy sampling uses these
composed windows and advertises no PCIe fetching, even when a captured window
of the same width is available. Prompt COPY declarations read the
published Join targets, rather than recomputing a static share in worker state.
The PCIe quota counts all missed Experts and prioritizes eligible pinned
sources with the most routed rows. CPU-only misses do not consume that quota.
Captured windows emit retained adaptive swaps first, then spend the remaining
share and staging room on ordinary misses; equal row counts prefer the original
miss-list suffix. Captured source claims retain first-occurrence order. Prompt
GPU groups retain ascending Expert order; their CPU tail starts with the most routed rows, breaking
ties by ascending Expert ID. Source reads and helper jobs therefore start larger
CPU groups earlier within the existing bounded slot batches. Group offsets are
built after ordering, preserving every original input and output pair. Unrouted
Scan sources remain in the CPU tail after routed groups.

Expert source requests, RAM-tier assignment, seed progress, disk completion and
failure drainage belong to `os/model/experts/source.rs`. Flash supplies Image
parts and profile ranks. PLE submits its selected rows first; once all rows
are accepted, cold Expert reads use free lanes while PLE completions drain.
Successful PLE publication follows its own completions; source failure still
waits for all accepted writers to drain. Activation lends one filled resident
view to composed and captured grouping and adaptive source management. Policy destinations do not
establish that a cache slot has completed its transfer. The adaptive policy
borrows routing counts read-only and returns a decay multiplier; only a
successful hook applies it in place, without a usage mirror or copy.
It borrows the worker's same Swap records, including writing round and VRAM slot,
and returns only changed records. The owner admits those outputs once between
Steps; release/acquire publication and the landed handshake fence slot replacement.

Native binding retains one window view; each round replaces only its inputs and self-commit choice.
Internal consumers borrow those fields with the existing Step lifetime and drainage contract.

CPU Expert inputs are quantized once per CPU-routed row. The first worker to
read a row converts it with the unchanged original kernel; its release word
publishes the shared bytes to the other Experts. Quantization remains on the
original helper path beside source reads and COPY, without a serial layer-wide
conversion. Hidden quantization and output remain private to each worker.
The composition frame charges the shared input bytes and one coherent ready
word per capacity row. The next layer resets those words after every preceding
source batch and helper drains.

Each CPU worker computes at most eight eight-row batches per AP turn under the
original atomic fence and claim protocol, amortizing dispatch before yielding
to shared rings and cache/TLB service. Its source cursor resumes without rescanning
pending entries for every batch. The prompt walk also claims ready CPU batches
while its expert COPY is pending, using the same board and private scratch as
its ordinary dispatch turns. GPU group publication still waits for COPY, and
CPU source drainage still precedes the output transfer and combine. Prompt GPU groups retain each
Expert's full interval; the grouped kernels stage eight rows at a time internally.
Resident and fetched decode outputs are written directly by the GPU down kernel;
only explicitly skipped CPU rows are zeroed by the worker. The layer walk retains
its current batch across Pending AP turns, letting other Instance rings and
platform rendezvous run while CPU/source completion is pending.

The existing `TRACE_STEP` records prefill and window positions, rows, banks,
resident experts and cumulative CPU/source pool time and expert jobs.
Ordinary serving records the existing `ROLE_ROUND_PROFILE` fields at the first
and final output of each Request; `trace` records every round. Composed Flash
windows also report the first sampled token's actual logit as
`sample_logit_bits`. Every native window gathers each sampled logit into its
drained known-token seed cell with the original indexed COPY kernel, after
acceptance and MTP finish. The same Step fence precedes the CPU token-bound
and finite-logit checks; neither output nor Commit publishes on failure.
All builds seed target outputs with -1 to detect a missing sampler write.
These checks retain legal token zero and do not change logits or sampling.
After the Step drains, failed validation still releases its writer and round
references before returning the error, so no returned binding slot remains borrowed.
Opaque captured windows retain their original token-bound validation.
These are sampled
Step intervals, including overlapping GPU/CPU/fill/COPY time, not an additive
TPOT partition or a whole-Request total. The default performance counter wire
still has no per-stage producer; the raw boot log retains these endpoint samples.

The first-layer diagnostic COPYs are removed after the native reset payload
overlap was identified. Original `TRACE_FLASH_STAGE` logs and their site
definitions remain in `results/analysis/20261208-rq5-flash-first-layer.md`.
