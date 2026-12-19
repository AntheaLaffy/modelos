# Qwen3 execution adapter

`Binding::after_model_activation` binds the Image's fenced code/tensors, charged
commands, coherent output, prompts/KV and actual Channel. The same `Binding`
implements the OS model port in the charged Image frame, with execution fields
initialized at construction. OS admission borrows that frame directly as
`&mut dyn Runtime`. Detach returns the drained Channel and restores it on refusal.

`Source` carries either dense `NativeRounds` or hybrid `Rounds`, including
its model reference; `Binding` owns that choice and the compiler resources directly. Dense activation
binds the fixed ForwardConfig, weight addresses and metadata Program once. Each
round fills its row counts, output and causal metadata from the same ownership. Dense launches take shared storage
from the Image recipe; publication resolves model-shaped compiler resources
before recording. Recipes carry config/layer and hybrid graph operand ports
into the same Sequence, with their original ABI offsets and scales. Verification
records physical token rows; Request splits and state slots live in the row
tables and COPY operands, without per-token convolution argument ports.
Its last drained decode encoding stays beside the same storage; exact config
and resource identities permit reuse. It retains no old Work or Version.
Changing shape/phase discards the encoding. Each Step validates current Work,
owns its KV writers and drains before canonical Commit/readback; cancellation
aborts publication. There is no second scheduler or execution loop.

Dense and hybrid demands share one pass-budget loop, retaining each original
shape, query cost and per-Request limit. Their retirement paths share failure
handling and resource cleanup; MTP still collects all device results before Commit.
Checkpoint layout and encoding select the same borrowed state projection.

Linux hybrid execution uses this same preparation, MTP recipe, fenced flight,
acceptance and Commit. `Sequence` records original entries into the CUDA stream
through the driver seam; the serving shape cache retains that command image's
key and COPY port ordinals. Replay patches those COPY nodes from the current
operands, including the growing causal indices. Serial Requests reuse one
slot, so kernel argument address ports keep the same managed allocations.
Both devices seal their Step and retain the same Flight/writers through the
actual fence, then the original Runtime reads and publishes the retired output. No separate target-only
lowering, output read loop or model-side CUDA command cache remains.

After every model's polls and submissions, the owner prepares dense and hybrid
successor rows, COPY operands and immutable Programs in the other charged slot. Hybrid candidate
tokens and original reservation references stay in that slot, accessed through the lease's
extra CPU alias. Candidate storage initializes each live cell before borrowing it,
without clearing the unused suffix. The predecessor's admitted passes
supply the successor's MTP capacity; actual tokens and acceptance tables are
filled at seal. Preparation never claims a writer
or changes the preceding Step's input frame. Seal patches returned decode tokens,
adopts those references and claims KV writers through the shared
device handoff. One admitted slot uses the same path serially. Workspace layouts
remain cached per `(rows, prompt)` in the original preparation. Each metadata batch
borrows the shared KV Mapping once; Port/Rounds retain it through the Step fence.

After the device fence, sampled tokens are read and validated once into the
caller's output scratch. The entire batch must pass before Commit, which consumes that approved completion;
the owner publishes scratch only after retirement succeeds. MTP uses the same readback.

NativeAcceptance charges VRAM descriptors and a separate coherent CPU source
through Memory/Space. One CAB5 prefix and device acquire restore descriptors
before the dependent compute root; GPU descriptor immutability is not assumed.
Dedicated sampler preparation precedes compute. Contiguous final rows are
head-input views; strided prefill retains its original gather. Dense single
outputs run the final layer output projection, post-norm and FFN only for their
last row; hidden-only chunks stop that layer after attention. KV writes still
cover every input row. Causal inputs
have a charged VRAM destination and coherent producer. Admission builds the
reservation's single ABI index view (dense u64 or hybrid u32) in the retained
input Mapping; adopting a shared prefix refreshes that view through Runtime.
Steps copy each Request's effective prefix without rewriting its unused capacity.
Restoring a Version leaves the reservation's slot mapping unchanged. CPU metadata
projects slots from the reservation directly. The Program
publishes the whole reserved index view on first single-Request use or when its
Request/table address changes; only hybrid refreshes current row indices. Multi-Request
CSR tables copy nonempty prefixes directly from those views and append immutable sink zeros; fresh multi-Request prefill emits no COPY for empty context.
Single-Request hybrid drafts reuse the target's published index table; only
multi-Request drafts need another COPY to select each Request's index bank.
Cancellation or failure drops the retained table identity. The sampler's counter
reset COPY reads the activation owner's immutable zero page. Reused encodings
refresh COPY operands while preserving release/acquire dependencies. Consecutive
rows requested for host sampling share one logits readback COPY and acquire;
unrequested rows remain outside each transfer. Hybrid verification combines
readbacks only when both selected logits and host output rows are adjacent.
Unchanged fenced descriptors reuse their device image; changed ports retain
the required upload. CPU/emulated checks qualify this
new operand path until its physical first-use receipt.

Dependencies are the OS Image, GPU/Program, Memory and Step traits. Run
`qwen3`, `qwen_metadata` and `qwen_native_program` via `models/Cargo.toml` in
the canonical Cargo target. CPU fixtures emulate math/MMU/releases. Actual
guest receipts and reference observations are in
`docs/reports/native-request.md`; CPU checks supply no timing qualification.

The existing deferred prepare record includes `requests` and `logical_rows`
after owner normalization. These describe the actual Work slice compiled into
that Step, independently of host client concurrency or padded kernel tiles.
They are observations, never admission or completion gates.

Automatic-owner CPU coverage includes admission during an in-flight Step,
then mixed decode/prefill and final transport release for every Request.
The original native causal ABI requires leading decode rows. A failed prepare
flushes its deferred records because that Request cannot reach normal retirement.

The actual-Image CPU owner fixture also covers 128 unequal short prompts and
32 output publications per Request. It sizes metadata from the same Image/KV
capacity calculation, validates one full-cohort publication and final release,
and emulates math/MMU/fence values. Physical request-file checks separately
record actual completed shapes; no qualified reference is invented for them.

Sampled batched prefill retains one COPY port per contiguous run of selected rows.
Replaying the same geometry, upload count and run count patches each source, destination and
byte count, including when run lengths or query lengths change within the original
extend kernel's 64-row launch tile. Different run counts, scalar row/output counts
and decode prefixes select distinct recordings. The Step slot charges
and reuses the temporary port/operand storage. Decode and single-request tails
retain their direct hidden-row views. The actual 0.6B recorder test changes the
row selection while alternating both binding slots and checks Program reuse.
Hybrid draft copies and gathers reuse the target sample's staged row offset;
preparation and recording do not sum earlier Request counts again.
Hybrid verification also binds convolution restore/snapshot COPY ports; changing
the previous accepted column leaves the retained Program unchanged. Fresh
Requests omit restore COPY ports; the restore count selects the command geometry.
First-use GDN clears bind COPY ports; their count selects the command geometry,
while their positions in the batch and Request slots only update operands.
Non-verifying prime token handoff uses a COPY port: the target sample's low u32
at the prompt boundary, otherwise the staged next prompt token stays in place.
The key retains draft matrix sizes and pass/sample presence because those change
original kernel launches. Dense keys retain row/output counts, the effective
decode prefix and extend tile count for the same reason. Dense preparation
collects the decode prefix, maximum extend and sample presence in its row pass.
Hybrid recording binds operands in the graph's fixed-size stack table; each
stage borrows it without a temporary heap allocation.
Dense head selection uses the row total to recognize contiguous last rows.
Hybrid preparation assigns reservations and totals index lengths in its row
pass; template-key dimensions share one pass instead of rescanning the work.

The `actual_image_06b_http128_waits_for_the_original_kv_pool` CPU fixture
uses the Image's initial physical token capacity rather than allocating its
whole cohort demand. It submits the Image's full HTTP cohort, retains refused
wires and lets real owner/compiler/Memory releases admit later waves. For
128-token prompts and 128-token budgets it completes 128 Requests / 16384
output events, with emulated device math, release words and MMU. This proves
backpressure and reservation reuse, not physical KV expansion or GPU B128.

State geometry accepts an owner-selected physical token capacity up to the
Image ceiling; the initial allocation remains one sequence. Enlarged KV stride,
metadata and slot count come from the same model recipe. The actual-Image CPU
fixture binds a pre-reserved 32768-token backing, completes 128 original-length
Requests through chunked automatic prefill and publishes all 128 together, with
emulated math/MMU. At Request release, a deferred fenced-peak record retains the
largest actually published Step even if the finite per-round ring lost its
lines. It adds no per-token UART or shape gate.

The existing Runtime checkpoint port selects SAVE or a fresh RESTORE target
from actual KV reservations, layer banks and consumed-input history. It is
available only between drained execution Steps. The model writes opaque
schema/regions using the complete KV range retained by activation, including
its mapped tail after growth, without searching the submission Mapping list.
It writes into caller-owned buffers; it allocates no snapshot, posts no
copy and publishes no prefix entry. `qwen_snapshot` and the bound-Image codec
case in `qwen_native_program` cover the projection. The serving provider delegates transfers to its existing Image/Engine service.

Qwen can select an earlier immutable append prefix, deriving its history from
the exact owned prompt. The full producing Version remains frozen through
SAVE; RESTORE projects a fresh target's own private slot addresses. The Engine
now wires these ports to its original RAM transfer/Step and radix service.
Physical RAM reuse and disk tier remain separately qualified in job records.

MTP acceptance, promotion, metadata selection and draft token/hidden handoff
run in the same GPU Program and retire at its one fence. The Step owns every
metadata snapshot and output bank. Prime promotion leaves accepted convolution,
recurrence and hidden state in canonical slots. Successor preparation and retired
publication use those slots directly; a verify without a prime retains its
accepted column for the next restore. That pending selection keeps even a
single-token target on the verification path until its state is restored.
Each draft samples one tail row: the original
index-select gathers its accepted last hidden row before the original one-row
head, logits conversion and argmax. Padded draft rows still run the MTP block
and retain their hidden outputs for the second pass. Each draft output bank
contains one proposal, independent of the target's accepted length.
The serializer writes shifted known tokens and
the final next/draft token directly. Draft index COPY reads the Request's original
ids bank through its retained Mapping; readback holds the metadata prefix and
output banks. Without verification, the Step reads the
target sample bank directly in Request order; only verification gathers the
accepted last column into the next-token bank. Its argument table binds Request state,
convolution row indices, sample ranges and metadata banks; COPY ports bind
hidden transfers and sampled prompt tails. Changing the row distribution
within the same target/draft shape reuses the recording. Draft kernels retain
the allocated padded shape while query tables keep their real live rows and
padded StoreKV indices remain sink zero. Target split-K attention uses the next power-of-two capacity of its staged CTA
count, capped at the charged table extent, instead of launching the full maximum
split capacity for every physical row. The capacity is part of the retained
Program key; original validity and merge tables remain unchanged. Drafts retain
their padded bound across device-selected keep counts. Prompt chunk/launch
dimensions still select distinct shapes. The actual 27B Image fixture compares fresh recordings
and retained replay byte for byte in both Step slots; it emulates GPU/MMU and
establishes no device performance result.

The Linux CUDA adapter binds the same `Binding`, `Inputs` and preparation slot.
The original Instance owns admission, prompt chunking, output progression and
transport release. Hybrid preparation records target/draft ports through vendor
capture callbacks. Seal claims writers before the Device launches and fences it;
the common Runtime validates readback and commits its reserved inputs.

Dense preparation reports GPU failures through the shared core conversion;
the caller logs stage 6 and template retention logs stage 64.
The four-Image retained-shape fixture also runs with no optional RAM cache share:
new Program sources remain charged execution Objects, including across both slots.

Dense metadata totals query rows and context indices in one scan. Hybrid
prompt planning writes the retained request table directly from Work, combining
its shape totals with that write. Decode avoids constructing an unused prompt
request table; the argument-range iterator is consumed once when filling ports.
These changes preserve the existing device tables, copies and recorded Programs.
