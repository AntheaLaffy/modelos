# Models

Architecture adapters consume the public Image interface. Qwen3 validates its
named tensors against the selected Native Image. Flash borrows the original
Graph directory, Program modules, weights, Live and Expert records. Dimensions,
vocabulary, context, layers and state layouts come from those Images.

The catalog records model identities and producer selections. Native checkpoint
producers embed their declared serving envelope in each Image; the Flash
catalog identifies the existing opaque graph Image without repeating its
geometry. Weights stay outside this checkout and the system boot Image.

The canonical tools/build.py attaches selected immutable model disks. It builds
the sole Rust runtime without baking model facts, C tables or device programs.
Activation/Step submission and retirement are owned by Engine. Binding and CPU
command checks are not evidence of a new boot, GPU arithmetic or serving output.

The Qwen3 Program compiler binds dispatchable entries and callable-only device
functions separately from the actual Native Image. Both use the sole CUBIN
loader and retain their actual mappings. `compile_greedy` links a complete
original forward plus token selection; `compile_forward` links an intermediate
prompt chunk and returns hidden state. The resulting `Compiled` retains the
Image, original Work batch, code dependencies and private staging, and builds
one GPU Op in the existing Engine Step. It does not post, advance KV, publish a
Commit or create another owner loop.

`compile_native` consumes the original 0.6B inference Forward and owner-selected
last rows. Its kernel roles bind to the complete selected Image records; an
optional source origin is not required by older records. Actual ELF entry
arguments remain mandatory. The GPU Program recorder links compute runs and
CAB5 copies into one pushbuffer: intermediate producers use distinct signals
and device acquires, and the final QMD alone publishes the ticket's release.
Copy operands retain their actual mappings and reject Object-offset aliases.
`compile_native_forward` uses that same original walk without the gather,
LM-head or sampler, returning `Product::Hidden` for an intermediate chunk.
The native compiler also checks the complete extend extent against current
Work, so a smaller grid cannot silently omit a Request's final query rows.

The original entry shape contracts still apply (8B decode1/16 and bounded
contiguous/packed queries; the native backend's dynamic rows). General batch
partitioning and long-prompt continuation belong to the shared Engine. The
complete Flash forward and real platform upload/readback integration remain
unfinished. CPU-emulated command/fence checks do not qualify serving.

Flash `compile_route` now composes the original device choice and Rows recipe
through the same Program recorder and Engine Device. Policy tables remain
owner-written data; optional sharing only selects the existing recipe. Code,
original runtime functions, private staging, input/output mappings and Work
stay borrowed through drainage. This is one routing segment that the owner
can append to the same open model Step, not a complete Flash forward.

Flash compile_projection binds the selected tensor's actual dimensions and
format. It emits the original BF16 high/low GEMMs, or the original packed-weight
dequantizer followed by its FP16 GEMM. The same retained Program also serves
compile_hc_read (norm, low-rank projections, activation, mix and injection)
and compile_hc_write (write, optionally fused with the following half's
normalization). Tensor extents and physical aliases are checked against their
actual mappings. No stage allocates, posts, polls or selects placement.
These segments still need complete prompt assembly and Expert/CPU-join
stages for a complete Flash forward. CPU checks load the actual original modules and
validate their entry arguments; uploads, payloads, fences and execution are
emulated, so these checks do not establish GPU arithmetic or serving.

Flash compile_gdn reuses that projection lowerer inside one complete GDN
Program: original gates, convolution/history, L2 normalization, short or chunk
recurrence, output normalization and projection. State addresses come from the
same immutable schema decoder and the selected BankBinding's actual leased
Objects and mappings. The Program retains that binding through drainage.
This Op handles one Request's bank; Engine may append independent bank-bound
Ops to the same Step. The Image chunk limit remains mandatory. Actual-module
CPU checks cover both bank0 and a relocated slot through convolution and
recurrence row boundaries. They neither initialize/commit state nor execute
GPU arithmetic. The complete Expert/CPU-join forward and full prompt
assembly remain unfinished.

Flash compile_gdn_half lowers HC read, the complete GDN and HC write/next
normalization directly into one recorder, root and tail release. It validates
that stage consumers name the exact producer views, and retains the selected
bank with the Program. The stage APIs reuse these same lowerers; this adds no
temporary Programs, separate submissions or owner loops. Actual Image CPU
checks cover the complete half at the same row and bank boundaries.


Flash compile_qsa emits the original projections, rotary/normalization, INT8 KV
append, indexer updates, query scoring, selection, attention and output.
compile_qsa_half surrounds the same lowerer with HC read and write in one
Program. Both retain the selected bank and uploaded four-integer query table.
The borrowed schema view shares the existing positional decoder; its page
maps are explicitly initializer data. Dispatch uses the selected bank's actual
device page-table address and complete pool mappings. CPU command checks
follow the actual QMD chain to the consumed CB parameters, excluding inactive
padding left in reused staging. They cover first/open/completed index blocks,
multiple query batches and both canonical and relocated slots.
The original binaries' head/rotary/selection specialization is an explicit
admission contract. Multimodal position-table ownership remains unfinished;
this text path refuses it. No kernel source, arithmetic or benchmark settings
are changed, and these checks do not qualify physical attention or serving.


The Expert lowerers now bind the Image's original MMQ/quantizer table, retain
its first minimum-column-tiles selection and stream-k/fixup rule, and charge
the declared Q8 pitch, tails and fixup extents. The device owner supplies its
compute-unit count; CPU command tests use explicitly synthetic capacity data.
ExpertBlob is bound to one Model, layer and Expert after the owner's faithful,
fenced transfer. Original gather and MMQ/fixup enter one retained Program.
Hidden activation/quantization, the original shared Expert and both combine
forms use these same lowerers and recorder. Consumer parameters, actual QMD
links and tail-only release are inspected through the real command bytes.
These remain stage compilers. Ordered source-to-ring phase copies and H/X
producer/consumer commands now use the same retained Program. The original
CPU Expert mathematics, group scheduling and complete prompt assembly remain
unfinished; no stage or command fixture establishes physical execution.
No CPU fixture transfers an actual Expert payload or qualifies GPU numerical
output. Complete prompt assembly and physical activation are still required.

Native Envelope metadata carries the admitted catalogue key and whole disk
length separately from directory length. Equal-size Images retain distinct
keys. This identity/bounds view initializes no GPU resources and cannot make
an unbound device ready.

Adapter layers are borrowed from the selected forward instead of a fixed
28-entry array. Tape base extents use that same checked layer count. The
original adapter binaries' row/channel specialization remains an explicit
admission bound; this does not make the original specialized training entries
generic or qualify training on the GPU.

Original embedding rows and the PLE key/value/postop/history recipe now use
this same recorder. PLE history is selected through Memory's canonical schema
and actual bank Mapping, with no copy of its schema decoder. The Image's source
catalogue distinguishes logical tensor bytes from physical pack extents; its
exact block table validates source tensor sizes. Graph activation load plans
retain that distinction and reuse the existing read-only disk extent queue.
These remain metadata and CPU command boundaries. Engine's retained Qwen
binding now invokes the original per-Work builders on submit, then uses the
same native Step/Channel and coherent result retirement. Its real boot
activation and automatic input/KV metadata producer are still required;
Flash's complete prompt assembly remains unfinished.

Native model submit now generates original 0.6B token/position/causal metadata
from reserve-owned prompts and existing generation-matched Memory KV token
reservations. It binds the actual coherent input Mapping and original sampler
counter-reset source before invoking the same Program compiler. This neither
allocates/initializes KV nor publishes Commit. CPU inspection of the original
embedding's actual CB0 confirms consumption of this buffer; physical aliases,
initialization, math and releases still need device receipts. The 8B variant now
uses its EXISTING paged serializer on the same submit path. Temporary page,
sequence and layer views are exact charged CPU records beside that wire payload;
there is no second serializer, allocation loop or fixed layer/Request table.
The boot delivers its completed Binding into the same registered Image Instance
through owner::bind_image_activation; physical preparation remains unfinished.

`activation::Model` is the Image-selected activation interface. It validates
the actual tensor schema and backend, supplies model resource/frame requirements
and attaches the original serializer/compiler to fenced resources. It owns no
allocator, transport or polling loop. `runtime::Binding` is the Engine-facing
handoff; rejection returns the original resources. Its loaded variant delegates
to the same architecture compiler and actual GpuDevice through the one Engine
Step. Native Images currently select Qwen3; Graph/Flash needs its complete
execution binding before it can join this interface. Unsupported ports refuse
before a Ready Instance is published. Run the existing `qwen_native_program`
(single-request128) and `qwen_program` CPU consumers via os/Cargo.toml. Real
module loading is CPU work; device math, initialization and fences are emulated.
