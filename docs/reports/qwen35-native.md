# Qwen3.8-27B NVFP4 native bring-up

The checkpoint is `RadixArk/Qwen3.8-27B-NVFP4`, retained once at
`/local-nvme/models/qwen3.8-27b-nvfp4`. The accepted uninstrumented SGLang
baseline remains `bench-qwen38-27b-nvfp4-sglang-1794876402208524291`.
This report records implementation inputs; it changes no benchmark settings
or paper claims.

## Original execution capture

`bench-qwen38-27b-nvfp4-sglang-capture-r1` completes on `6d36ba9e` using the
accepted stock launcher with the existing host observer and optional
Triton/PyTorch hooks. The single paired repeat at 128/128 B1, 2048/128 B1
and 128/128 B16 completes all 18 production streams at 128 output tokens
each. Each matches its independently obtained same-shape SGLang reference;
paired token mismatch rate is zero. This is SGLang against itself, not a
native ModelOS comparison. The normal closed-only reference-pool collection
also runs. Peak supervised process-tree RSS is 36,115,951,616 bytes under
the unchanged guest-worker budget of 36,507,222,016 bytes and separate host
allowance of 8,589,934,592 bytes.

The raw capture retains 95 modules, 325,720,128 module bytes, 136 Triton
launch classes and 506 distinct driver-launch classes. All 506 resolve to
original module entries with matching parameter layouts; module-dump gaps
and other observer gaps are empty. The raw CUPTI stream has 5,303,077 events.
No GPU kernel is authored or altered.

Three instantiated decode templates have 998 kernel nodes each, for batch
sizes inferred as 3, 2 and 1 from the original GDN operands and launch grids.
The batch-3 and batch-2 templates additionally contain 128 and 16 copy nodes;
these copies are not described by the Python kernel-node observer. The
existing C observer retains its own copy and dependency records. The Python
observer reports no graph-inspection error.

**Attribution limit:** the guest's cached filesystem view kept the observer's
phase at `startup` while the host updated the shared phase file. Thus these
launches cannot be assigned to individual request phases from their phase
labels. The inventory excludes startup graph replays from its request-level
selection, so it reports zero selected replayed kernel classes even though
all three original templates are present. Raw graph-launch records contain
769 batch-1 and 1,397 batch-3 launches in total; this includes warmup. No
request-level timing or kernel-count attribution is claimed.

The original templates and Triton metadata establish the next ABI work:

- 48 GDN blocks use a fused projection-unpack/causal-convolution kernel,
  BF16 rows, FP32 recurrent state and an RMSNorm/swish gate. The original
  recurrent kernel accepts distinct input/output state pointers, although
  SGLang binds them to the same allocation here.
- 16 full-attention blocks use fused Gemma QK normalization, partial rotary
  position encoding and gate extraction, FP8 KV storage, FlashInfer attention
  and gated output.
- Dense MLP and the output head use the original FlashInfer SM120 NVFP4
  block-scaled GEMMs. Attention projections use FP8 entries; GDN's small
  B/A projection stays BF16.

Flash's existing GDN builder uses Strata's different tensor layouts and state
contract. Its entry serializers cannot be applied to SGLang's BF16/F32 GDN
entries unchanged. Both architectures use the same OS cubin loader,
`KernelBinding`, `Sequence`, mappings and Step owner.

Raw evidence and inventory remain under the job directory. The next steps
are typed native argument construction, the architecture's tensor/state
binding and Image production, followed by one original-output comparison.
No native 27B Image or completed native request is qualified yet.

## Native GDN decode construction

The new `models/src/qwen3_5` module builds the original SGLang convolution,
packed recurrence and gated RMSNorm calls over owner-provided Mapping views.
The source decoder joins the recorded Triton function and tensor views to
its witnessed launch and actual ELF parameter table. A 708-byte fixture
retains the original B3 inputs and all three parameter banks.

Five scoped CPU cases pass, including the original-ELF case: the builder
reconstructs all 272 parameter bytes, grids, blocks and dynamic shared sizes
exactly; relocated B16 inputs produce the expected row grids and distinct
recurrence Version pointers; short state fails before any call is appended;
a recorder refusal is propagated. These cases emulate mappings and establish
no device execution or B16 serving. The initial host compile found a fixture
using the wrong error enum member; a forward commit fixes that test.

Image production also needs the original loader's transformed weights and
scale layouts. The source-export observer streams named text-model tensor
storage after `ModelRunner.load_model` returns, preserving physical bytes,
strides, source addresses and aliases. Four CPU export cases cover transpose,
slices, aliasing, disjoint payload spans, empty selections and the actual
loader-return observer seam without initializing CUDA. Together with the
existing capture cases, nine Python cases pass in 0.084 s. The source scene
passes its official dry-run. No transformed tensor export or native model
Image is qualified until its guest receipt is read.

## Original transformed tensor inputs

`bench-qwen38-27b-nvfp4-source-r1` completes on `084cfb1f`.
The original loader exports 2,186 named text-model views over 1,379 physical
storage extents, totaling 20,223,340,548 payload bytes. The manifest is complete
and no tensor-export error is present. Aliases such as `weight_scale` and
`weight_scale_interleaved` share payload offsets. Transposed FP8 projections
retain their original strides, and precomputed Gemma norm weights and FP8
alpha tensors are present. The payload is raw original-engine evidence,
not a second model Image.

The 128/128 B1 production stream completes all 128 tokens and matches its
paired original SGLang reference, with zero token mismatch. The coherent
job share fixes phase observation: graph replays are labeled `startup`,
`reference-128/128-B1-R0` and `production-128/128-B1-R0`. Peak supervised
process-tree RSS is 36,019,978,240 bytes under the same 36,507,222,016-byte
worker budget and separate 8,589,934,592-byte host allowance.

The original SM120 NVFP4 launch has a 2,304-byte CUTLASS parameter object.
Its shape, mainloop TMA records, epilogue and scheduler must be described
from the installed headers before runtime construction. The raw object also
contains uninitialized host padding; pointer-like words alone cannot identify
its live GPU operands. Image binding uses source layout and original tensor
views, not a scan that treats every pointer-like word as a device address.

## Native FP8 projection construction

`qwen3_5::linear` now constructs the original static FP8 quantization and
single-row SM120 GEMV calls. It uses the source argument order
`(output, input, weight, alpha)` and the original per-tensor alpha object.
Quantization retains the source's same row stride on both input and output;
its B16 CPU case verifies the actual strided output extent. The architecture
shares one call frame/recorder interface with its GDN tail.

All 128 FP8 projections in the production-replayed B1 template bind their
weight, input-scale and alpha tensors by original identities: 384 named
source bindings. They comprise 48 linears with K/N 5120/16384, 64 with
6144/5120 and 16 with 5120/14336. Dimensions and tiles are read from the
original demangled template specializations. The native builders reconstruct
all 256 quantization/GEMV calls, 11,264 parameter bytes, grids, blocks and
shared-memory sizes without differences. This is argument reconstruction;
it does not establish native inference or batched GEMM performance.

Ten distinct Rust CPU cases cover this step and the shared GDN call-frame
change: five GDN and five FP8, including the retained original-CUBIN cases
and the complete FP8 bank. The final FP8 subset takes 0.62 s, and the
freestanding check passes in 1.73 s. Earlier FP8 subset runs overlap and are
not counted again. The decoded source bank remains under the source-export
job as `fp8-bindings.bin` and `.json`.

The first host CUTLASS layout build reaches its linker, which reports missing
CUDA runtime references retained by installed header definitions. Its raw
failure is preserved under `qwen35-blockscaled-layout-r1`. The corrected
build links the existing matching runtime and retains a named failure receipt
on any further compiler refusal. No new device function is written. The
retry's actual layout result is pending.

The streaming source inventory completes under a 2 GiB per-process virtual
limit: 1,210,422 raw events, 91 modules, 325,505,736 module bytes and 477 launch
classes, with no unresolved identities, dump gaps or graph inspection errors.
It selects 52 distinct replayed kernel launch classes at reference/production
phases. This count groups repeated layer entries and is not the 998-node
per-template count or a per-request GPU timing.

The second host SDK layout probe completes successfully: the original
blockscaled parameter ABI is 2,304 bytes, aligned to 128 bytes. Inspection
against the captured symbols then identifies a type mismatch in that probe:
its tile is 128/128/256 with swapped operands, whereas the actual B1 graph
uses 128/32/128 swapped for gate-up, 128/32/256 swapped for down, and
128/128/256 without swapping for the head. The preliminary probe has not
been used in a native launch. A corrected observer instantiates all three
actual types and reports primitive dynamic fields separately from padding.

`qwen3_5::blockscaled` binds the six explicit input, weight, input-scale,
weight-scale, alpha and output operands through the existing Mapping and
Program interfaces. The source consumer selects the original type by its
demangled specialization and joins model operands to the post-load tensor
manifest. It preserves source-defined live parameter fields, removes host
padding and unused source-C/workspace data, and normalizes the six addresses
before Image use. Geometry remains the selected original specialization;
this component does not establish an arbitrary-row or B16 GEMM. The corrected
SDK compile and complete original bank comparisons are pending. No native
27B Image, request or timing is qualified yet.

The source symbol decoder observes 64 gate-up entries with seven stages,
64 down entries with three stages, and one head entry with two stages.
Two scoped host metadata cases pass; the Rust original-bank test target
compiles in 3.62 s. The actual freestanding check with the canonical kernel
flags, build-std and `kernel` feature passes in 0.99 s. Two preliminary
commands omitted build-std and then the kernel feature; their failures are
retained in the lane logs, and no source change was made for them. The three
original-bank CPU cases await the corrected SDK layouts and decoded bank.

The corrected third SDK probe completes successfully. All three compiled
types match their captured stage counts and shared-memory sizes. Each type
has 900 source-defined live bytes and 1,404 omitted padding/unused bytes in
its 2,304-byte parameter object. The retained source bank is 631,596 bytes,
covering every 129 B1 FP4 call and 387 named weight/scale/alpha joins.

Three CPU cases pass in 0.47 s after 0.65 s incremental compilation: all
297,216 normalized original parameter bytes and launch dimensions match,
every specialization relocates its six operands through real Mapping views,
and short views or malformed metadata are rejected before recording.
Normalization deliberately excludes host padding and unused source-C and
workspace fields; this is not a literal comparison of those uninitialized
bytes. No GPU execution or native model result follows from these CPU cases.

The original FlashInfer/TensorRT-LLM source defines the remaining NVFP4
quantization arguments. The B1 graph has 81 plain BF16/E4M3 quantizers and
48 fused SiLU/mul quantizers. The architecture now serializes both ABIs
through its common call frame, with source padding and per-expert mask/scale
extents. The fused input consumes both halves of the gate-up output; a dense
mask stages the row count, as SGLang's Qwen2MoeMLP implementation does. A
source decoder joins quantized values/scales to the immediately following
GEMM and original global-scale tensor. Original-bank and larger-row CPU
checks for these new calls are pending; no native inference is claimed.

All 129 quantizer outputs and scale buffers resolve to their following
original FP4 GEMMs in graph order, and all non-null global scales resolve
to exported text-model tensors. The retained source bank is 26,004 bytes.
Three scoped CPU cases pass in 0.27 s after 1.44 s compilation, covering
all 6,900 original parameter bytes and launch dimensions, sixteen-row plain
quantization with padded columns, and fused gating with two expert masks and
scales. Parameter differences are zero. The freestanding check passes in
0.92 s. These are argument and Mapping-bound checks; they do not execute
quantization arithmetic or qualify native B16 serving.

The cached generated FlashInfer config for this model is available in the
existing stock-engine cache. It defines the actual BF16-query, FP8-KV
`PagedParams` used by all sixteen full-attention layers. The same host layout
observer can now read that exact header and report each pointer and scalar
member, without copying the generated source or writing a device kernel.
The actual attention-layout compile is pending.

The second attention-layout attempt completes. The initial attempt refused
the host pointer-field formatting expression; the forward fix uses an
explicit standard trait before formatting, and the failed receipt remains.
The original generated `PagedParams` is 384 bytes, aligned to eight bytes.
Its five-word fast divisor contains the original CCCL divisor, multiplier,
add and shift words followed by FlashInfer's divisor. Recompiling with the
original vendored CCCL changes none of the three FP4 layout records.

The architecture now builds this attention ABI and its original split-KV
merge from geometry and owned Mapping views. Query, cache, plan, partial
output and LSE spans are explicit. The model remains responsible for plan
contents, KV reservation identity and retention through completion. The
original `DefaultAttention<false,false,false,false>` disables custom-mask
and ALiBi fields; its unused source ALiBi pointer and host padding are
omitted from normalized references. This is a typed argument builder, not
a native plan writer or complete architecture runtime. Its original-bank
comparisons and larger-row CPU checks are pending.

The original attention bank contains all sixteen adjacent attention/merge
pairs (14,988 bytes). Their source capacities are 103,708 KV tokens plus
the source pool's guard page and an 8,192-token context. Each attention
object has 349 selected bytes and 35 omitted bytes (11 padding, 24 disabled
pointer bytes). All sixteen source ALiBi pointers are disabled by the
actual compiled variant and absent from runtime packets.

Four scoped CPU cases pass in 0.08 s after 0.25 s incremental compilation.
All 7,104 normalized attention/merge parameter bytes and launch dimensions
match. The other cases cover the source fast-divisor consumer at integer
edges, relocated sixteen-row bounds, and direct output with optional plan
arrays. The first test compile needed an explicit fixture index type;
that failure is retained, and the production builder was unchanged.
Conservative source spans and these CPU cases do not inspect GPU plan
contents or qualify native inference.

`qwen3_5::plan` now stages request, query/KV indptr, tile, split-output and
merge tables from the model's retained sequences. Both direct and split-KV
paths use the original kernel indexing. The owner supplies coherent mapped
CPU aliases and retains each KV reservation; the planner allocates nothing
and makes no scheduling or placement decision. All sequence and destination
bounds are checked before any table changes. Its semantic CPU cases are
pending.

Three planner CPU cases pass in 0.00 s after 1.17 s compilation. Uneven
requests produce the exact expected query/KV/tile/partial/merge tables for
direct and split paths. A bad page in the later request, short destination
or zero chunk size leaves every old word unchanged. No GPU plan has yet
executed natively.

The remaining B16 linear ABI gap needs original source observations: stock
serving capped at three requests does not expose B16 FP8 GEMMs or B16 FP4
TMA descriptors. An offline post-load producer now calls each distinct
original loaded linear method at sixteen rows, captures its graph and
retains the input and two output samples. It records current tensor names,
shapes, strides and addresses. The existing static-weight export remains
native Image input; this probe does not export those weights again. This
defines no GPU arithmetic and changes no model
method or baseline setting. The extraction scene serves no measured HTTP
requests; stock initialization/readiness and the source manifest are distinct
receipts. Seven scoped Python cases pass in 0.040 s (three producer cases
and four existing tensor-export cases). They check original method selection,
actual tensor strides and the loader-return callback, without a CUDA context.
The official scene dry-run passes. The new architecture's freestanding
check passes in 0.99 s. Actual B16 source extraction remains pending.

The B16 extraction completes on `48683c38`. Seven original method graphs
cover FP8 5120/16384, 6144/5120 and 5120/14336; BF16 5120/96; and NVFP4
5120/34816, 17408/5120 and 5120/248320 (K/N). Each takes sixteen input rows.
All 5,187,072 output elements agree between the two original runs; no
nonfinite value appears. The 22,321,152 bytes of input/output samples remain
in the job. All 34 representative tensor views join the prior source export
by name with zero shape/stride/dtype/span changes; addresses belong to the
new process and are not reused as native addresses.

The inventory has 609,519 raw events, 90 modules (325,474,000 bytes), 54
Triton and 326 driver launch classes, with no unresolved identities, dump
gaps or graph errors. B16 FP8 uses original cuBLAS FP8 XMMA entries with a
736-byte parameter ABI; the BF16 projection uses the already-supported
360-byte WMMA and split reduction. FP4 retains the 2,304-byte original TMA
ABI. The measured HTTP loop lists are empty as intended; stock startup
still performs its own readiness/warmup activity. No request or timing
qualification follows from this extraction.

Peak tree RSS is 36,059,389,952 bytes against the unchanged worker budget
36,507,222,016 bytes and separate host budget 8,589,934,592 bytes. The
framework records RSS-watchdog enforcement after its cgroup operation
reports busy, rather than a kernel-enforced memory limit. Frontend,
inventory and the explicit source manifest all complete successfully.

The three B16 FP4 linears all select the original normal-operand
128/128/256 tile, stage count two. Their operand decoder now shares the
existing source-layout serializer, using the post-load representative graph
and current tensor identities. The native template binder is unchanged;
original-bank comparisons at sixteen rows are pending.

Each B16 FP8 graph also contains one CUDA memset node. The observer currently
records its node type but no destination, value or extent. This is an
identified capture gap despite the absence of graph API errors. Those three
nodes need their original parameters before the native FP8 program is
composed; no unknown node is treated as a no-op.

The same native FP4 binder reconstructs all three B16 packets (6,912
normalized bytes) and plain quantizers (156 bytes), without differences in
arguments or launch geometry. Three FP4 CPU cases pass in 0.01 s and the
one affected quantizer case passes in 0.01 s. Fresh in-memory reconstruction
of the old B1 banks still equals their retained 631,596-byte FP4 and
26,004-byte quantization files, with zero byte differences; none is rewritten.

The graph observer now reads `CUDA_MEMSET_NODE_PARAMS_v1` from the original
driver API: destination, pitch, value, element width, row width and height.
It retains logical payload bytes and pitched span separately. The actual
GPU readout is pending. Original FP8 kernel disassembly and ELF metadata are
retained in the extraction job: both used XMMA variants are SM120 code with
parameter-bank base 896 and extent 736 bytes. No new kernel is written and
unused host fields are not classified by scanning for pointer-like values.
The observer also records the original driver's allocation-range lookup for
that destination, including its status; a failed optional range lookup does
not invent an allocation or alter the graph. Raw disassembly constant-load
evidence names six operand fields (input, weight, two output references and
two scales). Workspace/global-address def-use and native FP8 binding remain
unqualified. Five observer CPU cases pass in 0.607 s; the targeted FP8 scene
dry-run passes. The range-read extension's scoped case passes in 0.561 s;
it overlaps that five-case observer run. The targeted GPU readout remains
pending.


The targeted FP8 source job `bench-qwen38-27b-nvfp4-fp8-graphs-r1`
completes with three graphs and 573,440 output elements. Two original runs
agree exactly, with no nonfinite values. All three memset descriptors and
allocation lookups succeed. Their zero-fill footprints are 1,024, 960 and
896 bytes within the original 40 MiB workspace allocation. Inventory records
607,942 events and 90 modules (325,474,000 bytes), without unresolved
identities or graph errors. Peak tree RSS is 36,055,973,888 bytes; enforcement
remains the recorded RSS watchdog, with the same worker and host budgets.
No measured HTTP loop or native inference ran.

`qwen3_5::fp8_matrix` binds the two original SM120 XMMA specializations using
736-byte model-private templates. Original SASS literal constant reads select
295 live bytes; ELF parameter metadata agrees with the graph observer. Nine
verified address sites bind current input, weight, output, scales and three
workspace references. Integer strides and packed dimensions remain scalars;
441 unread padding/unused bytes are zeroed. The source decoder retains each
original SASS and command alongside its 6,084-byte bank. Original allocation
bounds anchor all workspace addends. A retained immutable zero source and
the common ordered Program copy reproduce each reset before the original
GEMM. This adds no GPU kernel, allocator, queue or runtime.

Three CPU cases pass in 0.01 s after 1.84 s compilation: all three matrix and
quantizer packets (2,376 bytes) and launch geometries match with zero
differences; relocated operands and reset spans match; malformed metadata
and short operands refuse. The byte comparison normalizes unread padding
on both sides. CPU copying of a guarded zero footprint checks only that data
flow, not CUDA execution. The freestanding kernel-feature check passes in
2.63 s. Native GPU execution and inference remain pending.


The original KV-store ABI is the public 104-byte `StoreKVCacheParams` in
SGLang's `kvcache.cuh`: five pointers, four independent byte strides, an
index element stride, batch size, slot limit and reserved sink. Native
`qwen3_5::kv_store` binds retained owner views; the same KV reservation stages
indices in range. The original kernel performs the copy and assertion.
All 16 source calls (1,664 bytes) and launch geometries match; the 4,748-byte
source bank retains ELF joins. Two CPU cases pass in 0.03 s, including sixteen
rows with unequal key/value strides and short/overflowing views.

`qwen3_5::gate` reuses the shared cuBLAS factories. The shared GEMV gains an
explicit original 128-thread/32-lane entry; its existing default 64-thread
path remains byte-identical in its scoped geometry case (0.00 s). All 48 B1
gates match 7,296 argument bytes. The B16 gate uses one original WMMA plus
split reduction, matching all 584 normalized bytes and both launches. Two
new CPU cases pass in 0.09 s on the B1 bank; the same source-comparison case
passes in 0.00 s on the B16 bank, rather than being counted as a third test.
The split test checks actual partitions when requested splits differ and
rejects a short owned workspace. Freestanding check passes in 1.03 s.

Inspection of the three retained GDN decode sources and their recorded
constexpr sets finds no batch-size/BT specialization. Convolution takes a
runtime row grid with a compiled slot bound of 19; recurrence derives the
row from program ID divided by 48 heads; gated norm takes runtime M. Thus
sixteen rows require those runtime grids and sufficiently sized state, not
a fresh batch-size kernel. The native producer must retain the compiled
19-slot bound or compile unchanged upstream code for a different bound.
This source fact does not qualify GPU math or native serving.


`qwen3_5::transform` builds the original fused Q/K Gemma RMSNorm, partial
MRoPE and gate-deinterleave packet (128 bytes), plus the original attention
sigmoid gate (48 bytes). The original constexpr set fixes head dimensions,
weight shift, epsilon and activation; token rows and seven strides are live
arguments. Positions use three axes and a retained original axis map/cache.
All 32 serving calls (2,816 parameter bytes) match arguments and launches.
The 8,972-byte source bank joins every Q/K weight, cache and axis-map pointer
to the static tensor export and checks each original ELF ABI.

Three CPU cases pass in 0.06 s after 0.67 s compilation, including sixteen
rows with strided packed projections and all ten short-view refusals, and a
strided head gate with in-place output. A forward bounds addition preserves
the original Q/K entry's signed-32-bit row-stride arithmetic; the repeated
three-case result remains 0.06 s and is counted once. The freestanding check
passes in 0.95 s. These are native packet/source-contract observations,
without native GPU math, Image activation or inference qualification.


The next host preparation selects 36 witnessed entries in 33 original
containers (112,798,736 bytes), covering 1,018 graph observations across the
serving and both sixteen-row extraction jobs. Its plan contains source paths,
entry names and declared parameter coordinates, without captured argument
values or VAs. The new host decoder uses the existing `Cubin::kernel`,
`entry::requirements` and `entry::template` paths, including the existing
CUDA constant-bank environment fields. It reports every named native refusal
and ABI difference in one run. The scoped example compiles in 2.58 s;
actual original-module preparation is pending. This does not resolve/link
module imports or exercise mappings, GPU work or model activation.


Host native entry preparation completes: all 36 witnessed entry/container
pairs in 33 containers are accepted by the same `Cubin::kernel`,
`entry::requirements` and `entry::template` used at runtime. All 15,964 declared
parameter bytes agree with the observer ABI; there are zero native refusals
and zero ABI-coordinate differences. The compiler takes 0.16 s. The result,
per-entry resources and log remain under `qwen35-module-inputs-r1`. This checks
constant-bank preparation, including the FP8 pre-parameter environment, and
does not qualify import linking, actual mappings, module upload or GPU work.

`qwen3_5::norm` reuses a factored shared 52-byte CuTe norm serializer. The
existing Qwen helper keeps its prior launch policy. The hybrid architecture
supplies the original specialization's two rows per CTA, 128 threads and
20,496/40,976 shared bytes for RMS/residual norm. All 129 original calls
(6,708 bytes) and launches match. Two CPU cases pass in 0.18 s after 1.23 s
compilation, including sixteen and seventeen rows and short residual views.
Four affected existing helper cases pass in 0.02 s after 0.58 s compilation.
The source bank is 20,136 bytes; no norm arithmetic has run natively yet.


`qwen3_5::pointwise` composes the original PyTorch BF16 division, E4M3
conversion and SGLang FP32 logit cast. The divider reuses the shared original
IntDivider serializer. Its OffsetCalculator supports one coalesced dimension
or two strided dimensions; a strided V input can write dense BF16 scratch
before conversion, preserving the original intermediate BF16 rounding.
Active dimensions, data pointers and runtime dtype tags are reconstructed;
inactive arrays, empty functors and padding are zero. Original conversion
SASS confirms its one-byte empty functor is unread. Every KV scale resolves
to a loaded FP32 model tensor.

All 65 source calls (21,808 normalized bytes) and launches match. Three CPU
cases pass in 0.08 s after 0.68 s compilation, including sixteen strided V
rows with exact logical byte offsets, and dense/strided sixteen-row logit
outputs. The affected existing tensor-divider case passes in 0.00 s.
`qwen3_5::tensor` then reuses the original shared SiLU and embedding
factories. All 17 calls (1,696 normalized bytes) and launches match. Two CPU
cases pass in 0.02 s after 0.63 s compilation, including both gate/up halves
and sixteen embedding output rows. The four affected shared helper cases
pass in 0.02 s after 1.31 s compilation; they overlap the earlier norm
regression cases. No GPU arithmetic or inference is qualified by these runs.


The common native directory now accepts opaque immutable byte extents
(dtype 2, zero arithmetic rows/columns). Models retain dtype/rank/stride
interpretation. BF16/F32 encoding stays unchanged; the same `NativeBinding`
uses exact file extents and retained mappings. One scoped CPU case passes
in 0.01 s after 0.19 s compilation: bytes are preserved, opaque data cannot
be interpreted by the old Qwen tensor schema, and unknown kinds refuse.
An initial fixture borrow error was fixed by retaining scalar coordinates
rather than the borrowed Tensor; its compiler log remains. This is a generic
Image interface change announced before editing `os/image/mod.rs`.


The hybrid Image producer now packages original static data with the common
native v3 header/directory and module path. Model-private `MOSHYB01` metadata
carries 2,186 scalar/strided views, 1,379 physical extents, 48 Gated DeltaNet
and 16 full-attention layers, the original 19-slot convolution bound and nine
address-free FP4/FP8 templates. Within-page alignment and original aliases
are retained. The original export coalesces its shared 64 MiB RoPE cache with
a neighbouring FP8 weight; the producer moves that entire 98,566,144-byte
physical interval to the second constant bank. No tensor data is duplicated.
The first plan incorrectly assumed an exact cache-sized extent and failed
before writing an Image; the coalesced-interval layout fixes that assumption.

Identical original containers are compared as bytes and shared. The plan has
32 kernel entries and the two existing original libcuda callable modules,
using 32 distinct containers. The driver functions are explicitly separate
producer inputs from the witnessed SGLang kernels. Native module relocation
is still pending. Catalogue key 4 names this checkpoint and charges sixteen
rows, 131,072 KV tokens and the model's stated 8,192-token context; these are
native capacity choices, without a change to baseline settings.

Two scoped producer/publication CPU cases pass in 0.001 s: aliases, scalar
rank and strided spans retain their coordinates, coalesced input bytes survive
the actual common-header writer, and it publishes exactly one model Image.
The original-source metadata case passes in 0.35 s after 1.17 s compilation:
all 2,186 views, 64 layer kinds and nine template bounds parse through the
same native Rust interfaces, with zero coordinate differences. Truncated or
malformed metadata refuses. The freestanding kernel-feature check passes in
2.73 s. An initial host decoder compile error converting the GPU error type
was fixed by formatting its named class; its log remains.

The sole planned disk is 20,325,814,272 bytes, at the configured model-disk
root's `qwen3.8-27b-nvfp4` directory. Publication and host relocation checks
will run detached. No complete architecture activation or native request is
qualified yet; the model still needs its Step/state composition and the
common activation ports before numerical and timing measurements.


The sole 20,325,814,272-byte Image and its manifest are now on disk. The
publisher frontend exits with a `TypeError` after publication because its
completion summary supplied two `bytes` keywords: full Image and private
metadata size. The Image has the expected v3 directory (195,755 bytes),
2,186 model views, nine templates and 34 program records. Its data copy and
manifest publication completed; module relocation did not run in that job.
The original failure receipt remains unchanged. The summary now uses
`image_bytes` alongside the metadata's `bytes`. The existing two publisher
CPU cases pass in 0.001 s with both fields checked. The completed Image is
retained and will be checked directly, without copying its tensor bank again.


The hybrid state layout now derives all state from the Image: 48 GDN layers,
16 FP8 attention layers and 19 compiled state slots. Sixteen full 8K contexts
need 7,219,937,280 bytes of state, including a 2,924,937,216-byte fixed GDN
prefix. Each GDN row holds 61,440 convolution bytes and 3,145,728 recurrent
bytes per layer. KV growth changes the K/V plane layout while keeping the
GDN prefix's relative addresses stable. These are calculated byte charges,
not measured GPU allocation or throughput.

Checkpoint projection reuses the common Memory reservation and Version,
coalesces its committed KV indices and emits the existing opaque Region ABI.
It projects one caller-retained GDN row and only committed token positions;
an unfinished writer or short destination leaves old metadata intact. The
caller still holds row ownership and excludes new writes through the actual
copy fence. No allocator, slot policy or Version publisher is introduced.

Two new CPU cases pass in 0.36 s after 0.20 s compilation. The checkpoint case
also feeds its 128 regions and 154,042,368-byte three-token payload through
the common CopyPlan/CE encoder; that scoped extension passes in 0.35 s after
0.16 s compilation and overlaps the two-case run. Hardware fences and data
are emulated. The initial array/tuple fixture mistake and DmaCopy fixture
construction error were fixed in tests; their logs remain. The freestanding
kernel-feature check passes in 1.04 s. Native model composition and GPU state
transfer remain pending.

The direct check of the existing Image completes successfully in 1.28 s
(`qwen35-image-check-r1`). The common loader relocates all 32 original
containers and resolves both explicit libcuda callable functions. The
20,325,814,272-byte artifact has 2,186 views, 34 program records and nine
matrix templates; staging geometry is 67,982,336 bytes. Relocation uses
diagnostic host addresses, without GPU mappings, upload or inference.

The new architecture binding validates all 64 layers against Image geometry
and borrows every tensor from the common NativeBinding. It selects original raw Gemma weights for CuTe RMSNorm and the fused Q/K
rotation kernel, interleaved NVFP4 weight scales and the original
FP8 scalar/alpha tensors. Exact template selection distinguishes B1/B16
NVFP4 and B16 FP8; absent shapes return Unsupported to their caller.

Two new CPU cases pass in 2.13 s after 3.16 s compilation. They bind all
layers and nine original shapes at two different actual ObjectMemory/MMU
layouts, preserve shared convolution and rotary aliases, and distinguish a
byte-valid transposed gate projection from the required architecture shape.
MMU fences and backing data are emulated. The freestanding kernel-feature
check passes in 1.08 s. This binding allocates nothing and adds no state
owner, activation or GPU execution. Non-template specialization metadata,
Step composition and actual native requests remain pending.

The address-free specialization bank now covers all 32 original kernel
records in published program order (2,320 bytes). Original ELF parameter
layouts, graph identities and Triton constexpr fields supply the facts;
no captured pointer, function handle or raw argument block enters this bank.
Launch geometry is retained as a witness, separately from shape-dependent
runtime scheduling. GDN, FP8 quantization/GEMV, norm and Q/K/gating factories
now construct their existing leaf specializations from this metadata.
SGLang's prefix-cache state tracking has an explicit policy identity;
this work does not treat it as an unknown no-op or add a cache owner.

Two new source-bank CPU cases pass in 0.35 s after 1.38 s compilation,
including all 14 GDN fields matching the earlier independent source fixture.
One Python case confirms that changing captured pointers changes no emitted
quantization fact. The freestanding kernel-feature check passes in 1.08 s.

A dry plan appends these facts inside existing metadata padding. Private
metadata grows from 250,576 to 252,896 bytes with 1,056 bytes still free;
all model weight/program bytes, bank offsets and total Image size stay fixed.
The common directory's metadata span changes with it. Five scoped CPU cases
accept the prepared version-two schema: all 64 layers and nine templates at
two actual MMU layouts (2.12 s), schema/alias geometry (0.36 s), and the
specialization cases (0.36 s). These overlap earlier cases. Hardware fences
and data remain emulated. Publication will replace metadata in the sole
Image under both canonical writer leases, retain small preparation receipts,
invalidate the header before writes and publish the valid header last.
No GPU activation, numerical request or timing result is qualified yet.

The metadata extension is published and checked (`qwen35-compiled-image-r1`,
all three stages return 0, 1.64 s). Actual disk inspection reports 2,186 views,
34 programs, nine templates and 32 compiled records, with 32 linked original
containers and two resolved callables. Size stays 20,325,814,272 bytes.
This remains host preparation, without upload or native inference.

Forward composition exposed a binding mistake in the earlier description:
the captured CuTe kernels are the Gemma variants and add one internally.
Their 129 actual norm operands all name raw `.weight`, including final norm.
The binding now follows those original operands. The raw Q/K selection was
already correct. A retained list from the original norm capture independently
checks every norm selection at both Mapping layouts. These two existing CPU
cases pass in 2.13 s after 1.46 s compilation, with emulated MMU/data fences.
The earlier successful shape checks did not establish this weight convention.
No Image weight bytes or original GPU kernel changes are needed.

The complete one-token native wave now composes all 64 layers as original
kernels and ordered copies, ending with the captured FP32 Torch ArgMax.
A borrowed command recipe lowers directly to the common Sequence recorder;
it adds no device queue, execution loop, allocator or state owner. Scratch
geometry comes from the Image and original matrix workspace requirements.
B1 needs 44,657,664 bytes and B16 needs 83,211,520 bytes, separate from state.

The recipe preserves the source's two MLP conventions: GDN layers fuse
SiLU/multiply into FP4 quantization; full-attention layers materialize the
original BF16 SiLU/multiply result before quantization. It also preserves
BF16 KV division before FP8 conversion, partial-attention merging, every
XMMA workspace reset and the sampler semaphore reset. All 16 exported K/V
scale pairs are 1.0; the original attention scalar specialization therefore
applies to each full-attention layer of this actual checkpoint.

SGLang's identified cache-tracking kernel copies selected GDN rows into its
separate prefix cache. This native wave has no separate prefix-cache row;
state snapshots and moves use its existing Memory Version/projector. The
sampler is inside the native recipe rather than outside the reference graph.
B1 has 998 kernels and one ordered copy; B16 has 1,046 kernels and 129 copies,
including 128 XMMA resets. After those explicit policy/sampling placements
and the original B16 matrix/gate substitutions, source kernel-class counts
agree. This count comparison establishes recipe coverage, not numerical
agreement or performance.

One new whole-wave CPU case passes in 2.26 s after 1.30 s compilation. It uses
actual Image views, Object/MMU mappings, source plan construction, all kernel
serializers and dependency/reset checks at B1 and B16. A short state mapping
refuses before emission; a short sampler partial buffer refuses. Data/MMU
completion is emulated, so no kernel executes. The freestanding kernel-feature
check also passes. Full common Sequence encoding, native activation ports,
GPU initialization, request comparison and timing remain to be qualified.

Layer tensor views are now borrowed from the owner's prebound layer frame;
compiled specialization metadata is parsed once into Model. A wave therefore
does not look up every layer's tensor names or revalidate the complete
specialization table on each token. Re-running the same two-shape recipe
case passes in 1.29 s after 0.75 s compilation; this overlaps the earlier
case and is not a GPU performance measurement. The latest freestanding
kernel-feature check passes in 1.10 s.

A further CPU case is prepared to relocate and admit the actual Image's
original modules through common Modules/Entry interfaces, then encode both
complete waves through common Sequence with original resource templates.
Its upload/channel tails and data are explicitly emulated. This case will
run detached under the canonical reader leases; no success, actual GPU
upload, execution, activation or numerical result is claimed for it yet.

The complete common-recording CPU case passes (`qwen35-wave-record-r1`,
10.17 s after 0.51 s compilation; frontend 10.72 s). All 32 original entries
are admitted through common module upload/Entry templates with two callable
functions. B1 records 1,872,768 descriptor bytes, 58 push words and two roots;
B16 records 2,057,088 bytes, 4,794 words and 130 roots. Module staging is
67,982,336 bytes in 32 copy commands. Actual uploads, channel tails, data and
MMU visibility are emulated; this is CPU encoding evidence, without GPU math.

Installed original FlashInfer source computes a chunk divisor even in direct
attention. The direct plan now supplies its positive maximum context length
instead of zero. Three existing scoped plan cases pass (0.00 s timer
resolution), including the direct divisor and unchanged split/alias bounds.
No kernel, scene or benchmark setting changes.

Hybrid metadata now reuses the common native Qwen serializer for known
prompts, Request identity, Memory Version and KV write-conflict validation.
It adds three-axis positions, stable GDN row indices, current-token store
indices, dense-expert mask and the existing FlashInfer plan tables. A retained
coherent metadata port emits the same Program's CE publication before compute;
it creates no reservation, pending writer, Version, allocator or new owner.
The wave can borrow that published immutable zero source and the existing
owner's coherent token-output cells instead of its private scratch defaults.

New Requests clear only their exclusive GDN rows before any reader. Adjacent
rows coalesce; ordered CAB5 copies first take initialized zero bytes and then
double each zeroed destination prefix. One row clears 153,944,064 bytes in
768 copies; sixteen adjacent rows clear 2,463,105,024 bytes in 1,152 copies.
A sparse four-row case clears 615,776,256 bytes in 2,400 copies. No other GDN
row or FP8 KV plane is written. This is a byte/copy recipe, not GPU timing.

Two new CPU cases pass: sixteen actual Memory reservations and cold/mixed
metadata (0.35 s after 0.22 s compilation), and zero-source coverage with real
MMU mappings (0.36 s after 0.23 s compilation). The metadata case's coherent
port/CE-publication extension passes in 0.35 s after 0.50 s compilation and
overlaps that case. Stale generation, active writer, short output and invalid
or duplicate initial slots refuse without partial metadata/copy emission.
Visibility/data fences and backing bytes remain emulated. The freestanding
kernel-feature check passes in 1.13 s. A complete original-module/common
Sequence check including fresh-row initialization is prepared for a detached
run; it has compiled, but its result is not yet known.

Cold whole-wave common encoding also passes (`qwen35-cold-wave-record-r1`,
10.17 s after 0.52 s compilation, 10.73 s frontend). B1 has 769 copies and
17,722 push words; B16 has 1,281 copies and 31,290 words. Descriptor bytes
stay 1,872,768 and 2,057,088, with two and 130 roots respectively. Kernels
stay 998 and 1,046. Original module/entry work is real CPU work; upload,
visibility, data and channel tails are emulated. No GPU request executes.

The native directory now supports an optional CPU-readable view of opaque
RAW bytes. It uses a flag and directory-relative offset in the existing
40-byte tensor record; ordinary records retain flags zero. File/bank extents
stay unchanged. The common parser bounds names before the inline payload
and exposes borrowed bytes without interpreting any architecture content,
allocating storage or granting GPU readiness.

One new generic Rust case passes in 0.01 s after 1.47 s compilation. The
four-case native-directory subset, including that overlapping case and three
legacy mapping/schema cases, passes in 0.05 s. Two new Python cases check the
RAW byte view, ordinary bank geometry and malformed inputs. No GPU kernel,
architecture dispatch or runtime/owner changes are introduced.

The hybrid model can now bind its private schema from that explicit directory
view, without a CPU tensor-bank alias. One new source-model case passes in
0.66 s after 0.21 s compilation, resolving all 64 layers, 2,186 views and 32
compiled records over actual Mapping identities and emulated MMU fences.

The private producer places the schema into the native directory. An in-place
publisher for the existing sole disk has a dry plan: directory size grows
from 195,755 to 448,651 bytes, retaining the same directory offset. Total
Image size grows from 20,325,814,272 to 20,326,068,224 bytes. All model weight,
rotary and program bytes and offsets remain fixed. The original 252,896-byte
schema stays in its bank too; the added directory view is the input available
to the CPU activation factory. No second Image or source tree is made.

Three new Python cases cover generic inline metadata and the private writer;
the writer checks unchanged bank bytes, one inode/two artifact files, valid
common publication, and inline/bank metadata synchronization after a later
compiled-fact extension. Together with two existing publisher cases they pass
in 0.011 s (overlap with earlier runs). The freestanding kernel-feature check
passes in 2.86 s. Actual publication plus direct Image binding/module checks
will run detached. These are input/serializer results; live activation ports,
GPU initialization, native numerical requests and timing remain pending.

The in-place publication is now complete (`qwen35-inline-input-r1`). All
four stages return zero, retaining the same inode. The sole Image is
20,326,068,224 bytes, with the 448,651-byte directory at its original
20,325,617,664 offset. Actual input decoding reports 252,896 inline bytes
and zero inline/bank byte mismatches, 2,186 views, 34 programs, nine
templates and 32 compiled records. The common host loader links all 32
containers and two callable functions with 67,982,336 staging bytes.
The directory-only Model/MMU case passes in 0.64 s. No actual GPU upload,
activation or inference is implied by these host checks.

Hybrid waves now lower to the existing Qwen `Compiled`, `Storage`,
`Submission` and `Step` types. The retained encoding borrows its original
model through an architecture variant; ordinary Qwen encoding reuse still
checks that exact model identity. Hybrid code emits the original kernel
recipes into the same `Sequence`, including current metadata publication,
descriptor upload and fresh-row clears. It adds no execution loop or device
owner. Prompt continuation omits the four head/sampling kernels and returns
hidden state; the prompt tail produces the existing coherent token output.

The shared helper regression (`actual_native_decode5`) passes in 8.04 s,
using the existing original-module fixture and simulated fences/output.
The new full hybrid Compiled/Submission/Step case has compiled in 2.05 s;
its B1/B16 sampled/hidden execution is prepared for a detached host run.
Those submissions use emulated MMU/data/uploads and a simulated final SYS
tail. Live activation integration and actual numerical/timing results remain
the next work.

The complete shared-Compiled case passes (`qwen35-shared-compiled-r1`,
10.13 s after 0.06 s compilation). Each row below is one actual common
Submission/Step with an emulated final release:

| Rows | Product | Kernels | Copies | Descriptor bytes | Roots |
| --- | --- | ---: | ---: | ---: | ---: |
| 1 | Tokens | 998 | 770 | 1,872,768 | 2 |
| 1 | Hidden | 994 | 769 | 1,863,296 | 1 |
| 16 | Tokens | 1,046 | 1,282 | 2,057,088 | 130 |
| 16 | Hidden | 1,042 | 1,281 | 2,047,616 | 129 |

The hybrid activation context now implements the existing OS model ports in
caller-charged storage. Its immutable schema comes from the native directory;
the parameter frame holds prebound layers and the same native `RuntimeSlot`.
State geometry includes the fixed GDN prefix and owner-selected FP8 KV planes.
Metadata aliases bind in Resources order; the serializer is constructed after
Acceptance supplies the exact KV stride. Inputs, Readback, reservations,
writer claims, channel preparation, Step drainage and batch Commit use the
existing Qwen runtime. No second owner or execution loop is introduced.

The new runtime CPU cases pass in 22.85 s after 0.24 s compilation. B1 and
B16 each consume two known prompt tokens and one decode token, checking the
committed positions/history after every Step. Hidden rounds have 978/1,026
kernels, sampled rounds 982/1,030. This initial recipe uses direct attention,
so it omits the sixteen split-merge calls of the preceding split-plan fixture.
The prefill quantum is one known token per Request. These are diagnostic
kernel counts, without native speed or numerical qualification.

A second case cancels an accepted warm-state Step after its previous committed
token. After its emulated final fence, the same current Program, writer and
pins remain retained for recovery. Output and the previous Version cannot be
published/reused. Append-only KV abort cannot restore GDN's in-place state.
Ordinary pending Version observations retain their existing metadata semantics.

The first runtime run refused with page-table Capacity: its fixture used
4 KiB alignment for the multi-gigabyte state allocation. Using production's
2 MiB alignment fixes that fixture; the original failure log remains. The
existing native factory/128-token prompt regression passes in 7.86 s after
0.47 s compilation, and the freestanding check passes in 1.19 s. All data,
aliases, activation visibility, math and GPU releases are still emulated.
These fixtures establish no physical teardown or GPU initialization receipt.

The protected executable factory still needs to delegate checked hybrid
directories to the private architecture factory. General 2..15-row waves,
parallel GDN prefill and the runtime checkpoint codec remain pending. The
hybrid checkpoint layout currently reports no codec instead of reusing the
append-only Qwen schema. Actual native GPU requests, numerical comparison
and B1/B16 first-token/time-per-token measurements remain pending.

Partial batches now retain only live Work/reservations while using the
original sixteen-row matrix shape. Captured convolution arguments declare
PAD_SLOT_ID=-1 and NUM_STATE_SLOTS=19. Its source masks invalid state loads
and stores. The original packed recurrence's captured PTX branches on a
negative state index before state loads; that branch writes zero output.
The original StoreKV kernel reads each row then skips the configured
reserved index, so padding can use immutable page 0 without a dummy writer.

Private metadata gives padded rows token/position/store index zero, GDN index
-1 and a one-query page-0 attention sequence. Matrix, norm, gate and quantizer
rows are independent. The dense-expert mask covers all sixteen physical rows,
so the original fused quantizer initializes their inputs/scales before GEMM.
Only live coherent output cells are validated/read back, and the same Step
and Commit retain only live Work. No extra GDN row or Memory reservation is
created. Metadata reserves room for repeated sink indices even when real KV
capacity is fully reserved.

One new CPU case uses two sparse live handles (slots 2 and 15) and a completely
reserved four-token KV pool. It stages sixteen physical rows, fourteen negative
GDN indices and fourteen page-0 references, with only two reservations and
fresh-row initializers. The existing sixteen-request cold/warm case also
passes: two cases in 0.36 s after 0.97 s compilation. The larger 256-token
metadata capacity is now 26,512 bytes. Full partial-batch runtime checks at
two and fifteen live rows have compiled in 0.29 s and will run detached;
their result is not yet known. Data visibility and math remain emulated.

Default activation state now requests the Image's complete declared B16 KV
capacity through the same owner: 131,072 tokens and 7,219,937,280 bytes including
the fixed GDN prefix. Owner-selected smaller-capacity queries still work.
This avoids relying on growth of an initially single-context pool for the
long B16 scene. No actual allocation, GPU initialization or inference result
is established by the geometry query.

The complete partial-batch runtime case passes (`qwen35-partial-runtime-r1`,
22.54 s after 0.01 s compilation). Two and fifteen live requests each consume
two known prompt tokens and one decode token through the existing Engine,
RuntimeSlot, Memory and Step. Hidden/sample kernel counts are 1,026/1,030,
with only two/fifteen Commit records. Original modules/schema work is real
CPU work; data, aliases, activation, math and final GPU releases are emulated.

The hybrid checkpoint port now projects its current GDN row plus committed
FP8 KV through the existing Snapshot/CopyPlan interface. Its 336-byte opaque
schema names model geometry and layer kinds without physical addresses,
Request row numbers or KV capacity. A fresh destination can therefore use
another row, reservation, Mapping and larger KV pool. Projection and copied
bytes publish no Version: the existing owner must complete the actual copy
Step before restoring the canonical consumed-input Version.

GDN's in-place state has no historical row for an earlier append prefix.
SavePrefix at the current consumed position is supported; older selections
return no projection through the runtime, and the generic prefix service can
skip them. This preserves the existing service's one owner. With single-token
prefill waves, a current interior prompt position can be saved before the
next token mutates it. No replay or separate source-cache state is invented.

One new projection CPU case passes in 0.37 s after 0.25 s compilation:
128 regions / 154,042,368 payload bytes at three consumed tokens. It rebinds
source GDN row 3 to destination row 11, changes the first KV cell and grows
KV capacity from 32 to 64, while retaining identical schema/payload geometry.
All four state-role counts are 48/48/16/16. Active writers, wrong history,
short outputs and older recurrent selections refuse without partial encoding.
The first test compile used a repeated non-Clone DmaCopy value and failed;
constructing each record individually fixes the fixture, with its log retained.

The three existing Qwen snapshot cases also pass (0.00 s timer resolution);
the freestanding check passes in 1.24 s. Full 154 MB payload simulation through Snapshot/CopyPlan and the bound native
runtime's checkpoint/restore-target port have compiled for a detached run;
their results are pending. This is metadata and emulated copy evidence,
without actual RAM/disk transfers, GPU inference, cache hits or performance.

The detached checkpoint run now completes (`qwen35-checkpoint-ports-r1`,
both stages return 0). Full Snapshot/CopyPlan simulation reports zero CPU
byte mismatches over 154,042,368 bytes in 2.00 s. The bound runtime case takes
11.12 s: consumed positions one and two expose 128 regions and payloads of
153,976,832 and 154,009,600 bytes. A fresh target keeps Version zero after
projection. An older SavePrefix produces no runtime projection. Copy fences,
aliases, activation, math and data remain emulated; these are not physical
RAM/disk transfers, cache hits, GPU inference or serving timings.

The existing source capture also supplies nine original parallel GDN prefill
entry variants: convolution, gating, L2 normalization, chunk cumsum, KKT solve,
W/U recomputation, recurrent state, output and gated normalization. Their
native leaf serializers reconstruct 704 parameter bytes, grids, thread counts
and dynamic shared memory with zero ABI differences. Three scoped CPU cases
pass in 0.01 s after 2.06 s compilation, including actual retained CUBIN
parameter-extent inspection and dynamic 2,048-token / sixteen-sequence metadata.
The freestanding kernel-feature check passes in 1.33 s. A Python regression
keeps the original prefill gated norm distinct from its decode variant despite
their shared symbol name; both scoped Python cases pass. Its first fixture
used an empty parameter list, refused before specialization decoding, and was
corrected to an 88-byte parameter bank. The failure log is retained.

The production observation has 125 uncached tokens, one sequence and two
64-token chunks; it is not a new 128-token benchmark result. The stock source
had reused three cached prefix tokens. The inventory retains representative
launch classes per symbol, geometry and phase, rather than every pointer
variant or the complete execution order. In particular, one L2 observation
does not establish both Q and K materialization/normalization launches.

The new address-free compiled facts and private typed builders are leaves,
not a second owner or runtime. They do not yet extend the sole Image or replace
the serving recipe's single-token prompt waves. Dense Q/K/V materialization,
larger-row FP8/NVFP4 templates, admitted variable-length tables and complete
prefill/attention/MLP integration remain necessary. The installed SGLang source
contains an original Q/K/V materialization helper suitable for a subsequent
diagnostic capture. No handwritten GPU kernel or new baseline setting is used.

All nine retained prefill modules also pass the common native Entry template
preparation on the host (`qwen35-prefill-host-r3/templates.log`): zero named
refusals, zero ABI mismatches, 704 declared parameter bytes. This checks common
constant-bank/resource preparation, without module upload, GPU linkage or a
launch. It adds no new Image entries by itself.

The next diagnostic source producer calls the installed original
`gdn_prefill_qkv_prepare_fwd` on strided Q/K/V at 128 and 2,048 rows, followed
by six original loaded projection/MLP methods at each row count. It records
the helper's two-replay spread and its comparison to the original dense
materialization plus L2 path as numbers. Sample output uses streamed CPU
memoryviews instead of another full-size Python byte copy. Five scoped CPU
tests pass in 0.030 s, covering loaded geometry, exact noncontiguous Q/K/V
views, BF16 sample serialization and the existing post-loader hook. CUDA is
not initialized by these tests. The new diagnostic scene's official dry run
passes. GPU source extraction and numerical sample results are still pending;
there are no measured HTTP requests and accepted baseline settings are unchanged.

The source job now completes (`bench-qwen38-27b-nvfp4-prefill-inputs-r1`,
frontend/inventory/extraction all return 0). The 15-minute wake included about
ten minutes queued before the guest; the active guest was compiling original
large-row methods without a repeated error, so it was retained. Both QKV shapes
finish: 22,282,240 output elements, zero original two-replay differences, zero
differences against the original dense materialization/L2 path, and no nonfinite
outputs. All twelve original linear samples also have zero replay differences
and no nonfinite outputs. Raw samples occupy 1,030,275,072 bytes. These are
synthetic original-library samples, not native or whole-model comparisons.

The capture records 93 modules / 326,260,376 bytes, 395 driver launch classes,
70 Triton classes and 56 replayed graph kernel classes, without unresolved
module identities, dump gaps or graph errors. Peak process-tree RSS is
36,043,304,960 bytes under the 36,507,222,016-byte watchdog budget; the watchdog
is not a kernel-enforced aggregate memory limit. No HTTP requests were measured.

The new native QKV materialization leaf reconstructs both original 96-byte
argument banks, grids and resources: 192 parameter bytes, zero ABI differences.
The observer follows actual pointer flow from materialization through both
original L2 nodes, rather than inferring graph order from node indices.
Three CPU cases pass in 0.01 s after 1.96 s compilation; the freestanding check
passes in 1.40 s. Three scoped Python facts cases pass. Both three-kernel source
graphs pass the common Entry template reader: six observations over two modules,
352 declared parameter bytes, zero refusals and zero ABI differences. This adds
no Image program, producer ownership or executable parallel prompt recipe.

Existing source-defined decoders recover four original NVFP4 matrix templates
at 128/2,048 rows and one 128-row FP8 XMMA template. They do not cover every
new shape: five FP8 projections use two original `nvjet_sm120` TMA variants,
and the large-row NVFP4 quantizer has its own TMA ABI. The ten distinct linear
entries pass common template preparation except for those two nvjet variants,
which report Unsupported on the host. Their original ELF global `.nv.info`
has a zero symbol-table link; the current common reader requires an explicit
link. This observed format difference must be handled in that reader before
native use; it is not a numerical mismatch or a reason to run a known-refusal
GPU guest. Every source capture and refusal log is retained.

The common CUBIN reader now accepts an absent global symbol-table link when
the module contains exactly one SHT_SYMTAB. Explicit links retain their scope;
an absent link with multiple tables remains ambiguous. The regression uses
the two replayed nvjet variants plus one warmup-only variant, compares absent and explicit links, and
checks wrong-link/duplicate-table refusals. It passes, and all ten distinct
large-row linear entries now pass common Entry template preparation with zero
ABI differences. These modules report 255 registers and 640 parameter bytes.
This is host parsing/resource evidence; nvjet argument binding, uploads and
native execution remain pending.

Five replayed nvjet projections now have exact shape templates. The source
observer joins their quantizer outputs, inline 64-byte TMA descriptors, original
weights, both per-tensor scales and BF16 outputs. Eight explicit pointer sites
are rebound from five admitted tensor views. Two CPU cases pass (0.00 s timer
resolution after 0.22 s compilation): 3,200 parameter bytes match the original
semantic frame, with unused workspace/padding zeroed; a relocated layout replaces
every address. The first fixture compile called unwrap on a conversion whose
error type lacks Debug; using the existing optional-conversion idiom fixes that
fixture. Its log remains. No kernel arithmetic runs in these tests.

Original SASS loads the workspace word into UR6, then overwrites UR6 from the
K-loop index before any consumer. It does not require a separate workspace
allocation for these variants. Two indirect constant reads use `lane * 4`
through IMAD.SHL's multiplier, selecting two 32-word layout tables at parameter
offsets 256 and 384. The prototype retains those semantic tables and hardware
descriptors, without captured CUDA addresses or unrelated suffix padding.
Exact shapes remain 128/2,048 rows; templates are not interpolated.

The same SASS loads a driver pointer at C0[0x110], adds 0x400 and 0x440, and
issues UTMALDG against the two inline descriptors. Their offsets are the
896-byte argument base plus 128/192 bytes. The common entry binder now supplies
its own global CB0 address at 0x110 for template creation and each rebind. This
requirement is inferred from original instructions and payload placement; the
original driver's header value was not directly captured. The scoped metadata
case verifies a changed CB0 base and argument span after relocation. All ten
source linear entries still pass common preparation; the freestanding check
passes in 3.16 s. Physical nvjet execution remains unqualified.

A further common Sequence case has compiled in 0.19 s. It will load the original
modules, encode all five argument banks and dependent QMDs, and inspect every
fresh CB0 self-pointer and inline descriptor. Its upload/data/MMU visibility
will remain emulated, with no GPU submission or completion claim. The sole
published Image and serving recipe still contain the previous decode path;
parallel prompt integration, Image additions and native numerical/performance
measurements remain pending.

The detached nvjet Sequence case now passes (`qwen35-nvjet-sequence-r1`): five
original modules/calls encode into 10,112 descriptor bytes, 21 push words and
one dependent root. All five CB0 self-pointers and inline descriptor addresses
match their fresh banks. The case takes 0.01 s after 0.01 s compilation. The
single existing Qwen factory regression also passes in 7.90 s. Uploads, data,
MMU visibility and final releases remain emulated; neither case executes native
GPU arithmetic.

The private Image schema now supports nvjet template kind 3, and the shared
projection recipe can emit that original call without an XMMA workspace reset.
Exact template selection remains inside the model; no OS architecture branch
or new owner is introduced. The existing single-token prompt recipe remains.

The new same-file Image extension plans 48 Programs (46 kernels plus two
original callables), 19 shape templates and 268,700 bytes of inline schema.
It appends fourteen original kernel entries over thirteen new containers,
retaining the original Program IDs. Existing primary weight-bank offsets stay
fixed. The entire 200,548,352-byte rotary/code tail moves forward 16,384 bytes
inside the same file to provide metadata space. All seventeen rotary-bank
views move together, including the coalesced 31,457,280-byte layer-4 GDN output
weight. The private view/extent rows and common tensor directory retain these
aliases. The planned Image is 20,327,649,280 bytes, replacing the previous
20,326,068,224-byte layout in the same inode.

Three scoped Python cases cover overlapping reverse movement, coalesced aliases
and address-free nvjet template extraction; they pass in 0.001 s. The new
binding case passes in 1.19 s after 0.91 s compilation: all 64 layers, nine GDN
prefill entries, materialization and ten added matrix shapes bind through the
same Model/Mapping. It also checks that the coalesced weight still belongs to
the rotary object. Two compiled-fact cases pass in 0.36 s, preserving original
entry identities while admitting 46 records / 3,328 bytes. The freestanding
check passes in 1.34 s. Tests now derive total record/schema sizes from the
directory while retaining the original geometry and Program-ID assertions.

The full proposed program bank also passes the common native reader and
relocator before any Image write: 45 original containers, two original
callables, 68,912,544 charged staging bytes and zero inline/schema byte
differences. This preview reconstructs code only in CPU memory from retained
original CUBIN files, with a small source-path table on disk. It creates no
second Image or program-bank copy. The extension's official dry run succeeds.
Publication and a single post-publication common-runtime confirmation are
prepared for detached execution; their results are still pending.

That publication now completes with all four stages at status 0
(`qwen35-prefill-image-publish-r1`, 21:11:59.706936–21:12:31.900896 UTC).
The sole Image is 20,327,649,280 bytes, with unchanged inode 4,884,232.
Moving the 200,548,352-byte tail forward 16,384 bytes records zero
read-after-write byte differences. The actual disk then passes the common
reader/relocator: 48 Programs, 46 kernels, two callables, 45 containers,
19 templates and zero inline-bank differences. The new typed binding takes
1.20 s. A single common-runtime confirmation takes 30.01 s for B1 and B16,
each consuming two known prompt tokens and one decode token. Data, upload,
MMU visibility, math and completion fences in that fixture are emulated.
This Image maintenance is not a physical prefix-tier transfer measurement.

The new prompt component separates logical token count, physical matrix rows,
live state rows and head rows. Original variable-length GDN tables preserve
exclusive slots and each sequence's chunk boundaries. One ragged example has
lengths 65/1/127, token offsets 0/65/66/193, chunk offsets 0/2/3/5 and actual
head source rows 64/65/192. All output lengths are checked before staging
changes; duplicate slots are refused as invalid metadata. No table operation
admits a Request or publishes a Version.

The composed GDN layer emits seventeen original kernels, using the existing
WMMA BA projection/reduction and plain projection quantizers with the new exact
matrix shapes. The original `[b,a]` order is retained, along with strided Z
and dense normalized Q/K. At 125 logical tokens and 128 physical rows, five
ordered CE copies clear the 36,864-byte normalized matrix tail; these padded
rows own no state. The B1 scratch is 94,341,120 bytes. At 2,048 logical tokens,
16 Requests and 32 chunks, scratch is 880,242,944 bytes and no tail clear is
needed. The maximum supported layout reserves 903,835,904 bytes for 47 chunks.
Prompt attention currently reserves only direct-plan intermediates. Serving
still reserves its existing decode arena; the new layout is not activated yet.

Head gather uses ordinary ordered CE copies after final normalization, with
1/16-row head buffers and no extra kernel or Request. The ragged three-Request
case checks all three source tails and clears 133,120 bytes for thirteen unused
head rows. The two scoped host cases pass in 0.69 s after 0.55 s compilation;
the freestanding library check passes in 1.31 s. An initial fixture hit page-table
capacity while replacing a small arena at the same virtual address; reserving
the owner's maximum arena once fixes that fixture. Both failure and success
logs remain. This is CPU metadata and recipe evidence, without GPU arithmetic.

The original-module common Sequence case is compiled and ready for detached
execution. Full prompt metadata/Work integration, all-layer prompt compilation,
variable-length full attention and runtime sizing remain pending. Serving
still uses one-token prompt waves; no native numerical or timing result is
claimed by these new components.

The detached seventeen-kernel layer recording now passes in 12.70 s
(`qwen35-prompt-record-r1`, terminal 0). Both 125-token/B1 and 2,048-token/B16
cases encode 27,520 descriptor bytes. The padded former has 150 push words and
two dependent roots; the latter has 21 words and one root. Actual original
module parsing and relocation run on the CPU; data, upload, MMU visibility and
completion remain emulated.

The same all-layer forward recipe now also selects parallel prompt mixing.
Logical token rows and live sequences are distinct from physical matrix and
position rows. KV conversion/store, paged attention and attention gating use
only logical token rows. CE clears any unused normalized tail before the
physical output matrix. All prompt MLPs use original dense SiLU followed by
the original plain FP4 quantizer; decode retains its fused policy. Final
normalization runs before per-Request head gathering. Hidden continuations
stop before gathering and sampling.

The whole-prompt metadata case passes in 1.59 s after 0.68 s compilation.
Both cases emit 1,462 kernels across 48 parallel GDN layers and sixteen
attention layers, then a single head/sampler. The 125-token/B1 case uses 47
attention blocks and 1,106 ordered copies, including fresh-row initialization;
the 2,048-token/B16 case uses 768 blocks and seventeen copies, with retained
initial state. Query count, actual Request count, KV-store row count, final-norm
ordering and selected original operation classes are checked. Source table
vectors and mapped addresses in this fixture do not establish uploaded GPU
data. An initial assertion used the wrong CuTe argument offset for the final
norm weight; the fixture now uses its original fused ABI offset 32. The failure
log remains.

One existing B1/B16 decode metadata case also passes in 1.29 s: 998/1,046 kernels
with zero source-class differences. A new `compile_prompt` entry uses the same
recording builder and retained Compiled/Submission/Step as decode. Staging
bounds now include both recipes and matrix/head padding. The original-module
whole-prompt common compilation and a single existing decode compilation
regression are prepared for detached verification. Service metadata and
RuntimeSlot still consume one token per Request; prompt arena activation,
native GPU numerical comparisons and benchmarks remain pending.

The whole-prompt common compilation now passes
(`qwen35-prompt-wave-compiled-r1`, terminal 0, 14.35 s). Sampled/hidden programs
contain 1,462/1,458 kernels. For 125-token/B1 they encode 2,667,392/2,657,920
descriptor bytes and 83/81 dependent roots; for 2,048-token/B16 they encode
2,663,296/2,653,824 bytes and 3/1 roots. Copies include descriptor publication,
cold-state initialization where selected, matrix padding, head gathering and
sampler reset. The single existing decode compilation regression passes in
13.93 s. These exercise the same Compiled/Submission/Step and emulated final
SYS tail; they do not execute GPU math.

The metadata port now accepts multi-token Work while reusing the existing
common serializer's exact generation, consumed Version, prompt-token and KV
write-alias checks. Source geometry and output capacities are checked before
common serialization, which itself validates the whole batch before writing.
Architecture tables follow only after that validation. The complete metadata
prefix is initialized, including padding and the immutable zero source, and
the same Program's CE copy publishes it before readers. GDN chunk offsets use
aligned 64-bit values; matrix padding creates no state row or reservation.

Three scoped metadata cases pass in 0.41 s initially. The new actual-Memory
case covers 193 logical tokens over three live Requests, with a decode prefix,
known prompt continuation and a fresh row. It has five chunks, 197 context
indices, 74 attention blocks and 2,048 physical matrix rows. The second shape
has 2,048 logical tokens/B16, 32 chunks and 768 blocks. Both allocate 219,520
metadata bytes for a 4,096-token KV pool. Stale generations, an active writer
and an unsupported partitioned prompt leave all prior bytes unchanged. Existing
single-token and sparse-slot metadata cases still pass. Actual Memory ownership
and slot assignments are checked; initialization/data visibility are emulated.

Private activation now requests the 903,835,904-byte maximum scratch arena
once. Per-round scratch layouts take views of that one Mapping. Rounds and
the same Compiler/RuntimeSlot select the parallel prompt recipe when any Work
count exceeds one. The existing owner's total row-budget division determines
quantum; the old hybrid one-token clamp is removed. Normalization checks the
whole logical row total against Image.rows before changing Work. Known prompt
commit, sampled-output selection and in-place failure quarantine remain in
the same owner. The freestanding check passes in 1.26 s and lifecycle test
compilation passes in 0.37 s. Detached lifecycle verification is prepared for
B1 2,048-token prompt, B16 128-token prompts, a hidden continuation followed
by its tail/decode, and cancellation after a warm multi-token GDN write.
Actual results and physical native GPU qualification remain pending.

The owner lifecycle job now finishes with all three stages at status 0
(`qwen35-parallel-owner-r1`, 22:13:02.408733–22:13:46.705647 UTC).
The parallel stage takes 44.10 s. B1 consumes 2,048 known prompt tokens in one
1,462-kernel Step, then decodes through 982 kernels. B16 consumes 128 known
tokens per Request in one 1,462-kernel Step, commits all sixteen Versions,
then decodes through 1,030 kernels. A 256-token B1 prompt consumes 128 tokens
without sampling (1,458 kernels), reaches its tail with 1,462 kernels and
decodes with 982 kernels. Canonical history records the consumed input spans,
and output/release remain unavailable before the completion fence.

The warm multi-token cancellation case passes in 14.97 s, preserving the
current Program, writer and pins and refusing the old Version/output. One
existing Qwen factory regression passes in 7.92 s. All three use actual Image
metadata, original modules, Memory reservations and the same Engine/RuntimeSlot;
their data, uploads, activation, math, MMU visibility and final releases are
emulated. These are not physical Ready or timing claims.

The single-disk 27B builder input and tokenizer pass catalog admission and
the public canonical build dry run, including DWARF selection. No build or
Image replacement is performed. The existing native-request client selects
catalog key 4 and its retained 128-input/128-output reference through the same
mode. Physical boot still needs the protected executable composition root's
factory routing; the private factory and common owner path are complete.

Original run7 closed observations supply eighteen shape/batch-specific floor
rows and seventeen unique boot cases. All ninety expected-versus-actual
original-worker observations compare 11,520 tokens with zero mismatches.
Their batch effects and repeats are retained; this is not a same-batch
determinism claim. The job's transient frozen input snapshots are absent.
Short arrays come from its retained reference corpus; the long array is
explicitly selected by case ID from the retained corpus. Both selections are
recorded. An initial Python read split literal Unicode paragraph separators;
the extractor now reads physical JSONL lines. No retokenization or new model
inference contributes to the derived reference data.

Seven scoped Python cases pass in 0.003 s. They cover original batch-specific
reference pairing, nonzero spread, Unicode records and carrier identity. The
identity reader now supports the current builder's attached model disks and
retained text catalogue, alongside older receipts; it does not infer an old
carrier's contents from a mutable build-input file. The vLLM scene's public
dry run passes. The ModelOS scene retains the three accepted shapes/five
repeats and requires a matching 27B canonical carrier before measurement.

The installed second baseline is vLLM 0.32.0, Torch 2.13.0 and FlashInfer
0.7.0.post1. Installed source registers Qwen3_5, ModelOpt mixed FP8/NVFP4 and
the original FlashInfer CUTLASS route. This source inspection makes no device
support claim. The new launch script preserves the established context 8,192,
maximum sequences 128, memory fraction 0.85 and batched-token budget 8,192.
It captures graphs through batch sixteen and disables image/video profiling
for the text-only inputs. Cache variables leave HOME unchanged; all GPU math
remains the installed original implementation. A detached stock run will
record whether this checkpoint actually executes on SM120 and, if it does,
the same floor measurements. This proceeds independently of the remaining
protected native factory routing edit.

The first vLLM attempt ends at the framework's 600-second HTTP-readiness
deadline (`bench-qwen38-27b-nvfp4-vllm-r1`, frontend status 1). It loads the
same checkpoint in 34.21 s, reporting 18.96 GiB model memory. Torch compilation
takes 31.33 s; original FlashInfer `gemm_sm120` and `gemm` libraries are retained
in its cache. The original `fp4_gemm_cutlass_sm120` build is still in progress
at the last log entry. No HTTP-ready or completed-request receipt exists, so
there is no vLLM TTFT/TPOT result and no demonstrated SM120 incompatibility.
Peak process-tree RSS is 36,007,907,328 bytes under the 36,507,222,016-byte
watchdog budget; kernel cgroup enforcement is unavailable. All raw failure
logs and the failed results row are retained.

The scene now uses the existing `ready_timeout_s=1800` option for startup.
Its three shapes, repeats, request settings, engine flags and caches remain
the same. The public dry run passes. A single new detached attempt will reuse
completed original-library compilation and allow the remaining startup work
to finish before deciding whether this baseline can execute.

The second attempt completes original-library profiling but is refused by
vLLM's own cache-capacity check (`bench-qwen38-27b-nvfp4-vllm-r2`, status 1).
Initial profiling/warmup takes 709.86 s. Graph memory profiling finishes in
48 s and reports 0.17 GiB; available KV cache memory is 5.75 GiB, with 81,920
token capacity and reported full-context concurrency of 10.00 at 8,192 tokens.
The subsequent initialization raises ValueError because max_num_seqs 128
exceeds the 120 available Mamba cache blocks. The outer adapter reports HTTP
readiness failure after the engine exits. No HTTP request completes and no
TTFT/TPOT value is produced. Peak process-tree RSS is 36,007,432,192 bytes;
the watchdog budget remains 36,507,222,016 bytes without kernel enforcement.

The installed original guard at compilation.py:1510 reproduces that named
refusal on the host with metadata alone: 128 requests/120 blocks refuses,
120 requests/120 blocks does not. No Torch import or CUDA context is used
for this reproduction. Following the error's explicit suggestion, the launch
admission bound is now 120. The three measured shapes, largest batch sixteen,
five repeats, 0.85 memory fraction, context, graph cap and original quantized
implementation remain unchanged. The public dry run passes; one cached
confirmation will test initialization and the original requests with this
supported admission bound. Raw attempts and both failed results remain.

The third attempt is also refused before HTTP readiness
(`bench-qwen38-27b-nvfp4-vllm-r3`). Original profiling/warmup completes in
717.12 s and graph memory profiling takes 48 s / 0.17 GiB. Available KV memory
is now 4.35 GiB, with 62,122 reported tokens and 7.58 full-context concurrency.
The original check reports 91 available Mamba blocks, so max_num_seqs 120
still exceeds this run's capacity. No request completes. Peak tree RSS is
35,995,754,496 bytes under the same watchdog budget. All failure records remain.

The admission bound is now sixteen, the largest batch actually requested by
these floor scenes. This avoids treating an earlier profile's available-block
count as a fixed capacity for later initialization. The original host guard
reproduces 120/91 refusing and 16/91 or 16/16 admitting that precondition.
Shapes, repeats, graph cap, memory fraction and original quantized code stay
the same. The public dry run passes; a single new attempt will test the
resource bound needed by the offered workload. No request performance is yet
available, and the actual startup cache capacity will be recorded again.

The fourth vLLM run completes: all final done/perf/client receipts are true,
and all ninety measured streams return 128 tokens
(`bench-qwen38-27b-nvfp4-vllm-r4`). Five isolated repeats per shape give the
following medians, using the same client fields for both engines:

| Shape | Engine | Client TTFT ms | Tail TPOT ms | Aggregate output tok/s |
|---|---|---:|---:|---:|
| 128/128 B1 | SGLang run7 | 90.028 | 12.741 | 74.933 |
| 128/128 B1 | vLLM run4 | 82.071 | 14.806 | 65.208 |
| 2048/128 B1 | SGLang run7 | 152.337 | 12.784 | 72.074 |
| 2048/128 B1 | vLLM run4 | 168.925 | 14.838 | 62.316 |
| 128/128 B16 | SGLang run7 | 10083.884 | 12.761 | 174.970 |
| 128/128 B16 | vLLM run4 | 174.429 | 16.701 | 893.407 |

TTFT is the original last-stream client field. Tail TPOT is that stream's
first-token-to-complete-SSE interval divided by 127; this is not a per-token
SSE latency distribution. Aggregate throughput is batch × 128 divided by
cohort wall latency. The harness's `output_throughput` uses another denominator
and is not substituted for this quantity. SGLang's state policy caps running
requests at three; vLLM admission is sixteen. Both use the same checkpoint,
offered shapes and repeats; these are distinct engine cache policies, not a
claim that their configured admission bounds are identical.

Both B1 shapes match vLLM's own original expected output in all five repeats.
B16 differs in 79 of 80 complete streams: 7,583 of 10,240 tokens differ, with
first divergence ranging from index 1 to 121. Its original reference cohort
and production batch differ; this observation is not same-batch determinism.
No numerical equality predicate affects completion. Native ModelOS numerical
comparison remains unmeasured.

The actual startup reports 4.45 GiB available KV memory, 63,488 cache tokens
and full-context concurrency 7.75x; admission sixteen starts successfully.
Original profiling/warmup still takes 709.86 s; engine initialization totals
857.88 s. Those startup intervals are excluded from request TTFT. Peak tree
RSS is 36,118,581,248 bytes under the 36,507,222,016-byte watchdog budget,
without kernel enforcement. The same-checkpoint second baseline is now
measured on SM120; no healthy rerun is needed. Native factory routing and
physical native requests/timing remain outstanding.

A scoped composition-root test now reproduces the remaining native routing
gap directly from the sole disk's actual header and directory. The private
hybrid factory admits the schema with a 1,272-byte, eight-byte-aligned context,
64 layers and key 4. The executable composition factory returns named
`Invalid` from native_layout; the test fails in 0.66 s before any GPU setup.
Its second half will also exercise bind_native and state geometry once routing
is supplied. The test is data-dependent and ignored by default. An initial
fixture compile tried to compare the Header type without its Eq/Debug traits;
explicit public-field comparison fixes the fixture, and both logs remain.

The concrete two-method delegation patch is retained in the lane directory
as `qwen35-composition-delegate.patch`. `git apply --check` succeeds against
the current shared tree; the protected composition file is unchanged. This
is a reviewable integration handoff, with no alternate factory owner, boot
Image or Ready path. Kernel compilation of that patch is still the file
owner's work after application.


The original large-row NVFP4 quantizer now has a separate source-evidence
extractor (`quantization --tma`). It joins the two actual replayed 2,048-row
linear graphs to their loaded BF16 input views, named input-scale owners and
following blockscaled GEMM input/scale descriptors. Columns are 5,120 and
17,408. Each original launch is grid 128 × 1 × 1, block 288 × 1 × 1, with
66,560 bytes of dynamic shared memory. Original ELF and observed launch
parameter layouts agree.

The compiler places the opaque 128-byte CUtensorMap argument at parameter
offset 128. Ordinary fields end at offset 52, leaving a 76-byte alignment
hole. Thus each complete parameter bank occupies 256 bytes, although its
semantic fields sum to 180 bytes. Concatenating those fields would produce
the wrong ABI. The source encoder describes a BF16 rank-three tensor with
dimensions [64, 2048, K/64], byte strides [2K, 128], tile [64, 16, 8] and
128-byte swizzling. Original descriptor bytes remain in the raw observation;
the extractor does not supply a new descriptor encoder.

Three focused Python cases pass in under 0.01 s, covering the sparse compiler
layout, both witnessed geometries and descriptor/input identity. The actual
source extraction takes 0.16 s and writes a 788-byte two-case bank under
`qwen35-tma-quant-source-r1/quantizers-joined.bin`, with explicit provenance in
its adjacent JSON. A small source ABI fixture is committed for reproduction.
The scoped Rust common-loader/Sequence case compiles in 0.25 s; execution is
next. It relocates explicit observed address fields in a CPU fixture and does
not constitute a runtime TMA descriptor implementation.

Original cuobjdump output is retained in the same job, including the target
SASS and ELF metadata. The target SASS uses `UTMALDG.3D ... desc[URZ]` and
`desc[UR4]`; this differs from the explicit global CB0 descriptor-address
flow observed for nvjet. These are observations, not evidence of a loader
failure or a qualified native TMA launch. Its loading requirements still
need physical qualification. The serving recipe and sole model Image remain
unchanged and continue to use the original plain NVFP4 quantizer. No native
request, TTFT or numerical result follows from this source ABI work.


The TMA common-loader/Sequence case now passes in 0.31 s. Both original
CUBINs load on the host, their 512 total argument bytes occupy the correct
CB0 locations, and two calls encode into 3,456 descriptor bytes and 21 push
words with one root. Uploads, physical data, MMU visibility and completion
remain emulated; this establishes no native TMA execution or numerical result.
The first fixture run failed because it selected the tenth ELF parameter by
iteration position; this original metadata lists parameters in reverse ordinal
order. Selecting ordinal 9 fixes the fixture. No loader or runtime code changes;
the named failed run and corrected log both remain in the source job.


The original TMA pointer flow is now resolved on the host: at SASS PC 0x780,
`LDC.64 R20, c[0x0][0x348]` reads the parameter-start pointer; PC 0x990 adds
0x80, and the pair enters UR6/UR7 before the first UTMALDG.3D at 0xab0.
`parameter-start-flow.json` retains those exact instructions. The common
binder already supplies that parameter-start pointer. This is an inference
from original instruction flow and the source ABI; original driver-header
values were not captured and native GPU execution remains unobserved.

Exact original TMA templates are now part of the same hybrid recipe. Each
320-byte, address-free template preserves the original descriptor geometry
and relocates the four explicit tensor pointers plus the descriptor's input
address. Image kind 4 binds the existing original CUBIN entry; compiled Op 37
names it. Physical 2,048-row gate/up and down projections select their exact
original widths. Other dimensions and older Images keep the existing plain
quantizer. The sampler/head, state ownership, common compiler/Step and Commit
are unchanged. No device arithmetic, kernel or second runtime was written.

Three scoped Rust cases pass in 0.30 s: exact source argument reconstruction
for both widths, fresh mappings with complete input/output/scale bounds, and
actual original CUBIN/public Entry/Sequence encoding with emulated uploads.
Five Python cases pass in 0.006 s. The freestanding check passes in 2.99 s.
The complete prompt construction passes in 1.59 s on the new metadata preview:
125 logical / 128 physical rows select zero TMA quantizers; 2,048 logical and
physical rows / sixteen requests select 128. Both retain 1,462 kernels,
48 parallel GDN layers, sixteen full-attention layers and one tail head.
These are host construction results with emulated data, not numerical output
or TTFT gains.

The sole-Image dry run adds one entry and two templates using a container
already present: 49 Programs, 47 kernel facts and 21 templates, with no new
module or tail movement. Private inline metadata grows from 268,700 to
269,468 bytes. The planned Image grows by 4,096 bytes to 20,327,653,376 bytes
because the common directory grows. Tensor/program-bank offsets stay fixed.
In-place publication and one scoped common compiler/runtime confirmation
are next; physical native requests remain pending protected-root routing.


The TMA Image publication completes successfully (`qwen35-tma-quant-image-publish-r1`):
all four driver stages return zero. The sole disk keeps inode 4884232 and is
20,327,653,376 bytes. No tail bytes move and no tensor/program-bank offset
changes. The actual reader admits 49 Programs, 47 kernels, two callables and
21 templates. Module activation retains 68,912,544 charged staging bytes and
45 container copies; no new module container was added.

Whole-prompt common Compiled/Submission/Step confirmation passes in 14.81 s.
The 2,048-row sampled/hidden programs use 2,696,064 / 2,686,592 descriptor bytes
with three / one roots. They select 128 original TMA quantizers. The 128-row
programs retain 2,667,392 / 2,657,920 bytes with 83 / 81 roots and select none.
The same Engine/RuntimeSlot/Memory case passes in 45.79 s: B1 consumes a
2,048-token prompt then decodes; B16 consumes all sixteen 128-token prompts
then decodes; a 256-token prompt is split into hidden and sampled steps.
Each Request's consumed Version advances only after the emulated final fence.
These are CPU construction/control results with emulated physical data,
uploads and completions. Native GPU numerical comparison and performance
remain unmeasured; the executable composition root still lacks hybrid routing.


Preparing C exposed a shared scheduling defect for current-state-only models.
After a full parallel prompt, the prefix Store chooses at most prompt length
minus one inputs so a cache hit can still run the last input and output head.
A GDN checkpoint cannot project that older recurrent state from the completed
full prompt, so publication is skipped. The host scheduling reproduction records
128 requested inputs where the needed current-state boundary is 127.

The same owner now caps its requested prefill quantum at one before the
remaining prompt tail for cacheable requests using the dynamic prefix provider.
It passes that cap into the existing provider planner, keeping the provider's
retained quantum and Flight advancement consistent. The prefix copy still
holds the original producing Flight until its fence. Requests with sharing
scope zero and legacy fixed-prefix providers retain their previous budget.
There is no model-name dispatch, second state owner or codec rollback.

All 51 object-owner CPU cases pass in under 0.01 s, including eight prefix
publication cases covering current-state boundary, private-request budget,
publication fences, cancellation and retained reader/host charges. The
freestanding check passes in 3.06 s. A scoped actual hybrid RuntimeSlot case
is prepared to consume 127 hidden inputs, project that exact current state,
consume the last input with sampling, then decode. Its GPU data and fences
will be emulated; execution is next. Physical RAM/disk reuse on 27B and Flash
remains unmeasured, as does native 27B output.


The actual hybrid RuntimeSlot boundary case passes in 15.25 s
(`qwen35-prefix-boundary-host-r1/runtime.log`). Its first Step consumes 127
inputs without sampling, using 1,458 kernels, then exposes a 128-region,
336-byte-schema checkpoint carrying 158,105,600 payload bytes. After the last
input, 982 kernels produce the sampled token and the current 128-input
checkpoint carries 158,138,368 bytes. One subsequent decode also completes.
Fresh restore-target projections preserve their initial Version. No copy,
restore publication or physical GPU operation is inferred from projection;
uploads, arithmetic, MMU visibility and final fences remain emulated.


The existing joined radix/ObjectMove migration leaf is now exposed by
`memory::prefix::Migration`. Its implementation moves from the Engine prefix
module to Memory; there is one implementation and no new transport or poll
loop. Its twelve existing disk movement cases pass in under 0.01 s, covering
queued flush, different RAM placement, namespace/write authority, cancellation,
reader exclusion and uncertain completion. The freestanding check passes in
2.97 s.

A complete 27B checkpoint CPU fixture now exercises this same public capability
between SAVE and RESTORE. It retires the original frame mapping, writes the
entire frame through CacheQueue and ObjectMove, holds the flush incomplete,
then reads into a different RAM address and creates a fresh GPU mapping.
Snapshot identity and consumed Version remain the same; both radix tier
accounting and ObjectMemory wait for the same transfer fence. The fixture uses
synthetic state bytes and an emulated eight-slot BlockQueue, so this establishes
no physical NVMe/GPU bandwidth, serving cache hit or native model output. Its
actual full-frame execution is next. The serving Store still uses RAM only;
physical cache-device admission and owner wiring remain outstanding.


The full-frame CPU disk round trip now passes with both existing hybrid
snapshot cases (three cases, 4.95 s). The frame is 154,071,040 bytes, of which
154,042,368 bytes are model state. The emulated queue executes 37 writes,
one deliberately delayed flush and 37 reads, reaching eight commands in flight.
Whole-frame write and read differences are both zero; the restored 128-region
state payload also has zero byte differences. RAM placement and the frame's GPU
mapping change, while the same Snapshot and semantic Version survive. These
are synthetic bytes and CPU-emulated disk/DMA/flush, with no physical bandwidth,
serving-cache-hit or model-output result.

The first two fixture attempts undercounted radix RAM metadata and received
SPACE (-28). Exact capacity includes Cache, Node arena, Entry and token key,
as well as the backing. A subsequent attempt exposed the fixture's exact-key
lookup: prefix reuse needs one unconsumed input, so lookup now supplies a
four-token prompt for its three-token cached prefix. Both issues were in the
fixture. A concurrent M6 edit also briefly stopped models compilation at
qwen3/execution/mod.rs:383 and flash/runtime.rs:1524, which still used the
removed Image::format method; the owning lane updated those callers. No
protected source was changed by this work. Every failed log remains.

CacheQueue now offers admission into that same ObjectMemory namespace.
It validates the original queue's write authority before adding the Disk-tier
range, returns the original queue on refusal, and provides the exact namespace
bounds to the Move reservation. Fourteen disk movement CPU cases pass in under
0.01 s, including namespace collision, read-only refusal without allocation and
a full queued/flush-completed Move using the admitted queue. The freestanding
core check passes in 4.18 s. Device discovery and serving Store migration are
still unwired; these checks do not claim a physical disk-tier cache.


Disk-hit readback now has an explicit ownership handoff in the same Migration.
`begin_for_read` consumes the lookup's exact sole radix reader while the frame
moves from disk to RAM. New lookup remains hidden during MOVING. A completed
or fenced-cancelled move reconnects that original reader to the resulting
entry epoch; `take_reader` returns it only after the terminal data fence.
Admission refusal restores the caller's original lease. Other readers exclude
the move, and uncertain I/O retains the reader and both backings. This adds no
new key lookup, fabricated reader, cache index or polling loop.

All seventeen disk movement CPU cases pass in under 0.01 s, including the
three new reader handoff cases for success/invalidation, refusal/cancellation,
and accepted-but-uncertain readback. The freestanding core check passes in
1.80 s. The uncertain-I/O fixture first injected its fault before the transport
had accepted a data command; it now observes actual queue admission before
injecting uncertainty. Both logs remain.

The complete 27B frame fixture is updated to use this same reader handoff.
Its recompilation currently encounters a concurrent Flash prompt interface
change: prompt_step.rs:48 still calls the new engine::prompt::stages with
three arguments and destructures a pair, whereas it now takes caller-owned
stage storage. That Flash source is owned by the other lane and remains
untouched. The new reader handoff has core CPU coverage; its full model-frame
rerun is pending that compile fix. Physical cache admission and serving Store
migration/readback remain outstanding.


## Composition routing and full-frame reader confirmation

The public composition factory now delegates the actual 27B Image to its
private architecture factory (`cfc32f20`). The scoped host case
`composition_factory_binds_the_actual_hybrid_image_contract` passes in 1.55 s
(build 0.59 s), using the sole 20,327,653,376-byte Image. It exercises both
public `native_layout` and `bind_native`: the 1,272-byte, alignment-8 context
reports the Image's key 4, 64 layers and complete model geometry, with
7,219,937,280 bytes of state. These are CPU metadata/MMU fixtures; no GPU
activation, output token or serving time is established. The retained receipt
is `qwen35-composition-host-r1/factory-r3.log`; earlier named `Invalid`
refusals remain as raw evidence.

The full 27B Snapshot fixture now uses the original lookup reader handoff
through disk readback. `qwen35-disk-snapshot-host-r1/reader-fixture-r2.log`
passes in 5.03 s: 154,071,040 frame bytes, 154,042,368 payload bytes,
37 writes, one held queued flush, 37 reads and eight commands in flight.
Write, read and restored payload byte differences are all zero. The exact
reader returns with the resulting Entry epoch before its release; the same
Snapshot and semantic Version survive changed RAM and GPU virtual placement.
All bytes, DMA, flush and MMU completion are emulated; this is no physical
disk cache hit or bandwidth measurement.

One batched core CPU confirmation after namespace admission and reader
handoff passes 427 kernel-feature library cases, zero failures, in 0.79 s
(`prefix-disk-core-confirm-r1/core.log`, terminal status 0). It establishes no
physical device, model request or performance result.

The next confirmation builds the one canonical boot carrier with
`models/qwen3_5/boot.json` and debug information. Its dry-run selects only
the existing 27B model disk as `vda`, no graph model and no second build or
Image copy. Native first output and comparison numbers remain unmeasured.


## First native carrier and same-boot failure evidence

The canonical debug system build completes with status 0 in 22.74 s
(`qwen35-native-system-build-r1/done.json`). Its receipt names
`models/qwen3_5/boot.json`, the sole 27B model disk as `vda`, 32,768 MiB
of role RAM and the existing boot base. It replaces the prior boot Image;
no model tensor disk or kernel source/build is copied. This is a successful
build, with no GPU activation or native output claim.

The existing `--observe-owner` native diagnostic now also retains debugger
evidence when the original boot/request controller raises. Before the
original VM exits, `eval/observe_failure.py` opens that VM's QMP gdbserver,
reads CPU stacks, registers and current instruction bytes against the leased
canonical ELF, and writes its receipt and transcript under
`boot-failure-observation/`. It installs no breakpoint and writes no guest
memory. A debugger timeout is bounded to 20 s; a VM that was running is
resumed, an already paused VM is kept paused, and an observation error cannot
replace the original controller error. This diagnostic cannot qualify timings.
Three new host cases plus three existing owner-observation cases pass in
0.012 s, without any actual VM or GPU. The initial integration test overmocked
the global subprocess helper, causing a fixture-only record error; isolating
that fixture's result envelope fixes the test.

The first native request dry-run passes with the unchanged original
`sharegpt-4-128-fcbcdcbf395c` case, 128 inputs and 128 expected outputs,
`eval/bench/corpora/qwen35-nvfp4/reference.json`, B1 and the existing 600 s
boot deadline. It enables owner observation for same-boot diagnosis; its
wall times are diagnostic, not the number-5 benchmark. Native output,
mismatch rate and first divergence are still pending actual GPU execution.


## First actual GPU binding and unresolved completion

`qwen35-native-first-r1` reaches the actual 27B native binding: the original
bootstrap, model body reads, weights, 49 Programs (47 kernels and two helper
functions), local state, 7,219,937,280 state bytes and inputs all fence.
The original Instance reports key 4 and work-data readiness. The unchanged
128/128 B1 case submits once and receives HTTP 200, but receives zero SSE
events/tokens before the original 600 s deadline. It does not complete.
No output mismatch rate or performance number can be inferred from this run.

Same-boot QMP gdbserver observation succeeds (return code 0): the BSP is in
`GpuDevice::poll`, reached through `Gpu::poll_gpu`, the original Instance and
owner loop. Seven APs are idle. The 585 retained QMP progress samples and
`boot-failure-observation/gdb.log` show a pending GPU completion, without
identifying the stalled model entry. Peak supervised tree RSS is
34,530,021,376 bytes under 36,507,222,016; the kernel cgroup limit is false,
so this is the existing RSS-watchdog boundary. A compact receipt is
`qwen35-native-first-r1/first-native-summary.json`.

The first failure collector omitted the current Program/release value,
unflushed log ring and original channel error pages. The extended optional
collector reads those retained CPU aliases through the leased ELF's DWARF,
plus raw VF MMU fault-ring registers, without an inferior call, breakpoint,
PRAMIN selector change, mapping write or resource release. It saves the
original descriptor and push bytes and entry names/resources, so an accepted
command's completion boundary can be joined to its source entry. This is
additional failure evidence, with no claim that the hang is fixed. Three
scoped observer ownership/error-path host tests pass; offline inspection of
the canonical ELF confirms the actual registry, ring and runtime field paths.
The next GPU job is a targeted diagnostic with this added evidence, using
the same original case and boot carrier, rather than an algorithm change.


## First completed native GDN segment and the next unresolved segment

`qwen35-native-first-r2` again binds the actual 27B Image and submits the
original B1 request once, receives HTTP 200 and no SSE token before the
unchanged deadline. Its same-boot collector now retains the complete current
Program: 1,458 kernels, 81 roots, 978 copies and a 127-input hidden-state
Work, corresponding to the before-tail cache boundary. The actual primary
signal is 776, while its final Step value is 1.

The retained CPU push and QMD bytes join that value to real execution:
the first 17-kernel compute root publishes 773, then three padding copies
publish 774, 775 and 776. The next compute root should publish 777 and has
24 kernels, global ordinals 18 through 41. Thus the first GDN segment and
those copies completed, while the next root remains unresolved. This proves
completion boundaries, not numerical correctness of those kernels. The
root includes the output NVjet specialization, the first NVFP4 MLP and the
following GDN block; these data cannot yet identify one stalled entry.
`boot-failure-observation/command-boundary.json` keeps the decoded source
names, launch geometry and raw provenance. VF MMU ring GET/PUT are both
zero; the original notifier-page bytes are retained without calling them a
new decoded hardware fault.

An optional `Sequence::trace_kernels` diagnostic now uses the existing QMD
release1 encoder to write each generated kernel's ordinal. It preserves the
primary release, dependent links, copy ordering and original Step completion.
The hybrid bring-up caller explicitly enables it and reserves one word at
the end of its same charged coherent command arena, outside the slice used
for actual commands. No allocation, queue, polling owner, GPU kernel or
second runtime is added. The original path's recorded push has no timestamp
reports, so this diagnostic uses that command-tail word, not an assumed
active timer payload. The collector reads the original full arena's last
word. Remove the explicit hybrid enable and extra reserved word before
qualifying performance; per-kernel SYS release stores change observation
cost and may affect ordering.

Five scoped Sequence CPU cases pass, including ordinals spanning two
compute roots around a copy, preserved primary release, unchanged final
value and invalid-alias refusal. The freestanding model check passes in
3.21 s. These are descriptor/lifetime checks, with no physical kernel or
hang-fix claim. One canonical debug rebuild and one targeted GPU diagnostic
will establish the last completed ordinal on this same request.

The actual hybrid RuntimeSlot CPU carrier also passes with the traced
command layout in 15.40 s: 127 hidden prompt inputs, the final sampled input
and a decode retain the original Memory/Step/Version contract. The recorded
payload projections are 158,105,600 then 158,138,368 bytes. GPU math, MMU
visibility and final completions remain emulated in this carrier.


The traced canonical debug build completes with status 0 in 23.29 s, and its
new-Image native-request dry-run also returns 0
(`qwen35-native-progress-build-r1/stages.jsonl`). At 02:36:44 UTC the worker
is still blocked in `locks_lock_inode_wait` on the existing GPU flock;
its own VM and guest serial log do not exist yet. The dispatcher’s 15-minute
marker therefore describes queue delay, not a guest or GPU deadline failure.
No duplicate job or device reset is submitted. The same queued request will
supply the per-kernel observation when it acquires the original lease.


## 2026-11-19T05:41:57.117465+00:00 — composition routing regression

Read coordinator fix b28c4620: absent `modelos.qwen3_5` is a lookup error, and the optional architecture probe must let the ordinary Qwen3 validator run. Added a host regression beside the hybrid factory test, reading only the existing 0.6B Image directory, proving the missing tensor lookup, public `Models::native_layout`, public binding and key/1024-hidden/28-layer facts. Its real ObjectMemory/MMU fixture emulates mapping completion; no tensor payload or GPU arithmetic is read. One case passes in 0.02 s (compile 4.75 s); the existing actual27B factory case also passes in 1.50 s, context1272B/align8/64layers/key4. Logs: `/workspaces/modelos/jobs/qwen35-routing-regression-r1/{qwen3,hybrid}.log`. Neither the protected root nor the coordinator fix was changed.

The prior traced first27Brequest ended with HTTP200 and zero SSE by600s. Actual per-kernel progress21 and primary release776 place the first missing completion at original NVFP4 GEMM ordinal22, not before Program submission. It does not establish whether that kernel started or explain the missing release. No token, numerical comparison or timing result is claimed. Peak process-tree RSS34545995776B under36507222016B RSSwatch; no hard cgroup. Full raw retained in `qwen35-native-progress-r1`. Continuing source Params/launch analysis before another boot.


## 2026-11-19T05:46:52.631365+00:00 — original cluster builtin constants

The first uncompleted original NVFP4 GEMM reads `SR_CgaSize`, multiplies it by -0xa0 and loads integer cluster dimensions at `CB0[0x2a0 + index]`/`+4` and f32 reciprocals at `+0x10`/`+0x14`. Its original SASS is retained in `qwen35-native-progress-r1/boot-failure-observation/first-uncompleted-original.sass`. The actual failed native CB0 has zero in all these primary/fallback fields. Existing original CUDA driver controls (`/workspaces/core/mtp-family/family/controls`) provide independent evidence: among6570 CB0 records,6524 have both slots dimensions1,1,1 and reciprocals1f,1f,1f;46 have fallback1,1,1 and primary8,1,1/reciprocal0.125f,1f,1f. The generated Launch QMD contract uses one CTA per cluster.

The common driver-bank initializer now supplies the48 live bytes required by that contract, including on rebind. It copies no opaque driver fields/pointers and changes no model parameters, original kernels, captured graph QMDs, owner loop or release protocol. A48B raw fixture and provenance retain the first original header’s live spans. The host regression fails before the fix and passes after it; both `SR_CgaSize` slots now supply nonzero division geometry. Initial test invocation selected0cases because `--exact` needs the fully qualified name; retained corrected before/after logs select1case, fail then pass.

Scoped checks: one core builtin case passes; five Sequence cases pass; four original FP4 cases pass0.01s including actual CUTLASS CUBIN metadata/template/rebind and all3 retained B16 GEMM packets (6912parameterbytes,0differences). Freestanding models check passes3.38s. These are host ABI/ownership/encoding results. This is a confirmed missing driver ABI field, with the actual first-request hang’s GPU confirmation still pending; there is no first token or numerical/timing qualification.

The actual hybrid RuntimeSlot boundary fixture also passes15.25s on current HEAD:127hidden prompt tokens (1458kernels) ->1sampled tail token (982kernels) ->1decode (982kernels),128region current checkpoints with payload158105600/158138368B. Real module metadata, Memory ownership and command generation; GPU math, MMU visibility and releases remain emulated. Build dry-run for `models/qwen3_5/boot.json` passes; next is one detached canonical debug build and original128/128B1 functional request, retaining ordinal tracing for the diagnostic boundary.


## 2026-11-19T06:01:34.805565+00:00 — cluster-r1 terminal observation gap

Canonical debug build succeeds21.035504s; dry-run succeeds0.064281s. `models/qwen3_5/boot.json` boots the sole27B model; original modules/weights/KV/inputs bind successfully. The same128/128B1 request gets HTTP200 and zero SSE events, then times out at the unchanged600s deadline. Peak process-tree RSS34458955776B under36507222016B RSSwatch; no hard cgroup. Original QMP owner samples: 586.

The opted-in failure collector cannot launch its debugger: host `gdb` is absent (`FileNotFoundError`), and `native.json`/per-kernel ordinal evidence is absent. The job is terminal1 and the VM has exited; no PID needs stopping. This result does not show whether the cluster fix moved computation past ordinal22. Raw receipt: `qwen35-native-cluster-r1/cluster-confirmation-summary.json`; all failed-run evidence is retained. Restore the host debugger (Debian candidate16.3-1), exercise its Python/DWARF support on the one rebuilt ELF, then collect one diagnostic request. This is an observation dependency repair, no additional kernel change or performance experiment.


## 2026-11-19T06:20:02.388346+00:00 — shared build handoff

Adopted one outer transaction flock, `/workspaces/core/mtp-build.submit.lock`, for both lanes from before their build until their test/bench `--wait` completes. Omp’s bench invocation and Codex’s detached build/probe driver take that same outer flock. The builder still takes the existing two EX artifact leases itself, and jobs hold their existing SH leases. Keeping the outer transaction lock across the subprocess handoff closes the gap in which a different scene could replace the sole Image. The exact wrapper commands and current handoff are recorded in workspace `COORDINATION.md`; no benchmark settings, kernel output directory or extra Image is introduced.

During the initial06:18UTC inspection, the existing cluster-r2 worker holds BOTH SH leases and GPU lock; QEMU has run545s (frontend933s, includingqueue), within the unchanged600s deadline. Its retained `inputs.json` names `models/qwen3_5/boot.json`, and actual QEMU uses the sole27B model disk plus its recorded boot Image. Serial reaches key4/full activation with no repeated error. No live PID was stopped. This job predates the outerlock protocol but already protects its running Image through existing SH leases. Future drivers take the outerlock.

Dependency recovery succeeds: gdb install3.547365s/Python support0.057893s. The same canonical27B debug build succeeds14.469938s, offline RuntimeSlot/registry DWARF check0.075663s, request dry-run0.061757s. Request remains nonterminal at that observation: no post-fix ordinal/token claim.


## 2026-11-19T06:26:01.956390+00:00 — cluster-r2: MMU fault before recorded progress

Terminal1/HTTP200/zeroSSE by600s. GDB succeeds0 and native metadata is observed. Actual primarysignal0xfffffffe is the initial complement of final1, kernel ordinal0. The compute error notification is31 (`ROBUST_CHANNEL_FIFO_ERROR_MMU_ERR_FLT`, original NVIDIA `nverror.h`); the previous progress-r1 error notification was zero. VF MMU nonreplayable buffer0 PUT at0xb8300c is1; the prior collector only captured replayable buffer1’s descriptor. The fault address and originating engine are not yet recorded. No completed CE/kernel or token is claimed; this is an earlier fault boundary than old ordinal22.

The CPU source for the current first root contains the corrected48 cluster bytes at both ABI slots. This validates construction, not their upload, since no intermediate release is observed. Peak process-tree RSS34548277248B under36507222016B RSSwatch/no hard cgroup. Full raw remains in `qwen35-native-cluster-r2`, compact `cluster-confirmation-summary.json`. No live process needs stopping. Extend the same-guest read-only observation to original VF MMU fault address/info and nonreplayable buffer0 before choosing a mapping fix.


## 2026-11-19T06:28:30.743777+00:00 — nonreplayable fault observation

The opted-in same-guest failure helper now reads the original Blackwell VF MMU ADDR/INST/INFO/STATUS registers and both existing fault-buffer descriptors (gb100/dev_vm.h offsets0x3080..0x3094 and0x3000+32*i, mapped atVF0xb80000). For physical SYS DMA views it preserves the latest32B C369 record, including all8words/rawbytes, whether or not VALID remains set; unavailable aliases/unsupported apertures are observation data. No GET acknowledgement, STATUS clear, PRAMIN selector, mapping write, inferior call, retry or completion assertion is added. The actual retained Program’s Mapping VA/extent/root/Object IDs are also recorded for an offline fault-address join. Existing native metadata still survives partial optional-observation failures.

11 focused CPU observer cases pass0.011s. New cases exercise nonreplayable0 with replayable1 unavailable, original64-bit address/instance/engine/word preservation, PUT wrap and failed DMA reads while retaining registers. Existing same-guest ownership/error cases pass; these synthetic reads are not a GPU/MMU qualification. Changed Python parses and diff checks pass. A source-only observer repair still needs one real failed-guest capture; no production kernel or serving runtime changed.


## 2026-11-19T06:46:50.276413+00:00 — mmu-r1: completed binding was treated as unloaded

Terminal1/HTTP200/zeroSSE/600s; GDB0/native metadata succeeds. Signal remains0xfffffffe, ordinal0;66 retained Mapping references are visible. The last, descriptor destination object240, has root_tier0xffffffff while the preceding65 have validVRAM root1/address262144. This matches an `Option<Mapped>` already taken into retirement while its bound reference remains reachable. MMU live INFO VALID is false; both fault-ring views are unavailable, so their raw register addresses do not establish a fault VA. Peak process-tree RSS34554748928B under36507222016B RSSwatch/no hard cgroup. Raw `qwen35-native-mmu-r1` retained, compact `mmu-summary.json`.

Source cause: `Completed::poll`’s new c4c11f9a unload cleanup uses `Acceptance::is_prepared() && !has_binding()` as `recycled`. Every successful `bind_image` consumes Acceptance’s binding into the Engine, so the condition also holds during normal Ready service; `retire_stages` then starts unmapping its descriptor destination. It must distinguish a binding handed to the live Engine from a binding actually released by unload. The existing Engine `native` owner supplies that distinction. This explains the new earlier MMU fault after c4c11f9a; old progress-r1 ordinal22 predates it and remains a separate bring-up boundary. No old commit is reverted.


## 2026-11-19T06:48:24.033682+00:00 — retain stages owned by the live Engine

Forward fix in `os/engine/images.rs`: automatic recycling of a prepared, handed-off Acceptance now also requires `instance.engine.native.is_none()`. The explicit Retired cleanup remains; ordinary placement teardown retains its original detach/drain path. A normal Ready/working Engine still owning the binding no longer enters unload cleanup. No descriptor/kernel code, model runtime, protected root, benchmark settings or design document changes.

Host confirmation: all437 kernel-feature core library cases pass0.74s (including original unload/reload/activation lifecycle tests); actual27B RuntimeSlot current-checkpoint case passes15.20s through127hidden tokens/1458kernels ->1sampled tail/982kernels ->decode/982kernels. That fixture uses real metadata/Memory ownership but emulates GPU math/MMU/activation/releases; it does not reproduce the completed-Image owner’s real MMU teardown, so GPU confirmation remains necessary. Freestanding models check passes3.23s. Build dry-run and detached-driver syntax/AST pass. Logs `/workspaces/modelos/jobs/qwen35-live-stage-host-r1`. Next one original128/128B1 request under the shared outer build/submission flock. Old pre-c4c11f9a ordinal22 remains a separate possible next boundary.


## 2026-11-19T07:13:32.198462+00:00 — Ready binding handoff regression and GPU confirmation

4f6dcf80 is confirmed on the actual live-stage-r1 GPU guest: all66 retained Mapping roots are valid tier1, channel notification words are all0, primary release776 and diagnostic kernel ordinal21. Build20.939564s/dry-run0.062532s/GDB0. The original128/128B1 request still returns HTTP200 with0SSE and no token by600s; first unfinished ordinal22 is the separate original NVFP4 GEMM. Peak tree RSS34554662912B under36507222016B RSSwatch, no hard cgroup. Raw job and live-stage-summary.json retained. These observations show removal of premature live-stage unmapping, not successful inference.

The requested regression uses real Acceptance.take_binding, Binding.after_retention and Instance.bind_model_activation: the Instance becomes Ready with Acceptance prepared/binding absent while Engine owns the binding. Repeated cleanup decisions retain the stage, draining retains it, actual retire releases the Engine binding and allows recycling, and activate reaches Restoring with rebuild required. Only device work and the completed activation fence are emulated; metadata-only stage fixture makes no MMU teardown claim. The exact production cleanup decision is shared with Completed.poll. Focused case passes0.00s after1.68s compilation; all438 core library cases pass0.74s. Logs qwen35-stage-handoff-host-r1 preserve initial fixture compile failures and passing rerun.


## 2026-11-19T07:14:48.089687+00:00 — bench build/submission handoff

bench run now holds the agreed `<build>.submit.lock` across its scene-input build, post-build model identity read and test subprocess; --wait retains it through teardown, non-wait test freezes its submission before returning. Existing artifact leases remain child-owned. Dry-run still performs no build and reads the existing carrier. This closes the separate build/read subprocess gap, rather than treating per-process artifact locks as a transaction. A real build validates the newly selected carrier after replacement, not the previous scene before building. Benchmark configurations/settings are untouched.

17 focused bench CPU cases pass0.942s. A new test attempts an independent nonblocking flock during both mocked child calls, checks identity read follows the build, and checks release for wait/non-wait/build failure; no GPU or real build was launched. Codex direct build/test drivers keep their outer flock. bench now acquires it internally and must be invoked directly, without nesting the same external flock.


## 2026-11-19T07:22:14.011845+00:00 — original NVFP4 named-barrier resources

Read the CURRENT live-stage-r1 first unfinished QMD/CB0: ordinal22, original CUTLASS128x128x256 stages2, grid170x1x1/block384x1x1/registers168/shared84992B. The corrected48 cluster header bytes are present. The QMD declares only1 named CTA barrier. Original cuobjdump ELF for the same entry declares EIATTR_NUM_BARRIERS=8 (kind0x4c/formBVAL/value8), and its unmodified SASS executes BAR.SYNC ids0,1,7. The common generated QMD path was hardcoding1 for every kernel. NVIDIA QMDv5 defines the field at bits1141:1137 ([original field definitions](https://raw.githubusercontent.com/NVIDIA/open-gpu-doc/master/classes/compute/clcec0qmd.h)). Raw first-uncompleted-qmd.bin, CB0, original-elf.txt and named-barrier-mismatch.json remain with the failed job. This is a concrete resource mismatch; whether it explains the entire hang still needs GPU confirmation.

Forward fix reads the original per-entry EIATTR_NUM_BARRIERS into Kernel, Prepared and Launch, and the one Sequence serializer writes that value. Entries lacking the attribute retain the previous1 default; explicit0 is preserved. Captured QMDs already retain their own resource fields. The diagnostic observer also records this declared count. No original instruction, tensor, parameter geometry, runtime owner or benchmark setting changed.

Actual retained original CUBIN -> entry template -> production Sequence regression fails before with1 versus8, then all9 rendezvous cases pass0.00s after0.77s compilation. Test arguments are unpublished host bytes; no GPU arithmetic claim. All438 core cases pass0.73s, including template-reuse preservation of8 barriers. The actual sole27B Image/common RuntimeSlot fixture passes14.71s through127 hidden tokens ->1 sampled tail ->decode; real metadata/Memory/command construction, emulated math/MMU/fences. Freestanding check passes2.96s, build dry-run passes. Initial host test invocation/fixture compile errors remain in the raw logs, followed by the before failure and passing correction. Next: one detached build and original128/128B1 GPU functional request under the agreed outer lock.


## 2026-11-19T07:26:13.522141+00:00 — first complete native27B stream; numerical divergence remains

qwen35-native-barriers-r1 on e980a81b is terminal0. The actual original128/128B1 HTTP request returns all128 tokens after allocating each original entry's named barriers. This is the first complete native27B stream. Every output is token15 (text `0`), compared with the original SGLang reference:128 mismatches/128 compared (100%), first divergence index0 expected17/actual15, shared prefix0; text differs too. Original paired SGLang self-spread remains0/11520 tokens across90 observations. Completion establishes execution progress, not numerical correctness.

Sole carrier inputs models/qwen3_5/boot.json, sole model vda20327653376B, role32768MiB. Build20.745012s/dry-run0.061490s. Peak tree RSS34454323200B under36507222016B RSSwatch, no hard cgroup. Serial confirms the original first127-token hidden Program1458kernels/81roots/978copies fences; later sampled streams complete. Optional per-kernel ordinal tracing was enabled, so no qualified timing is reported. Same-guest failure collector correctly does not run on a completed request. Full raw retained; compact barriers-confirmation-summary.json.

Next remove the explicit architecture bring-up tail/trace and adapt the existing optional logits debugger to the actual hybrid workspace. Observe the first sampled head/cast after its own successful retirement, using retained typed Mapping/Buffer spans; report NaNs/top values before choosing a numerical fix. No optimization or baseline timing rerun.


## 2026-11-19T07:30:55.519172+00:00 — remove temporary trace and observe the first sampled hybrid logits

Removed the architecture-specific extra push word, reserved ordinal tail and unconditional trace_kernels call. The existing common optional diagnostic API remains. Normal27B programs now use their original complete push slice with no per-kernel progress release. The failure observer reports progress only if the actual last QMD explicitly targets the reserved tail; it no longer labels an ordinary push word as an ordinal.

Extended the existing opt-in logits observer to the same Native compiler's hybrid data. It counts actual Compiled.Product::Tokens retirements, skipping hidden prompt continuations; requested output0 therefore means the first sampled step after the127-token hidden Program. Before retirement it reads the current CPU QMD roots/chain and exact softcap_inplace_logits_kernel CB0 parameters to locate original BF16 head and FP32 cast operands inside the retained workspace Mapping. It reads those GPU operands only after the original retirement returns, through the existing temporarily saved/restored PRAMIN selector. No inferior call, new runtime, storage layout formula, sampler or kernel is added. Observation failure remains a separate receipt and does not decide request completion.

11 CPU observer cases pass0.003s, including hidden/token distinction, actual packet/QMD chaining across CE-separated roots, exact relocated cast parameters, missing banks, descriptor bounds and cycles. Real soleImage/common RuntimeSlot127hidden ->1sample ->decode passes15.24s (math/MMU/fences emulated), freestanding check1.24s; changed Python AST/diff checks pass. Next one untraced original128/128B1 request with --observe-logits-step0; the actual GPU logits/NaNs remain unknown until that capture.


## 2026-11-19T07:40:17.212552+00:00 — untraced first sampled logits are finite; cast and sampler agree

qwen35-native-logits-r1 on acd83a09 is terminal0. Untraced original128/128B1 still completes all128 tokens, all15; reference mismatch128/128, firstindex0 expected17/actual15. Existing debugger observation succeeds (GDB0, PRAMIN selector restored), on actual sampled step2/position127/count1, after the hidden127-token step. All248320 FP32 logits are finite, no NaNs or zeros; range[-13.375,9.625]. Exact BF16-to-FP32 comparison has0/248320 differences. Top1 token15=9.625, top2 token16=9.4375, gap0.1875; reference token17=8.75. The original sampler selected the actual maximum. This localizes the numerical difference upstream of cast/argmax; it is not a NaN sampler symptom.

Build17.780816s/dry-run0.058714s. Peak tree RSS34583523328B under36507222016B RSSwatch, no hard cgroup. All source/logit bytes and logits-summary.json remain in the job. Observation pauses the original guest for data reads; no timing is qualified. Its optional metadata_publication observation is absent because the hybrid compiler records its input copy directly and has no refreshed InputUpload slot; this does not invalidate the head/cast read. Next check actual input/operand bindings and first numerical stages against the retained original source.


## 2026-11-19T07:47:34.094565+00:00 — retain actual input and head-quantization operands

The existing optional successful-retirement observer now also preserves the current CPU descriptor/push bytes and original entry registry. For the hybrid sampled Program it decodes the actual indexSelect and last head FP4-quantizer CB0 arguments: GPU input IDs, BF16 head input, packed FP4 input, swizzled E4M3 scales and original input-scale scalar. It retains the CPU metadata IDs at the corresponding source offset and one original embedding row. GPU reads select each operand's actual retained Mapping/root, after the same successful retirement. No model layout is reconstructed, no kernel is changed, and missing optional data remain observation errors. These operands allow an exact next original-kernel control without a new weight export.

12 CPU observer cases pass0.002s. New original-ABI cases check relocated embedding/quantizer fields, B1/B16 extents for128x4/8x4/linear SF layouts, null scale and truncated records. Python parses/diff checks pass. The pre-build request dry-run correctly refuses the currently replaced single0.6B carrier (no admitted27B binding); the detached pipeline first rebuilds from models/qwen3_5/boot.json under the agreed transaction lock, then repeats the request dry-run before submission. No request was submitted against the other lane's carrier. Actual GPU input/quantizer bytes remain pending.


## 2026-11-19T07:53:14.904249+00:00 — actual input IDs and embedding bytes agree

head-operands-r1 is terminal0; untraced128-token stream remains all15/reference128mismatches. On actual step2/position127/count1, both CPU metadata and GPU indexSelect input are16, the original prompt tail. The captured10240B GPU embedding row16 equals the soleImage tensor row byte for byte (0 differences). Head input_scale_inv is46.14591979980469, all4 bytes equal the soleImage tensor. All six requested operand views are observed through their own retained roots; GDB0 and selector restored.

Head input5120BF16 values is finite, range[-32.5,25.875], RMS1.7069959743. Packed FP4 has2549/2560 nonzero bytes; swizzled SF has320/40960 nonzero bytes, as one live row in128-row padding. Head/cast retain the earlier finite top15=9.625,16=9.4375 and candidate17=8.75. Current CPU descriptors/push/registry and original embedding/quantizer parameter bytes are retained. These show actual input identity and one model-data row, not whole-model numerical correctness.

Build14.903223s/dry-run0.066520s; peak tree RSS34583875584B under36507222016B RSSwatch/no hard cgroup. All raw and head-operands-summary.json remain. Next one original-CUDA control using this exact native BF16 head input, original quantizer/CUTLASS bodies and soleImage head tensors. Compare packed bytes, SF live bytes and head outputs as numbers; this separates a head/resource mismatch from an upstream hidden-state difference. No healthy serving benchmark rerun or new GPU kernel.


## 2026-11-19T08:04:15.074420+00:00 — original CUDA component control prepared

Added an original-component adapter to the existing GPU suite/queue, stock guest and GPU/memory ownership. Its model-specific plan reads the retained actual sampled QMD/CB0 and the sole27B Image's original CUBIN/head tensor extents. The model Image remains one read-only raw data disk; no second weights export, source tree, kernel build or hand-written GPU body is produced. No ModelOS build is required for this source-only job, so the shared build-to-submission transaction is untouched. The receipt carries the component boundary rather than an HTTP/timing claim.

The control first launches the original CUTLASS head on exactly the captured native packed input/SF. It then launches the original quantizer on the captured native BF16 hidden state and original input scale, records packed/SF differences, and repeats the original head. Opaque TMA addresses are replaced through the original CUDA driver, with descriptor-byte differences also reported. All numerical differences remain observations; original API execution and completed output reads establish component completion. This does not establish full-model correctness or reference hidden-state agreement.

20 scoped CPU cases pass0.125s, including actual Image/original CUBIN parameter layouts: quantizer52B with nine original ABI fields, head2304B, source member patch offsets128/384/640/896/1320/1664. Actual quantizer grid128x1x1/block512x1x1/shared0; head grid170x1x1/block384x1x1/dynamic shared83968B. Mocked guest tests preserve the sole read-only disk path, reject incomplete/API-failed controls, and accept completed numerical divergence. Changed Python parsing/diff checks and host-only plan generation pass; no CUDA context or GPU math ran on host. Plan/config receipts are retained at qwen35-stage-handoff-host-r1. Next one detached original-CUDA component job; first correct native token remains outstanding.


## 2026-11-19T08:08:35.039639+00:00 — source control refused before CUDA; fix diskless QEMU argv

qwen35-head-cuda-control-r1 is terminal1 before any guest/CUDA component output. Actual source-control/eval-boot.log says QEMU `Unknown protocol` for a bare default virtio-blk JSON value. The common no_disk removal slice deleted the default disk's objects/drive/device key but omitted the final device value, leaving it as a positional QEMU argument. The observed ConnectionRefusedError was the resulting closed QMP socket. No model comparison, GPU numerical result or live process to stop; all raw data retained. Peak tree RSS241762304B under36507222016B RSSwatch, no hard cgroup; guest RSS0.

Forward fix includes that final value in the removed range. A host regression exercises actual Guest.start through its actual subprocess.Popen boundary with device/process launch mocked. It fails before on exactly the orphan JSON and passes after, covering no_disk with its sole read-only data disk and the normal default-plus-data-disk path.21 related CPU cases pass0.146s, including actual original CUBIN ABI and existing observer/submission tests; diff check passes. No guest policy, benchmark setting, model/kernel instruction or Image changes. Before/after logs remain in qwen35-stage-handoff-host-r1. Next one detached source-control-r2 with the same captured operands/original modules/sole model Image.


## 2026-11-19T08:11:24.121113+00:00 — original CUDA head and quantizer agree byte for byte

qwen35-head-cuda-control-r2 is terminal0, original CUDA API execution/output reads complete. On the exact captured native BF16 input, original quantization produces0/2560 packed-byte differences and0/40960 SF-byte differences, padding included. Original CUTLASS head on captured packed/SF and again on original-CUDA-recomputed packed/SF both produce0/496640 byte differences,0/248320 BF16 element differences, no NaNs, maximum absolute difference0. Both retain top15=9.625 and16=9.4375. All five TMA descriptors' driver address replacements agree with native explicit base patches (0 byte differences). Original soleImage head weights/modules were read directly from the read-only disk, with no second export.

This removes the final quantizer/head/cast/sampler as the observed source of divergence for this input. The input hidden state still lacks agreement with the original full model. This component control does not establish whole-model correctness; native128-token output remains all15 versus original first17. Next capture the original model's same-prompt hidden-state/stage boundary, then locate the earliest concrete upstream difference. No numerical gate or timing qualification.

Peak tree RSS34688442368B under36507222016B RSSwatch, no hard cgroup. Existing stock guest powers down normally, vendor0x10de afterwards; no wait-timeout or live own process to stop. Complete raw component outputs and compact head-control-summary.json retained. No native rebuild or full healthy benchmark was rerun for this head control.


## 2026-11-19T08:16:50.059790+00:00 — prepare original same-prompt eager-prefill stage observation

Added a model-specific read-only producer using the existing ModelRunner.load_model return observer, without changing shared capture/runtime code or the installed original model. It installs ordinary forward hooks on the original text layer stack, all64 layer boundaries and detailed modules in layers0/3/63. For the original source scene's two existing128/128B1 phases, it records actual IDs/positions and the last two token rows (positions126/127) of outputs and borrowed residuals, plus pending-update type names. Final layer-stack output is the original normalized hidden state. The hook performs only observation transfers; it neither completes pending residual arithmetic nor replaces output. Raw original shape/stride/address and saved tail extent are distinct metadata. Unselected startup/graph/decode work is untouched. Observation errors have explicit receipts and the original forward result continues.

The diagnostic config derives the existing qwen38-27b-nvfp4-source scene outside Git, preserving its command and request settings, replacing the post-load weight export with these stage observations. It exports no second weights file. Host input preparation succeeds, and the selected case sharegpt-4-128-fcbcdcbf395c has128 IDs with0 differences from the native reference input; actual guest IDs will also be retained.11 CPU cases pass0.068s, including the existing loader producer seam, exact original outputs/tail bytes, residual snapshots, ignored phases/row counts, hook removal after both phases, and nonfatal observation errors. CUDA remains uninitialized in these tests. This supplies missing source-state evidence, not a native correctness fix or timing run. Next one detached original source pair with stage capture.


## 2026-11-19T08:18:11.412376+00:00 — repair capture hook path after bench directory move

Pre-submission inspection found kernel-capture.sh still computes Python hooks from baseline_script.parents[2]. With the current eval/bench/scripts layout, that names absent eval/kernels/capture/recording, so no source observer would load. The wrapper now resolves the existing kernels/capture/recording/sitecustomize.py under a baseline-script ancestor. The original stock command/environment choices remain. The actual shell-wrapper regression updated to eval/bench fails before on PYTHONPATH and passes after; all11 observer/tensor/kernel-capture CPU cases pass0.056s, shell syntax/diff checks pass. Before/after logs retained; actual source path resolves to the sole checkout's kernels/capture/recording. No GPU job was submitted with the wrong hooks path.


## 2026-11-19T08:31:30.238255+00:00 — source pair completes; input IDs were not the same

qwen35-original-stages-r1 is terminal0; the original source pair completes128 output tokens with0 paired output differences, first17. The104 hooks install, but stages.json has0 captures and remains incomplete. Read the actual original multimodal path: general_mm_embed_routine calls the text model with input_ids=None and input_embeds; the observer incorrectly required a Tensor in that argument. Actual IDs remain in forward_batch.input_ids. This is a named observation dependency, not source hidden-state evidence. No tensor-error JSON or wait-timeout/live own guest.

Actual original source-prefill kernels under both reference and production phases have125 token rows. The common HTTP/SSE boundary sends the unchanged case text to stock SGLang, which tokenizes it with this checkpoint; the native boot reference directly sent the corpus's128 precomputed IDs. Running the installed original checkpoint tokenizer on that same unchanged text on CPU gives125 IDs,123 differences over the128-token maximum extent, first divergence0. This independently agrees with the125-row original GPU launch evidence; full actual GPU IDs are still unobserved. The ID values differ throughout, not just a three-token length discrepancy. Thus previous head agreement was a valid same-native-input component result, while the native/full-reference comparison used different input tokens. It does not yet show native math differs on identical source tokens.

Raw input-boundary-summary.json retains both arrays and source facts. Peak tree RSS36118589440B under36507222016B RSSwatch, no hard cgroup. The instrumented framework writes generic qualified flags; this run remains diagnostic with no timing qualification. Next fix observer batch-ID lookup/actual row count on CPU, and produce a separate functional reference input with the original tokenizer over the same text, preserving original outputs and leaving committed corpora/benchmark settings unchanged. Then one native same-text functional confirmation.


## 2026-11-19T08:34:09.989023+00:00 — bind functional input to original text tokenizer

Added a separate functional input producer models.qwen3_5.text_inputs. It calls the installed original checkpoint tokenizer over each selected case's unchanged HTTP text, retaining the original output IDs/text and nominal historical shape/batch fields. The diagnostic reference and full old/new token arrays live only in the new raw job qwen35-text-input-binding-r1; committed corpora, benchmark scenes/settings, expected outputs and the paper are untouched. Provenance names the original reference, corpus and tokenizer. Differences are observations, with no numerical gate. The actual selected125 IDs differ123/128 from the old corpus IDs. The latest original GPU output also matches the retained original reference0/128, so the expected output has not drifted.

Fixed the stage observer to read forward_batch.input_ids when the original multimodal layer-stack argument is None, retain input_embeds as a borrowed input, and use actual observed prefill row count for tail slicing. A different nominal corpus shape cannot suppress observation. Decode/startup/capture filtering remains observational.12 relevant CPU cases pass0.009s, including the actual None-plus-input_embeds call pattern with three actual rows versus four nominal rows, unchanged original computation, Unicode source text, original output/reference immutability, case selection, and retained old/new IDs. Actual checkpoint-tokenizer input production and Python parsing/diff checks pass with no host CUDA context. Next one detached native same-text125-input/128-output functional request through the original common HTTP/owner path; original settings and output reference remain. No native math change or correctness claim yet.


## 2026-11-19T08:37:55.862070+00:00 — first correct native27B token on the original text input

qwen35-native-same-text-r1 on563f0084 completes all128 outputs with actual125 original-tokenizer prompt IDs. First native token17 equals the unchanged original SGLang reference, and the first7 tokens agree. Full output still has116/128 mismatches (90.625%), first divergence index7 expected1865/actual2259; no whole-sequence equivalence claim. Original self-spread remains0/11520 across90 observations, and the latest stock pair still matches its retained original output0/128. Changing only the pretokenized functional input from the other tokenizer's corpus IDs to the same original text's checkpoint IDs changes the prior all15 stream into a matching first token/prefix. Original committed corpora, expected outputs and benchmark settings were untouched.

Actual successful-retirement observer step2/position124/count1 picks true maximum17=22.0 over15=20.375, gap1.625. All248320 logits are finite, no NaNs, range[-10.75,22.0]. Input CPU/GPU tail ID16 agrees; original124-token hidden prefill precedes the sampled tail. Debugger0/selector restored. Build15.020719s/dry-run0.060465s. Peak tree RSS34584059904B under36507222016B RSSwatch, no hard cgroup. Debugger data reads make this diagnostic, not qualified first-token/per-token timing. Raw same-text-summary.json and all source/operand/output evidence retained; no timeout or own process stop.

This closes the coordinator's immediate G6 first-token milestone, while later-output numerical divergence and number5's B1/B16 standard measurements remain open. Per the lane order, move to C's physical disk-tier function on Flash and27B; report the residual mismatch alongside future placement controls rather than turning equality into a gate. The original stage capture can be resumed with its corrected batch-ID observer when a concrete later numerical boundary needs it.


## 2026-11-19T08:43:26.673691+00:00 — B16 functional preflight before physical C integration

The full brief still requires B16 before C's physical disk run; the previous entry closes the first-token milestone, not all of G6. Standard timing/config reruns are handed to omp as the brief requests, while this lane confirms actual multi-request state/function. Existing vLLM run4 already supplies the second healthy baseline; it is not rerun. C inspection finds real RAM radix/Snapshot reuse and existing Migration/ObjectMove/CacheQueue primitives, but Store::poll has no physical cache-disk transport. This remains the next substantial implementation gap after the B16 functional probe. No C code changed yet.

Produced original-text checkpoint IDs for all17 retained cases outside Git. The16 short nominal128/128 cases have actual input lengths125,127,145,141,136,132,136,130,130,129,130,128,128,130,128,131; every original128-output reference is unchanged. A single actual soleImage/common RuntimeSlot test passes45.38s after1.90s compile, exercising2048-token B1,128-token B16 and256-token B1 chunked prefill followed by decode. Real metadata/Memory/command ownership is exercised, GPU arithmetic/visibility/fences emulated. The official16-request dry-run on the current carrier refuses missing27B binding because the other lane replaced it; no request was submitted against that carrier. Next detached pipeline rebuilds27B under submit.lock, repeats the actual dry-run, then submits one16-client functional cohort with per-case mismatches and actual prepared request/row counts recorded. No benchmark setting or numerical gate is introduced.


## 2026-11-19T08:56:46.832580+00:00 — actual sixteen-request27B Programs complete

qwen35-native-cohort16-r1 is terminal0: all16 offered/submitted requests finish128 outputs each,2048 total, no short/failed stream. The actual original compiler/owner serial log records16-request Programs, not just16 HTTP clients: the second prepared Program has1861 logical token rows/1462 kernels; subsequent decode Programs have16 requests/16 rows/1030 kernels. Ragged125..145-token source-text inputs remain distinct in their own contexts. All completion/reference observations and prepared shapes remain in cohort16-summary.json.

Numerically, 15/16 first tokens match; full outputs have1676/2048 mismatches (81.835938%). Every comparison is present, so both offered and completed denominators are2048. The existing original SGLang self-spread is0/11520 over90 observations. These are functional multi-request/Commit results with residual numerical differences, not whole-model equivalence or the standard B16 timing number. Peak tree RSS34455715840B under36507222016B RSSwatch, no hard cgroup. No timeout/live own process to stop. Full raw retained.

The immediate G6 bring-up has a matching B1 first token and a real16-request device Program completing each request; the remaining original floor timings and later-output differences stay explicit. Continue the ordered C implementation: wire the existing one-radix Snapshot/Migration/ObjectMove/CacheQueue primitives into physical disk spill/readback through the same owner, starting with ownership of the writable cache medium. No healthy baseline rerun or performance tuning.


## 2026-11-19T09:17:39.160266+00:00 — C Store frame/reader migration handoff

The existing Engine Store now exposes its original Snapshot/Entry to the original caller-owned Migration/CacheQueue Step, retains migration state through actual data/flush drainage, and returns the exact lookup reader after readback. A disk lookup reports Disk as its source even after its same Object is back in RAM. Placement labels distinguish tiers while Snapshot/ObjectMemory retain physical authority. Initial new tests refused reuse of the same source/destination placement label; the corrected tier labels pass. No Object, pin or physical address is manufactured from those labels.

Original GPU mapping retirement and RamBuffer pin export precede spill. A refusal returns the original pin/reader; uncertainty retains moving metadata. RAM readback remains charged before its new mapping. The existing mapping path now pins the relocated Snapshot Object, rather than allocating a fresh unrelated RAM frame; invalid disk frames are freed only after radix/mapping/readers drain. No second allocator, index, transport, owner loop or model arithmetic was added. The physical writable medium and serving-tick attachment are still unwired; this is a Store ownership step, not a hardware disk-prefix result.

All430 default core tests pass0.15s; all4 Store cases pass0.00s, including delayed flush publication, physical-address change with stable Object identity, exact reader/epoch handoff and unchanged reader on readback-capacity refusal. Disk commands/completions are CPU emulation, and the later model RESTORE completion is explicitly emulated. Freestanding models/core check passes4.38s. Kernel-feature full core run compiles and has439 passed/1 failed0.75s; the failure is the concurrent lifecycle writer's acceptance_tests.rs:200 unload fixture returning Quarantined. Its images.rs/step.rs remain untouched by this lane; the failure is recorded to that writer. Earlier intermediate compile errors and test refusals remain in raw c-store-* logs.5 existing native-placement client cases pass0.003s; diff check passes.

Next C subset establishes the27B RAM-prefix baseline around a same-Instance park/reactivation, before physical disk spill/readback is attached. The functional case keeps the same original125 input IDs and asks one output each time; original128-output reference/corpus/settings remain unchanged. A model's disk-backed activation will be reported separately from prefix-frame backing tier. No disk-prefix success or qualified timing is presumed.


## 2026-11-19T09:25:10.911225+00:00 — same Instance park/reactivate completes; numerical localization resumes

c27b-prefix-ram-r1 is terminal0. Both original125-input functional requests return HTTP200, complete one output, token17; the same Instance moves Ready1 -> Retained5 -> Ready1 without an error. Peak tree RSS34453438464B under36507222016B RSSwatch, no hard cgroup. There are0 ROLE_PREFIX SAVE/RESTORE receipts, so this confirms request completion across model reactivation, not a RAM-prefix hit. No writable cache medium is attached; model reload from its disk is not disk-prefix evidence. Compact prefix-ram-summary.json and all raw data remain. No timeout or process stop.

The coordinator's09:22 order supersedes the previous continuation: localize the later numerical divergence first, then the committed standard27B B1/B16 scene, then C's physical disk tier. C Store ports in f367d23c remain incomplete hardware integration. The open numerical facts remain116/128 B1 mismatches, firstindex7(expected1865/actual2259), and1676/2048 B16 mismatches against original self-spread0/11520; equality is a reported number, never a gate.

Resume the original per-layer observation with the already-fixed None-input/batch-ID/actual-row observer. The first observation run installed104 hooks but captured0 values, so its corrected rerun supplies missing evidence rather than repeating a healthy timing measurement. Existing source pair command, original text, shape and output budgets stay unchanged. Observe all64 layer outputs/borrowed residual tails and detailed modules in layers0/3/63, actual IDs/positions and final normalized hidden state; native's124-token hidden prefill and one-token sampled tail must be compared at the same actual position124.6 CPU observer/input-binding cases pass0.010s. Actual freeze_perf/verify preflight passes; the public test-perf CLI has no dry-run mode (the rejected attempt is retained), so preparation is checked through its existing functions. No native arithmetic/protected OS file/settings changes or qualified timing. Next one original source diagnostic, then compare with native stage operands to find the earliest differing operation.


## 2026-11-19T09:38:16.226938+00:00 — actual original per-layer values locate the disagreement before the head

qwen35-original-stages-r2 completes terminal0, both source phases complete with104 hooks and260 saved tensor views each. Actual125 input IDs equal the native same-text functional input0/125; positions end at124. All observed BF16 layer outputs, borrowed residuals and final normalized hidden state are byte-identical between the two original phases. Only the uint8 model.layers.0.mlp.down_proj.input.1 view (shape128x1088, no token axis) differs:3255/139264 bytes. Its full stored scale workspace includes shape padding; the observation does not assign those differences to live values. Original output self-spread0/11520 remains its separately recorded measure.

The actual original final normalized row124 differs from native-same-text-r1 head-input in5075/5120 BF16 elements; maximum absolute difference2.5, mean0.272343576, cosine0.977903545, both finite. Original RMS1.656562448 versus native1.678277731. This is same prompt position with different execution partition shapes (stock125-token prefill, native124 hidden then1 sampled), so the location is before the final quantizer/head, not proof of a particular arithmetic defect. Existing original-CUDA head equality was conditioned on identical native hidden input; it did not establish whole-model hidden equality. Raw stage-comparison-summary.json preserves the comparison and all260 per-view source repeat observations.

Peak tree RSS36060086272B under36507222016B RSSwatch, no hard cgroup; no timeout or process stop. Next inspect the earliest operation using these actual original embeddings/normalized row and the native Program's retained original norm/FP8 projection kernels, through the existing CUDA component-control adapter and sole read-only model Image. No model computation, native production command graph, benchmark settings or protected peer files change for that diagnostic.


## 2026-11-19T09:41:11.867455+00:00 — first-layer original-kernel component control prepared

Added models.qwen3_5.stage_control through the existing source_control GPU adapter. It reads the completed native sampled Program's actual first norm, static FP8 quantizer and SM12016384x5120 GEMV QMD/CB0, preserves scalar arguments and launch specialization, and replaces only allocation addresses for the original CUDA driver. Kernels and83896328B of first-layer tensors are read directly from the sole read-only model Image. No GPU instructions, alternate model runtime, weight export, native production graph change or benchmark setting change.

The actual source row is selected by position124 inside saved rows123/124, rather than nominal128. Its10240 embedding bytes equal the native Image-row observation exactly0 differences. The control compares the original norm against stock's normalized row, then compares the original native projection against stock's projected row using both native-control norm and the independently observed stock norm. This separates upstream norm effects from projection effects. The source computed a125-row prefill and the selected native entry computes1 row; a component difference will be reported with that shape boundary, not called a defect by itself.

9 CPU cases pass0.005s,1 existing real-artifact case skipped. Tests cover actual saved position versus nominal length, original QMD/CB0 scalar and resource preservation, nonfinite/finite numerical reporting and the unchanged component guest adapter. Actual source_control.freeze preflight succeeds using retained native descriptors and original source operands: norm52B/grid1/block128, quantizer56B/grid1/block256, projection32B/grid512/block256. The new Python modules parse and diff checks pass without a host CUDA context. Next one detached first-layer CUDA component guest; no native image rebuild or healthy baseline rerun.


## 2026-11-19T09:48:26.191317+00:00 — first norm exact; first original projection has three adjacent BF16 differences

qwen35-first-layer-cuda-r1 completes terminal0. Original native norm over the actual stock embedding row matches all5120 BF16 elements exactly. Both projection paths (control norm and independently captured stock norm) differ from stock's125-row prefill in3/16384 elements (0.018310546875%), all finite; max absolute0.03125, mean0.000002413988. The same original native1-row GEMV under stock CUDA reproduces these differences without ModelOS GPU submission. This is the earliest reproduced original-kernel difference, not yet an internal native-backbone stage readback.

Cells1215,11448,14941 differ by exactly one BF16 representation:0.12353515625 vs0.1240234375;-5.6875 vs-5.65625;-1.296875 vs-1.2890625. CPU FP64 dots of the actual quantized input and same Image weight rows lie7.83e-9,-4.84e-6,-8.58e-7 from their BF16 rounding midpoints. Native alpha equals the FP32 product of the original input/weight scales. The original SGLang GEMV source uses FP32 partial dot accumulators/warp reduction; stock prefill uses its original GEMM. The evidence is consistent with shape-dependent accumulation near a rounding boundary, not a wrong norm weight or scale binding. No arithmetic change is justified by these three cells alone. Raw first-projection-rounding.json retains values and boundaries.

Peak tree RSS34672066560B under36507222016B RSSwatch, no hard cgroup; no timeout or process stop. Deep normalized-hidden divergence and116/128 output differences remain open. Next capture actual native layer boundaries through optional diagnostic ordered copies in the same owner-charged scratch/Program, then use the existing post-retirement read-only observer. This will distinguish a small legitimate first projection spread from an additional deeper defect; standard timing and C remain after numerical localization.


## 2026-11-19T09:56:26.375248+00:00 — explicit native layer observation without changing ordinary Programs

Added --observe-stages to the sole builder. Only this diagnostic build enables137 ordered original Copy Ops into1478912B at the start of the same owner-charged scratch Mapping: actual last live row at nine first-layer boundaries/operands and each of64 layer outputs/borrowed residuals. Both cold-state initialization and original compute kernels remain in their existing Program; no new GPU kernel, Mapping, allocator, owner, runtime or weight copy. The original compiler checks disjoint retained Copy ranges and the original Step fence drains them. The existing post-retirement debugger reads these snapshots through the actual workspace Mapping, using the live Image's typed header/schema geometry. Ordinary builds have no observation allocation or Copy Ops.

The builder records the flag, implies existing DWARF support, and replaces the single image when either direction changes between diagnostic and ordinary build. A CPU cache regression verifies both replacement directions and identical-diagnostic reuse, so the standard bench's ordinary build cannot reuse the diagnostic carrier. Standard scenes/settings and protected peer OS paths are untouched. The added metadata marker names this diagnostic capability, not a completion or readiness grant.

Actual sole Image/common compiler/Submission/Step CPU bridge passes13.71s with observation and14.14s without, each covering B1/B16 and sampled/hidden Programs; original GPU arithmetic, upload and fence tails are emulated. Each of137 views has exactly one nonaliasing retained copy. B1 scratch46136576B versus44657664B; B16 scratch84690432B versus83211520B, delta1478912B. Normal classes/kernel counts remain identical. A geometry unit passes0.00s; freestanding kernel-feature models/core check with the observation flag passes7.95s.27 Python cases pass0.111s,1 existing real-artifact case skipped; actual public build dry-run reports the flag/DWARF and canonical path. Parsing/diff checks pass. No GPU stage values or model improvement is claimed yet.

Next one native diagnostic on the unchanged original125 input IDs, requesting only one output through the existing functional request file, with the original sampled-retirement observer. This supplies internal stage evidence without repeating the128-output healthy completion test. The outer build.submit.lock spans diagnostic replacement -> same-ELF observer support -> actual-carrier request dry-run -> submission/completion. Later standard B1/B16 uses the committed scene and its ordinary rebuild, without this flag/debugger.


## 2026-11-19T10:05:11.238668+00:00 — actual native first difference reproduced by the original kernel

qwen35-native-stages-r1 is terminal0 and completes the one-output request with token17. All137 real native stage views are observed and compared at position124, no observation errors/nonfinite elements; debugger exits0 and restores its selector. The actual embedding and first norm agree exactly with stock. The first differing operation is QKVZ projection:3/16384 BF16 elements differ, and all32768 native output bytes equal the independent original-CUDA GEMV control0 differences. This establishes the same first rounding difference in the actual native Program, not only the component control.

The gate branch differs20/96 BF16 elements from stock's125-row WMMA/split-K projection, maximum0.0625. CPU FP64 dot products over the identical actual normalized input and same Image BF16 weights, rounded to BF16, agree with native0/96; stock differs20/96. This independently supports a difference between the original single-row GEMV and prefill's BF16-workspace projection, not a wrong norm/weight/gate binding. Native gate RMS4.630705833 versus stock4.628730297. No original math change is justified at the first differing operations.

Later native differences are real and remain explicit: layer0 GDN output mean absolute7.02258e-5/max0.0009765625; layer0 MLP output0.000184740/max0.00390625; layer15 output0.00861285/max0.0439453125; layer31 output0.0588374/max0.5390625; layer47 output0.0978380/max0.693359375; layer63 output0.557464/max24. Final normalized hidden difference remains5075/5120, max2.5. These distinguish the first proven shape-dependent projection spread from the remaining accumulated deep difference; they do not attribute every later cell or establish whole-model numerical equivalence. Existing full B1 mismatch116/128 and B16 mismatch1676/2048 against original output self-spread0/11520 remain.

Peak tree RSS34571235328B under36507222016B RSSwatch, no hard cgroup. No timeout/process stop, no qualified timing for this diagnostic. Raw actual stages, per-view comparisons and first-gate-fp64-summary.json remain. Per coordinator09:22, proceed to the committed standard B1/B16 run now that the first differing operation is located and independently reproduced without evidence of a binding defect; differences remain reported, never a gate.

Preflight finds the standard27B scene is missing its inputs key, despite coordinator's intended a13c5f59 scene-owned Image selection. Its expected_model correctly names27B; current carrier is diagnostic. The existing bench transaction rebuilds only when inputs is present, so running it as-is would retain the diagnostic carrier. Correct only this missing runtime input binding to models/qwen3_5/boot.json, preserving every existing measurement setting/shape/repeat/reference/model identity. This restores the specified standalone27B scene and lets its existing builder replace the diagnostic Image under the shared lock before timing. No GPU timing job was submitted against the diagnostic carrier.


## 2026-11-19T10:06:43.736969+00:00 — bind the standard27B scene to its original intended Image

The committed27B ModelOS scene now names models/qwen3_5/boot.json through the existing inputs field. Before, the bench transaction would skip its build entirely because that field was absent, and would accept whichever currently built27B carrier passed model identity, including the diagnostic carrier. With this binding, the existing a13c5f59/ea86fabd transaction rebuilds the sole ordinary standalone27B Image before submitting it, under its own build.submit.lock. The builder's tested diagnostic-to-ordinary replacement removes both stage copies and debugger support.

Every prior scene key/value is unchanged: expected model/checkpoint, reference/corpora, three closed shapes128/128 B1,2048/128 B1,128/128 B16 and five repeats. This is a missing runtime model binding, not a measurement-setting change.22 existing bench/identity cases pass0.937s, the exact public standard command dry-run passes with the resolved inputs, and a one-off comparison with the prior JSON confirms every existing value is unchanged. Next one detached ./modelos bench run qwen38-27b-nvfp4-modelos --wait, using the committed scene and no observer/debugger flag. Existing healthy original SGLang/vLLM floors are retained.


## 2026-11-19T10:12:00.867700+00:00 — standard run refuses missing reference-pool binding before any guest

bench-qwen38-27b-nvfp4-modelos-native-r1 ends1/passFalse with ModelOS perf requires own original-worker reference_corpus. The ordinary standalone27B rebuild succeeded; the job's frozen build explicitly records observe_stages=False and debug_info=False. The subsequent perf manifest check refused before client initialization or any guest:0 guests,0 HTTP requests offered/completed, no profile/client result and no TTFT/TPOT number. Worker peak RSS58068992B under36507222016B watch, no hard cgroup; this is host preparation memory, not a model guest measurement. No wait-timeout or process stop. The failed standard index row and all raw evidence are retained.

The scene already declares immutable short/long original-run7 corpora, their expected outputs and the original reference.json/spread.json, but omits the separate reference_corpus field required by the standard client. Its closed cases consume those same per-case sglang-stock references; the missing field is only the existing reference-pool input binding. Connect it to the already declared short.jsonl without changing any case, expected output, corpus contents, model, shape, repeat, timing setting or open rate. This fixes the manifest cause rather than weakening reference checks or changing measurement settings. Next exact preflight and a new standard job; r1 evidence remains unchanged.


## 2026-11-19T10:13:29.118585+00:00 — wire the existing standard reference corpus without changing its data

Added only reference_corpus pointing to the same already declared immutable short.jsonl. Every prior scene key/value remains unchanged; a same-file check confirms this is the existing original-run7 short corpus, not a new reference or a replacement for long/closed references. Original closed cases still select per-case sglang-stock output IDs/text from their respective short/long corpora. The public standard dry-run and the actual freeze_perf/verify preparation succeed, and22 existing bench/identity CPU cases pass0.940s. The actual client reference-pool file is now present before its manifest check.

The earlier refusal is committed with its failed index row in fcafb753. Next standard native-r2 uses all original shapes/repeats and the existing bench build/submit transaction, without a debugger or observer. No check was removed and no timing has yet been obtained.


## 2026-11-19T10:26:25.039322+00:00 — partial standard populations and connection admission failure

bench-qwen38-27b-nvfp4-modelos-native-r2 ends1/passFalse after a600s /generate connect timeout. Five128/128 B1 repeats and one2048/128 B1 repeat complete128 outputs each:6 completed streams/768 tokens; a seventh client generate attempt cannot connect. Planned population15 batches/90 streams; B16 never starts. All completed rows have protocol-complete/per-token-SSE receipts. This is a partial failed standard job, not the full standard result.

Short B1 TTFTs6173.352,41.887,42.035,41.892,41.994ms, median41.994ms with the first6173.352ms sample explicitly retained. Client TPOT=stream tail/127, median14.378ms across all five. Each short output differs116/128; aggregate580/640. The one completed long B1 has TTFT192.244ms, TPOT15.078ms, total latency2.107123s,124/128 differing IDs. Combined compared mismatch704/768; the failed attempt has no comparison and is not counted equal/different. No B16 timing or full-run qualification. Raw partial-standard-summary.json retains every sample/denominator. Peak tree RSS35740753920B under36507222016B watch, no hard cgroup. No named GPU fault or live failed job remains; normal cleanup ended the guest.

Source shows a concrete server lifecycle gap: serve::read marks EOF, but the production stage calls neither net::close nor existing reclaim_idle. The TCP stack retains owned phase1 sockets until the owner releases them, so completed/disconnected HTTP connections cannot return slots to its listener. This is a source-supported explanation for connect failure after repeated successful batches, requiring an actual churn confirmation rather than a GPU/math guess. Next retire only empty, unowned connection slots; preserve live Requests, waiting encoded wires/decoder ownership and terminal-release receipts. Host ownership/churn checks precede a focused hardware subset. No settings/timeout workaround.

Index bookkeeping correction:8f9775f5 appended this job's existing failed row and one peer's already generated q1-rates-modelos-1795083446568458616 row. A Python ownership assertion failed, but the following shell commands continued. Neither row's data changed; the peer is notified in coordination and no history is reverted. Subsequent mutations stop on a failed prerequisite.


## 2026-11-19T10:34:07.554524+00:00 — return completed HTTP connections to the existing TCP owner

The real serving pass now retires empty EOF or unowned failed connections through the original TCP close/abort, and invokes the existing acknowledged-idle reclamation only between Requests. Live Requests, retained decoder/wire owners, partial headers/output and terminal-release receipts remain held; a failed close leaves the same slot/session for another pass. A transport read failure marks Lost so the owner can reclaim an unowned broken endpoint. Graceful close leaves queued TCP bytes in the original socket until FIN/ACK completion. No new connection pool, allocator, runtime, timeout policy, GPU operation or benchmark setting.

The original smoltcp/server/Net CPU fixture reproduces the old call sequence:17 completed HTTP responses and peer FINs leave17 owned CloseWait sockets; no listener remains, and the next connection stays SynSent. After the original owner retirement path is invoked, the same stack completes96 sequential real HTTP sessions through EOF/FIN/ACK with all HTTP slots returned. This is real stack/transport code over a simulated NIC, not a hardware claim. The failed standard guest declared33 connection slots; its corresponding exhaustion is the hardware confirmation still to be rerun.

All435 default core tests pass0.16s; all445 kernel-feature core tests pass0.73s. The focused21 serve tests include96 mock sessions beyond initial capacity, protected half-closed/live/decoder/terminal owners, and close/pressure retry behavior. The real-stack before/after fixture passes0.08s; an intermediate fixture assertion placed before response/EOF failed and its corrected log remains. Freestanding models/core check passes7.12s; diff checks and the exact public standard dry-run pass. Next one complete original standard run confirms this serving fix across its short/long/B16 populations, without observers or changed settings. Earlier partial rows remain separate.


## 2026-11-19T10:55:45.014932+00:00 — all ten B1 repeats finish; single-HTTP B16 response fails

Standard native-r3 ends1/passFalse after600s SSE read timeout on its first B16 batch. All five short and five long B1 batches finish128 tokens each:10 streams/1280 tokens, of planned15 batches/90 streams. Short B1 median TTFT41.848ms, TPOT14.377ms; first TTFT5896.635ms explicitly retained. Long B1 median TTFT192.088ms, TPOT15.046ms. TPOT is client stream tail/127. Raw partial-standard-summary.json retains all samples; no B16 or full-run number. Peak tree RSS35750203392B under36507222016B watch, no hard cgroup. Normal guest teardown completed; no timeout-stop or debugger.

This extends hardware progress past r2's six completed B1 streams after connection retirement7eab7418. The next failure is an established connection whose batched SSE does not finish. Source routes every row token to the first text decoder, ends the entire HTTP stream on the first row terminal and stores only one pending terminal acknowledgement. Prior successful cohort16 used16 independent HTTP requests and did not cover this single-HTTP batch path. Fix the serving/decoder ownership at this boundary, retaining each original Request handle until flush and acknowledgement; then confirm only the failed B16 subset before the complete original standard.


## 2026-11-19T11:00:31.178430+00:00 — preserve every row of one batched HTTP response

The serving path uses each Event.request decoder ID rather than feeding all rows into the first decoder. A row terminal keeps other rows streaming; only the final row appends the global DONE and HTTP zero chunk. Per-row original handles remain in the connection until transport flush and canonical release both succeed. Framed handles suppress repeated terminals without inventing Request completion. Each decoder drops after its own acknowledgement; the first ID is only an adoption marker and is not dropped again when another row finishes. Capacity refusal retains the unadmitted suffix of the same encoded body and resumes only that suffix, counting only its pending state demand. No repeated tokenizer/adoption or alternate runtime.

437 default core tests pass0.15s;447 kernel-feature tests pass0.75s. Freestanding core check passes2.00s using the existing build-std flags (the first command omitted build-std and could not find core; retained log, corrected invocation succeeds). New16-row single-HTTP test runs128 rounds, an early row terminal, repeated old terminal, terminal flush failure and a middle release failure; all16 original handles/decoders release once, exactly one response head/DONE/end chunk. A real Instance fixture fills seven slots, admits one of two rows, releases one occupied slot, and admits only the retained second row with unchanged wire/session and accurate demand. The first full test run caught an incomplete synthetic Stream demand condition; corrected to count only an actual pending suffix, all tests pass. Final admission arithmetic validates demand before engine side effects;23 serve tests and kernel check pass after this change.

The next GPU job uses the same original standard client and corpus for just the failed128/128B16 shape once, diagnostic only. Actual freeze/verify/model/original-reference preflight passes. The committed standard scene remains three shapes and five repeats; it will run completely after this functional subset completes. No debugger, observer, numerical gate, kernel math or benchmark-setting change. The prior native-r3 ten completed B1 streams differ1200/1280 IDs (short580/640;long620/640); this receipt is independent of completion and timing.


## 2026-11-19T11:36:16.569089+00:00 — single-HTTP B16 completes on hardware

qwen35-batched-http-r1 ends0; final done/perf-done/client-done all passTrue. One original standard-client JSON batch completes16/16 streams with128 outputs each:2048 tokens, protocol-completed. This confirms the b922d6e4 row decoder/terminal ownership fix at the previously failing single-HTTP boundary. Per-token SSE qualification is unavailable (null), not claimed. The original independent16-HTTP cohort was a different population.

Numerical comparison remains1676/2048 differing IDs (81.8359375%);15/16 first tokens agree;0/16 entire streams match. All16 original references are available; no failed/short row is treated as equal. Raw functional-batch-summary.json retains case denominators and first differences. No numerical gate. This cold subset has client TTFT6467.368ms, TPOT21.580ms (response-wide stream tail/127), total latency9.208069s, client aggregate222.414 output tokens/s including activation. This single diagnostic repeat is not the full standard floor. Peak tree RSS35872063488B under36507222016B watch; no hard cgroup. The frozen standalone27B build records debug_info=False/observe_stages=False and only the model's existing disk. No debugger/observation copies/new Image/base.

The earlier15min timeout was lock queueing: actual driver starts11:34:24UTC after the peer transaction releases and completes11:35:09UTC. No process was stopped. Raw build/client/guest/protocol outputs retained. The unchanged committed standard scene's public dry-run passes for native-r4. Next run all three original shapes with five repeats through ./modelos bench run, using its own internal build/submit lock and no outer flock; original SGLang/vLLM floors are not rerun.


## 2026-11-19T11:41:28.986730+00:00 — complete original standard:90 streams,11520 outputs

bench-qwen38-27b-nvfp4-modelos-native-r4 ends0; done/perf-done/client-done all passTrue. The committed three shapes each finish all five repeats:15/15 batches,90/90 streams,128 outputs each,11520 total tokens; no unavailable/short stream. HTTP/SSE protocol completion holds for every batch. Per-token SSE qualification remains null, so TPOT below is the response-wide client tail/127, not a verified distribution of per-row token intervals. No debugger/observer/stage-copy profiling; actual frozen ordinary27B build has debug_info=False/observe_stages=False. Original source floors are not rerun.

| Original shape | Repeats / streams | Median client TTFT ms | Median client TPOT ms | Median aggregate output tok/s | ID differences | Exact streams |
|---|---:|---:|---:|---:|---:|---:|
| 128/128 B1 | 5 / 5 | 41.804 | 14.379 | 68.519 | 580/640 | 0/5 |
| 2048/128 B1 | 5 / 5 | 193.013 | 15.054 | 60.814 | 620/640 | 0/5 |
| 128/128 B16 | 5 / 80 | 403.846 | 21.609 | 650.523 | 7898/10240 | 5/80 |

All five short TTFT samples are retained:6128.218,41.939,41.804,41.693,41.709ms; the first includes cold activation and is not discarded from the median. Full sample arrays/denominators are in raw standard-summary.json. Total ID differences9098/11520 (78.9756944444%);85/90 complete streams differ,5/90 match. These are numerical results, not completion gates. The existing original-reference self-spread remains0/11520; shape-specific rounding explains the first differing operation as previously observed, without a claim that every later difference is explained.

Peak tree RSS35802877952B under36507222016B watch; no hard cgroup. The optional bench function-check line says no segment finished because this is a closed-only scene with no trace segments to score; all15 closed batches above completed in final client receipts. No timeout or process stop. Original three-case/five-repeat settings and reference files stay unchanged. Its raw result-index row was already included unchanged by peer commit2a44a75b while committing the two q1 rows; do not append it again. This report supplies this lane's own completed receipt. Next coordinator item C: bind the existing physical writable cache transport and Migration to the original prefix owner, preserve Snapshot/reader/fence ownership, then exercise disk readback on27B/Flash.


## 2026-11-19T11:51:53.897970+00:00 — C: retain the writable medium and its original Migration

Added owner-private prefix::Medium, retaining the existing CacheQueue and pinned Migration together. Admission validates geometry/write authority before publishing its namespace in the same ObjectMemory. Spill/readback keep the original Store paired to that queue through data/flush completion; another Store cannot start, poll or cancel its outstanding operation. Normal reservation refusal returns the exact source pin; cancellation keeps ownership until drainage. The explicit physical constructor uses the existing ModelDisk::bring_up_cache, actual capacity and canonical memory table. This is a binding port, not a second cache index, transport or owner loop.

Six prefix CPU tests pass in both default and kernel builds, including two new cases. They hold queued flush incomplete, move the containing handle while Migration's address stays pinned, reject cross-Store operations without touching the queue, preserve Snapshot Object/Version and the exact original reader through readback, and retain the source pin after exhausted disk admission. Cancellation then returns the same Object to RAM. Transport/DMA payload completion is emulated; these tests establish no physical disk write or served cache hit. Freestanding core check passes0.64s. Initial test compiler errors used wrong enum names and attempted to copy a non-Copy reader; corrected to observe only its pointer/epoch, with raw logs retained.

Next connect this binding to boot and the original prefix service tick, with an explicit lifetime while MMU retirement is pending. During a selected spill, exclude new Store lookup before starting unmap; only the actual mapping fence allows pin handoff. Keep the existing last-input prefill frontier: owner objects.rs already caps cacheable dynamic prompts at remaining-1, and the provider uses that cap. No additional chunking change is warranted by the absence of a serial prefix line alone. Physical Flash/27B disk readback remains unfinished and unclaimed.


## 2026-11-19T12:02:31.386877+00:00 — C: boot binding and original prefix service tick

Boot now probes once after its catalogue/allocator are initialized. It selects the separately appended ordinal after all model/source disk descriptors and requires that device's offered writable/FLUSH capability before resetting/opening it; read-only model queues stay with their original owners. The actual admitted capacity enters the canonical ObjectMemory Disk tier. Its retained queue is handed to the first enabled prefix Store. This initial production binding is for one Store; cross-Store routing of a shared medium remains open.

The original prefix service advances its bound Migration before accessing a relocated frame or invoking model restore. RAM pressure selects an unleased frame, excludes new Store lookups throughout its multi-pass original MMU retirement, hands off the same pin, and posts the existing disk Move. Disk lookup uses its exact held reader for readback. Destination RAM reservation is charged before the data fence. Cancellation/refusal retain ownership; aborted spill reconstructs its CPU owner from the same post-fence RAM Object, never another allocation. Unknown pin ownership remains retained. Only actual committed Moves emit ROLE_PREFIX_MOVE from/to metadata. No new model runtime, cache index, allocator namespace, GPU kernel or independent polling loop.

A functional request file may explicitly name cache_volume; its resolved path/actual size reaches the existing boot writable_disks port. The unchanged guest implementation retains cache-output raw evidence. The committed benchmark scenes/settings are untouched. Python test uses a real temporary volume, the actual native request/boot input paths, and verifies the same original token/output budget and writable attachment. No eval/job.py or peer host-client code edit.

439 default core tests pass0.15s;450 kernel core tests pass0.74s. The final seven prefix cases pass0.00s, including exclusion of new readers while a selected unmap is pending. Final freestanding check passes0.50s; Python cache-volume test passes0.014s. Source review corrected a premature System-catalogue borrow by waiting for retained activation metadata, retained RAM charge during readback, and CPU ownership recovery after aborted spill. Tests emulate queue/MMU completion and still prove no guest disk hit.

Prepared one512MiB sparse raw cache and one original text-tokenized125-ID request with1 output, followed by the existing park/reactivate/same-case path without prefix flush or debugger. The initial exact public dry-run refused because the shared sole build is now Qwen3-0.6B; requested model is27B. No wrong-model guest was submitted and no check bypassed. Its receipt is retained. The detached driver will own build.submit.lock, rebuild ordinary standalone27B, rerun that exact public dry-run, then submit one functional boot job. Its first purpose is actual cache-device/Store binding plus RAM-prefix reuse; claim disk readback only if real committed Move receipts occur. More pressure/migration and Flash evidence remain required.


## 2026-11-19T12:07:45.835261+00:00 — cache binding attempt: requests pass, writable attachment absent

qwen35-prefix-cache-bind-r1 ends0; both125-input/1-output requests complete and return17, with the original park state5 and reactivation Ready state1. No qualified numerical reference or timing claim. Peak tree RSS34459090944B under36507222016B watch; no hard cgroup. No timeout/live failed process to stop. Raw cache-bind-summary.json retains these bounded outcomes.

Its frozen inputs explicitly declare the512MiB writable cache, but guest launcher.json has writable_disks=[] and cache_devices=[]; no cache-output volume exists and no ROLE_PREFIX_CACHE/ROLE_PREFIX_MOVE or prefix-save/restore receipt appears. This proves neither medium attachment nor a RAM/disk prefix hit. The boot branch of eval.job._run passes model data_disks but omits writable_disks, whereas the other guest adapter already forwards that field. The earlier input/boot preflight test did not exercise this final launcher boundary. Fix that exact branch, add an actual _run adapter test with a mocked VM launch, then repeat the same failed C subset. Retain every original raw input and guest record; do not interpret frontend0 or token17 as cache completion.


## 2026-11-19T12:10:26.360136+00:00 — forward the declared cache through the actual boot worker

The boot branch of eval.job._run now passes each original writable_disks path to the existing VM launcher, alongside the unchanged model disks. The new regression executes that actual worker branch with a mocked VM context for both absent and present cache volumes; it verifies separate firmware/model/writable arguments and successful boot verdict publication. Together with the request-file/boot-input test,2 Python cases pass0.006s. This covers the missing boundary that the prior preflight-only test did not reach. No new guest runner, volume-copy path, benchmark setting or numerical gate.

Prefix save now prints a bounded ROLE_PREFIX_PLAN skipped decision for existing busy/disabled, unsupported layout/prefix layout, or host-budget choices. It reports original position/need/limit/charge only; it is not a copy, fence or completed hit and changes no policy. This is needed to explain why the one-token functional run emitted no save/restore record. Seven prefix cases pass0.00s; freestanding check passes0.68s. The first check used an unavailable raw log helper; corrected to the original NUL-terminated serial writer before any GPU submission, with failed compiler output retained.

Next repeat only the same failed C attachment subset with a fresh512MiB raw volume:125 original input IDs,1 output, original park/reactivate and same case, no prefix flush/debugger/timing claim. The driver rebuilds ordinary standalone27B and runs the exact actual-model dry-run under the shared build/submit lock before launching. Require actual launcher cache_devices plus admitted/bound evidence before recording medium attachment; actual committed write/readback and model restore remain separate evidence.


## 2026-11-19T12:17:51.619327+00:00 — writable disk arrives; namespace and snapshot budget are separate refusals

qwen35-prefix-cache-bind-r2 ends0; original requests before/after park each return17, parked5/Ready1. Actual launcher now attaches one writable512MiB vdb and retains guest/cache-output-0.raw at536870912 bytes. Driver initializes model disk0 read-only and cache disk1 writable. This confirms the boot forwarding fix, but ROLE_PREFIX_CACHE refused code0 (Invalid), so no Store medium was bound. Peak tree RSS34473025536B under36507222016B watch, no hard cgroup; no timeout/process stop.

Source localizes cache admission refusal: platform::System imports the original read-only boot partition as a pinned Disk-tier Object at logical address0. The new cache also attempted address0, so canonical range overlap was correctly refused before any cache command. A cache needs a disjoint logical Disk range translated to its own device offset by the existing CacheQueue; the original boot Object must remain unchanged.

The new plan record also exposes the missing snapshot allowance: position124, required158044096 bytes, limit983040 bytes, charged0. Instance's current Envelope.host is computed as weights plus per-request ID/KV-index metadata only; prefix publication uses its remaining metadata bytes as the entire snapshot budget. Thus the actual154MB-class hybrid state is skipped, then the smaller prefix query is correctly refused because recurrent state cannot be projected backward. No saving/restoring/Move receipt exists; neither a RAM prefix hit nor a disk hit is claimed. Next add an explicit owner RAM allowance for dynamic snapshot accounting, backed by the original physical pool, preserving the immutable model envelope/request geometry and every real allocation check; test it alongside the namespace collision before the next C run.


## 2026-11-19T12:23:31.278982+00:00 — separate cache namespace and owner-granted snapshot RAM

The cache namespace now uses the existing high logical Disk range2<<48, translated by CacheQueue to this cache device's byte0. The boot partition stays a pinned source Object in its original logical Disk0 range. A new real ObjectMemory regression reproduces the overlap refusal, admits the disjoint cache without issuing I/O, and verifies the original pinned boot Object/extent unchanged. This changes no physical disk contents or Image descriptor.

Instance now holds a separate optional dynamic-prefix RAM allowance. After an actual native provider is bound/Ready, the boot owner grants headroom from the original physical RAM pool's current free bytes once. The allowance is a ceiling and reserves no bytes; every Snapshot/RamBuffer still allocates/pins the same canonical ObjectMemory, whose capacity remains authoritative. Image identity/envelope, Request storage/maximum batch and model geometry stay unchanged. Actual snapshot charges, admissions and the provider budget use the owned allowance; overcharge still refuses. Weight placement also preserves the retained snapshot's existing host charge, which it previously overwrote during park/reactivation.

441 default core tests pass0.15s;452 kernel core tests pass0.74s. The new allowance test covers overflow refusal/no state change, one-time grant, immutable Image/Request geometry, larger-than-metadata snapshot accounting, bounded admissions, retained charge through weight placement, charge shrink, over-limit refusal, and the actual publish provider receiving the granted headroom minus ordinary charges. Final scoped case passes0.00s and freestanding check passes0.85s. No new numerical gate, kernel math or benchmark-setting change. No images.rs/step.rs/owner-mod/runtime/Flash edit.

Next one fresh512MiB C volume and the same125-ID/1-output park/reactivate subset under the shared build/submit transaction. Verify medium admission/binding and the real RAM save/restore before any disk-hit claim; pressure-driven disk movement and Flash/multi-Store evidence remain open. A one-time physical-headroom allowance is not a reserved cross-model quota or a proof of multi-model placement policy.


## 2026-11-19T12:31:54.077654+00:00 — actual27B RAM prefix survives park/reactivation

qwen35-prefix-cache-bind-r3 ends0; cache admission and binding now both appear for the actual512MiB writable volume. The original owner grants10921540048 RAM bytes as a non-reserving ceiling. Serial records an actual saved prefix consuming124 inputs and158007296 payload bytes, then a restored124-input RAM prefix after the original park5/reactivate Ready1. The subsequent published model Step contains exactly1 logical row, rather than the original124-row prefill. Both125-ID/1-output requests finish with token17. This is actual RAM-prefix/lifecycle evidence, not merely equal tokens or an attached volume.

Snapshot host charge is158044600 bytes; the later position125/prefix124 unsupported-layout plan is expected for recurrent state and does not undo the earlier saved124 frontier. Peak tree RSS34469134336B under36507222016B watch, no hard cgroup. Normal build, no debugger/observer/timing floor/qualified reference gate. Raw cache-bind-summary.json and full guest/cache output remain. No ROLE_PREFIX_MOVE occurs, so this run establishes no disk hit. Next explicitly request the existing owner Move on this one unleased saved frame, wait for its actual write+flush fence, then reuse the original park/reactivate/request to observe readback and model restore. No large pressure cohort or healthy timing rerun is needed to test that mechanism.


## 2026-11-19T12:37:50.888698+00:00 — explicitly select the original prefix Move before placement reuse

Added prefix-spill control for a Ready, idle Instance with a bound physical medium. It selects one unleased saved RAM Snapshot; the original owner alone retires its MMU mappings, transfers the same pin and drives the existing Move/data/flush. HTTP acceptance is frozen once and reports selection only. No new queue, Snapshot copy, worker, model math or benchmark setting.

Functional request-file spill_prefix survives the actual native inputs/boot path. The existing placement client waits for a NEW committed RAM-to-disk log record after its command, then does its original park/reactivate/same-case request. Old records and pending I/O do not count as completion; a timeout retains the first raw stream and does not park or resubmit. Readback/model restore remain separate actual evidence required from the next GPU run.

442 default core tests pass0.15s;453 kernel tests pass0.74s. Nine Python placement/cache/actual boot-adapter cases pass0.130s, including pending-before-flush, stale-log exclusion, no-fence refusal to advance, original input preservation, optional flag forwarding and absent/present writable volumes. Freestanding check passes0.68s using the existing RUSTC_BOOTSTRAP build environment; the first command omitted that environment and Cargo refused -Z before compilation, raw output retained. No physical disk hit claimed from these emulated tests.

NEXT commit/push owned controls/selection/tests/docs now, then ONE detached qwen35-prefix-disk-r1 with a fresh512MiB raw volume, same125IDs/1output, spill_prefix enabled, original park/reactivate/samecase, no debugger/observer/timing floor. Outer build.submit.lock spans normal27Bbuild→exact publicdryrun→native-placement --wait. Inspect same Object/generation committed RAM→Disk and Disk→RAM, then restored124 prefix/one suffix row and original tokens. RAM r3 baseline remains separate; multi-Store/Flash work stays open. No STOP.


## 2026-11-19T12:41:44.242932+00:00 — one physical local-NVMe prefix round trip serves27B

qwen35-prefix-disk-r1 ends0/pass true on246c1c1d, ordinary build/debug_info false/observe_stages false. First125-input/1-output request saves124 inputs,158007296 payload bytes. Explicit spill selects the saved frame; actual committed Move writes158035968 bytes to disk, after which original park reaches5 and reactivation reaches Ready1. The second request commits the same158035968-byte disk-to-RAM readback, then restores124 inputs and publishes only one suffix row. Both requests finish HTTP200/output17. Both Moves name the same Snapshot Object slot251 (fb), generation1; no reconstructed copy identity is used.

The actual QEMU cache path in launcher.json is /local-nvme/timing/writable/workspaces/modelos/jobs/qwen35-prefix-disk-host-r1/cache-input.raw, a512MiB writable vdb. df identifies the local-NVMe mount. guest/cache-output-0.raw is the retained512MiB raw result, copied to the job after teardown. An initial commentary confused that retained location with the actual mounted path; launcher/source inspection corrected this before any rerun or code change. No storage-location repeat is needed. Peak tree RSS34457522176B under36507222016B RSS watch; no hard cgroup. Actual prefix-disk-summary.json/launcher/serial/requests/volume retained.

This proves one27B Snapshot physical NVMe spill/flush/readback and served prefix reuse across park/reactivation. It proves no multi-Store cache sharing, Flash prefix hit, agent-trace result or sustained-pressure policy. Completion timestamps alone do not give each Move's duration/bandwidth; add bounded begin/end duration receipts to this same Move before the next functional subset, then exercise the next model/trace boundary. No performance/reference gate or changed benchmark settings.

NEXT committhisreceiptNOW, then C Move bytes/time instrumentation and next supported model/agent workload; retain the original mechanisms and report-only comparisons. No STOP/no timeout/processstop.


## 2026-11-19T12:43:15.834774+00:00 — record the original Move's byte/time interval

The bound Medium retains the calibrated begin clock only while its original Move is active. A committed record emits begin_ns, committed_ns, elapsed_ns and the existing frame bytes, Object generation and direction. The timestamp begins immediately before original Move admission and ends after its actual data/flush completion is polled; it includes allocation/admission and owner polling, excludes preceding MMU retirement and subsequent model restore. Refused attempts emit no success record; pending/quarantined work retains its same active owner and start. No new timer, I/O, observer, timing gate or placement policy.

Four original Medium ownership/refusal/namespace cases pass0.00s; freestanding check passes0.53s. These emulate queue/MMU fences and do not establish physical bandwidth. README now states the bounded27B hardware evidence and keeps Flash/multi-Store gaps explicit. The next single functional C job repeats the same mechanism with this newly required byte/time receipt, rather than repeating the healthy standard benchmark or optimizing it. Actual QEMU path is local NVMe, cache=none/aio=io_uring; no cache-location repair is needed.

NEXT commit/push onlymedium/README/report, then ONE detached qwen35-prefix-disk-r2, same125IDs/1output/fresh512MiBcache/spill/park/reactivate/samecase. Inspect both committedMoveintervals before calculating observed GB/s beside the9.3GB/shost and14.5GB/srating references already recorded in docs/todo.md; these rates are records, never gates. After receipt continue C model/trace/multi-Store work. No STOP.


## 2026-11-19T12:46:33.542698+00:00 — measured physical prefix Move intervals

qwen35-prefix-disk-r2 ends0/pass true on3156e6ab, normal build without debugger/observer. Same Snapshot Object251 generation1 moves158035968 bytes in each direction: RAM→local-NVMe admission through data/flush completion18042586ns (0.018042586s,8.759053054 decimalGB/s); local-NVMe→RAM19202197ns (0.019202197s,8.230098254GB/s). These intervals include admission/allocation/owner polling, exclude prior MMU retirement and subsequent model restore; they are not raw-drive bandwidth. Existing host9.3GB/s and drive-rated14.5GB/s references remain distinct records, no rate gate.

Both original125-input/1-output requests finishHTTP200/output17; parked5/Ready1, actualsaved/restored124-input prefix and one-row suffix. SameObject/generation/bytes in both committed records;512MiB writable cache uses actual/local-nvme/timing path and preserves guest/cache-output-0.raw. Peak treeRSS34457305088B under36507222016B RSSwatch, nohardcgroup. prefix-disk-summary.json retains decoded timestamps/rates/full raw unchanged. OneSnapshot27B mechanism only, no Flash/multi-Store/agenttrace claim.

NEXT commitreceiptNOW, then originalboot/Store queue handoff for multiple Stores. One actualMedium remains physically unique; accepted I/O, pending MMU detach and exact readback reader cannot be handed off. Idle ownership may move without copying any queue/allocator/Snapshot, using the original registry/owner pass. Flash's model restore hook and graph binding still require source review before a hardware prefix-hit claim. No STOP/no timeout/processstop.


## 2026-11-19T12:50:20.441646+00:00 — route one physical cache queue across original Stores

Boot now offers the admitted writable capacity as metadata to every enabled Store and lends its single Medium only to selected spill, pressure or disk-readback work. Idle ownership returns to boot; round-robin registry order chooses the next waiting Store. Disk Snapshots keep their canonical distinct extents while the original queue moves, rather than requiring another queue or cache allocator. A queued explicit spill selects its unleased frame without claiming a write fence or physical ownership.

Accepted I/O, pending MMU retirement, the exact pending disk reader and uncertain returned pins retain the queue. Source review found an important new boundary: a disk lookup may happen after boot's routing pass. With no Medium yet, Store service now defers all RAM alias/model restore access until the actual transport arrives; it never reconstructs a disk Object as RAM. After completed readback, RAM model restore needs no disk transport, so another Store may use it while the first finishes its original restore Step.

443 default core tests pass0.15s;454 kernel tests pass0.74s;freestanding check passes0.65s. The new actualObjectMemory fixture creates two logical Stores and two Snapshots in the SAME pool, spills both with ONE pinned Migration/queue, verifies distinct retained disk extents, reads each sameObject/generation back and returns its original radix reader/consumed Version. Existing tests assert no handoff through pending flush or disk reader and queued selection through multi-pass MMU retirement. Queue/MMU completion remains emulated; no new multi-Store hardware claim yet.

Flash source review finds runtime.restore is currently a no-op and no checkpoint_layout override exists; the default returnsNone. Thus queue routing alone cannot prove Flash prefix restoration. No protected Flash/model-runtime/owner-mod/images/step files or graph boot modes changed. Next one8B functional disk subset on the existing three-model Image set requests the SECOND native Store, with firstStore0.6B present; it directly tests the removed firstStore-only limitation. Flash codec integration/agent traces/cross-model RAMquota remain later C work, not silently completed.

NEXT commit/pushownedboot/prefix/README/tests/report now, then ONEdetached c-native-prefix-8b-disk-r1 normalbuild existingkernels/capture/image/inputs.json, original8B128-input case/1output/fresh512MiBcache, explicitspill/originalparkreactivate/samecase. Underoutersolebuild.submit.lock withactualmodeldryrunAFTERbuild; no benchmarksetting/observer/timingfloor/referencegate. No STOP.


## 2026-11-19T13:05:07.730218+00:00 — secondStore spill succeeds; readback routing stalls after a new registry head

c-native-prefix-8b-disk-r1 ends1/pass false onf30213a7. Target is native8BInstance2/key3 beside first0.6BInstance1. First128-input/1-output request finishesHTTP200/output17, saves127inputs/18726912payload bytes. Actual committed RAM→NVMe Move Object284 generation1 writes18743296bytes in52146602ns (0.359434657GB/s over Move admission→flush completion). Original park reaches5 and reactivationReady1. But no Disk→RAM Move/binding/restored prefix appears; secondHTTP200 gets no token and timesout on the original600s boot deadline. PeakRSS34495496192/watch36507222016B/nohardcgroup. Raw volume/log/requests/summary retained; no live job/timeout marker/processstop. No served diskhit claim.

Root is the new boot round-robin policy: registry::next(after) follows newest-first linked-list links, not increasing numeric IDs. Once Flash registersInstance3 as the new head after8B's spill, the numeric wrap check info.id>cursor immediately stops at3 and never reaches pending8B2. The Medium/Snapshot remain retained; there is no readback I/O to complete. Fix traversal in registry order, including the cursor last, and test a new head inserted between spill and restore plus stale/empty cursors. No changes to peer-owned registry/owner files are needed.

NEXT commitfailure receiptNOW thenownedbootpolicyfix+focusedtests andonefailed8Bsubsetretry. PeerWIP os/engine/owner/mod.rs/registry.rs untouched/uncommittedbyme. No STOP.


## 2026-11-19T13:06:42.860799+00:00 — honor registry links when selecting the next cache Store

Boot cache selection now follows registry::next links, wraps at the actual head and considers its previous cursor last. IDs serve only as identities; a new larger head cannot truncate the scan. An absent/retired cursor wraps to head; an initial cursor0 scans once. The production selector is directly exercised with links[3,2,1], matching0.6B1/8B2/newlyregisteredFlash3: pending8B2 is reached after its retained Snapshot spill, successor1 goes before wrapped3, cursor1 wraps to3, cursor3 reaches2, missingcursor99 still reaches2, idle visits[1,3,2] exactly once, initial scan[3,2,1] once and an empty registry returnsNone.

The focused regression passes1case0.00s; final freestanding check passes0.51s. Queue ownership, namespace, Snapshot, disk I/O and model math are unchanged. The failure had no readback command to drain; correcting traversal lets the original exact held reader acquire the same idle Medium. No workaround timeout, prefix invalidation or fallback computation is introduced. Peer owner/mod.rs+registry.rs WIP stays untouched; checks currently compile with that shared WIP and its source receipt will remain visible if still present at build time.

NEXT commit/pushonlyboot.rs/report NOW, then ONEdetached c-native-prefix-8b-disk-r2 repeats the FAILED same8B128IDs/1output/spill/parkreactivate subset underouterbuild.submit.lock and exactafterbuilddryrun. Fresh512MiBrawvolume, existing3modelinputs; no healthy27Bbaseline or performance optimization. Inspect new8Bbindingafterreactivation/Disk→RAMcommit/sameObjectgen andactual127-prefixrestore/onesuffix beforeclaimingservedDiskhit. No STOP.


## 2026-11-19T13:10:55.440657+00:00 — second native Store serves its disk prefix after routing correction

c-native-prefix-8b-disk-r2 ends0/pass true on279d245c. Target8BInstance2/key3 beside0.6BInstance1; both128-input/1-output requests completeHTTP200/output17, park5/Ready1. Same SnapshotObject284 generation1 writes and reads18743296bytes. Writeelapsed30445593ns (0.615632483GB/s), readelapsed2981182ns (6.287202861GB/s). These are originalMove admission through data/flush poll completion intervals including allocation/owner polling, excluding MMU retirement/modelrestore; concurrent boot work affects them, no rawdrive/performance gate. The second actual cache-bindingInstance2 now appears after reactivation, followed by disk-to-RAM commit and actualrestored127-input/18726912Bpayload prefix, then one-row suffix.

Actual512MiB writablelocalNVMe/cache=none/aio=io_uring and retainedrawvolume unchanged. PeakRSS34494865408B under36507222016Bwatch/nohardcgroup. This confirms the registry-order correction and served disk reuse on a second nativeStore. It is not yet hardware evidence of two Stores retaining distinct diskSnapshots simultaneously and handing the samequeue back and forth. No Flash/modelcheckpoint claim. Rawsummary/log/launcher/requests preserved.

NEXT commitreceiptNOW then add a functional twoStore workload to the existing placement client: complete bothoriginalrequests, spill bothsavedSnapshots through ONEqueue before either readback, originalpark/reactivate both, readback/restore/serve each. Reuse actualnativecatalogue/tokenizer/HTTP/client/management/raw retention, no newVM/runtime/cacheallocator or benchmarksetting. This exercises the unverified handoff directly; Flashcodec/standardagenttraces stay next. NoSTOP/no timeout/processstop.


## 2026-11-19T13:15:37.379768+00:00 — exercise two retained disk Snapshots in one original guest

Functional request-file cache_peers now selects peer files through the same actual native catalogue/tokenizer parser. Existing native-placement completes each peer original request, retains every first raw stream separately, spills all saved Snapshots before any readback, parks and reactivates each original Instance, then serves each again through the same HTTP client. Per-model raw directories reference the ONE original guest log by symlink; no VM, owner loop, runtime, cache index, allocator or model math is added. An incomplete peer stops this workload before spill/park and retains both original/partial streams. Reference differences remain records, independent of functional completion.

Actual Move records now carry the Instance given by the boot's actual Medium handoff, alongside the existing SnapshotObject/generation/bytes/direction/clock interval. The client waits only for a NEW committed write belonging to the commanded Instance; a pending record, an old record or another Store's concurrent completion cannot satisfy it. Handoff still rejects active/uncertain transport and retains the exact original queue on refusal; no extra numerical or performance gate.

27 Python native-request/placement/boot-adapter cases pass0.197s, including twoModels-before-spill ordering, bothwrites-before-anypark/readback, separate raw retention/sameguest reference, perInstance endpoint, report-only mismatch counts, peer interruption, and wrongInstance completion exclusion. Nine original prefix cases pass0.00s;freestanding check passes0.64s. Shared peer owner/mod.rs/registry.rs WIP stays untouched and was present in those checks; real8Br2's build receipt also retains that exact shared WIP. README retains bounded27B/8B hardware facts and keeps simultaneousStore/Flash evidence open until the next run.

NEXT commit/pushownedfilesNOW, then ONE detached c-native-prefix-two-stores-r1 on unchanged3modelinputs with actual0.6B/8B original128-ID cases, each1output, onefresh512MiB writableNVMevolume. BothSnapshotwrites precede eitherreadback; inspect two distinctObjectgens and actualsamequeue binding1→2→1→2, actualrestore127/suffix1 andallfourrequests. No benchmarksetting/debugger/timingfloor/referencegate. Flash codec and standardagenttraces remainnext; noSTOP.


## 2026-11-19T13:20:23.116933+00:00 — two Stores retain distinct disk Snapshots and serve after queue handoff

c-native-prefix-two-stores-r1 ends0/pass true on4820b6ff. One actual512MiBNVMe writablecache/queue binds1→2→1→2. Instance1(0.6B)SnapshotObject160 generation1 andInstance2(8B)Object287 generation1 BOTHcommitwrites before eitherreadback. After originalpark5/Ready1 forboth, the sameObjects/generations commitreadbacks andbothrestore127-inputprefixes, thencomputeone-rowsuffixes. AllfourHTTP200requestscomplete:0.6Bbefore/after15,8Bbefore/after17; these functionalcases carry noqualifiednumericalreference.

Move(intervaladmission→actualdata/flushpoll,notrawdrive): instance1 ram→disk 14577664B/39274151ns=0.371177062GB/s; instance2 ram→disk 18743296B/12520281ns=1.497034771GB/s; instance1 disk→ram 14577664B/2539391ns=5.740614187GB/s; instance2 disk→ram 18743296B/4576910ns=4.095185616GB/s. PeakRSS34484293632/watch36507222016B/nohardcgroup. Originalstreams,perpeerbefore/after,oneguestlogandraw512MiBoutputpreserved;prefix-disk-summary.json holdsdecodednumbers. NoFlashcodec/agenttrace/broaderthroughputclaim.

Newcoordinator13:17order takesprecedence: joinprefixdisk/tier codeintoone os/memory tier; thenoriginal27BSGLang+vLLMbaselineconfigsonclient.py onceeach; thencommittedagent-trace-qwen-0_6b+HiCache/Strataconfigsonceeach. Flashextensionisdeferredbythisorder. NEXT commitreceiptNOW, moveoriginalprefixStore/frame/MMUcopy/Medium/migrationimplementationintoMemorytierwithEngineonlyusingitsport; originaloneObjectMemory/queue/ModelStepcontracts staythe same. NoSTOP/no timeout/processstop.


## 2026-11-19T13:23:55.323057+00:00 — one Memory tier owns retained prefixes and migration

Per13:17coordinatorstep1, the original Store/frame/SAVE/RESTORE/MMU-transfer bookkeeping, Medium and migration integration now live under os/memory/tier with the existing ExpertRamTier. Files were renamed, not copied; the Engine prefix module is only a port reexporting Memory's Store, and boot admits/lends Memory's Medium directly. The radix Snapshot Migration joining physical ObjectMove also moves from memory/prefix into this one tier; disk tests import that original type fromMemorytier. Index/cache metadata remain memory/prefix, with only READY visibility widened to its parent Memory module so the same migration validation can use it. There is no second Engine tier implementation, allocator, queue, cacheindex, owner loop or new state policy.

All original allocation/radix/Lease/reader/Version/MMU/DMA/data+flush/uncertainty contracts and transfer method bodies remain the same. Existing ExpertRamTier sizing/eviction/fill logic is untouched. Protected peerowner/mod.rs+registry.rs WIP and images/step/Flash/modelruntime are untouched; Engine's existing field uses the same Memory-owned type through its port. README now explains this ownership and updates scoped test paths.

443 default core tests pass0.15s;455 kernel tests pass0.75s;freestanding check passes1.38s. This includes the same actualObjectMemory Snapshot spill/flush/readback/reader/multiStore tests now named under memory::tier::prefix and original Expert/disk tests. The first compile exposed the moved Migration's prior child-onlyREADY reference; corrected to the shared Memory-internal constant without changing phase values or validation, failed rawlog retained. Checks include shared peer owner/registry WIP. This is code ownership consolidation; no healthyCtiming/GPU repeat is needed for unchanged operations. ActualtwoStorehardware811bc5b0 remains the preceding behavioral evidence.

Next step2 uses committed qwen38-27b-nvfp4-sglang then qwen38-27b-nvfp4-vllm once each through the same installed client.py, existing three shapes andfiveclosedrepeats; no scene/script/benchmarksetting edits or additional observer. Step3 follows: committed agent-trace-qwen-0_6b and existing HiCache/Strata baselines once each. No Flash detour/performance optimization. NEXT commit/pushownedtierfiles/report NOW, prepare exactpublicdryrun, then ONEdetachedSGLangbaseline underbenchINTERNALbuild.submit.lock(noouter). NoSTOP.


## 2026-11-19T13:41:41.867243+00:00 — SGLang27B committed baseline rerun completes on the shared closed client

bench-qwen38-27b-nvfp4-sglang-client-r1 ends0/pass true: original3shapes×5repeats=15batches/90completeHTTPstreams/11520outputtokens, exact90/90 againstthisrun's pairedreferences(0/11520IDdiff). Five-repeat medians (upstream batchlast_ttft ms / streamtail-per127 TPOT ms / aggregateoutputtok/s): 128/128B1 86.888106/12.739947/75.075337; 2048/128B1 152.335868/12.776835/72.119194; 128/128B16 10066.374324/12.760277/175.234640. Per-token SSE qualification remainsNone; these TPOT numbers are response-wide tail/127, not per-row interval distributions. ActualSGLangstartup capsrunningrequests3 by its18-blockMambacache(5states/request), so B16lastfirsttoken includesqueueing; originalflags/capunchanged.

Onecorrection to13:17's client.py premise: actualclosed_loop runs eval/boundary.py::measure through upstreamSGLangone_batch_server. ModelOSnative-r4 andtheseSGLang/vLLMscenesuse that SAMEadapter. Installedjob/loadgen literalbytesmatchclient.py, but open_rates=[] means it is not the timedclientfortheseclosedshapes. Keepcommittedsettingsandthecommonmeasurementpath; do notforceclient.pybyinventingopenratesorchangingclosedbenchmarksemantics. Prior installed-client statements establishartifactidentity, notexecution. CoordinatorinformedhereandinCOORDINATION; noquestion/approvalneeded.

Againstthefixedoriginalr7reference usedbyModelOS, newSGLangoutputs differ600/11520(5.2083333333%): exactlyoneB16case,120/128eachover5repeats, firstdivergenceposition7, withsamenominalinputIDs/textcase. B1shortandlongremain0diff. No causeisassignedfromthiscomparisonalone; referencesarenotgates. The existingModelOSr4 rawresponses comparedpositionallyagainstnewSGLangstilldiffer9098/11520; its originalrowisnotrewritten. PeakRSS36059881472B under36507222016Bwatch/nohardcgroup. Actualrawsummary/closed-gates/harness/guestserverlog/referencecorpusretained. Framework'no segment finished' postmessage concernsunsettracesegments; all15closedbatchescompleted.

NEXT commitresultreceiptandONLYownindexrowNOW;thenONEdetachedcommittedqwen38-27b-nvfp4-vllmsceneonce, sameoriginalclosedadapter/artifactclient.py, threeoriginalshapes/fiveclosedrepeats/flagsunchanged. Thencommittedagenttrace+HiCache/Strataonceeach. NoSTOP/no timeout/processstop.


## 2026-11-19T14:01:59.164187+00:00 — vLLM27B original baseline completes; documented SGLang capacity check selected

bench-qwen38-27b-nvfp4-vllm-client-r1 ends0/pass true,15batches/90completeHTTPstreams/11520outputs. Originalthreeclosedshapes×5repeats,readytimeout1800/serverflags unchanged. Five-repeatmedianTTFTms/responsewidetail-per127 TPOTms/aggregateoutputtok/s: 128/128B1 80.082869/14.780615/65.380503; 2048/128B1 168.767343/14.822408/62.393963; 128/128B16 168.908477/16.943086/881.717287. Exact13/90pairedreference streams, IDdiff7594/11520 (65.920138889%), differencesreportonly;completionqualifiedtrue/closedexactqualifiedfalse. Per-tokenSSEqualificationNone. ActualvLLMlog5.85GiBKV/83285tokens/10.17x at8192 context;B16requestlength256tokensfitsandactualB16streamscomplete. SameclosedadapterasModelOS/SGLang,client.pyinstalledbutnoopenworkload. PeakRSS36173332480/watch36507222016B/nohardcgroup. Rawsummary/harness/gates/server/inputsretained.

The15minwait-timeout occurred during healthyvLLMwork with completedrequests, not repeatederrors; no process was stopped and originaljobfinishednormally. Retain timeout marker under a completed-state name and clear activewaittimeout before the next job. No duplicatevLLMrun. OriginaloneMemorytier488638ef/twoStore811bc5b0 remaincomplete.

Coordinator13:45capacitycheck: SGLangactualservercaps3 via18Mambaslots/5perrequest; KVpool3.18GiB/104034tokens. OfficialSGLangQwen3.8cookbook documents disabledradix=1slot/request and max_mamba_cache_size=target_concurrency×slots; installedv0.5.23 KVCacheConfigurator._calculate_mamba_ratio confirmsdisable_radix_cache returns1 and explicitpoolsizeoverridesratio. ChooseONEsupplementalB16run with --disable-radix-cache --max-mamba-cache-size16, retainingFP32SSM/0.85fraction/8192context/weights/math/kernelsettings. Existingclosedadapterflushesbeforecases,so thisworkloadrequires no prefixreuse; disablingradixremovesunneededtrackingcopieswithoutreducingSSMprecision. Predictedpool16statesversusold18 andcap16 instead3; actuallogmustconfirmbeforeanyclaim. No parameter sweep and no change tocanonicalbaseline scene or measuredthree-shape row. Source: https://github.com/sgl-project/sglang/blob/main/docs/cookbook/autoregressive/Qwen/Qwen3.8-27B.mdx (Deployment/Mamba ratio calculator); localkv_cache_configurator.py3063/3137/3303. This supplementalshape/one-repeat request is explicitly authorizedbylatest13:45task, not attributed as a new verbatimoperatorrule.

NEXT commitvLLMresult+ONLYownindexrowNOW, then addone documentedB16supplement launcher/scene(+original launcher passthrough args, emptydefaultunchanged), dryrunandlaunchdetachedbehindinternalbenchlock. Thennumber8originalagenttrace+HiCache/Strataconfigsonceeach. NoSTOP.


## 2026-11-19T14:03:47.417200+00:00 — one documented SGLang B16 capacity supplement

Added qwen38-27b-nvfp4-sglang-b16-capacity as a separate one-repeat128/128B16 experiment per13:45task. It reuses the original launcher through an argv passthrough (emptydefault preserves original launch) and adds only --disable-radix-cache --max-mamba-cache-size16. The canonicalthree-shape/five-repeat scene staysunchanged. FP32SSM/dtype/quantization/0.85fraction/8192context/graph/kernel/checkpoint settings stayoriginal. No precision reduction, sweep, addedrate, numericalgate or paper/design edit.

The official [Qwen3.8 deployment cookbook](https://github.com/sgl-project/sglang/blob/main/docs/cookbook/autoregressive/Qwen/Qwen3.8-27B.mdx) documents1state/request withdisabledradix and an explicitpoolpin asconcurrency×states. The installedv0.5.23source independently confirmsbothbranches;16states shouldallow16runningrequests while usingfewerstates thanoriginal18. The sharedclosedadapterflushesprefixesbeforecases,so thissupplement tests its actualcold-prefix B16work withoutunneededtrackingcopies. Predictedcap16 isNOTyetahardwareresult; inspectstartup cap/pool andactualrunningcount/outputcompletionbeforecomparison. Originalcapped3rowremainsrawandunchanged.

Bothlauncherspassbashsyntax;publicbenchdryrunpasseswithoneB16/oneclosedrepeat/noopenrates, usingthesameclosedadapter. Additionalwrapperisimmutableartifactalongsidecanonicalscript. Theseareconfiguration/launchchangesonly,nonewtestrunner/runtime/VM. NEXT commit/pushsupplementfiles/reportNOW thenONEdetachedbenchrun(internalsharedlockNOouter). vLLMrowalreadycomplete2891d808;afterthiscapacitycheckcontinueoriginalagenttrace+HiCache/Strataonceeach. NoSTOP.


## 2026-11-19T14:17:40.992888+00:00 — documented SGLang setting removes the B16 concurrency bottleneck

bench-qwen38-27b-nvfp4-sglang-b16-capacity-r1 ends0/pass true onba421bba. Actualstartup says16Mambastates/1stateperRequest/max_running_requests16; decodedbatchesactuallyrun16Requests, not justoffered16. FP32SSMpool2.39GiB(conv.05GiB),FP8KV113430tokens(K1.73GiB,V1.73GiB),availableGPU3.90GiB; originalprecision/.85fraction/8192context/weights/kernelsretained. Single128/128B16timedbatch completes16/16streams/2048outputs, all16pairedreferenceexact/0IDdiff.

Single-sampleTTFT152.166354ms, responsewidetail-per127TPOT16.382184ms, aggregate917.273526outputtok/s. Originalcap3five-repeatB16median10066.374324ms/12.760277ms/175.234640tok/sremainsunchanged; disablingunneededradixtracking removesqueueingandtheobservedthroughputis5.234545timeshigher. N=1supplementisnotafive-repeatmedianorper-rowTPOTdistribution; per-tokenSSEqualificationNone. PeakRSS36063911936/watch36507222016B/nohardcgroup. Fullraw/summary/logspreserved. Thiscompletes13:45documentedcapacitycheck; no further27Bflagscanorrepeatedhealthybaseline.

Next13:17number8: existingagent-trace-qwen-0_6bsceneisModelOS,3copies,16constructedSWE-smithagentturns/2084-2560inputs/64outputs/1.5sarrivals. RepositorysearchfindsNOcommittedHiCacheorStrataagent-traceconfiguration(theyareonlytodo-baselinenames;todo'srow8explicitlylistsbaselineconfigurationsmissing). RunexistingModelOSconfigurationfirstwithitsown0.6BImageidentitydeclaredforatomicbuild/submit, preservingallworkload/copy/profileparameters; thenmaterializetheactualmissingbaselineadapter/configurationgap,withoutclaimingunsupportedbackend/modelcompatibility. Coordinatornotifiedasfact,noquestionorSTOP.

NEXT committhisreceiptandONLYownresultrowvia privateindex(ifsharedpeerrowsremain), thenpreparedeclared0.6BImageinput/dryrunandONEdetachedoriginalagenttrace.


## 2026-11-19T14:22:54.164999+00:00 — restore the existing agent scene's actual boot and default-identity interfaces

The committedagent-trace-qwen-0_6b has no model_id in anyofits16rows (client.py'sdefaultidentityis""). Its3copiesare residentcontrols, notthreeagents oradditionaltraffic. Legacyperf._copy_model_ids requiredoneexplicittrafficIDpercopy and _model_routes indexedmissingmodel_id, so thisconfigurationcouldnotreachreplay. Theadapter now assignsprivate bookkeepingIDs onlytotheconfiguredresidentcopies and keepsalloriginaltrafficonthedefaultlogicalroute/actualQwen3-0.6Bname, matchingtheclient'sexistingdefault. Explicitmulti-modeltracebehavior/constraintsremainunchanged; nocorpus bytes, arrivals, text, outputbudgets ormodelIDsareedited/invented.

The ModelOSscene VM boundary also omitted build.model_disks when the scene hadnoexplicitdata_disks. Itnowforwards thatactualselectedImage set, while retaininganexplicitoverride(includingexplicit[]). A new test executesthe actualperf.scene launchbranch withmockVM/controlstop andchecksmodel/boot/firmwareargumentsforthreecases. Theagentconfigadds ONLYits existing0.6Binputset identity so bench'soriginalatomicbuild→submit lockreplacescurrentthree-modelImage beforethisone-modelmeasurement; scene3copies/profile/scale/16turns/2084-2560inputs/64outputs/1.5sarrivalsunchanged.

16 focused scene-route/actuallaunch tests pass0.309s. Realagentcorpus isexercised unchanged withdefaultidentity beside3residentcopies andwithoutcopies; originalfour-model/stringID/sourcecopy/clientlifetime testsremainpassing. Publicagentbenchdryrunpasses. No newruntime/VM, copiedmodelsource, flag sweep or paper/design edit. SourceinspectionalsoconfirmsoriginalagentconfigdeclaresNOWRITABLEcachevolume: this run measuresitsconfiguredresident/RAM-prefixbehavior, notanewNVMe-hitclaim; the physicaldiskmechanismisalreadyproven811bc5b0. HiCache/Strataagentbaselineconfigurationsremainmissing; implementthatgapnext ratherthanclaimingtheywerecommitted/run.

NEXT commitownedperfsceneadapter/tests/configinputdeclaration/reportNOW, thenONEdetached ./modelos bench run agent-trace-qwen-0_6b --wait (internalbuild.submit.lock/noouter). ThejobmustrecordwhichImageitbuilt, actualcopiesandrequestcompletion/reuse/rates/referenceavailabilitywithboundaries. NoSTOP.


## 2026-11-19T14:33:42.445967+00:00 — agent scene reaches source Ready, but the resident-copy operation is absent

bench-agent-trace-qwen-0_6b-codex-r1 ends1/passfalse onbbcfc1d1. It builds ONLYthedeclared0.6BImageandactuallyattachesthecanonicalmodeldisk; originalsourceInstance1completesbody/code/resources/acceptance/work_data_ready. BeforeANYtraceRequest, POST/modelos/control/copies/post returns404. No3copies/no16turns/nooutputs/noTTFT/prefixhitclaim. PeakRSS34485760000/watch36507222016B/nohardcgroup;fullboot/inputs/error/summarypreserved. No livejob/timeout/errorloop tostop.

Sourceauditfinds the gap is largerthanaroutealias: http::Route implementsnocopypost/loadoperationroutes; owner::registry::copy_instance onlymarksmetadata andhasnocaller; Retainedtablecapacityisfixedtocataloguesourcecount; nooriginalbootcopy-activationdispatcherexists. RealcopiesneedindependentInstanceResources/Acceptance/privateModelstateandretainedactualImageactivationowners. FakingreadyfromthatmetadatahelperorcloninglinearBody/Code/transporthandleswouldclaimnonexistentbinding. ReopeningthesamevirtioModelDiskwouldresettheexistingphysicalqueueandisnotacceptableasareaderhandoff. Chooseoriginalsharedsource-reader/immutablepinnedObjectleaseswithsamebootstagepipelineandexplicitretention; thisisamulti-turnfunctionitem,notareason toremovethe3-copybenchmarksetting.

KeepcopyfunctionOPENandnotifycoordinator; meanwhiletake thenextindependentnumber8baselineconfigurationitem (the user's large-item/spansturns rule). SGLanghasanexistingrecorded-arrivaladapterandcanrunthesame0.6BtracewithdocumentedHiCache. StratarepositoryREADME/packagedscenes currentlynameFlashonly;verifycapabilityratherthanassumethe0.6Bcheckpoint. No papers/settings/design changed, no permission question orSTOP.


## 2026-11-19T14:38:17.049672+00:00 — committed HiCache baseline for the unchanged agent trace

Added agent-trace-qwen-0_6b-sglang-hicache with the original Qwen3-0.6B BF16 checkpoint and all sixteen constructed SWE-smith turns: original text, 2084–2560 input tokens, 64 outputs per turn, arrivals 1.5 s apart, scale1, one timed replay. Real installed tokenizer confirms all sixteen lengths, output budget1024, last arrival22.5s. Original ModelOS three-copy configuration is unchanged and remains functionally blocked at its missing copies/post operation; stock HiCache does not claim an equivalent resident-copy control.

The baseline uses the existing eval.arrivals adapter and installed client.py, with one independent untimed original-worker response per row. References are each flushed separately; one flush precedes the timed trace and prefix caching stays enabled during it. Corrected the adapter's two model_id lookups to use the client's existing empty default for absent IDs; no corpus identity is inserted. Nineteen scoped tests pass0.314s, including the actual sixteen-row corpus through reference generation and replay publication, existing explicit-ID worker isolation and original scene/model-disk regressions. Public bench dry-run and shell syntax pass.

[Official HiCache best practices](https://docs.sglang.io/docs/advanced_features/hicache_best_practices) documents enabling the hierarchy and page64, with kernel I/O, page_first and write_through. The new wrapper selects enable-hierarchical-cache/page64/cache reporting; original dtype/context8192/mem_fraction0.85/running limit/kernels stay unchanged. Host sizing stays the installed worker's default: Memory.hicache_host_memory_fraction0.8, ten-GiB reserve and auto_size_hicache shrink the default ratio to visible host/cgroup memory, with5% allocation slack. No explicit host size/ratio or GPU KV cap, no tuning sweep. Actual startup pool/ratio must be read before any capacity claim. It is L1/L2 only, matching the original trace's absence of a writable cache volume; no storage backend or disk-hit claim. Original physical NVMe proof811bc5b0 remains separate.

Next run this new committed configuration ONCE through the standard bench adapter and its internal shared build/submit lock, no outer lock. Consume actual references, all sixteen completion counts, mismatch rates, dispatch/TTFT/ITL quantiles, cache reports and memory boundary. Then finish the native-copy activation function through the existing boot pipeline with one-writer coordination, and verify Strata's actual model support before creating its agent configuration; its current packaged README/scenes name Flash only. No paper/design/settings changes or STOP.


## 2026-11-19T14:41:53.496742+00:00 — 修复 HiCache wrapper 的实际脚本路径

`bench-agent-trace-qwen-0_6b-sglang-hicache-r1` 已终止：driver1、guest shell2，在服务启动前报 cannot open /workspaces/repository/bench/scripts/sglang-06b.sh。新增 wrapper 的绝对路径写错；实际文件为 /workspaces/repository/eval/bench/scripts/sglang-06b.sh，与已经工作的27B wrapper目录一致。仅修正该路径，原16回合、到达间隔、64输出预算和全部服务参数保持原配置。

本次参考请求0、trace请求0、输出0，尚无 HiCache池容量、命中率或时延数字。实际进程树峰值RSS 35954675712 B；watch预算 36507222016 B；kernel_memory_limit=False，不声称有硬cgroup限制。guest/client/inputs/driver/memory及失败摘要完整保留。无wait-timeout、无存活的本作业frontend/perf/qemu，无需停止进程。先提交失败记录和修复，再通过标准入口dry-run，并启动同一配置的r2；这是未开始测量的启动故障重试，不是健康基线重复。


## 2026-11-19T14:45:10.365279+00:00 — 同一 checkpoint 的旧地址与14:44新顺序

HiCache-r2已终止：原0.6B launcher仍引用不存在的 /workspaces/models/qwen3-0.6b/hf，SGLang config加载失败，尚未HTTP Ready。实际同一BF16 checkpoint在 /local-nvme/models/qwen3-0.6b/hf，已在data.toml声明并由标准guest models只读mount提供；只修正物理地址，不改模型或服务参数。所有其他launcher显式依赖目录（原JITcache、CUDA_HOME、venv Python）实际存在；无新增源副本/镜像。参考0、trace0、输出0，无HiCache池/命中/时延数字。峰值RSS35956625408B/watch36507222016B，无硬cgroup限制。原始数据保留，无存活进程和wait-timeout。

COORDINATION.md 14:44更新已读取：runtime Instance from Image和owner activation Step从OMP移交Codex；我拥有boot.rs、owner/及server copies route，OMP退出这些路径。接下来先实现copies/post和未持有Image的load两条路径并测试，再跑原agent-trace一次，之后HiCache/Strata。故此轮不再立即重启HiCache，把0请求失败如实记录；先提交地址修复和失败索引，再开始新优先级的功能实现。


## 2026-11-19T14:51:35.670240+00:00 — 激活进入原 engine owner pass（14:44移交第一步）

启动时将原boot Owner交给OwnerLive持有；platform entry只调用server stage的一个pass，engine pass在遍历Instance前推进同一个有界activation turn。原15阶段的实际disk/MMU/upload/binding代码和保留owner不复制。Pass单独记录activation进展，不能算成模型event；即使暂无Instance，激活进展仍使pass活跃。已有Ready Instance继续遍历。第二次安装返回原待装owner，不能替换已持有的激活owner。

新增测试通过真正engine::pass_once在一个已完成host activation证明的Instance旁推进两轮，检查Ready保持、第一次有进展/第二次闲置、没有伪模型event，并检查第二次安装被拒绝且返回owner。首次测试把注册误当Ready，暴露测试夹具错误（不是生产状态机缺陷）；改用原Instance测试相同的显式fenced host证明，失败日志保留。kernel特性全456项单测通过0.76s；freestanding release检查通过1.97s（使用项目原-Zbuild-std，首次未带build-std缺core的日志保留）。源码未发布任何新的Ready捷径。

这只完成单一调度入口，尚未完成整个review step3：boot中的原阶段/平台调用及prefix服务待继续归位，runtime copies/load还未接通，原agent不重跑。接下来复用同一已打开的只读ModelDisk队列，加入序列化读端口和源metadata的真实pin，再把copies/post和未持有Image的load交给已有activation stages；不重置队列、不克隆线性owner、不伪造绑定。


## 2026-11-19T14:57:43.486310+00:00 — 后续激活复用同一只读源队列

新增disk::Reader只读端口，内部只持有一次原BlockQueue，使用原OS allocator/Rc保留同一队列；没有新controller、ring、第二套Move或数据cache。端口拥有实际接受的命令直到全部完成，其他端口Busy且不能取走completion；不确定外层错误保持原owner/quarantine，不能用新端口覆盖；默认拒绝write/flush，即使底层队列有更宽权限。原Image loader在首次bring_up后建立此共享读源；原ExtentQueue/DiskDevice/Body读取和上传不变。

Activation::fork分配独立charged metadata frame，为实际source Object和每个metadata backing分别取得新pin（也保留间接共享metadata的pins），复用已验证不可变目录及相同队列的新读端口；graph目录在handoff后保留不可变视图。Instance、Body、GPU映射、channel、Code、Resources和Acceptance不克隆，未建立任何新的Ready捷径。失败按原约定返回完整owner供保留。fork和runtime dispatcher尚未在GPU上运行，不声称副本创建完成。

新增2个CPU队列测试验证两个读端口的真实复制字节、原队列投稿次数、部分完成时仍Busy、另一端口不能stealcompletion、只读权限、未知完成锁住原队列。kernel特性全458项单测通过0.76s；最后独立pins链补充后相关2测试再次通过0s，none release检查通过1.83s。原456项含owner统一pass测试覆盖；这些是host模拟队列，非设备DMA证据。标准0.6B canonical build dry-run已通过。

14:44任务仍OPEN：copies/post与未持有Image的load/loads操作队列、实际create_from_image、Retained动态容量、同阶段dispatch、prefix服务迁移、server codec依赖反向调用清理、两路径unit及原agent一次验证还未完成。先提交本源复用步骤，再启动一次detached canonical0.6B build验证实际role链接；不是GPU测量，不重跑未修复的agent或HiCache。后续用此fork接原bootstage，不重开相同ModelDisk。284f63ec已推送owner单一pass；a79fe585已推送同checkpoint真实NVMe地址修复/HiCache-r2零请求失败收据。


## 2026-11-19T15:03:25.018710+00:00 — canonical role 构建成功，进入运行时创建接线

上轮runtime-instance-build-r1结束0，14:59:31.355至14:59:51.292 UTC，约19.94s；原canonical build-done pass_=true，声明0.6B输入，实际role/archive/kernel链接完成。仅一个kernel/tree/build/Image/base；原收据保存于lane/runtime-instance-build-r1-build-done.json，未复制编译产物。无GPU启动/请求/副本验证，不能将构建成功当作copies功能完成。无wait-timeout和需停止进程。

按14:44继续：本轮接owner创建操作、Retained可增长所有者表、同一原阶段的运行时dispatch，以及server copies/post和loads/未持有Image的load。只由真实绑定/Instance状态发布ready，HTTP接受只表示已排队；两条注册路径host测试后再原agent一次。os/engine/images.rs本次仅Retained增长与source关联由Codex写，COORDINATION明确范围；OMP的连接容量逻辑不改。


## 2026-11-19T15:14:03.474573+00:00 — runtime copies/post 与未持有Image的load已接原激活阶段

owner::loading现在保留已解析Image事实和可增长operation记录；copies/post[/source]以catalogue slot+1选择源，默认源固定首次公布的Image，不随registry新copy头部漂移。load在没有对应Instance时按Image名称/key找原源并排队；已有Instance仍走原park/unload重建流程。GET loads/op读取操作快照。创建由原owner pass消费：对Retained中的原源Activation::fork，随后复用原Body/Upload/Code/Resources/Acceptance阶段，不另开loader或重置ModelDisk。注册只得到Activating，只有原bind_image已消费实际Acceptance且新Instance确实Ready后才将operation发布ready。失败保留原阶段owner，后续无法启动的排队请求报告failed/quarantined，不能永远伪装loading或覆盖未知DMA。

Retained改为原OS allocator的可增长handle Vec，try_reserve先于转移owner，分配失败返回原Completed。handle内引用仍指向各自不移动的charged frames；未克隆线性资源，也不再以catalogue Image个数限制运行时Instance数。每个Completed记录原source token，fork优先原源而不是新副本。copy使用同一create_from_image构造逻辑和原registry::copy_instance标志，快照显示native-copy-ID，控制面也能按该名称找回它；Image/模型名与codec保持原身份。runtime fork复用已初始化的同Image codec，避免创建副本时重置已有请求的文本状态。

HTTP Copy和LoadOperation路由已接通；load仅在没有Instance时转至Image队列。每连接缓存一次不可变operation回复，短写/EAGAIN不能再次提交创建，也不因后台状态变化改变Content-Length。原连接容量/数据面逻辑不变。

新增3项测试（其中1项覆盖两条真实注册路径）：copy和没有任何Instance持有的Image load都真正走Queue::register→原Image/registry，检查source/key/privatecopy标志、Activating、无fence不能ready、重复注册拒绝、显式host fenced证明后ready，以及未知源/错误Image不生成Instance；HTTP路由区分source token和op id；实际control_reply在短写期间只post一次且冻结queued快照，下一GET可见loading，未持有Image的HTTP load也确实进入同队列。Host模拟fence不声称GPU绑定。kernel全461项通过0.75s，默认449项通过0.16s，最新none release检查1.82s；所有失败/构建旧日志保留。原agent场景精确r2 dry-run通过。

接下来提交/推送本步，按14:44启动ONE原agent-trace-qwen-0_6b-r2：原0.6B输入、3copies、16回合2084–2560输入、64输出、1.5s原到达间隔。将确认真实三次创建都ready、全部原trace请求的完成/输出/时延/缓存证据；没有独立参考时如实报告，不把自己输出当oracle。尚无本步GPU证据。review step3仍有原boot15阶段组织、prefix服务归位、两处bootstrap server codec反向依赖及平台port清理，不能因为单pass/接口已接通宣称整体完成；继续作为同一功能任务推进。之后才HiCache/Strata，无健康27B或C重复。


## 2026-11-19T15:20:38.468022+00:00 — 三个运行时副本已实际绑定；回放客户端默认身份校验修复

agent-trace-qwen-0_6b-codex-r2结束1，但创建路径已有硬件证据：原Instance1及runtime copy2/3/4分别完成原Body读盘、upload、Code、Resources、Acceptance bound和work_data_ready，全部绑定Image1；profile-start的四条记录均ready/live0，copies.json映射1→2、2→3、3→4，最后operation3=ready。四组独立shader local窗口分别0x200000000/0x400000000/0x700000000/0xa00000000，shared窗口0x300000000/0x500000000/0x800000000/0xb00000000；各自kv_bytes941621248、kv_slots8193。原源只枚举一次，后续激活复用同一已打开源读端口。证明真实私有绑定，尚未证明各copy能执行模型请求。

trace仍为0请求/0完成/0输出：原client在replay_fields中既给缺失model_id默认空串，又要求它truthy，发HTTP前退出“Replay model_id and consistent positive token lengths required”。此前只测adapter没覆盖实际client入口，这是遗漏；本次保持原语料不变，删除非空身份要求，保留到达时间和正数token/shape一致性检查。路由把空串当真正默认身份，可使用model_map空串项；与其他身份混合时仍要求分别指向实际worker，不会静默合并。

新增CPU端到端预检在现有test_loadgen真实HTTP/SSE服务上执行原16条agent语料（仅CPU fixture配置压缩时钟），实际源码client.py完成16/16、64各条/1024假服务输出；case顺序、空默认身份、原due-offset按fixture缩放及语料字节不变均检查。也覆盖隐式默认身份与命名模型混合仍需显式独立路由，原显式多模型/任意长度/短流/不同token/无参考/多Instance corpus回归通过。这个1024是CPU fixture输出，不是模型结果或延迟数据；全部原始预检输出保留agent-implicit-client-cpu-r1。

r2实际峰值RSS34490253312B/watch36507222016B/kernel_memory_limitFalse；无wait-timeout/活着的旧作业、未停止进程。完整profile/boot/请求配置/失败日志与agent-trace-summary.json保留。没有trace时延、命中、相等率数字。先提交本硬件部分结果和client修复，标准dry-run后重试原agent-r3；不改3copies/16回合/2084–2560输入/64预算/1.5s到达/scale1，不重复任何健康基线。


## 2026-11-19T15:49:44.218498+00:00 — agent r3 的前缀服务失败，功能顺序改为先修 27B 输出

原场景 agent-trace-qwen-0_6b-codex-r3 在 c4a6ba25 再次完成 root1 与 copies2/3/4 的真实绑定，均为 Image1；实际模型轮次推进，日志有两次 RAM 前缀保存，分别 consumed2164/2092。随后 instance4 在 commands 阶段报告 Engine(code4)。定位到 Completed::poll 的 service_prefix 返回错误后，Retained 将该 Completed 标记 failed 而不再推进；Store 的匹配 ticket 仍永久返回 Pending，原请求看不到错误。尚未确定最底层 Engine 错误来源，不能归因为 RAM 或 GPU 映射资源不足。

在 15 分钟超时后保存控制快照、timeout-observation.json 与 stopped-processes.json，并只向本作业 frontend540933/perf540955/qemu540959 发 SIGTERM。作业终止 false，原错误为 terminated by signal15，marker241。client 在全回放结束才写记录，因此最终完成请求数和输出数未知，不能以两次保存声称两条 HTTP 完成。安装的 client 是修复独立到达前的串行版本；未来功能重试使用共享 8dda366c，不把此次当合格的到达时间测量。峰值进程树 RSS34505584640B，watch36507222016B，kernel_memory_limit=false；所有原始输出保留，无时延、相等率或磁盘命中数字。

遵循协调 15:48 新顺序：先解决 27B 输出差异（原标准9098/11520），再完成 copies/unheld-load 的 agent 功能与场景内磁盘层。HiCache/Strata 数字等功能完成后再做，性能继续暂停。前缀失败传播和最底层错误定位仍 OPEN；当前无前缀修复代码，不声称已修好。review step3 余项仍 OPEN。


## 2026-11-19T15:54:17.775864+00:00 — 27B 首轮隐藏 prefill 的独立观察

依协调15:48，先追查27B输出。之前570c0d14观察了首个sampled retirement的position124；这一步实际是124-token并行prefill后的单行decode尾，原版则125-token prefill，首投影3/16384和gate20/96差异只证明单行/矩阵形状舍入，不能解释整个模型后续差异。新增观察在第一个真实Hidden retirement后保留同一charged scratch中已有137个stage tails，使用该Work的position+count-1（预期123），再继续原sampled观察；不改生产kernel、算子、调度、prefix或请求。将与原版已留存的position123因果行比较，区分错误是否早于最后一行decode。两方总prefill行数仍124/125，均使用原矩阵族，不能预先声称数值一致。

观察读取复用一份原PRAMIN/page-table reader，读取完整保留Mapping且恢复原selector；错误只记收据，不成为请求门槛。CPU19项0.007s通过，覆盖跨64KiB VRAM窗口/越界与selector恢复、没有head/Product::Tokens时读取相同137尾的真实DWARF形状字段，以及原norm/QMD/实际position等回归。CPU是模拟读端，不是GPU证据。后续ONE27B功能诊断启动时会替换唯一Image，外层build.submit锁涵盖直接build→实际carrier dryrun→boot读端→退出；无额外bench外锁/性能测量。


## 2026-11-19T16:04:16.777309+00:00 — 找到并修正 prefill BA gate 错选 decode 程序

qwen35-native-stages-r2结束0，实际125个相同inputIDs完成1输出17。首个Hidden Work为position0/count124，固定尾position123；137个GPU尾均读回，原selector恢复，初次按token_axis识别136项，第7项是原125×48×128的flattened BF16数组，补按实际完整字节数取123行，原始收据与补比较均保留。embedding、第一norm、QKVZ投影分别0差异；首次不同为BA gate27/96，最大0.03125。后续GDN输出/层0MLP/深层已有差异，不再以最后一行单行舍入解释前124行。随后sampled124仍QKVZ3/16384、gate20/96；既有9098/11520输出差异尚未重测。峰值RSS34571325440/watch36507222016B，无hardcgroup，无超时或停止进程，诊断没有合格性能数字。

根因：prompt.rs仍用唯一GateMatrix，来自B16 decode的16×16 WMMA、16份BF16 partial。已留存的原版linear-B128-I1-template使用32×32 WMMA/8份partial（grid16,1,8，128threads，33792shared）；linear-B2048-I1-template使用128×64 tensor-op/5份partial（grid32,1,5，128threads，73728shared）。不同BF16部分和累加顺序改变实际投影。现改为在地址无关编译事实中保留rows/原factory，原table按rows选择对应程序；decode16仍沿用原程序。128/2048 prefill调用已有共享WmmaGemm/TensorMatrix参数工厂及原splitK reduction，不写GPU数学。单一Image producer将加入这两个原版entry（同一原CUBIN），不是新runtime或第二模型盘。

HOST验证：原捕获两种prefill gate全部四个multiply/reduction调用，360+224+440+224=1248参数字节及grid/block/shared逐项一致；2项gate测试0.01s通过。真实preview的gate表选择同时检查decode16/128/2048，2项0.36s通过；两个原GDN/whole-prompt recipe测试分别1.25/1.61s通过，23项Python0.006s通过，freestanding models/core release检查3.53s通过。预览从49到51个program、47到49个compiled records，新增1个原module8657696B，metadata269612B，tail_shift0，仍未改Image磁盘。所有HOST GPU/data/MMU/fence均模拟；原preview第一次漏import packed失败日志保留，已修正重跑。尚无修复后硬件数值证据。

下一步在共享submit锁内原盘就地发布、检查原module通过共同Compiled/Submission/Step，然后一次功能诊断：原125inputIDs/128输出，同原参考，先观察position123+124的stage，再记录完整128输出差异；只测本修复，不跑性能campaign。协调15:51的2b（copies硬件后记录code/state/acceptance阶段时间、0.6B park→wake一次）已排入续记，当前不越过27B输出功能优先级。


## 2026-11-19T16:07:19.983760+00:00 — 原版实际 125 行 gate 调用也确认该缺陷

进一步读取 original-stages-r2 原始 cupti-295.jsonl，reference与production两个实际125-token阶段都明确使用32×32 WMMA，Params前10word为(125,96,5120,4,3,8,2,1,8,640)，grid(16,1,8)/block128/shared33792。不是仅从padded128分量推断原版选择；精选原调用收据已保存 qwen35-gate-prefill-host-r1/actual-stock125-gate.json。

53b02a7d已推送形状专用gate修复及原1248B调用一致性/真实Table选择/两类prompt recipe测试。原128输出reference的功能请求公开dry-run通过，原语料和reference不变；下次一次运行同时观察hidden123和sampled124，并收集全128输出。驱动先持共享submit锁原盘就地加入原entry（不留第二Image），以原CUBIN通过共同Compiled/Submission/Step的CPU案例检查，再构建唯一diagnostic carrier、实际carrier dryrun、原HTTP请求。编译/CPU/fence模拟与真实GPU输出边界分开；GPU结果仍pending。


## 2026-11-19T16:14:38.939161+00:00 — Gate 修复已在硬件生效，下一错误为 prefill 非因果 attention

qwen35-native-stages-r3 全阶段0：原盘就地发布51programs、inode4884232保持不变，共同Compiled/Submission/Step原module CPU案例14.53s通过，canonical build/同ELF/DWARF/实际carrier dryrun完成，原125inputIDs/128输出全部完成。数字比较118/128不同（92.1875%），firstindex7 expected1865/actual2259；旧116/128及标准9098/11520不改写，不能声称完整输出已修好。RSS34586128384B/watch36507222016B/nohardcgroup，无超时或进程停止，无性能资格。

修复效果有内部硬件证明：Hidden Work0,count124尾position123的137项均读回并比较、selector恢复；embedding、首norm、QKVZ、BA gate、GDN输出、层0MLP以及层0/1/2的output与residual全部逐字节一致。BA由27/96降到0，首个差异从层0推到层3fullattention：layer3output4986/5120不同/max0.00457763671875。首sampled124仍是单行decode与原125prefill的分割差异，QKVZ3/gate20不同；不将隐藏prefill的修复等同整条输出一致。

继续核对原始cupti actual125 reference阶段：原版fullattention使用FlashInfer KernelTraits MaskMode1/querytile64，block[32,4,1]/shared98304，grid[12,1,4]；当前Image唯一PagedAttention来自decode，MaskMode0/querytile16、block[32,1,4]/shared66048。forward和metadata将这份非因果decode程序用于多行prefill。这是第二个具体错选，不是浮点舍入解释。接下来将原版因果prefill entry加入同一Image，并让prefill计划的querytile与该原程序一致；decode不改，GPU数学不写。现尚未修改/发布此attention修复。


## 2026-11-19T16:20:06.999965+00:00 — 接入原版因果 prefill attention 与同一 tiling 计划

现为原版MaskMode1/querytile64设独立PrefillAttention类型；原PagedAttention继续是decode MaskMode0/tile16。原Image producer登记已存在原CUBIN里的这一entry，原始PagedParams的384字节ABI不变；forward按实际prompt/decode布局选程序，原spec给metadata布局和stage提供相同tile尺寸，不再把decode的tile16计划交给prefill。没有自行实现mask/softmax/GPU代码、没有新owner或第二runtime。声明类型来自实际原版KernelTraits，保留原double scalars/window与launch资源。

HOST预览52programs、50compiled records，比51/49增加1entry；新增module0/bytes0、tail_shift0，仍未改原Image盘。原模块已在原盘，只有登记缺失。真实Table的两类原entry名字/mask/tile/block/shared校验与删除causal类型不得退回decode的负例通过（2项0.37s，最后负例补充重跑通过）；3个真实Memory/metadata案例0.41s通过，其中2048-token causal计划192blocks，ragged65/1/127计划20blocks，保留相同真实KV reservations和Request身份；原whole-prompt recipe1.58s通过，检查每次fullattention都选MaskMode1/tile64/原block与98304shared。24项Python0.007s与freestanding release1.32s通过。CPU的data/MMU/arithmetic/fences均模拟，尚无causal修复后的GPU输出。

下一次功能检查沿用原125IDs/128输出reference，只观察原137 hidden/sample tails；就地发布后由共同Compiled/Submission/Step再检原entry，才构建唯一carrier并提交。重点首个不同层是否从3往后推进、完整128输出firstdiff/mismatch；旧118/128与9098/11520原记录不改写。没有性能campaign，后续copies/2b/磁盘顺序不变。


## 2026-11-19T16:22:26.411330+00:00 — 保留第一轮真实 prefill 的命令收据

为确认下一次GPU实际提交的是新的causal程序，现将原sampled观察已经读取的CPU descriptors/push/registry收据读取提成共用函数，也用于第一个Hidden退休之前；不执行guest函数、不改GPU命令或额外创建Program。Hidden和sampled仍按原真实fence后读取137个既有scratch tails。收据失败只记观察错误，不阻止原请求。19项观察回归0.007s通过。下一驱动会从真实CPU命令链识别MaskMode、该entry调用次数与首调用grid/block/shared/rows/blocks，不从source状态推定运行。因果修复3785435a的硬件结果仍pending。


## 2026-11-19T16:29:54.972243+00:00 — 124-token prefill 全部已观测层精确，剩余 prompt 尾错误进入 decode

qwen35-native-stages-r4全阶段0，原盘52program/50records登记完成（新增module0bytes），原共同Compiled/Submission/Step案例15.30s通过；真实原125IDs/128输出全部完成。首个Hidden退休position123的137个尾全部与原125-token prefill中同位置逐字节一致，包括64层output/residual、第0层详细GDN/MLP。selector恢复；真实CPU命令链证明16个attention都为MaskMode1/tile64，grid12,1,4/block32,4,1/shared98304、rows124/blocks12/partition0，没有decodeMask0的prefill调用。causal修复3785435a的效果已在硬件内部证明。

完整输出仍119/128不同（92.96875%），firstindex7 expected1865/actual830；旧118/128、116/128、标准9098/11520均保留。首sampled124又回到single-row decode，首QKVZ3/16384、gate20/96差异，之后层63output5048/5120/max8。RSS34588688384B/watch36507222016B/nohardcgroup，无timeout/停止进程，无性能数字。

下一具体错误已从代码定位：Native::prepare_inner根据真实prompt位置正确给出decode_rows=0，但qwen3_5::metadata::Round::write却用any(work.count>1)判断prompt；一个仍处在prompt里的token（被缓存边界拆出的最后一行、或者本来只有一token的prompt）因此被降为Recipe::Decode。原版GDN按forward_extend/forward_decode分路，不按单词数量分路；该误判也把prefill应有的materializedBF16 MLP换为decode fused quant路径。修复会使用已有真实decode_rows判定剩余prefill，不增加第二阶段标志/owner、不改cache/corpus/settings；同时检查fresh1token、warm尾1token与真正decode的真实Metadata/Memory及RuntimeSlot/Step。


## 2026-11-19T16:39:04.763646+00:00 — 单 token prompt 保留实际 extend 阶段

生产修复仅将hybrid Metadata::Round的路由判据从any(count>1)改为实际decode_rows<live。该字段已经由原Native按每个Request的prompt位置/阶段验证得到；没有新增阶段来源、owner或缓存规则。现在冷1token与warm prompt尾1token均保留原prefill GDN/causalattention/materializedBF16 MLP，真正decode仍原decode程序。52program的原Image无需重发布；只重建唯一carrier。

新增真实Image/Memory回归先在原代码失败（position0、decode_rows0却无prompt plan），日志before.log保留；修复后冷0/warm124/decode125的输入IDs来源、真实KV reservation/Version/无写者、has_initial及prompt表都通过。4个metadata案例0.41s通过；旧两个fixture原先把one-token fresh/mixed prompt当decode且用了只适于decode的partitioned计划，初跑失败保留，已改为真实阶段，仍同时检查prefill128矩阵padding和真正decode16的14个负GDN索引/immutableKV0，只有2个真实Request/4个实际KV槽，不给padding分配状态。

真实原module→同ModelGPU/RuntimeSlot/Memory/Step案例B1及B16共31.10s通过：单token hidden-prefill1458kernels→sampled-prefill1462→真正decode982/1030。所有Version/known-input Commit仍等原Step fence；GPU数据/math/activation/fence在CPU是模拟。单token warm写取消案例15.76s通过，保留原Program/writer/pins并quarantine，不暴露旧Version；127-token prefix→1token tail的真实当前态checkpoint案例15.90s通过（consumed128/128regions/payload158138368B schema一致，投影不是物理copy/restore或Version发布）。freestanding release1.32s通过。只重测受本修改影响的phase/ownership子集，未跑性能或健康baseline。

下一ONE功能诊断保持原125IDs/128output reference、124+1缓存分割和所有请求/缓存设置，确认改变的是prompt尾程序而非输入条件。同一原Image52program不变；driver只重建canonical carrier、Dwarf/actualcarrier dryrun、一次原请求，保留hidden137尾、sampled137尾、两阶段真实命令收据。当前完整输出改善尚无GPU证据，仍报上一119/128/first7，不提前宣称正确。


## 2026-11-19T16:46:28.500729+00:00 — 单 token 阶段已证，首差缩到 GDN chunk 内续算

qwen35-native-stages-r5结束0，原125IDs/128输出全部完成；118/128差异（92.1875%），firstindex7 expected1865/actual830，旧119/128及标准9098/11520不改写。RSS34585001984/watch36507222016B/nohardcgroup，无wait-timeout/进程停止，无性能数字。第一Hidden123仍137项全0差异。新tail Work124,count1已实际提交48组prefill KKT/State/Output和16个causalattention（rows1/blocks1/grid1,1,4），没有原decode packedGDN/GEMV。该阶段修复e6f2e4b1生效。

末行QKVZ与BA gate现均0差异，首个不同从投影缩到GDN output2212/6144/max0.015625/mean1.0683501488510197e-5，之后放大至层63output5058/5120/max20.5。真实原GPU程序没改；现在比较的是原125整段chunk计算与cache策略强行124+1的中间chunk续算。将由模型从自身原prefill chunk元数据给出preferred cache截点，避免OS固定选择prompt-1；不是宣称任意旧Snapshot无效，也不改变已有restore/Version/Codec支持。

决定：按docs/design.md的模型自带state group/commit规则，新增很小的只读preferred-prefix提示，从模型NativePort经原Gpu Engine到原prefill预算计算；默认保持其他模型原行为，GDN选择原chunk的完整边界（125例为64+61）。没有新owner/loop/GPU数学，不改原benchmark输入/预算/reference/cache设置。此工作需要跨旧brief的runtime窄端口，已在共享COORDINATION声明单writer小范围；不改Flash实现或其资源处理，保留全部旧方法。2b/copies顺序仍在27B之后。


### 2026-11-19T16:55:00.289086+00:00 — 模型选择原 GDN chunk 的新缓存截点

在原125-token请求中，r5的QKVZ/BA已与原版逐字节相同，首差在124+1拆分后的GDN output（2212/6144，maxabs0.015625）；完整输出仍118/128不同、首差index7，不能称已修复输出。新增只读模型偏好，经既有NativePort/Gpu Engine传递给动态prefill预算；Qwen3.5从原prefill元数据chunk64选择64+61，其他模型默认保持原行为。已有任意Snapshot的有效性和恢复支持不变，没有改变输入、预算、reference或GPU数学。

主机：核心kernel配置463测试通过0.78s，动态prefix发布子集10项通过，chunk边界1项通过；真实Image/ModelGpu/RuntimeSlot/Memory/Step的旧127+1 checkpoint案例通过15.89s，证明偏好没有收紧旧状态支持（CPU模拟MMU、算术与fence，不是物理恢复证据）。freestanding release检查3.22s通过。最初不带--lib的models广泛编译碰到既有snapshot_disk旧Migration导入及tensor_gemm旧Launch缺barriers字段，原日志保留；改用相关lib与runtime目标后通过。原始日志位于`/workspaces/modelos/jobs/qwen35-chunk-prefix-host-r1`。新64+61边界尚无GPU输出证据。依16:45协调，先处理0.6B扩容→park→reactivate回归，再回27B prompt尾。


### 2026-11-19T17:01:18.566125+00:00 — 0.6B 扩容后失败：先保留真实错误域

复核`bench-q1-rates-modelos-1795102788173408379`原日志：32个RAM前缀保存已完成，然后扩容到32768 state tokens，park→activate→约0.21s后Engine4。`phase=commands`只表示Acceptance字段存在；Completed::poll会先服务Snapshot Store，因此它不是Acceptance回收的栈证据。增加前缀服务与各真实stage retire的错误来源标签，以及原map/map-finish/unmap/VA释放/RAM/VRAM释放的Memory错误码，保持原能力、错误返回及隔离规则。尚未定位是哪一变更造成，不能称已修好。

原重传`bytes=0x48530800`是1,213,401,088B，`elapsed_ns=0x18fe112`是26.206482ms，不是198秒。activate_begin至activated为637.297901ms；前缀保存、整个激活与DMA各自边界不得混同。原始失败与所有数据保留。

扩展同一个真实Binding/Instance生命周期单测：Ready持有移交的Binding，缓冲增长需求32768，经真实park/detach/activate/bind_model_reactivation后重新Ready，连续owner判据仍不回收新stage，随后unload才可回收。继承Channel所有权真实；无物理state扩容、MMU或GPU，完成fence是模拟，不能当硬件回归已过。核心kernel463项0.77s与freestanding3.25s通过。接下来一次原0.6B功能复现保留原32个128/128输入、128并发的扩容压力，再显式park/wake；只定位失败、完成数与数值差异，不测吞吐场景。


### 2026-11-19T17:16:18.999323+00:00 — 0.6B 扩容与唤醒完成，原故障仍未复现

`qwen06-growth-reactivation-r1`构建、实际carrier dry-run、原native-placement均0；停放前128/128请求、16,384输出，显式park/wake后128/128请求、16,384输出全完成。首次扩容state_tokens16,384，再扩至32,768，最后显式park/wake仍保留32,768。64次RAM SAVE、4次RESTORE，无ROLE_STORAGE_REFUSAL/prefix_service_failed/placement_failed；不是NVMe或完整agent trace证据。本次无数值reference，不能称输出已对原版验证。

4次原1,213,401,088B上传的DMA范围78.130106/26.319785/26.177429/26.093916ms；3次activate_begin→activated为637.595974/670.482180/664.505329ms（含stage/owner调度，不能等同DMA）。进程树RSS峰34,522,849,280B、watch预算36,507,222,016B，cgroup报Device or resource busy，无聚合硬cgroup保证。所有原数据保留，job正常结束，无进程终止。

原失败`q1-rates-modelos`warmup实有32个完成请求；此前“未完成任何请求”不准确。169个不同case中，自request_index32起137个未完成，之后场景618个均失败。r1只取语料前32个case循环128次，和原warmup的169个不同提示不等价。已排除“增长到32768、停放、重新绑定必定失败”，尚未排除新前缀帧累积/映射路径，不能断言488638ef/9dd030df/b7f22db8之一已确定或回归已修复。下一次只取原warmup169个case的确切input_ids，各一次并发，保留原128输出预算并观察首次底层拒绝；不是率/性能场景，且不保持原到达时间。


### 2026-11-19T17:34:32.553696+00:00 — 0.6B 首个失败操作：可选前缀映射容量被误当致命错误

`qwen06-growth-reactivation-r2`复现原32完成后停顿：169个不同原输入已提交，32/169完成、4096输出，32次RAM SAVE、0 RESTORE，deadline后正常框架结束1。原source仍d7e2e0e5，未作假设修复。实际拒绝`ROLE_STORAGE_REFUSAL stage=prefix_map memory_error=1 object=0x2a9 bytes=0xde7000`，紧接`prefix_service_failed`和`placement_failed Engine4`；Memory 1是Capacity，slot681是对象记录表尾。它不来自Acceptance退休。已经增长到16384并唤醒，32768的新增长待完成时遇到新Snapshot映射元数据不足。RSS34,652,639,232B/watch36,507,222,016B/cgroup busy，无硬聚合限制，无手动停止PID、raw保留。两次1,213,401,088B DMA79.358704和26.300983ms，非198秒。

源码历史：906acde5（11-16 22:20）引入的Frame::mapped将space.map所有拒绝压成Engine；488638ef只是搬迁同一处理，9dd030df/b7f22db8未更改此分支。旧通过的增长场景不足以覆盖169个不同前缀压力；不能据时间顺序说这三个近期提交破坏了Binding。实际缺陷是可选缓存只处理RAM字节不足，却未处理页表/对象元数据的确定性准入拒绝。

前向修复：Space仍live且map返回Capacity/NoSpace时，保留原Reservation/RamBuffer并把未发布的拒绝交回既有Skipped/Miss路径；reserve拒绝也检查同一确定性，未知状态继续Engine。已经pending/mapped的MMU、已有复制Step/transfer/completion都不能走跳过路径，保持原隔离与能力。RESTORE跳过会释放恰好原radix读取租约并返回Miss，模型按原输入继续；SAVE返回Skipped，不能发布Snapshot。失败帧随后由原owner按原能力回收，无增加对象表界限、改缓存设置、假fence或新owner。

新主机回归先在旧错误处理下失败（admission-before.log：应Skipped却Engine），再通过。它让真实ObjectMemory记录耗尽，经真实PageTables拒绝新映射，断言无PTE写/flush/invalidate/伪MMU完成，驱动原Store的SAVE与RESTORE ticket，检查不发布、原Snapshot版本不变、读取数1→0且下一真实lookup能再次持有同一Snapshot；未知空间的Capacity仍致命并保留Pending。核心kernel464项0.78s、相关tier10项0.00s、freestanding3.19s通过；同Binding的增长需求→park→reactivate回归亦在464中。日志位于`qwen06-growth-reactivation-build-r2/admission-*.log`。GPU/MMU完成不由CPU单测证明；下一次同169个输入只确认该修复，无性能复测。


### 2026-11-19T17:51:36.064320+00:00 — 可选容量处理已推进，必需Resources仍暴露压力

同169输入的`qwen06-growth-reactivation-r3`完成96/169、12,288输出（r2为32/169、4096），71次SAVE，0 RESTORE。观察一次原prefix_map Capacity后不再prefix_service_failed，原Request继续执行；随后第二个增长的必需Resources阶段仍Engine4，完整0.6B回归未修完，不能宣称已通过。deadline终止1，RSS34,664,312,832B/watch36,507,222,016B，无硬聚合cgroup或手动停止PID，raw全部保留。下一步需确认并处理必需激活元数据与闲置缓存映射竞争的实际拒绝，不能盲目扩大682记录界限。

### Flash卸载的真实身份路由

协调17:47新增Flash阻塞，按序先处理。`bench-flash-sharegpt-1client-1795107196632372263`的原日志已包含GRAPH_ACCEPTANCE bound、work_data_ready、catalogue exhausted；最后prefix RAM grant只调用grant_prefix_ram设置预算上限，没有分配2.08GB或等待，不能由最后一行判定激活卡住。真正等待在eval/perf.py：旧C owner的分支假设Qwen是默认模型，卸载Qwen时发送无身份`/unload`，但现在注册表在头部插入新Instance，首项是Flash3。操作卸载了另一实例，场景随后等Qwen1 unloaded直至deadline。

修复scene adapter为每个明确命名的unload/load调用已有同名生命周期路由，删除过期C owner的固定模型路由假设，不改服务器默认选择、注册表、Flash runtime、场景配置或benchmark参数。新增测试直接运行真实perf.scene的完整生命周期段，以Flash3/8B2/0.6B1两种列表顺序测试HTTP状态转换：只卸载0.6B，再load8B，Flash保持Ready，最后向policy/3发请求。旧代码两顺序均因卸载错误实例失败，修复后26个scene/placement相关测试0.429s通过。原失败/修复日志保留在qwen06-growth-reactivation-build-r3/flash-scene-before.log和after.log。

已通过原`flash-sharegpt-1client`公开dry-run；CLI输出是文本而非JSON，最初尝试JSON读取的错误不是任务dry-run失败。下一次只跑此原场景确认路由及首次请求，保持OMP拥有的配置：inputs为默认3-Image、unload_models只列0.6B，8B仍可能Ready，必须报告实际激活快照，不能将其称为纯Flash独占数字。性能仍暂停，此次为协调明确指定的功能确认。


### 2026-11-19T18:09:29.662897+00:00 — Flash确认仍失败：实际carrier与卸载准入窗口

`bench-flash-sharegpt-1client-lifecycle-r1`结束1，仍报Scene model unload failed: Qwen3-0.6B ready，0请求，未取得Flash激活快照。检查实际inputs：framework为67a36681，但kernel carrier沿用edc37d50和inputs-qwen3-0.6b.json，实际只有Qwen1；它不是原三Image的Flash运行。原因是原scene缺inputs键，标准bench没有依据重建自己的Image输入集。现只声明原失败运行用的kernels/capture/image/inputs.json，恢复原三Image来源；不改场景unload列表、策略、workload、超时、profile、模型数据或磁盘配置。此窄改已在COORDINATION告知场景所有者OMP。RSS34,491,973,632B/watch36,507,222,016B，无聚合硬cgroup保证，raw保留。

上轮把原硬件主因直接归于HEAD选择过早。静态错误路由确实存在、主机已复现，但原硬件POST响应未保存，不能说已直接证明卸掉Flash。另一个实际存在的窗口是SERVE_READY先于模型绑定：scene立即unload，stop_for拒绝Activating，旧客户端忽略200响应中的accepted=false，随后等未接受的操作600秒。这能解释仅Qwen carrier仍同样失败；新增从loading开始的真实scene HTTP状态机复现旧逻辑过早POST。修复为先用原model_state等待明确identity Ready，已unloaded则保持；命名POST后保存原响应到追加型lifecycle-controls.jsonl，若明确accepted=false立即报告原code和instance。未知/尚未就绪不发布假完成，不改变超时或跳过必需操作。

扩展测试共两种三Image列表顺序×Ready/Loading/拒绝六个场景。旧67逻辑四项失败：两项过早卸载、两项忽略拒绝；修复后26相关测试0.436s通过。readiness-before/after.log在原lifecycle-r1 job内，公开bench dryrun通过。新尝试只确认正确输入集与真实生命周期进展；Flash的prefill/G2由OMP继续，仍不发布性能数字。0.6B的96/169后必需Resources压力尚OPEN，27B preferred chunk硬件也仍待办。


### 2026-11-19T18:33:30.999723+00:00 — Flash的控制修复已由OMP启动确认；继续收回闲置Snapshot GPU映射

自己的`bench-flash-sharegpt-1client-lifecycle-r2`确实选了fa3053cd和原inputs.json，但HTTP前即GPU_BOOTSTRAP_ERROR code4/gpu_code1，未到生命周期控制，最终marker143。原串口还记录SIGTERM来自pid609792(omp)，本lane未手动停止进程；RSS34,495,852,544B/watch36,507,222,016B，无聚合硬cgroup保证。此前未写入index的结束结果现按原index_row补记，只提交本job。

OMP随后`bench-flash-sharegpt-1client-1795112338316796967`过了bootstrap：原lifecycle-controls.jsonl明确unload/Qwen3-0.6B响应accepted=true、instance1、state0、live0、error0。activation.json实际Flash Ready、8B Ready、0.6B unloaded；因此fa3053cd的控制路径已经有硬件证据。场景接着在policy/3/strata遇404，这是OMP接手的真实策略路由缺口，尚无5请求/Flash独占或性能结果。本lane不重复健康卸载或修改OMP的G2/策略实现。

0.6B r3的96/169之后必需Resources失败继续OPEN；源代码中每个成功SAVE/RESTORE都clear_prepared并refs.clear后，仍无限期保留Snapshot的GPU映射和VA。不同缓存前缀随之占用不同页表足迹，即使原数据实际在RAM中、不再有GPU用户。edc37d50只让可选准入跳过，不能把被缓存长期占着的地址空间交还必需激活。

本次修改将同一Store现有MMU退休路径复用于每个copy完成后：保持原Pending ticket直到临时Mapping、待完成map或进行中的retirement、VA能力都返回；RamBuffer/Snapshot/Version/radix Entry保持原样，未来Restore重映射同一Object。取消先完成已接受的map，再用原Unmap Step；Space失败或未知所有权不发布完成。Allocation的只读has_ownership包含retiring字段，避免Mapping已移入MMU Step后被漏判。原磁盘spill使用同一helper和能力判断，不引入新tier/owner/资源上限/缓存设置或GPU数学。并为必需Resources的map/map_finish原拒绝补充Memory错误码与Object/bytes，以便硬件仍失败时给出确切下一原因。

新增ticket生命周期回归先在旧逻辑失败（copy完成即Published，而原映射所有权尚在），修复后SAVE/RESTORE都等owner返回，下一lookup仍持有同一Snapshot/Version。这里的copy/MMU退休完成由fixture模拟，ObjectMemory/radix/版本和ticket是真的，未伪造可用GPU Mapping或物理fence，不能称已验证物理反映射。相关tier11项0.00s、完整核心kernel465项0.77s通过；最后增加Resources拒绝日志后的freestanding检查3.17s通过。原before/after/core/none日志均保留在qwen06-growth-reactivation-build-r3/mapping-lifetime-*.log。下一轮只对同169原输入作一次物理功能确认；完整0.6B/27B输出正确性尚不作完成声明。


### 2026-11-19T19:03:05.903681+00:00 — 临时映射回收后完成160/169，剩余请求在准入前等待

`qwen06-growth-reactivation-r4`（33b7625e，原169个不同128-ID输入、每个128输出的并发burst）完成160/169、20,480输出，156次RAM SAVE、0 RESTORE；16384与32768 state tokens两次增长均激活完成。零storage_refusal、prefix_service_failed或placement_failed。相对r2的32完成、r3的96完成，返回Snapshot临时GPU映射已让必需状态增长继续，但这不是169请求全部通过或原rate场景通过。9个未完成请求索引155、160、161、162、163、164、166、167、168均已提交但未收到HTTP响应头；没有数值reference，不声明输出与原版相同。

框架按原600s deadline结束1，无手动终止或wait-timeout；全部原始数据保留。RSS峰34,660,864,000B，watch预算36,507,222,016B，cgroup busy，无聚合硬限制。3次原1,213,401,088B DMA为80.003416/26.100856/27.064121ms，两次activate_begin→activated为614.140560/665.374223ms，边界分列。服务连接容量257、事件容量128；BSP原只读采样仍在server accept/read/admission循环；旧采样器只留下Some成员缺失错误，没有原Native字段，不能据此区分未绑定Engine和空闲current.None。原逻辑假设current.Some，确实无法记录空闲Native；空日志环读取0字节也被GDB拒绝。

只读观察修复保留空闲Native及空ring，并独立读取原registry Instance状态/计数/请求槽、模型InputSlot和原server连接阶段；各来源失败不擦掉另一个来源，全部使用同guest/ELF的DWARF，不执行inferior调用、写内存、断点、GPU重试或新owner。新增空闲Program/空ring回归和原监视器生命周期共4项0.011s通过，CPU夹具不证明物理准入状态。此提交不更改生产准入、资源界限或调度行为；下一次同169输入诊断只区分尚未观察的传输/准入/后端容量原因，不凭猜测加界限。


### 2026-11-19T19:22:04.771540+00:00 — r5将剩余9个等待定位到Instance准入之前

`qwen06-growth-reactivation-r5`（实际carrier fbbc4a4b，含808bebfe观察器）同169个不同原128/128输入再次完成160/169、20,480输出、156次RAM SAVE、0 RESTORE；两次增长16384/32768都激活，零storage/placement/prefix_service失败。9个未完成case索引这次为156、159、161、162、163、164、165、166、167，和r4不相同，不能归因固定提示内容。原600s后框架退出1，无wait-timeout或手动停止，raw保留。RSS峰34,684,039,168B/watch36,507,222,016B/cgroup busy、无聚合硬限制。1,213,401,088B DMA为78.992859/26.481186/26.084901ms；两次activate_begin→activated为615.450668/669.889120ms。不是性能场景或数值一致性证明。

同一guest的只读DWARF证据：Instance Ready；accounting admitted=160、released=160、live=0；128个Core请求项全部None，模型128个InputSlot reservation也全部None，assigned=0；当前Program/Step/Flight以及prefix pending/moving全部None。Core与Native输入容量同为128，准入cursor32，generation最大65，没有耗尽或槽位数失配。host计费3,525,674,560B，prefix limit29,489,427,072B。因此剩余9个没有进入Instance，当前阻塞不是KV槽位泄漏、未完成GPU Step或Snapshot复制。

server元数据读到257连接/session171，但RawVec的内部指针是u8，旧观察器没有先转换成原Connection类型，索引后组件解码失败；不能把空connections数组当没有活动连接。观察修复按原DWARF类型cast，并保留原连接表字节及字段位移、各连接原输入span前2048字节（明确只是一段前缀，非完整body声明），另外独立读取原TCP状态；不改生产网络/准入/容量。新增夹具让Vec底层为u8指针且容量标量位于指针之前，确认按Connection类型索引并保留raw；原独立故障/空闲观察测试共5项0.014s通过。日志位于`qwen06-growth-reactivation-build-r5/typed-vector-observer-tests.log`。接下来同169输入的单次功能诊断确认请求停在收包、HTTP解析还是原准入连接状态，未观察前不猜改TCP或调度。


### 2026-11-19T19:41:59.344243+00:00 — 剩余9个请求的首错：解码器身份被误作行数界限

`qwen06-growth-reactivation-r6`同169个128/128原输入：160/169完整SSE、20,480输出、156 RAM SAVE/0 RESTORE，两次state增长16384/32768都activated，原600s deadline结束1，无手动停止/超时marker。RSS34,670,043,136B/watch36,507,222,016B、cgroup busy无硬聚合限制；原1,213,401,088B上传DMA78.216330/26.314864/25.996270ms，两次activate_begin→activated615.065877/652.756433ms。原始数据保留，无数值reference/性能claim。

这次server/TCP观察均无错误。9个连接全部Adopt，Generate(1)、instance1，完整HTTP长度及540字节wire已在各自原input span，text_id恰好129..137，count/live/state_tokens都是0，尚未进Instance。原wire逐项是magic0x31534f4d/version9/payload524/count1/id129..137/prompt128/output128；从原guest保存的prefix字节解码，非重新生成或推测，收据`admission-wire-refusal.json`。Instance Ready、admitted/released160、live0，原128个Core/Native槽全空，当前GPU Step/Program和prefix复制均None。9个TCP在客户端deadline关闭后是CloseWait；完整HTTP和已adopt的wire证明不是请求体丢包。

首错在`os/server/body.rs::decode_words`：`id > MAX_REQUESTS`把单个body的128行存储界限当作全局decoder ID界限。原文本信用随服务表增至257，实际adopt可分配129以上；parser却在Core准入之前返回Invalid。此检查从fc37b5bec（11-15）就在，8dda366c扩展服务表/解码器信用后暴露；和Snapshot/MMU临时映射是两个缺陷，不归因488638ef/9dd030df/b7f22db8。没有ROLE_ADMIT_REFUSED也不能排除拒绝：Invalid的值0恰好等于Connection.refused的初始0，原一次性日志分支不打印它；这个诊断缺口单独记录，本修复不扩展日志scope。

前向修复仅删除错误的ID上界。行数、body/storage容量、prompt/output长度、payload边界、非零ID重复检查仍由各自原协议处理，ID保持原u32身份，不用作行数组索引，不增加资源/请求上界或改benchmark设置。两个新CPU回归先在旧parser真实FAIL Invalid，再通过：129..137/257/u32MAX可在单行body保持原ID；相同高ID重复或两行超过单行容量仍拒绝；已adopt高ID原wire经serve进入原Instance并按原Handle释放，原字节不变。文本组件已有增长测试从仅128扩到169个真实JSON prepare/adopt，核对ID1..169、43,264待用tokens以及原289信用，ID1/129/169能输出真实SSE并全部释放。

相关两项通过0.00s，真实文本组件增长/SSE测试0.05s，核心kernel468项0.79s，freestanding release检查3.24s。日志在`qwen06-growth-reactivation-build-r6/decoder-id-{before,after,text-cohort,text-events,core,none}.log`；CPU测试不证明物理GPU输出。下一次仅同169输入作功能确认；完整通过后回27B prompt尾64+61，性能仍暂停。


### 2026-11-19T19:47:59.768812+00:00 — 0.6B原169输入全部完成，回到27B输出功能

`qwen06-growth-reactivation-r7`的build/actual-carrier dryrun/native boot均0，原b5f231d6独立0.6B carrier。169/169请求均HTTP200并完整结束，每个128输出，总21,632；同原169个不同128-ID输入、原输出预算的并发burst，不是旧q1到达节奏/率场景。没有数值reference，不能称token内容与原版逐项相同。原始逐请求收据与派生计数`cohort-function-summary.json`均保留。

实际增长16384再35072 state tokens，经历原park→activate→新绑定，156次RAM SAVE、0 RESTORE，无storage_refusal/placement_failed/prefix_service_failed/admit_refused。3次原1,213,401,088B DMA为79.066540/26.340793/26.089855ms；两次activate_begin→activated为615.943353/662.252836ms，不等同DMA或C系统park/wake数字。RSS峰34,513,911,808B，watch预算36,507,222,016B，cgroup busy无硬聚合限额；框架正常退出，无手动停止，raw全部保留。

同输入历史是：r2完成32/169，观察可选prefix_map MemoryCapacity被当致命；edc37d50采用原Skipped/Miss路径后r3完成96/169，接着必需Resources增长Engine4；33b7625e在原copy/MMU fence之后归还Snapshot临时映射，r4/r5/r6均160/169且两次增长完成；r6原wire确认余9个合法decoder ID129..137被body行数上限误拒，b5f231d6删除此错误条件后r7完成169/169。r3的Engine4没有原Memory子错误，不能把它精确命名为某个未观察的表拒绝；映射生命周期修复后的增长及完整cohort结果现已有硬件证据。共享main的实际source/patch各job单独记录，这不是逐位隔离的性能归因。

16:45要求的增长、停驻、再激活已由原生命周期单测以及r1显式128+128、r7同169不同输入硬件完成覆盖；不能据此宣布旧q1率场景、完整agent trace或NVMe步骤通过。后续不重复已健康0.6B性能测试，按协调顺序返回04932682的27B64+61 prompt尾，继续完整输出和首个不同中间操作。旧27B全128输出仍118不同、firstindex7，未以0.6B结果代替。


### 2026-11-19T19:59:03.925996+00:00 — 64+61后prompt末行137项全部精确，完整输出仍在生成阶段分歧

`qwen35-native-stages-r6`实际source09483a61，build/同ELF marker与DWARF/actual-carrier dryrun/boot均0；原125个input IDs、128输出全部HTTP200完成。实际firstHidden Work为position0/count64（最后63），firstSampled为position64/count61（最后124），04932682原chunk偏好已硬件生效。现有52program模型Image只读未发布，原compute entries、reference和预算均不改。

位置124全部137个观察view可与原125整段prefill的同一位置比较，共739,424个BF16元素：全部byte/element difference为0，包含64层输出与residual、layer0详细QKVZ/BA/GDN/归一化/投影/MLP。旧124+1的首差GDN output2212/6144（max0.015625）在此分段下消失；实际61-row尾使用原chunk GDN和Mask1/tile64 causal attention，没有decode recipe替代。firstHidden最后63只与原source保留的stage007 normalized GDN一项6144元素比较，差异0；其余136没有源数据，不声称全部精确。137观察与1比较的边界保留。原selector恢复与command roots收据均在job内。

完整128 token仍121个不同（94.53125%），firstindex7 expected1865/actual830，shared前7；没有以差异决定功能job通过。先前118/128的原数据保留，不能说新分段使完整输出一致。prompt尾中间张量现已逐元素一致，因此下一步比较生成阶段及prefill留下的循环/KV状态，定位第一处decode操作差异；原source capture目前只有prefill，没有实际decode中间值，不能把缺失数据当相同。

RSS峰34,600,411,136B/watch36,507,222,016B，cgroup busy无硬聚合保证；原600s范围内正常结束，无手动停止/raw删除。此为函数诊断，带额外Copy/原只读debugger观察，不发布吞吐或时间资格。0.6B全169完成的先前收据仍独立，下一步不重复它或健康baseline。


### 2026-11-19T20:11:50.372586+00:00 — 保留原decode CUDA graph的操作边界副本

原SGLang的decode使用CUDA graph，原模块hook只在建图时运行，旧stage_capture也明确跳过capture；不能用普通逐轮hook假称已采到生成阶段。为下一次函数定位新增可选`decode_positions`，默认eager-prefill观察保持原行为。借用已安装Torch的capture-start/end/replay-end hooks，在实际B1图的原模块边界保留独立Tensor.clone副本，原计算操作和启动参数不改；额外复制节点明确是诊断开销，不宣称图节点相同或原始时延。图replay后按原流顺序拷CPU，读取实际input IDs及位置，采集原同一模型的第1–7个decode位置125..131。

每个被图写入的snapshot都保留在观察器中；即使收据齐全、普通模块hook撤下，graph hook仍持有观察器与所有snapshot直到原source退出，避免图继续写入已释放内存。保存原Tensor地址与独立saved地址，不把后续被覆盖的原view当作边界值。三轴text MRoPE保留完整位置矩阵，只在三轴确实相等时记录单token绝对position；decode view的token_start记实际125..131，不错误地当作prefill局部0。

6个stage观察CPU测试通过，其中新夹具模拟原图向保留副本写入、位置/phase筛选和重复去重，确认额外clone不改变原CPU模型返回值，复制观察错误保留而不向原CPU模型抛出。初次新夹具暴露了positional forward_batch未取到的诊断问题，修正后通过；失败/修正日志均保留。相关stage/control/tensor-loader/source-control共22项在0.017s结束（1项需既有GPU组件收据的测试未选择而跳过），未初始化CUDA；不把这些CPU模拟当实际GPU graph/fence证明。

派生诊断配置`qwen35-decode-stage-host-r1/decode-stage-capture-config.json`仅改变观察器arguments与measurement_policy说明，原server script/flags、权重、语料、128/128 B1的reference+production、repeat与warmup保持原配置。标准test perf入口没有dry-run，拒绝记录已保留；改用提交实际调用的freeze_perf+verify完成主机输入预检，无guest/GPU。下一次只补确实缺失的原decode操作数据，不是健康baseline或性能复测；原137项prefill末行已精确但完整输出仍121/128不同。


### 2026-11-19T20:32:04.018833+00:00 — 原decode图实际采集完成，先比较第一个生成步

`qwen35-original-decode-stages-r1`在b9426502上正常结束，marker0、done.pass_与execution_completed均True。原reference/production两phase各保留位置125..131，共14组，每组261个张量view；实际decode CUDA graph保持开启。输入依次17、18、19、39、1089、321、279，三轴MRoPE逐轴等于实际位置。两次完整128输出ID相差0，且与此前同case参考相差0/128；额外Copy节点是诊断开销，不发布原时延或吞吐资格。

全部原始261×7个view合计1,827份、22,870,848字节，reference/production有115,891字节不同，全部在位置125的`model.layers.0.mlp.down_proj.input.1`，uint8形状[128,1088]、139,264字节。尚未证明哪些字节会被原kernel读取，不能将它们一概称为无效padding或宣布所有源字节精确。独立选取原生实现实际可比的137个BF16操作view，每个位置739,424元素，七位置总5,175,968元素相差0；两种分母分别保存在decode-source-spread.json与decode-source-target-spread.json。

原decode GDN模块返回tuple，实际数值输出是`linear_attn.attn.output.0`，`.output.1`是z；后续比较仅显式映射这个真实tuple元素，保留原名字及文件，不造张量。flattened归一化行偏移按position-capture.position计算，其他view按绝对token_start选行。

实际树RSS峰36,041,420,800B/watch36,507,222,016B，cgroup busy，无硬聚合限额；原始数据均保留，无手动停进程。下一次仅观察原生第一个生成步(position125/input17/output index1)，与这次原数据比较137个操作。此前prompt末124全部137项精确，但完整输出仍121/128不同、firstindex7；函数尚未修好，不以本次源数据齐全代替原生输出结论。


### 2026-11-19T20:36:05.954851+00:00 — 第一个生成步137项精确，下一观察直接到首个错误输出

`qwen35-native-stages-r7`在42592a43上正常结束，build/同ELF marker与DWARF/actualcarrier dryrun/boot均0，实际Work position125/count1/input17。137个view均观察且均可比，739,424个BF16元素逐字节和逐元素差异0；source input IDs与native均[17]，显式GDN tuple.0对应有效，selector已恢复。原生该步输出18，与参考相同；top2为18=21.625、39=17.125，无NaN。这说明第一个decode步的已观察操作精确，不能推论所有后续状态或生成步均精确。

同一次完整128输出仍121个不同(94.53125%)，firstindex7 expected1865/actual830，shared7。第一Hidden63仍仅1/137项有源可比(6144元素相差0)，其他136缺源，不扩大精确结论。实际decode命令为原48次conv更新、48次packed GDN及16次Mask0/tile16 attention，详细ABI/launch在sampled-decode-command-proof.json，无新增GPU数学。树RSS峰34,589,929,472B/watch36,507,222,016B，cgroup busy无硬聚合限额；这是Copy/debugger函数诊断，无性能结论。

下一观察直接选择首个不同输出index7，对应position131/count1/input279；输入仍位于共同生成前缀，源位置131已采齐，不需要重跑stock或逐步重复健康生成。以实际Work与输入核实后比较同137操作，保留首差和覆盖分母；原数据和先前121/128差异记录均保留。


### 2026-11-19T20:40:05.211466+00:00 — 首个错误输出的第一处已观察差异在layer3

`qwen35-native-stages-r8`实际109a3cac，marker0、build/ELF预检/actualdryrun/boot均0，完整128输出仍121不同、firstindex7 expected1865/actual830。该步实际Work position131/count1/input279，源native input IDs均[279]，137/137view与739,424个BF16元素均完成比较。此前15个view相差0，含layer0详细操作以及layer0、1、2输出/residual；第一差为stage015 `model.layers.3.output`，4,987/5,120元素不同、max0.0029296875；同层residual2,715/5,120不同、max0.00048828125。后续各层逐渐传播，不把最终logit并列当唯一根因。

实际原生logits的830与1865均10.9375，argmax取830、无NaN；原参考输出1865。该并列是在layer3已产生差异之后，不支持修改argmax规则掩盖前置错误。下一步在layer3补原inputnorm、QKV、query、attention、gate、output projection、postnorm与MLP边界Copy；原source已经采有这些模块数据，不另跑stock。只是细分实际首错层，尚未确认其内部哪一个原操作不同。

Hidden63仍只1/137项源可比(6144元素相差0)，其余136缺源；selector恢复。树RSS峰34,582,790,144B/watch36,507,222,016B，cgroup busy无硬聚合限额，原数据保留，无手动停止或性能资格。


### 2026-11-19T20:44:09.003178+00:00 — 细分layer3操作，保留同一个Step的诊断副本

只在`modelos_observe_stages`增加layer3九项Copy：inputnorm、QKV、rope后query、attention输出、gate后投影输入、output projection、postnorm、MLP gate_up及SiLU输出。原137view偏移保持，末尾追加9项，总146项/1,679,616B，属于原scratch owner；原计算内核/参数不改，普通构建不分配此区域。实际carrier新增marker才让GDB启用扩展geometry，旧137项carrier仍按旧布局读取，防止观察器读错已有scratch。

14个Python测试通过0.010s，含真实shape/marker区别、旧布局及selector恢复。Rust geometry不重叠/精确总字节测试通过；实际模型元数据的B1/B16 recipe测试1.33s通过，原998/1046个计算内核及类别不变，9个副本各一次对应真实last-row缓冲区。共同compiled Submission/Step测试14.36s通过，包含cold/hidden路径、原CUBIN/CPU命令编码和Step完成；其MMU上传/数据/fence是CPU模拟，不是GPU数值或物理fence证明。

bare-metal检查用项目实际build-std及kernel feature通过3.35s。最初普通target检查缺少core安装，随后build-std但未启用kernel时报TLS initialize配置缺失；两次是检查命令配置不完整，失败日志保留，未修改无关TLS/工具链。正确命令与两个原始失败分开记录。

原位置131的全部146项源数据extent已检查，共839,776 BF16元素，无需新原版采集。下一次仍原125input/128output、step7输入279，对照这146项按真实计算顺序定位第一不同操作；这次提交没有声称修好输出，也没有性能数字。


### 2026-11-19T20:47:56.468153+00:00 — layer3 Query精确，首差为attention输出

`qwen35-native-stages-r9`实际6b91004b，正常marker0/完整128输出，全部146项839,776个BF16元素可比。Work131/count1/input279与源一致；新增layer3 inputnorm5,120元素、QKV14,336元素、rope后Query6,144元素逐字节相差0。首差stage140 attention输出1,557/6,144元素不同，max0.0078125；gate后1,398/6,144，投影后3,777/5,120，随后传播。该首差早于logit并列，不支持以argmax规则掩盖。完整输出仍121/128不同、first7 expected1865/actual830。

读取安装版本FlashInfer scheduler原源代码及本次实际graph原始参数：原B1 Decode attention是page_size1、Mask0/tile16、partition1、padded85blocks，并有merge；本次native实际单块partition0。runtime rounds一直传prepare(common,None)，把原仅适合prompt的direct计划也用于decode。原scheduler的PrefillBinarySearchKVChunkSize最小chunk128，在本例132个KV token时原split为128+4；先前126个KV时只有一块，所以step1精确不能证明跨128后策略相同。接下来用原算法选原decode chunk，测试跨128和不同活跃长度，并保留prompt原direct路径；这仍是待硬件确认的函数修复，不宣布根因已闭环。

RSS峰34,588,610,560B/watch36,507,222,016B，cgroup busy无硬聚合限额，selector恢复；源数据与所有原日志保留，没有性能资格或新source采集。


### 2026-11-19T20:52:18.232639+00:00 — 恢复原Decode分块与merge，主机回归先失败再通过

runtime原先prepare(common,None)同时用于prompt和Decode，遗漏原Decode split-KV/merge。修复仅令Decode按安装版本FlashInfer的PrefillBinarySearchKVChunkSize生成chunk：page_size1、至少128 token、两CTA/SM跨KV heads的预算，按实际Query tile和全部physical行（含原sink补齐行）的KV长度求最小合法chunk。170SM/4KVheads的预算85；B1长度132得到128+4，16个2048长度请求得到410，两个20000长度请求加14个sink行得到572。Prompt保持原direct EXTEND；没有新GPU数学、缓存policy或benchmark设置。原AttentionMerge entry和同一个Step/metadata/scratch已有，无新owner或Image程序。

真实原Image及共同Runtime的跨128回归在旧实现实测失败：decode有982个kernel而原recipe期望998，缺16次merge；修复后同测试15.67s通过，prefill1462仍不变。分块及原tables的5个CPU测试通过，129-token计划确实partition=true、两个partial、kv_tile0/1、merge_indptr[0,2]，不是只测helper返回值。部分batch2/15的共同Runtime测试30.66s通过，实际Decode均1046个kernel；补齐行保持sink与原版本提交契约。裸机kernel/build-std检查3.23s通过。CPU测试的MMU/数据/fence是模拟，尚不证明硬件输出已精确；原失败和修正日志分别保留。

下一次同case125input/128output、位置131/input279比较146项。公共selected build dryrun通过；当前共享carrier已被另一lane选成不含27B的Image集合，所以公共request dryrun如实拒绝，stderr摘录和原空文件保留。已用先前实际27B身份做明确标注的CPU schema fixture，不能把它称新carrier准入；锁内selected27B重建之后另做actualcarrier exactdryrun才boot。原source146项839,776元素保留无需重采。完整输出目前仍旧121/128不同，硬件确认后再更新。


### 2026-11-19T20:56:29.556641+00:00 — 原Decode split/merge硬件闭环，完整128输出相差0

`qwen35-native-stages-r10`实际8c45a9c6，marker0、build/同ELF两个观察marker与DWARF/actualcarrier dryrun/boot均0；原125input IDs与128output预算不变。实际step7 Work131/count1/input279，全部146项839,776个BF16元素逐字节和逐元素相差0、无缺源；旧首差attention输出1,557/6,144现为0/6,144，后续投影、MLP与64层输出/residual也都精确。selector恢复。

原完整128输出ID及text均相同，token差异0/128，shared128；此前同case121/128不同、first7的原数据保持。该步原生argmax恢复1865，logits1865=11.0625、830=10.75、gap0.3125、无NaN，没有改argmax/参考/输入/预算。实际命令16次partition1 attention、grid[2,1,4]/blocks2，以及16次原merge grid[170,1,1]；与旧强制direct/no-merge的首差相互印证。此case的输出错误由遗漏原Decode分块/merge闭环确认，不推论其他形状或全部11,520 IDs已精确。

树RSS峰34,593,435,648B/watch36,507,222,016B，cgroup busy无硬聚合限额；原日志/source/reference/model盘保留，无手动停进程或性能资格。下一步一次B16及长prompt函数覆盖，再回完整agent/copies/load及activation分段观察。


### 2026-11-19T21:04:51.742075+00:00 — 普通构建的批量与长prompt均完成，数值差异仍单列

`qwen35-native-shapes-r1`正常marker0，实际cc4d5c50；一次普通--debug-info构建，无stageCopy或sampled debugger，两个独立函数boot各一次。cohort16-r2全部16/16 HTTP200/完整SSE，每个128输出、总2,048。原16个不同短请求实际125..145 input IDs；观察到prefill请求16/logical962、957、66，Decode请求16/logical16/1046kernels，后期请求10/logical10，证明真实派发过16行，不以客户端数量代替物理batch。原serial只记部分轮，不能把这些记录数当全轮统计。

cohort比较1,480/2,048 IDs不同（72.265625%），一个case完整128精确；旧cohort16-r1的1,676/2,048保留。case4在独立B1已0/128，而本组120/128、first7 expected1865/actual86278；case25-128在本组first0 expected16/actual15、118/128不同。原reference的第一case来自source B1、另15个来自source B16，此边界不隐藏；这是未解决的批量路径函数问题，不称B16精确。

long-r1实际2,055个input IDs（原nominal2048/128，未裁剪）、128输出完成；112/128不同（87.5%），first15 expected3184/actual1121。实际首个hidden prefill为2,048行；完整输出不等于原版相同。还需原长形状的首个不同操作定位，不能以已精确的125-token case代替它。

cohort树RSS峰34,457,235,456B，long34,457,202,688B；各自watch36,507,222,016B、cgroup busy无硬聚合保证，正常终止无手动kill，全部原数据保留。仅函数完成/数值边界，无TTFT/TPOT/吞吐资格。单B1先前146项与128输出精确仍成立，未扩展成所有11,520原标准IDs精确。

批量/长形状的继续定位仍OPEN；按操作者“item spans several turns则接下一项”的续接指令，同时推进原copies/load之后的完整agent场景函数确认，采用未改的既有场景运行一次。数值比较不作为阻止独立功能工作的gate，HiCache/Strata/性能仍等待函数工作。


### 2026-11-19T21:10:43.597913+00:00 — 三副本注册与原agent十六回合硬件完成

`bench-agent-trace-qwen-0_6b-codex-r4`实际28eac36c，driver0、done/perf-done pass_True。未改原配置：Qwen3-0.6B、3residentcopies、16个原SWE-smith agent回合、每回合原2084..2560 input tokens/64输出、到达间隔1.5s、scale1。copies.json真实operation3 Ready，copy映射1→Instance2、2→3、3→4，profile-start四个Instance（含原root1）均Ready/live0。

实际HTTP/SSE请求16/16完成、无failed_or_short，各64输出、合计1,024；不是此前CPU fixture输出。全部请求的token IDs可用，但独立参考16/16 unavailable，不能称数值相同或不同。实际model_map把空default身份路由到Qwen3-0.6B，resident copy控制不新增流量，本次不证明copy2/3/4分别执行过请求。原源枚举/私有binding已先前r2证实，现完整原场景函数链路已完成；无heldImage的load另仍待硬件覆盖，不能由同一heldImage创建副本推论。

原guest保留16次prefix SAVE、0次RESTORE，无storage_refusal/placement_failed/prefix_service_failed；结尾ring记录dropped78，不能把剩余日志说成完整事件清单。原profile仅control_plane stats，per-instance counters为空，因此不发布缓存命中率或额外精确counter。该场景无可写cachevolume，RAM保存不能替代agent内NVMe。树RSS峰34,507,583,488B/watch36,507,222,016B，cgroup busy无硬聚合限额；无wait-timeout/手动kill，所有raw保留。

下一项2b只补activation各stage wall时间并做一次0.6B park/wake函数确认，解释原26ms DMA之外的时间；不跑性能campaign。B16 1,480/2,048及长输入112/128差异仍保留待定位，单B1 0/128结论不扩大。


### 2026-11-19T21:14:00.485346+00:00 — 原保留Image再激活按stage记录wall时间

为2b增加同一个retained activation owner的时间边界：prepare、upload（包含Body串流read）、code、state(Resources)、acceptance、bind，以及prepare→Ready total。读原role时钟，记录Instance/ticket、start/end/elapsed/step_elapsed；不改变阶段、poll、提交、fence、Ready或退休契约，没有新执行Step。Code/State/Acceptance各自构造之前即切换阶段，故同步构造花费也被记录。旧activate_begin/activated事件保留；新增total边界从prepare开始，不能把它与旧边界默认为完全相同。

阶段只允许向前推进，反复poll先前已完成的阶段不会重置后来pending阶段的起点；失败不合成Ready/total。Graph保留原无Upload路径，不创造一段不存在的Upload。这些是顺序owner wall区间，含调度间隔、重poll和观察日志开销，不能当纯CPU或纯设备耗时；串流Body与Upload重叠的部分归入Upload，不重复相加。首次cold boot及新copy的15阶段尚未以此字段记录，本次目标是retained RAM的park→wake。

两个CPU测试通过，覆盖重复poll保持Code原50单位等待、区间和等于总区间、Ready只结算一次、下一ticket重置、Graph跳过Upload及失败不报Ready。最初不带kernel feature只选择到0项，日志明确保留；正确kernel feature实测2项。最后全部471个kernel host测试0.77s通过，裸机kernel/build-std检查1.99s通过；CPU时间夹具不是硬件时间或DMA完成证据。下一次只一组原0.6B请求→park→wake→原请求，按真实日志解释旧26ms DMA之外的区间，无性能优化或benchmark重设。


### 2026-11-19T21:18:43.471770+00:00 — 0.6B保留RAM再激活阶段硬件计时闭环

`qwen06-activation-stages-r1`实际a0086d37（包含0737f612，额外提交是todo记录），正常marker0/done.pass_True；同Instance1原128input/128output请求在park前与wake后均HTTP200完整且IDs/text各0/128差异。真实park→parked→activate→Ready完成，state_tokens8192，原5个RAM objects/1,384,120,320B保留；没有增长cohort或性能优化。

新owner wall阶段(ticket185)：prepare1.680626ms，upload34.818261ms，code351.122234ms，state208.290045ms，acceptance5.480384ms，bind1.471604ms，总602.863154ms，六项和精确覆盖、uncovered0。旧activate_begin→activated边界605.153236ms，host POST activate开始→最后Ready查询完成627.276912ms，park_begin→parked5.771978ms；各自起止点及串行输出/轮询开销不同，不混为一个数。

原1,213,401,088B权重DMA：cold79.905204ms（同时有4个disk outstanding），RAM wake26.236842ms（disk outstanding0）。Upload wall包含原Body streaming、poll间隔和日志；Code351ms、State208ms主要解释了此前26ms DMA之外未细分的约552ms。它们仍是owner wall，不是纯CPU或纯GPU，不能拿总602.86ms当上传耗时，也不拿C的36.7ms作同边界性能比较。新字段解释已有功能路径，并未缩短它。

树RSS峰34,458,726,400B/watch36,507,222,016B、cgroup busy无硬聚合限额；两次请求/所有原DMA与阶段日志保留，无手动kill或重试。2b的retained-RAM阶段数据现已有硬件证据，cold/new-copy15阶段组织与统一ActivationStep仍另OPEN。下一步agent内物理磁盘层函数证据，原canonical agent本身无volume不能由RAM SAVE替代。


### 2026-11-19T21:25:39.890272+00:00 — agent磁盘函数探针保持原trace并单列额外请求

增加scene可选prefix_function，仅job派生诊断配置使用；原committed agent配置、16行语料、到达间隔、3residentcopies与64输出均不改。原scene适配器没有将可写卷传入Guest，新增实际scene launch测试在旧实现失败(None vs per-job cache路径)，修复为可选每job生成缓存数据卷并复用统一Guest的writable_disks；普通配置不附卷。不是额外model/boot Image、base、build或第二VM。统一Guest原cache=none/io_uring和退出后cache-output.raw保留逻辑不变。

原16回合完成后，函数探针在同Instance显式prefix-spill，等待原RAM→Disk写入与flush committed，park/wake后仅重放原首行一次（完整原行，包括到达、文本、references与64预算，不缩改）。要求随后原Disk→RAM Move的Instance/Object/generation/bytes对应以及实际model prefix restore，不能由RAM hit或仅accepted请求宣称磁盘读回。原16回合requests.json与额外prefix-probe结果独立；profile含额外函数工作，派生运行不发布性能资格。失败也保存prefix-function.json及已观察到的写/读/控制结果。

22个相关CPU测试0.329s通过：actual scene确实在原16行replay一次后调用probe，原模型盘/可写盘分开，原首行字节语义保留，明确control refusal或无write-flush不执行park/probe，已完成请求但错误generation不声称readback。CPU假的Move日志/控制回复不等于物理磁盘或模型数学证据；下一次才以原agent trace做一次实际附卷函数确认，另保留1个原首回合probe。没有改OS tier/队列/GPU owner、baseline或canonical benchmark配置。


### 2026-11-19T21:30:46.465195+00:00 — agent磁盘函数尚未提交，构建遇到另一lane的接口中间态

`agent-disk-function-r1`driver1，selected0.6B构建在21:28:37–21:28:39失败，未进入actualcarrier预检、未创建GPU job/guest/缓存卷或发送任何请求。原错误E0061：Flash runtime.rs:1475对compile_template传9个参数，而正在修改的program.rs已要求第10个`Option<Rows>`。这属于共享树接口中间态，不是磁盘/agent请求失败。models/src/flash/program.rs和os/gpu/program/sequence.rs为OMP lane的未提交工作，已在COORDINATION写明完整错误位置与原build.log，未用任意None补它的prompt行逻辑。

原build日志/stages/done全部保留，无wait-timeout/重复guesterror或live frontend/perf/qemu需要手动停止。独立推进27B只读观察器的批量vocabulary/实际尾行元数据修正；共享调用方完成后再作一次agent磁盘函数提交，不问审批、不等待决定、不跑性能。此次没有新的trace完成或磁盘读回数字。


### 2026-11-19T21:35:46.785091+00:00 — 批量观察器按真实head词表和Work行解释

原native flat cast在B16覆盖16×vocabulary元素，旧观察器把它当成单行词表，可能将另一Request的logit选为row0的argmax。现从原embedding与head quantization元数据分离实际vocabulary、head rows和cast元素数，只读取readback对应的row0。原B1硬件command bank重放仍是248320词表/1行/248320元素，未改变先前B1结论。

原stage Copy是最后logical行，不能把cohort第一个Work当它的来源。现记录整个实际Work slice，分别标注stage尾行及logits首行；packed prefill按各Work count定位尾行，count1的Prefill仍保留模式，partial Decode尾部若是padded sink则明确没有live Request，不伪造source对应。没有增加GPU Copy、改kernel数学、请求顺序或原Copy布局。后续B16/长输入定位仍需真实同形状source与匹配的Request位置，本次不宣称数值修复。

16个观察器CPU测试0.019s通过，覆盖跨行较大logit导致旧flattened argmax选错、head形状不符、typed Work、prefill尾行、完整16行Decode、partial sink与无head Hidden。原日志及B1 metadata重放在jobs/qwen35-batch-observer-host-r1保留；未新跑27B GPU，B16的1480/2048和长输入112/128差异仍OPEN。共享Flash调用方现已提交实际Rows参数，agent磁盘函数可在同一build/submit锁内重试一次。


### 2026-11-19T21:43:02.600861+00:00 — agent磁盘探针跟随真实serving URL的Instance

`agent-trace-qwen-0_6b-disk-function-r2`的selected build和actualcarrier预检均0；原16回合全部HTTP/SSE完成，各64输出共1024，参考unavailable16/16。三副本2/3/4均注册Ready。guest实际接纳vdb可写缓存536870912B，launcher路径位于已验证的local NVMe，cache=none/io_uring；退出保留同大小cache-output-0.raw。随后探针对Instance1的prefix-spill返回acceptedfalse/error3(State)，故无park/probe、无Move写入/读回，也不能声称磁盘函数通过。guest有16次SAVE，无placement/storage失败；树RSS峰34508955648B/watch36507222016B，cgroup busy无硬聚合限额。raw及失败prefix-function回执全部保留，未手动kill。

根因是探针的控制目标与实际serving URL不一致。原requests-config对空model_id使用/generate；server::stage::admit_ready在ordinal0调用first_instance，后者取registry::next(0)。profile-start的注册顺序是native-copy-4、3、2、根1，因此原请求实际选择4，而非HTTP body的model名所指控制行1。16次SAVE不含Instance字段，归属由原路由及注册表代码解析，非凭SAVE文本直接测得。此前r4及续接记录中“default model_map路由root”的推断不成立，现明确更正：body模型名不能代替URL选择的Instance；仍不证明2/3分别服务过请求。

修正仅在可选函数探针：从原client model_map及原case读取原URL，/generate使用owner发布的第一行，/generate/N使用对应Instance；分别记录原target、实际control_target、URL和Instance。spill/park/wake沿真实serving对象进行，原16回合、额外原首行及所有请求路由保持不变，没有改server/registry/OS tier或benchmark。32个相关CPU测试0.429s通过，包括真实scene把原routes传到probe、根1在列表后时控制副本、显式ordinal仍选根、同Object/gen写读匹配及拒绝保留回执。CPU fixtures不冒充硬件磁盘证明；下一次一次r3重试同函数流程，性能仍停。


### 2026-11-19T22:00:53.214095+00:00 — agent内磁盘write/flush已提交，修正park后等待的API状态名

在r3的22:00:25 UTC现场读取中，原16回合已完整完成（1024输出），真实prefix Move为Instance4/Object330/generation1/248197120B，RAM→Disk已committed。begin→commit63809561ns包含写入、flush及owner polling，排除前面的MMU退休与后续恢复；这不是原始NVMe带宽或serving性能。之后guest依次打印park_begin和parked，无activate、读回或额外probe。

原因是函数探针使用了日志词parked作为控制API状态值。server::serve::state_name对code5返回retained，而model_state按实际字符串匹配，因此park已完成但探针一直等待不可能的parked。此前CPU假的wait接受任意状态词，漏掉这个契约错误。现探针等待retained；新的契约fixture只接受owner实际ready/retained值，旧实现实测3项失败，修正后32个scene/copy/lifecycle/placement相关测试0.436s通过，原before/after日志位于jobs/agent-disk-function-host-r3。未改OS park/activate或原16回合设置。

r3现场作业已运行约8分多钟，lane的15分钟超时包含之前等待共享build锁；guest没有重复错误且原16已完成，未手动杀其frontend/perf/qemu，也不把缺少probe回执称模型失败。让原600s控制等待自然给出终态并保留所有raw；下一次r4沿同一锁顺序重试修正后的流程。现场write/flush不等于完成Disk→RAM和模型RESTORE，最终磁盘功能仍待确认。21:49协调新增的模块复用与逐阶段wake测试排在磁盘函数之后，不启动baseline或性能campaign。


### 2026-11-19T22:15:09.606877+00:00 — agent原16回合与物理磁盘prefix恢复完整闭环

`agent-trace-qwen-0_6b-disk-function-r4`实际fc1f6fe1，selected build、实际carrier预检及job均0，done/perf-done pass_True。原committed配置的3copies、16SWEsmith回合、每条64输出、原输入文本/到达间隔/scale保持不变；16/16 HTTP/SSE完成、1024输出，独立reference unavailable16/16。额外原首行agent-2k-00单独记录1/1完成64输出，不能叫原benchmark多了第17回合。原请求URL/generate选registry首项copy4，探针也控制同一Instance4。

真实原Move：Instance4/Object330/generation1/248197120B，RAM→Disk写入及flush committed，随后park→retained→activate→Ready，同Object/gen/bytes Disk→RAM committed，模型原prefix restore consumed2164、payload248184832B，原请求完整完成。write begin→commit77339198ns，read begin→commit27662020ns；是Move数据/flush/ownerpoll区间，排除前置MMU与后置模型restore，不当原始NVMe吞吐或serving性能。原首行两次ModelOS输出64/64 IDs及text相同（0/64差异），这是跨磁盘恢复的同模型重复，不替代独立参考。

launcher实际vdb可写卷536870912B位于/local-nvme/timing/writable/...，原cache=none/io_uring，宿主预检dm0→nvme0n1p3→nvme0n1为NVMe；退出导出的cache-output-0.raw同536870912B保留。内存树RSS峰34508709888B/watch36507222016B，cgroup busy无硬聚合限额。原trace/单probe/Move/控制/缓存原始数据全部保留，无手动kill。此前r3自然结束为retained状态等待错误，原writeflush保留但无readback，不混入r4成功证据。

agent内disk函数现在有实际硬件闭环；不由此推论多Store同时命中、所有三副本服务、无heldImage load或27B B16/long数值已解决。按21:49协调顺序，下一项先复用park留下的已relocated模块（或保留resident），补生命周期测试，再同原0.6B128/128做一次逐stage park/wake；不修改论文、design、场景或发起baseline性能campaign。


### 2026-11-19T22:25:13.383119+00:00 — native park保留原模块，wake只重建新tensor视图与私有状态

按21:49协调选择保留resident模块：同一Code继续持有原模块VRAM Object、Mapping/VA、relocated source、Uploaded及其真实原upload Step。park照常退休Acceptance/Resources/权重Upload，模型先retire并隐藏旧tensor视图；wake在本次权重DMA完整fence之后，使用同一个Factory及私有metadata frame绑定新的tensor Mapping，再把本次Upload的实际drained channel交给新Resources。既不继续用已释放权重映射，也不重做ELF relocation/模块DMA，没有伪造空Step来代替原Uploaded proof。Resources的下一serial取原module Step与本次tensor Step较大者再加1，避免原module Step较旧导致重用已提交serial。

保留resident模块有park VRAM/RAM成本，不能称零idle成本；新的resident_code_objects/bytes日志统计原ObjectMemory实际模块对象/VRAM bytes（共享slot只计一次），不包括staging/control RAM，原free bytes也保留。unload仍完整退休；真实RAM压力回收park Body时先完整退休Code，保证payload/source借用先结束，后续cold rebuild仍可用。Graph park路径保持原行为。没有第二loader/owner/cache或GPU数学改动。

新增实际Code::park_native生命周期CPU测试，使用原ObjectMemory的Program分配和仿真上传fence：unfinished拒绝、park原对象/VRAM charge与原Step保留、重复park、park无model视图/channel交接、隔离拒绝；旧module fence7加本次tensor fence77后新Resources必须从78开始。仅metadata/lifetime夹具，不声明执行模块初始化、MMU或真实channel/DMA完成，成功wake仍要下一次物理确认。选中1项通过；全部472个kernel host测试串行1.24s通过，freestanding kernel/build-std检查1.80s通过。默认并行全测有一次SIGSEGV，未定位归因；同binary在GDB串行472项1.26s及普通串行均通过，不能说默认并行故障已修。所有原失败/后续日志在jobs/module-reuse-host-r1留存（初次测试导入名和peer中间log调用编译错误、stable未开bootstrap的检查拒绝也保留）。

下一次只用既有0.6B原128input/128output→park/wake→相同原128/128，原reference/预算/配置不变，记录code_reused、实际保留对象成本及每阶段wall；旧602.863154ms总/351.122234ms Code的边界并列。不能在运行前宣称新wake数值或已到C的36.7ms，也不启动baseline/性能campaign。


### 2026-11-19T22:45:28.013335+00:00 — native模块复用的实际wake与输出闭环

`qwen06-modules-wake-r1`实际49a5b16c（另含peer Acceptance诊断日志WIP，原source-working-state及build source_diff保留），build/实际carrier预检/guest均0，22:36:29–22:36:42正常结束，无超时或手动kill。同Instance1原128input/128output在park前及wake后均HTTP200完整、128/128 IDs及text各0差异。真实park/retained/activate/Ready均完成；原Code模块完成记录一次，wake另打印code_reused一次，未重建模块。

同一owner stage边界：prepare2.103492ms、upload34.561040ms、code4.507987ms、state205.372761ms、acceptance7.523533ms、bind1.524080ms，总255.592893ms，六项和精确覆盖/uncovered0。旧同case602.863154ms总、code351.122234ms、state208.290045ms保留；此次主要省下Code重新relocation/上传，State仍重新初始化，不能称整个activation已到36.7ms。各值是owner wall，含poll/logging，Acceptance还包含当时peer额外日志，非纯CPU/GPU或性能矩阵。

旧activate_begin→activated日志边界此次257.896016ms，park_begin→parked4.787553ms；host POST activate开始→最后Ready查询完成277.638508ms（含50ms查询间隔），不能当相同边界。权重1213401088B cold DMA79.133784ms/diskoutstanding4，wake25.982111ms/outstanding0；Upload wall与DMA也不混合。

实际park_begin/parked/activate_begin/code_reused/activated均保留原30个模块Object、146800640B（140MiB）VRAM；实际free bytes由同ObjectMemory给出。这个数不含Code retained source/control/metadata RAM，也不含原Body5对象1384120320B，不能称零idle成本或所有park物理成本。park后vram_free为33608892416B（原log字段为准）；压力回收分支与unload完整退休的CPU/代码路径保持，但本次无压力，不称压力分支硬件已资格。树RSS峰34458566656B/watch36507222016B，cgroup busy无硬聚合限额。

21:49的模块复用、一次逐stage wake及输出证据已完成，原数据全部保留；row3可引用此边界。下一步回到27B B16/长prompt首差操作，仍不以单B1精确或0.6B wake功能扩展成所有模型数值精确。


### 2026-11-19T22:56:56.248590+00:00 — B16原版源逐操作观察保留真实batch行和token位置

27B现有B16的1480/2048、长输入112/128差异仍OPEN。返回首差操作定位时，旧原版观察器只在ids.numel()==1的decode图保留快照，并把保存尾行解释成随后token位置；不能用它伪称已有原版B16逐层证据。现增加可选decode_rows（默认1保持旧B1），只对选定实际row数的原图追加同一clone快照。报告actual rows和全部输入/三轴位置；16请求在同position131的尾行是Request行15，token_start仍131，另记row_kind=batch/row_start15，不能误写成146。row_view对批量快照要求明确batch_row及匹配position，缺失或选到未保存行只报不可用，非模型数值gate。

CPU新B16 fixture在旧实现实测unexpected decode_rows失败；修复后28个stage捕获/原position选择/native观察器测试0.021s通过。覆盖真实16行维度、混合MRoPE位置不冒充单一位置、最后Request行15的数据、未提供row或未保存row拒绝、原B1/eager行为、graph storage寿命。仅CPU模拟graph hooks，torch.cuda未初始化，不称实际B16数学/graph已取得。

下一次用已committed的SGLang16-state capacity launcher（disable-radix-cache/max-mamba-cache-size16，其余0.85/FP32SSM/8192/原kernels不变），同原case4文本/nominal128 IDs/128输出预算重复16次，得到同token/位置的B16源，再与native实际尾行比较。现成capacity配置之前已验证真实16running，本次仍读实际startup/row数，不能仅凭client16宣称物理B16。此为job-only函数定位语料，不修改canonical benchmark或重做吞吐数字。现旧完整source corpus第7547行有未闭合字符串，预检如实发现并保留，不编辑/删除它；诊断选择其原第1行case4，与已提交short语料的文本/IDs完全一致，再生成独立16行重复诊断数据，所用行全部有效。

freeze_perf/verify的CPU路径预检与driver语法将完成后一次source捕获：原closed adapter单对reference/production用于源自身spread，额外Tensor.clone明确改变图的诊断节点、原计算与源server设置保留，不发布性能资格。需实际16row、全部位置125..131、reference/production各capture及原输出完成，才有B16源证据；B1旧源不能代替。


### 2026-11-19T23:38:59.631515+00:00 — 普通 native park 保存 State，wake 从同一 RAM Object 恢复（待硬件）

按22:48协调，旧wake的State205.372761ms仍重新构造模板并清零GPU状态。现改原Image Resources：Engine排空并detach、Model视图退休后，以原CE/GpuDevice和实际whole Step把shader-local、完整KV及native设备metadata复制至同一Resources持有的RAM Object。只有Save Step完成才退休这三块VRAM；模板/注册信息、coherent host arenas、VA windows仍保留。wake在原权重DMA完成、复用Code重新绑定当前tensor mappings后，只重新分配这三块VRAM并由原CE恢复字节，真正Restore Step完成后才重建Model的CPU视图、交给Acceptance与Ready。实际serial沿原Code/Upload单调推进，不将map/accepted当完成，不增加tier、allocator或runtime。无live Request是park原契约，恢复后的逻辑broker为空；prefix Snapshot的Versions仍独立持有。增长沿原reserved-new-state路径，graph不变。

保存的RAM Object及其Mapping在Ready和Retained期间都保留，下次idle detach后才覆盖。额外RAM的实际allocation字节由retained_state_ram_bytes记录；state_copy逐save/restore记录实际复制字节、完成Step和首次post尝试到fence的wall（含owner调度/背压，不称纯DMA）。原140MiB模块VRAM也仍驻留，不称zero-idle。unload/真实压力回收先完整退休Resources与backup，再Code/Body；分配后即记录KV原owner，后续分配拒绝也不会丢失物理所有权。

两项CPU fixture以原DmaCopy布局、原batch builder及实际Step搭配模拟设备，三个非零且不同区域save→释放/重建模拟VRAM→restore逐字节一致；accepted但completion未返回时Step仍Running；边界包括2MiB分块、可选metadata、溢出及copy容量拒绝。这里只证明布局/复制/Step边界，不冒充实际MMU、Resources集成或GPU功能。474个kernel-feature串行单元测试1.26s通过，x86_64-unknown-none bootstrap检查1.49s通过；初始生命周期/fixture编译失败及修复日志完整保留在jobs/retained-state-host-r1。正常并行测试此前一次SIGSEGV仍未归因，不以串行通过称已修复。

下一次只跑原0.6B native-placement一条128输入/128输出→同Instance park/wake→同原请求，记录前后原reference、Save/Restore实际fence/字节、resident成本和逐stage边界。尚无本改动硬件数字，不预测目标、不称36.7ms已达到。当前B16原版源任务第一次检查仍健康，启动/锁排队超过15分钟不是重复guest失败；新测试取同一build.submit.lock顺序执行，不覆盖正在使用的唯一Image，不杀它。27B B16/长prompt首差、无heldImage load硬件和ActivationStep统一仍OPEN，baseline性能继续后置。


### 2026-11-19T23:47:17.811325+00:00 — 保留状态硬件恢复：原0.6B前后精确，wake owner 76.101023ms

jobs/qwen06-state-wake-r1（代码7775d479，原source-working-state仅peer results/index.jsonl，build/actualdryrun/guest均0）同Instance1先完成原128输入/128输出，再park→Retained5→activate→Ready1，之后同请求128输出；前后HTTP200，各自对原reference的IDs/text均0/128差异。真实state_copy Save Step138和Restore Step153各复制1009033216B并完成；实际save wall43.633763ms，restore21.283176ms，从首次post尝试至实际Step完成，含owner poll/背压。只有恢复完成后state_restored/Acceptance/Ready，不能以Mapping或accepted代替。此次随后确有独立prefix RAM restore consumed127，因此输出精确不冒充对每个GPU状态字节的硬件逐字节比对。

顺序owner wall阶段（ms）：Prepare2.321881、Upload34.521034、Code4.711557、State28.772434、Acceptance4.306265、Bind1.467852，总76.101023，sumgap0。与同case上一轮255.592893/State205.372761相比消除了State的模板重建/清零；旧602.863154/Code351.122234仍保留。这里是Prepare→Ready边界，不称纯CPU/device时间、不以C36.7ms当同边界目标。旧log activate_begin→activated78.375063ms；park_begin→parked51.618768ms（上次4.787553，现增加保存），host POSTactivate→最后Ready查询110.296814ms，含50ms查询间隔，不能混成同一边界。权重1213401088B cold DMA79.652722ms、wake26.044113ms；Upload wall仍含别的owner调度。

实际backup RAM Object allocation1010827264B=964MiB，在parked/activate/state_restored/activated持续占用；复制payload1009033216B不是padding后的allocation。原30模块Object/146800640B=140MiB VRAM也继续保留，另有Body5对象1384120320B与Code/host元数据，不称zero-idle。park前vram_free30704893952B，parked33608892416B，activated30704885760B，数字来自同ObjectMemory；RAM free park前29470637928、park后28461205440B，也含其余模板/控制退休差异，不仅backup。峰值treeRSS34459283456B/watch36507222016，cgroup busy、无硬aggregate保证。原raw全部保留，不重跑健康wake。

另一个已完成任务jobs/qwen35-original-b16-stages-r1（23:07:30→23:16:46，marker0/实际16running/mamba16/CUDAgraphTrue）获得14个源capture，reference/production各位置125..131，三轴位置与16个实际输入ID，actual125input、原128output预算。目标146个BF16尾行15视图×7位置=1022项/5878432元素，源自身difference0、unavailable0；原261views/capture中未比较部分不称全部精确。输出pair16streams共2048expected/2048actual，IDs/text差异均0。旧B1源与这份B16源1936/2048 ID不同，源跨shape差异必须单列，不能将旧B1真值直接用于B16第一错误判断。峰值treeRSS35963252736B/watch36507222016，无硬aggregate；源完整报告与raw保留。27B native同shape比较仍OPEN。

23:44协调在COORDINATION.md插入Flash prefill binding功能：先定位其map_index3/mmu_code1，修复测试后告知omp只跑一次原scene；不因B16源就绪抢先忽略这项阻塞。


### 2026-11-19T23:49:52.693449+00:00 — Flash prefill拒绝发生在第四块映射，修复大descriptor对齐（待omp硬件）

按23:44协调检查bench-flash-prefill-1client-1795131321815399718：Flash确有7/7 VRAM groups、23/23 cache chunks、34 program banks，随后bind_error code4/map_index3/mmu_code1。这里boot把Acceptance.poll与bind_image合并记录成bind_error，mapped==3意味着第四块descriptor目标尚未映射，未进入binding.load/注册表Ready；memory::Error1是Capacity，是此map分支记录的错误，不是旧prepare值。Resources增加的可选backup槽不改变其公开MAPS9或Acceptance四个角色，不能归因于9/10索引串位。

prefill descriptor逻辑515177472B，页对齐515178496B；原Acceptance给RAM源与VRAM目标及两段VA都只4096对齐。若任一基址不是2MiB对齐，原PageTables给整块映射用4KiB叶，每个对象需约246个small-leaf页表Object，RAM源和VRAM目标合计约492（不含上层目录），即使数据VRAM仍足也会耗尽原对象/页表记录。host新回归用原ObjectMemory/PageTables、故意4KiB偏移的物理/VA起点、该原descriptor大小和原Completion流程，旧page策略实测Capacity失败，保留old-page-policy-test.log。

现在只对至少一个现有大页granule的descriptor，RAM源/VRAM目标及两段VA统一用PageTables::backing_geometry().granule；物理字节仍原page-rounded值，body沿原大页路径、尾部沿原小页路径，不额外padding、不增对象预算、不改原Image/QMD/launch/push/Storage尺寸。小native descriptor和push仍4096。新fixture在32个页表/64个对象测试记录内成功，两个Mapping仍各等实际模拟MMU票据才取得，table不uncertain；旧Ready/unload ownership fixture也通过。CPU模拟不等于prefill硬件Ready；真实旧job只证明Capacity分支，未采到其瞬时对象数，不冒称硬件精确耗尽记录个数。原job/log/raw未删。

将本修复commit/push后在COORDINATION.md通知omp（scene归它）只跑一次原Flash-with-0.6B prefill场景，以实际bound/Ready/原请求和cache chunks>0为硬件功能证据。不改benchmark设置，不额外开一轮Flash测量；本lane继续已有B16源的同shape native首操作比较。

最终475个kernel-feature串行单元测试1.25s通过，none目标bootstrap检查0.57s通过；日志jobs/flash-descriptor-mapping-host-r1/kernel-tests-serial.log及none-check.log。未用扩大预算或跳过MMU完成票据换取通过。


### 2026-11-19T23:59:34.138897+00:00 — 同原case B16完成，但cohort observer被runner跳过

qwen35-native-b16-stages-r1（实际4ca8f338，23:56:42→23:57:22，build/actualdryrun/job均0）16/16请求完成2048输出。对独立同shape SGLang B16源差异1852/2048；前7个ID共同前缀，部分请求首差7、两条14、一条27，16条native输出彼此全部不同，而原版同输入16条源输出彼此相同。没有把差异当pass gate。物理Program有16请求峰值，后续须读实际Work/位置/输入才能定位，不以客户端16替代所有算子形状。

stage-comparison-summary报告FileNotFoundError，实际没有logits-observation目录。原因已在eval/boot.py找到：虽然CLI/实际carrier支持observe_logits_step7且debug marker/DWARF通过，run仅在request_count==1时装原Observation；cohort走skipped分支，理由是client与Program行没有一一关系。现观察器23934476已读取全actualWork slice、stage_selection/row15与row0logits，所以这层旧跳过让本次诊断没有安装。尚未取得B16第一错操作，不能从最终输出差异猜具体算子；原数据完整保留。treeRSS34459086848/watch36507222016B，cgroup busy、无hardaggregate。

接下来用同一原Observation包裹cohort请求，保留真实Work行、缺失/padding语义；cohort的客户端参考历史只按client记，绝不填成被观察Program行的参考历史。CPU验证实际装观察器、只调用原request runner一次、B1原行为与cohort不假定row对应，再一次同原125input/128output×16捕获。无新runtime、模型计算或benchmark设置改动。Flash4ca8f338修复已在COORD23:50通知omp一次原prefillboot；硬件结论仍待其回执。


### 2026-11-20T00:01:42.497273+00:00 — 原观察器接入cohort，客户端历史不冒充GPU行

删除boot的request_count==1跳过条件；同一Observation context现在包裹原native_request.run一次，仍用现有同VM/GPU lease/GDB/PRAMIN恢复与原deadline。没有新请求路径、row调度、算子或sampler。B1保留原history_matches_reference/output_token_at_step；cohort这两个顶层字段为None，逐client记录case/原prefix对照和该client的ID，明确不是Program row。真正的行/输入/位置只读GDB actual Work和stage_selection，padding/缺视图仍不可比较。reactivated_probe原B1观察逻辑保持。

新3项host fixture在旧实现因run_request不存在报错，修复后原context先arm→只调用原runner一次→先close取receipt，分别覆盖B1历史、cohort两个不同原case/前缀而不生成GPU row、观察器/参考不可用和不完整client不被掩盖。与原RequestCohort/RequestConnection/GPU观察器合计30项0.019s通过，py_compile/diff检查通过。更宽37项尝试有两项环境失败：系统Python没有torch；旧test_same_case_ids读取当前solecarrier假设0.6B，而此刻27B载体没有该catalog。未改这两个无关fixture或报宽检查通过，所有日志jobs/native-cohort-observer-host-r1保留。

下一次同原case4×16/125input/128output、独立同shapeB16源/实际16row对照，增加的只是现在真正安装观察器；仍原146orderedCopy/fence诊断，不重发modelImage，不跑性能矩阵。第一次1852/2048及uniqueNativeStreams16/source1原始事实保留，不能事后将无快照的r1称已定位。


### 2026-11-20T00:12:57.623271+00:00 — 真正B16观察取得146视图，首差为原XMMA变体选择

qwen35-native-b16-stages-r2（actualb690c35a，00:02:57→00:03:32，build/actualdryrun/job0）这次原GDB观察器装上、observed/selector_restored均true；16/16complete2048，对同shape源仍1852/2048diff。Program实际1046kernels/205roots/277copies，head16rows/vocab248320；sampled退休ordinal7所选尾row15是request8/position130/count1/token321，logits另属row0/request9。同position130源row15/token321，146/146视图均比较、无缺失，共839776BF16元素/800940不同；embedding5120与第一层norm5120均0差异。按计算顺序首差QKVZ16384元素中1个BF16，maxabs0.00390625，无nonfinite。随后GDNattn3833/6144与out5016/5120不同，不把后续差异全归给这一元素。

实际native整batch并非source完全同步：CPUids第8行279，其余321；尾行自身匹配，不能冒称16行的全部算子输入一致。metadata observer另报DWARF Some字段缺失，但所有146视图/actualWork/CPUids独立取得，不隐瞒或扩大缺失范围。treeRSS34592935936/watch36507222016，无hardaggregate。

进一步对实际CPU QMD/CB0与源replayed CUDAgraph比对：native的[16,16384,5120] QKVZ用sm89_xmma...tilesize128x128x64_stage3，grid[1,128,2]/shared49152；源同shape用tilesize32x64x64_stage5，grid[1,256,3]/shared30720。native[16,14336,5120]也用128变体，源用32变体；[16,5120,6144]双方均32变体。两种都来自原库，不能将1个舍入差冒称手写内核错误；但native Image保留的是旧独立linear捕获的shape模板，而当前被比较原版实际选另一原模板，最早算术计划不同已明确。源实际32变体容器与soleImage既有program2原容器逐字节相同（各1279360B），不需要新CUBIN、重复源或第二Image。CPU source-inventory已生成、source graph_errors0，原图reset/workspace和真实参数可用。

下一步从这次实际replayed源graph导出原32变体的精确shape模板，替换soleImage里同shape旧FP8选择（不是追加后仍让runtime first-match取旧项），保留原指令与权重/行/输出预算，测试更新不影响其它shape。此为对齐被比较原版的操作计划，不改benchmark设置/扫描调参，也不称1852个后继差异全已解释。原3份B16结果、旧B1参考和shape跨源差异均保留。


### 2026-11-20T00:18:29.643147+00:00 — 原full-model图FP8精确模板与同shape替换，soleImage尚待原位更新

新增CPU-only fp8_graph生产器从实际replayed生产CUDAgraph选择decode16的三种FP8 shape，join实际quantizer输出/scale与reset destination/workspace owner，按原ELF参数布局和原SASS live fields清除非运行字节；九个原指针patch保持显式原role/offset/extent，得到同既有格式的MOSF8B01 bank。没有生成CUDA内核或host数学；其它shape不外推。raw图没有DAG edges，匹配沿观察node index/dataflow witness，不冒称重建了未记录的依赖边。symbolic zeros view沿现有control-bank约定，runtime仍绑定原实际zeros；不将symbolic地址放入运行模板。

升级器过去只append新增frame，runtime matrix返回首个exact-shape，旧模板不会被后来的原图选择替换。现显式供给的bank在原位置替换同operation/shape并移除其旧重复；FP8 XMMA/nvjet属同query、quantizer独立，其它shape保留。新回归用旧append策略实测FAIL，再覆盖替换首项、跨FP8家族旧重复、其它shape/quantizer保留、重复应用幂等。full-model bank用自身source inventory取原witness，而不是借旧prefill图的shape；相同原CUBIN可逐字节复用，不依赖路径名。源真实module47与soleImage program2旧module39均1279360B且byte-equal。

实际source bank3cases/6084B，[16,16384,5120]、[16,5120,6144]、[16,14336,5120]均原32x64x64_stage5/Grid split3。现有Rust fp8_matrix三项（include-ignored并指向本次actual-source bank）通过0.01s：原matrix+quantizer规范化参数/launch逐字节相同、relocation仅九处变、reset owner/extent和坏frame拒绝。producer/upgrade/image Python subset通过；最初prototype bank保留但未发布，校准为原SASS规范化reference/symbolic zeros约定后的verified bank才用于真实Rust验证，记录各自路径，不覆盖raw。

8GiB producer-AS上限内canonical upgrade --dry-run完成：soleImage bytes20336312320保持，52→52 Programs、0 new modules、21templates、tail_shift0，权重/rotary/代码无需搬移；只读预检目录jobs/qwen35-b16-first-projection-host-r1/image-upgrade-dryrun保留header/schema/plan。尚未实际publish，也未宣称GPU改善。下一次锁内原位publish（唯一Image有效header最后写入）、重建唯一carrier、actualdryrun后一次同原125input/128output×16与相同独立B16源捕获。继续检查第一QKVZ和后续GDN/层输出/全2048outputs；1852/2048、mixed-batch输入以及不同prefill窗口问题仍OPEN，不假定换原变体就解释所有后继差异。


### 2026-11-20T00:25:55.324838+00:00 — 首投影计划对齐后QKVZ/BA精确，下一首差在GDN

qwen35-native-b16-stages-r3（Image生产器ea9d6b3d，00:20:50→00:21:30）锁内canonical dryrun/publish/build/actualdryrun/job均0。Image实际原位published inode4884232→4884232，bytes20336312320、52Programs/21templates/0newmodules/tailshift0，原payload不搬。实际completed Program三种FP8都用原32x64stage5：16x16384x5120 grid1,256,3，16x5120x6144 grid1,80,3，16x14336x5120 grid1,224,3，block128/shared30720，与这次独立源计划一致。

实际相同尾row15/request8/position130/input321，另Native row8 input279仍先前进一位；source row15/input321。observer/selector恢复true，146/146视图839776BF16元素800955不同。embedding/norm/QKVZ16384/BA96各0diff，旧QKVZ1elem差消除。按实际计算顺序现在首差是GDN attention.output（即卷积/递归组合）的3833/6144，maxabs0.4375/mean0.0005367736344510377；GDNnorm3741/6144、GDNout5018/5120仍不同。说明换原版模板只消除首投影计划差，没有解决历史状态/后继GDN问题。

16/16complete2048输出，对同shape源仍1870/2048diff（旧r1/r2为1852），未隐藏变差或把完成当数值正确。输出首差多7，一条14、一条27，逐client参考历史和actualProgram行分开。treeRSS34591920128/watch36507222016，无hardaggregate/cgroupbusy。原始publication/FP8commandplan/stagecomparison/所有请求和旧模板证据完整保留。

下一步只增加首层GDN诊断：源图中分别记录原卷积输出QKV/Z/B/A、实际state_indices与所选slot在GDN前后的conv/SSM状态，再与native的原算子和初始状态比较。当前Source模块hook不记录这些内部状态，不能凭同token/QKVZ精确就认定递归数学错误；不同prefill窗口或更早状态也可能是原因。继续原input/预算/原server设置、只增加有序诊断拷贝，性能仍停。

Flash方面COORD00:14已验证omp的bench-flash-prefill-1client-1795132715328585839完成5/5，原4ca8f338映射阻塞已通过硬件；但输出以0,0开头、与Strata数值核对仍由omp处理，不能称Flash完整函数已精确。


### 2026-11-20T00:33:23.446010+00:00 — 首层GDN内部和状态观察器（待实际源捕获）

新增可选gdn_state（默认false不改变旧hook）在源进程中暂时包裹首层原GDNAttnBackend.forward_decode、原fused convolution/public recurrent wrappers；仍原参数原返回一次调用，不改SG​Lang磁盘源码/内核、flag、模型数学或Request路径。记录原卷积QKV/Z/B/A、递归out，及前后conv/SSM cache的有序graph-owned clone和实际state_indices的独立clone。图重放后按实际尾batch row的index取slot，只下载所选slot；不把batch row15当slot15。完整cache clone的GPU储存一直由原observer/graph持有，原数据不会因in-place update丢失；只读slot前后，不生成假fence。观察全部完成后恢复原Python wrappers，图仍持有snapshot storage。观察错误记入报告，仍调用原decode，不改变completion/pass。

CPU fake-source测试以真实Torch Tensor模拟原wrapper的in-place状态写入，验证keyword layer参数/原wrapper只调用一次、实际indices[1]=3而非row1、laterindices/state原地改写不污染快照、SSM前后字节/conv中间值、其它层不快照、完整后恢复原方法以及state观察失败仍完成原decode。连同旧stage/GPU观察器26项通过，CUDA未初始化；不冒充真实GDN算子数值或CUDAgraph资格。日志jobs/qwen35-gdn-observer-host-r1保留，freeze_perf+verify、driver预检通过后只跑一次原独立B16源pair，原125input/128output×16、相同16-state launcher/原server flags保持。实际GPU clone占用与报告完整性仍需读真实job，不称零诊断成本。


### 2026-11-20T00:41:51.821408+00:00 — GDN源r1在启动时被外部SIGTERM，尚无状态数据

qwen35-original-gdn-stages-r1（actual677609ef）driver00:35:44→00:38:55，returncode-15/marker241；统一worker最终报告Perf HTTP readiness failed。guest已加载原模型、真实mamba16/1slot perRequest、FP32SSM2.39GB、conv0.05GB、FP8KV与4.70GB free，00:37:09进入原FlashInfer autotune，00:38:13记原fusedGDN入口，然后qemu日志明确“terminating on signal15 from pid845530 (omp)”。该PID的进程名/启动时间也查为omp/11-19 23:45:08。没有Traceback、OOM或重复GDN错误；不将外部停止归因于模型/GDN观察器故障。没有停止其它进程，也不删除任何raw。

source observer已installed104modules，gdn_error/error均None，但captures0，源HTTP未Ready、无任何已完成请求，gdn-source-summary StopIteration是没有capture的后果，不是state比较。RSS peak35962085376B/watch36507222016B，cgroupbusy无hardaggregate，未越watch预算。没有新GDN数值/卷积/SSM比较，当前native1870/2048及GDN3833/6144差异仍OPEN。原图CPU26tests/预检通过不扩成GPU资格。

在COORDINATION.md记录精确job、信号来源和共享submit锁交接，按原配置重排一次source r2；仍原输入/预算/flags/参考pair/内存预算，只换未用输出目录，已有原build.submit.lock覆盖job，原数据全部留存。不为此次中断调参、扩大budget或重做健康kernel测试。


### 2026-11-20T00:57:22.293970+00:00 — 原版GDN内部/state源捕获完成，源自身45MB精确

qwen35-original-gdn-stages-r2正常完成（00:42:47→00:52:02，marker/driver0、worker/client pass）。实际同16running/Mamba16/原decode CUDAgraph，reference/production各16×128=2048输出完整，输出IDs/text自身0diff，亦与前次无GDN观察的B16源2048 IDs逐项0diff。仍原125实际输入/128输出预算/0.85/FP32SSM/16state launcher，未调server配置。完整14captures覆盖125..131。

新增9个GDN视图×7位置=63对全部可读，参考与production共45217088 payload bytes自身差异0，无gdn_error/omitted/unavailable。源实际被观察batch row15对应state slot16，不是slot15：conv原cache[17,10240,3]、下载[1,10240,3] BF16 61440B；SSM原[17,48,128,128]、下载[1,48,128,128] FP32 3145728B，前后各一份。另原卷积QKV20480B/Z12288B/B96B/A96B及recurrence输出12288B，均按实际源尾行取值。完整cache有序clone逻辑109767680B/图（约104.7MiB），不含Torch allocator/graph pool及其它stage copies，不能当总GPU成本；只下载实际slot。peak treeRSS35971141632/watch36507222016B，cgroupbusy无hardaggregate。所有原图、CUPTI和前次外部SIGTERM raw保留。

下一步优先沿现有Native退休断点读取layer0保留的conv/SSM状态：记录前一个完成Program的全部live Request slot以及当前Program实际尾行slot，验证request/slot/position相邻后与源before/after比。先不增加Native数学或执行图；只有读取不到必要边界才用原Program有序snapshot。当前投影QKVZ/BA精确、GDN3833/6144/完整输出1870/2048不同结论不变，源自身精确尚不等于Native精确。

已接收00:48协调：GDN后activation/park/wake收拢到os/image，state moves合一、单一ActivationStep；不遗忘这项结构工作，也不把它当GDN数值已解决。


### 2026-11-20T01:05:15.967742+00:00 — Native原退休断点读取GDN保留状态，不增加模型Op（待硬件）

新增显式--observe-gdn-state附着现有--observe-logits-step，沿原CLI→submission→worker/boot→Observation配置保存，默认false。GDB在前一个sampled Program的原Native::retire入口读所有live Request的原layer0 conv/SSM最终状态，在选定当前Program入口只读实际尾行slot。原GPU Step已到原退休边界，不提交任何GPU Op、不改模型执行图/内核/metadata，仅暂选PRAMIN窗口并恢复。真实QMD grid给rows，原Schema6个字段给kh/vh/kd/vd/convwidth/stateslots，原conv/recurrence CB0给state/indices指针；从当前保留Mapping读取，不用猜地址或把client row当slot。

前次State.after仅在实际Request相同、slot相同、position+count邻接，且中间hidden Program未碰此Request时作为当前before的候选；记录中间实际Work/step，未知或相关中间Program则该推断不可用。这里是两次完成GPU Step后的状态，推为当前pre-state有这些边界，不能冒称另加了fence或已排除任何未观察到的外部写入。所有live前次slot都记录，当前batch顺序变化不会配错Request。负slot/padded tail/读不到的SSM记录不可用；部分读取失败仍恢复selector，不改变模型完成或数值pass条件。

24项相关CPU测试0.036s通过：实际索引挑slot、原ABI/extent、不同batch序的request邻接、中间hidden写或unknown拒绝推断、真实gdn_states函数用fake原DWARF/command roots/MMUReader走通且SSM失败仍保存conv/恢复selector、既有GPU/head/cohort观察行为、实际CLI提交和worker准备新flag不丢失。py_compile/diff检查通过。均非GPU/MMU资格；下一次只跑原125/128×16请求+这项原退休读取，与刚完成且自身精确的GDN源按actual Request/slot/position对照，不重发modelImage或加Native math。


### 2026-11-20T01:14:50.247844+00:00 — GDN当前输入相同，历史SSM已在此前分歧

qwen35-native-gdn-states-r1（actual8d745b55，01:08:46→01:09:32，build/actualdryrun/job与marker均0）16/16请求完成2048输出，仍1870/2048 ID不同；与r3一致，不把请求完成称数值修复。原退休读取previous Step11/current Step12均observed/selector_restored，无中间hidden Work。当前实际tail row15是Request8/slot7/position130/token321，前次同Request在row0/slot7/position129；全部16客户端到该输入前的共同前缀与源相同。源tail row15实际slot16，Native容量19/源17；只按真实索引选相同请求的cell，不按slot号或容量相等推断。

四个state视图全部可读。候选before=前次已完成同Request/同slot/相邻position的after，有前述观察边界；它与源before的conv BF16 30720元素/61440B全部相同，current after conv也全部相同。SSM FP32 before 786432元素中556971不同（1745951/3145728字节，maxabs11.36613655090332，meanabs0.004073041765888601）；after 556937元素不同（1744046字节，maxabs11.301825046539307，meanabs0.004031571120950716），两者nonfinite0。当前embedding/norm/QKVZ/BA仍0diff，GDNattention仍3833/6144；差异已在当前递归之前的SSM历史，不直接据此修改当前recurrence。

额外CPU比较previous全部16实际Request cell（原raw不改，gdn-all-slots-summary.json新增）：全部与同position源after不同。最先Request1/slot0到pos130的SSM maxabs0.0549631、meanabs0.0000298778；其余到pos129，maxabs1.33726至28.6737，存在随实际prefill分组/slot变化的模式。此关联尚不是索引错或prefill缺陷的证明；继续检查真实varlen prefill参数、初始状态和chunk表。完整32份previous状态/当前2份状态、实际command roots、源参考及输出全保留。只读诊断暂停owner，时间不作性能资格，唯一Image仍52program只读，无新模型Op/数学/参考或benchmark设置变化。

接下来定位历史SSM首次写错；GDN项后仍按00:48把activation/park/wake收拢os/image、state moves合一、一个ActivationStep。


### 2026-11-20T01:19:40.170528+00:00 — 沿原Step补读prefill状态与真实变长表（待硬件）

显式GDN只读观察现在同时支持原decode 88/96B和prefill 80/112B ABI。预填充从原conv/state CB0读取独立state基址、真实indices、has_initial、indptr与int64 chunk_offsets，核对两个算子共享indices/indptr及原FP32 slot stride；state cell按sequence的实际slot取，不拿展开token行作sequence。真实旧hidden-prefill命令中48个原conv/48个State调用，首层CB0分别80/112B、stride786432元素、sequence1，CPU布局解析通过，不能冒称GPU新数据。

当开启原--observe-gdn-state，原Native::retire入口除原选定previous/current外，也读选定退休之前已完成的prefill Programs及首次decode；每份保留实际Work/step/indices/表和原layer0 conv/SSM after。相同原完成边界、原Mapping/PRAMIN读取，selector恢复，无GPU新算子/写状态/新allocator。默认关闭行为不变；预填充读数失败留receipt，不影响原请求继续，不能把缺失当数值相同。额外CPU读数会延长诊断wall、raw随实际早期prefill数增加，不是性能测量。

25项相关CPU测试0.019s通过：原实际readout函数覆盖混合新请求/continuation、不同indices真实slot、两个sequence合124token仍只两cell、has_initial/indptr/int64chunk_offsets、stride或边界错配显式不可用，以及原decode部分SSM读取失败恢复selector。没有CUDA初始化或模型算术变化。下一次同125输入/128输出×16原功能请求，针对最早state差异采证，不扩展benchmark矩阵。


### 2026-11-20T01:30:21.657997+00:00 — 真实预填充表正确，SSM请求间差异始于混合continuation

qwen35-native-gdn-states-r2（actual826eda8f，01:21:38→01:23:01，marker/build/actualdryrun/job0），16/16完成2048输出，仍1870/2048 ID不同。取得3个prefill（Step1、5、6）和首次decode（Step7），全部observed/selector_restored。has_initial、indptr与实际Work均0差异，chunk_offsets也按64-token chunk正确累计，真实indices分别[0]、[1..15,0]和[0,2..15,1]。无timeout或guest模型错误；peak treeRSS34600382464B，仍低于36507222016B watch，无hardaggregate资格。

Step1仅Request1/slot0从0算64token；Step5为Request2..16各0/64加Request1的64/61，共1021token；Step6为Request1的125/1加其余15个64/61，共916token，初态标志全1。CPU逐字节比Step5的15个新请求：conv 61440B和SSM 3145728B彼此全部相同，排除这一边界上它们已经彼此变异；相较Step1同0/64，conv仍精确，SSM741445/786432元素不同、maxabs0.073220253，跨实际128/2048矩阵形状差异单列。

Step6结束后，15个共同continuation到position124的conv全部与原版position125-before精确；SSM均不同且彼此不同，maxabs1.99783至32.46645（另Request2为31.20755，Request3为10.53366），meanabs0.000521128至0.00950497。Request1前一步到124的SSM与源maxabs仅0.058391571/mean0.0000279642。因此明显的请求间SSM分歧出现在混合1+61×15的预填充，不能将当前decode输入相同外推为这整轮中间操作相同。无源position63的状态视图明确unavailable；前64token彼此一致也不是与原版一致的证明。完整原state、表、command roots及gdn-fresh-64-comparison.json保留，下一步按该轮原执行顺序比较投影、卷积、归一化、gating/cumsum及chunk解算输入，定位首个操作差异。


### 2026-11-20T01:38:59.750514+00:00 — 第一层预填充有序中间值，两个实际continuation的完整61token窗口

在原modelos_observe_stages条件中扩展现有Observation scratch，同一第一层prefill Program内按原运算顺序保存input norm、QKVZ、BA、卷积QKV、Q/K norm、g、beta、cumulative g、KKT、W/U、v_new及output共14阶段。选两个实际sequence的最后64token；混合1+61×15的目标轮选择sequence1和15，两者窗口均完整61token，记录真实Work/position/flattened start，不以HTTP行当sequence。单sequence只存一份、长sequence只存尾64并明确位置，未覆盖部分不当全输入证明。其它层和普通构建没有这些拷贝；原kernel参数、数学和状态所有权不改。

27B诊断scratch增加16351232B（总Observation18030848B），每prefill至多28次原有序CE copy，编译容量同步计入；两个61窗口的14阶段下载15584768B。没有新Mapping、GPU kernel、owner、runtime或state搬移处。GDB只在新实际ELF marker存在时，用当前schema compiled KKT事实的原chunk及实际Work解读这些视图，只下载已拷贝live rows，恢复PRAMIN。额外copy会拆分dispatch并增加完成边界、wall；若观察下结果变化必须记录，不能声称这些快照完全不扰动执行。

相关27项Python测试0.030s通过，覆盖全部14视图/28份窗口、真实gdn_states分支读取actual schema compiled bank、live60/64行不读padding、原reader部分失败仍恢复selector。Rust普通/诊断布局各2项通过（计算不重叠、prefill窗口对ragged sequence），原sole52program的whole prompt经真实Compiled/Submission/Step CPU模拟测试1项17.27s通过：原1462/1458kernel数不改、125/2048两形状、诊断copy及容量实际录制、模拟fence与tail。均不是GPU数学资格。原测试日志jobs/qwen35-gdn-prefill-probe-host-r1保留，8GiB进程AS上限。

最初裸cargo none检查缺预装target，随后改用canonical build-std及现有RUSTC_BOOTSTRAP/flags；该检查撞上OMP正改的Flash compile_template API（program.rs增第11个packets参数，runtime.rs调用暂仍10个，E0061），已在COORD告知，不改其文件或报freestanding通过。自己的Qwen代码需下一次实际solecarrier构建复核；不为此安装第二toolchain/build或改变任何Image设置。


### 2026-11-20T01:44:33.622542+00:00 — 中间值诊断r3止于共享构建，未启动GPU；当前none检查恢复

qwen35-native-gdn-states-build-r3的marker1，01:42:29→01:42:30，solecarrier构建失败。实际错误是models/src/flash/program.rs:5导入私有modelos_core::image::graphs::Template（E0603），不是前一次少参数的E0061。没有生成qwen35-native-gdn-states-r3运行目录，没有QEMU、请求、快照或新的数值/性能数据；不能把它列成27B/GDN失败或已比较中间值。所有构建done、日志、source工作状态和原r2数据保留，无停止进程。

检查当前共享源码，负责lane已改为公开GraphTemplate别名并保持原compile_template调用接口；Codex未改或提交Flash/Cargo/activation等其余lane的WIP。用canonical build-std、原freestanding flags和诊断cfg复核，models lib none release检查1.36s通过，日志jobs/qwen35-gdn-prefill-probe-host-r1/none-after-flash-import.log。这只恢复当前源码编译资格，不是GPU结果。原27Python、普通/诊断布局和原Compiled模拟测试仍有效，未重跑未变的子集。下一次r4保持同诊断、相同125/128×16和全部预算，先重新构建唯一载体/核实际新marker/实际dry-run，再提交一次原功能请求。


### 2026-11-20T01:51:27.849762+00:00 — 首个缺陷已定位：KKT复用矩阵遗漏每次清零

qwen35-native-gdn-states-r4（01:45:59→01:47:38，build/实际marker/DWARF/dryrun/job/marker均0）完成16/16、2048输出，仍1870/2048 ID不同，额外CE观察没有消除该total。3个prefill的全部新live视图可读、selector恢复、无probe_error；Step1单sequence及Step5不同绝对位置窗口明确不作彼此数值比较。peak treeRSS34607259648/watch36507222016B，无hardaggregate，非性能资格。

Step6两实际continuation：sequence1=Request3/slot2、sequence15=Request2/slot1，位置64..124各完整61token；展开起点1和855。前次同Request/slot/相邻position的conv61440B、SSM3145728B已逐字节证明彼此完全相同。9个上游视图input_norm、QKVZ、BA、convQKV、Q/K norm、g、beta、cumulative全0diff。第一差KKT的187392个BF16中29040不同/maxabs1.05029296875/mean0.01884278847；随后W188756/374784、U256899/374784、v_new256821/374784、output351048/374784不同，不能称后继为首错。

CPU按原KKT的16×16块写入区域分类：29040个差异全部位于原内核不写的上方6个块，实际写入的10个下方/对角块差异0。首差[local_token0,head0,column16]；73728个未写元素中两个窗口分别144与28992个非零。原installed SGLang chunk_fwd.py的wrapper每次torch.zeros(B,T,H,BT)，随后内核只存p_A00/A10/A11/A20/A21/A22/A30/A31/A32/A33；wy_fast.py后继加载完整矩阵作dot。Native复用PromptA而没有这一初始化，旧varlen/旧layer写过的下方区域可在新BOS下变成未写上方区域，留有旧值。源初始化和内核写集合与真实差异逐项吻合，是具体生命周期缺陷，不能继续归为形状舍入。

原kkt-unwritten-region-summary.json及所有前后state/14视图/命令根留存；接下来先用实际Gdn recipe的毒化复用矩阵回归证明旧实现失败，再于每个prefill GDN的原Step中补等价live矩阵清零、计入编译容量，保持原kernel和状态归属，然后一次相同请求硬件确认。尚未称全部1870差异已修复。


### 2026-11-20T01:57:07.272419+00:00 — KKT每调用清零已修，毒化复用回归旧失败→新通过（待硬件）

Native每个GDN prefill现在于同一原Program、KKT之前，用既有Zeros和原有序CE清空T×H×BT×2字节的有效PromptA前缀。保持原十块写内核和全部算术不变，未用新kernel或另一个runtime；padding之外不清。不是仅activation或第一次使用时清零：每个layer、每次调用复用同一arena都执行。最大row数的清零copy数量按原copies_for计入common staging_layout，每125token调用9次、2048token13次；48个GDN层的最大新增预留624次，不增加模型scratch Mapping。

实际published Image上的Gdn recipe毒化复用回归在修复前失败（1.21s，明确KKT前有效A非零），修复后通过（1.75s）。测试125/1、2048/16和混合1+61×15=916token，连续两次用不同旧值毒化同一scratch；执行原recipe的CE命令，在原KKT位置验证完整有效矩阵为零、未使用尾部仍毒化，然后按原十个16×16写集合标记sentinel，验证Recompute读到未写上方块为零。该哨兵标记只测初始化/范围/顺序，不模拟模型算术或声称CUDA数值正确。旧失败和新通过日志都保留，无revert。

原CUBIN、真实Mapping/Registry/common Sequence录制目标1项15.04s通过；诊断构建真实wholeprompt经同Compiled/Submission/Step CPU模拟目标1项17.80s通过（125/2048两形状、sample/hidden，原1462/1458 kernel数不变、增加CE/roots，容量足够）。Freestanding诊断none检查1.67s通过。所有检查8GiB进程AS、canonical cargo目录，日志jobs/qwen35-kkt-reset-host-r1。未重跑无关core/Python子集。下一次同125/128×16原请求和原14视图诊断，确认上方块零、首错消失、前后SSM及最终ID差异；剩余形状舍入或其他缺陷按实测记录，尚未称全部输出已精确。


### 2026-11-20T02:12:19.188791+00:00 — KKT确认r5又止于共享API构建；先完成单一ActivationStep接口

r5等待原submit锁后于02:05:34→02:05:35构建，marker1。实际是Flash中途API迁移的两处不匹配：runtime.rs:1536缺compile_template第11个packets参数（E0061），activation.rs:590仍给replay_words usize、接口已改(u32,u32)（E0308）。没有native运行目录/GPU/请求/新KKT读数；1cdbd910硬件资格仍待确认。已写COORD，未修改或提交另一lane的Flash/Models activation WIP。检查当前源码，相关调用已更新，模型库canonical none检查1.37s通过，日志jobs/qwen35-kkt-reset-build-retry-host-r1/current-none.log；新旧失败raw均保留。

该GDN项跨多轮且硬件因共享源码中途迁移未能进入，按已排队的00:48结构项先完成独立部分：删除owner模块里把轮询驱动命名为ActivationStep的第二个trait。保留objects::ActivationStep及所有真实Step的activation_id、empty batch、fence completion状态证明，Instance Ready/retain/restore/park等判定未变。Live持有一个FnMut owner-turn回调，其bool仅表示本轮有进展；同一pass串行调用，第二次安装仍完整返回原owner。启动时把尚未poll的Owner移入该回调的一个稳定堆分配，原System仍在驱动的pinned frame，不额外增加owner或执行循环。

现有owner-pass回归继续验证回调进展不发布模型事件、Ready Instance保持、第二次安装拒绝且不丢失已安装owner；所有串行host core lib测试455项0.37s通过，core kernel none检查通过，8GiB进程AS/原canonicalcargo目录。日志jobs/activation-step-consolidation-host-r1。没有GPU资格或模块迁移完成之称：boot.rs的runtime activation/park/wake和多处state move仍待收拢os/image。本改动不触模型算术，随后同一KKT硬件诊断会同时验证实际启动回调接线。


### 2026-11-20T02:22:58.441079+00:00 — KKT清零硬件确认，1870/2048降至331/2048

qwen35-native-gdn-states-r6（02:15:16→02:17:19，solebuild/实际stage和GDN marker/DWARF/dryrun/job/marker均0）16/16完成2048输出。5个实际prefill窗口各73728个原未写上方元素全部raw零，observed/selector_restored均true。mixed Step6同先前conv/SSM、同位置64..124的两个61token窗口，14个阶段全部0diff；原KKT29040差异以及W/U/v_new/output后继差异全部消失。所选Request8/slot7在position130，与原版slot16的conv61440B、SSM3145728B，前后四份状态也全部逐字节相同。这给1cdbd910补上实际GPU状态/运算证据，951e7a7f的新启动callback接线也已进入Ready并完成原请求。

最终对同B16原版参考331/2048 ID不同（16.162109375%，原1870为91.30859375%），减少1539个。15个客户端各14/128不同、首次index114；另1个121/128不同、首次index7，共两种Native输出流，原来16种。这里只是实际client输出分组，不把client顺序推成Request/state slot。原版自身2048 IDs spread仍0，B1-vs-B16源1936/2048跨shape差异另列。该缺陷已修不等于剩余331已经归因或全部输出精确。peak treeRSS34601660416/watch36507222016B，无hardaggregate，诊断wall不作性能资格。

当前146阶段共839776BF16元素，只有layer3 raw qkv projection视图14329不同，其余145视图全部相同，包括该层的Q norm、attention、o_proj及所有后继层。检查观察器发现该raw projection快照使用Packed最大分配宽16384取row15，而此实际attention投影的连续行宽是14336；快照源偏移多61440B。运行的attention builder正确使用packed=14336，其后继精确与此一致。该视图的旧raw仍保留，现标为观察地址错误，不能把它当剩余模型首错、改写成0diff或声称取得正确raw行。下一步用真实Wave回归证明旧地址失败并修观察步长，然后继续已排队的Image activation生命周期归并；剩余晚端index114和跨shape单流index7留作有边界的未归因数值项。


### 2026-11-20T02:26:01.188021+00:00 — 修正projection诊断步长，不改模型执行

现有诊断copy现在以该操作的实际行字节数定位行，并检查该行完整落在原source Range；不以可复用arena的最大分配宽作leading dimension。Packed的GDN宽16384、attention宽14336共用较大arena，但各原投影输出保持自己的连续布局。普通构建没有该copy，模型投影、QK处理、参数和状态均未修改。

真实whole Wave的125/128和2048/16 CPU回归，直接检查layer3 projection copy的实际source/destination/bytes；旧实现1.29s失败（125形状偏移多507904B），修正后2.84s通过两形状。日志jobs/qwen35-observation-stride-host-r1，8GiB AS/canonicalcargo。该测试证明地址构造，未取得新的GPU raw行：r6错误视图仍保留且不可作为数值首错。剩余331/2048和15+1输出分组未因此改写。


### 2026-11-20T02:30:05.195813+00:00 — 已完成的Image activation生命周期归入Image

把原engine/images.rs原位移为image/activation/lifecycle.rs：Completed持有原Body/Upload/Code/Resources/Acceptance，Retained保存同一实例的park/wake、增长和最终退休；bind_image仍只交付原fenced Binding。Boot和原Acceptance回归现在直接用Image的唯一入口，不保留Engine兼容别名，不复制源树、stage或资源，不改变完成证明/轮询顺序/Step。

kernel-feature core串行475项全部通过（测试1.27s，构建加测试3.60s），含Ready交出binding仍保留stage、growth→park→reactivate及unload后重建的既有回归；core/models freestanding诊断none检查分别2.03/4.10s通过。8GiB进程AS，唯一canonical cargo目录；日志jobs/image-lifecycle-owner-host-r1。这是生命周期所有权移动，尚未把boot.rs中首次/运行时创建的整个stage machine移出，也尚未归并resources/retained.rs的state搬移，不把部分完成写成全部完成。


### 2026-11-20T02:35:59.955366+00:00 — startup与Image首次/运行时激活分离

engine/boot.rs从1986行到324行，仅持有磁盘、System载入、GPU固件Restore及单一owner回调的轮询接续。Image activation/owner持有同一组目录、Body、Upload、Code、Resources、Acceptance阶段，接受启动的原Space/channel端口，也消费copies/post或unheld Image load的原请求；完成后仍转交原Completed/Retained。graph body/residency/code和单一Memory medium接续分为同一私有owner的两个模块，没有新增loop、线程、ActivationStep trait、资源副本或独立状态机。System仍仅一个pinned实例，两个访问处都是其非拥有指针。

保持原3个startup+12个Image的15位置轮转，每pass仍为runtime request→选中stage→failure/cache→retained lifecycle。迁移的19个方法18个原逻辑逐字未动，native_image原直接读取Restore的settled条件由启动端当轮读取相同值传入；没有提前授予完成。唯一Box回调仍一次持有整个启动适配和内嵌Image owner，未新增堆owner分配。

kernel core475项串行1.28s通过（构建加测试2.58s），原Runtime创建、Ready/handed binding、growth/park/reactivate、retained保存恢复、cache registry环回测试全部继续；core/models freestanding none1.95/3.14s通过。8GiB进程AS、canonicalcargo，日志jobs/image-activation-owner-host-r1。迁移过程的未闭合语法/旧stage计数失败raw日志也保留，修正后完整检查通过。尚未运行迁移后的GPU，不以host回归替代；下一次同原27B B16功能诊断同时确认真实activation启动、已修projection快照和输出rate。resources/retained.rs的state copy归并仍另项OPEN。


### 2026-11-20T02:39:21.179000+00:00 — 依02:32新order停止输出定位，转标准27B与多模型压力

已读coordinator.md及COORDINATION.md的02:32新order和quotes349/350：停止GDN/B16、逐层逐token定位。上一段拟再做的诊断r7不启动；3de4bde9观察地址修正仅保留已取得的host回归资格，不再为它安排额外GPU比对。旧raw完整保留，剩余331/2048（诊断B16、15+1分组）仅为历史差异率，不能替代标准新场景的rate。

先依新order运行一次未改的qwen38-27b-nvfp4-modelos标准场景，原三形状/五次closed repeats和原corpora/reference不改，仅记录输出差异率。无GDB、stage/GDN观察器或新的等价门槛。当前solecarrier已被同workspace另一场景替换为0.6B，故public dry-run的真实identity检查先拒绝；不是27B模型运行失败，0 GPU。原selected build dry-run通过。detached driver将先在共用submit锁内构建原27B输入并实际public dry-run，再释放前置检查锁，让标准bench自己取得同锁、构建scene输入并持有至jobend，保证不会boot另一lane的Image。没有围住bench的递归锁或第二build/Image。

该标准场景会首次覆盖5c2e4fee的实际启动/绑定接线；475个host kernel tests通过仍不替代硬件。随后主任务是number1：压力下park idle Instance并释放VRAM/RAM、host tests及超VRAM模型集boot，再做plan.md模型集/Azure Functions arrivals/Azure LLM lengths的headline标准场景。旧HiCache/Strata、进一步诊断和单独小模型扫描不插队。state moves合一仍记开放项，随此场景代码收拢，不借结构工作继续输出定位。


### 2026-11-20T02:44:11.134486+00:00 — 标准27B固定输出版本一次完成，转number1压力

bench-qwen38-27b-nvfp4-modelos-fixed-r1，872d0868，02:39:41开始、02:41:14结束；sole27B普通build、实际publicdryrun、标准bench均0。原committedscene三形状各5重复、90/90 streams完整、11520输出tokens，无GDB/stage/GDNobserver。原corpus/reference不变，仅记录差异率，不作任何位置/运算定位。该次实际Ready并完成全部请求，同时给d56ee0e3/5c2e4fee的Image activation迁移补上硬件启动/绑定资格。

| 形状 | 完整请求 | TTFT中位ms | TPOT中位ms | 输出tok/s中位 | ID差异率 |
|---|---:|---:|---:|---:|---:|
|128/128 B1|5/5|147.164|14.382|64.715|0/640，0%|
|2048/128 B1|5/5|308.789|14.446|59.651|560/640，87.5%|
|128/128 B16|80/80|2795.377|21.567|369.919|7155/10240，69.8730%|

统计包含全部五次，不删除首个短B1请求的6172.638ms TTFT（min146.762ms）；长B1 TTFT294.037..324.545ms，B16 2790.193..2851.316ms。TPOT由complete latency减client TTFT后除127，B16的client标量不是逐请求P99。吞吐用perf-done中complete tokens/latency字段；closed-harness另记748tok/s左右，不能与该字段混称同一口径。本次没有重新解释它。job/standard-summary.json保存三组完整中位/min/max与aggregate mismatch，原90份输出全保留。frontend尾部no segment finished来自旁路witness报告，它不读取此闭环数组；perf-done实际15项/90请求且execution_completed为true，不据该尾行宣称未运行。

peak treeRSS35757842432<watch36507222016B，guest34420842496、host1346691072；rsswatchdog，cgroup EBUSY，无hardaggregate限制声称。开发共享host、diagnostic，不quiet-host final。profile.json缺席，component_profiles按原配置关闭；guest有实际round fences和峰值shape，原Ring drop0xe5保留。solekernel/bootbase/Image/build不变，source52programmodeldisk只读。现在继续number1压力park和保留RAM释放，停止输出对照及新诊断。


### 2026-11-20T03:00:23.392580+00:00 — number1的idle压力park与RAM退休路径；待超VRAM硬件

原来只有已park的immutable Body能响应RAM拒绝；Ready但无请求的Instance不会因另一激活的压力让位，普通park还保存1GB左右state到新RAM，并保留Code/Body。现由同一个Image Retained表在实际Body RAM拒绝或upload权重/rotary的对齐后VRAM需求不足时选idle native Instance，排除当前请求者、live Request/Flight、前缀copy/disk move、已有placement、growth/retirement。复用原post_placement(false)和actual MMU retirement，不新增owner、tier、线程或完成证明。重复需求等待同一次压力退休，不重复park。

压力park保留原stage直到真正的fence，退休Code和Resources、旧snapshot帧，经原读者/映射退出后逐个归还Body RAM，不分配新的retained-state backup；Image保留原reader/目录及Instance身份。只有真正清空prefix host bytes后才刷新旧RAM记账并归还扩展预算ceiling。并发load可排队，它等本次退休完成后从同Image重新装入。普通无压力park保持原module reuse/state save的快速wake（design原义RAM预算允许则保留）。当前自动victim为native；Flash graph chunks/两body循环仍在OMP的生命周期任务，本步不称异构headline已完成，也不声称所有Code/State后续独立NoSpace已有预留。

新增实际Instance端口回归覆盖live Request拒绝选中、busy engine不改变Ready、placement已受理而fence未到不释放记账、无重复placement、原prefix仍占RAM时拒绝归零、原Store退休后去掉7B模拟charge、同Instance再activate/admit。原radix回归新增pending/cancel仍不idle、原lease实际drain后才idle。core kernel串行476项1.25s通过（总2.44s），实际ObjectMemory/PageTables/MMIO unmap fence子集1项0.75s通过；core/models none1.88/3.23s通过。仅CPU模拟fence，不是pressure硬件资格。

新pressure请求文件沿用原8B closed corpus首个128token输入、128output预算；客户端接入已有native-placement scope，解析guest实际native source，创建两个8B副本，分别服务，再load原8B并服务。客户端不发送park/unload；pass必须有真实pressure park和ram_evicted行及四次完整请求，各流单独保存、同一guest日志用symlink。新client及原placement相关12项CPU测试0.11s通过，检查source token不等于device、copies的实际Image key、拒绝后不发后续请求、保留原SSE。功能请求文件无qualified数值reference，差异率记录为不可用，不能写0。没有新对照定位或数值门槛。

最初尝试0.6B/8B/27B三个Image的build plan被现有shared-native-codec要求拒绝（27B tokenizer不同），0GPU；未改codec或提供错误tokenizer绕过。改用同codec的两个原Image和两个运行时8B副本：0.6B加三个8B，纯权重50,337,671,168B，对34359738368B物理VRAM；这已足够直接验证本项而不扩展tokenizer范围。两个原Image磁盘只读，私有Instance权重/状态是运行数据，不是复制Image文件。新的committed测试输入selected build dryrun通过。

曾把依赖actual默认0.6B carrier的三个legacy Python case也放入广组，在当前27B carrier上按真实identity失败；旧raw保留，不称全Python通过。detached driver会在新的正确双模型载体构建后仅重跑这三个CPU case，再实际request dryrun。host所有日志jobs/image-pressure-park-host-r1，8GiB进程AS/canonicalcargo，无第二build/tree。下一步ONE many-model-pressure-r1，600s原scope/32768MiB guest/原lease和RSSwatch，外层唯一submit锁覆盖build→test→end；硬件资格和真实释放bytes等回执后记录。


### 2026-11-20T03:06:18.026663+00:00 — pressure r1：两次真实回收成功，首个8B副本KV映射失败

many-model-pressure-r1在565228cd，03:02:20→03:02:58，marker1/无timeout；build、正确双模型carrier上的3个legacyCPU case、实际request dryrun都0。原8B请求HTTP200/128tokens完整；第一次copies/post枚举source2生成Instance3，真实权重上传和Code完成，随后Resources map_index4（KV）报state_map memory_error1 Capacity、init_error4/loads status3，未到副本Ready。两个副本及原8B reload尚未完成，不能称4实例超VRAM功能通过。没有额外输出定位；功能request-file没有qualified数值reference，差异率不可用。任务已退出，无kill其它job。

客户端未POSTpark/unload。压力令0.6B(id1)与原8B(id2)自动park并进入ram_evicted：0.6B park_begin→parked7.146ms，VRAM free增加3,050,799,104B（含146,800,640B modules）；再1.780ms退休原Body1,384,120,320B，观察RAM free增加1,384,126,800B。8B park19.647ms，VRAM free增加21,757,571,072B（含138,412,032B modules）；再30.898ms退休Body16,573,792,256B，观察RAM free增加16,573,712,000B。后一个期间新副本已同时分配16.404GB左右VRAM，ram_evicted时VRAM free因此低于parked；这些是并发owner wall/netfree观察，不当纯DMA时间或精确全部backing大小。目录/reader/共享固定开销仍保留，不称park零内存。

peak treeRSS34,472,853,504B<watch36,507,222,016B，guest34,436,509,696/host60,436,480，RSSwatch而非hardaggregate。raw streams在before-park，guest与全部done/压力日志保留。当前首个失败是回收后的新KV映射，不是RAM/VRAM未归还或numerical问题；接下来定位原VA/PTE/原Object映射拒绝，host回归后同场景一次。


### 2026-11-20T03:14:31.665952+00:00 — pressure后KV映射的元数据容量回归已修，待r2硬件

更正1939f440初始回执：Memory Error枚举1是Capacity，Invalid是0；之前把名称写错，原日志始终memory_error1。本次CPU重现证实一个已退休4KiB映射遗留的小页目录，会让随后整个大KV映射退回4KiB页；128MiB对象在同一64Object预算下即Capacity。原PageTables事务能回滚未发布的临时table，问题是新VA仍反复选中这个目录，不是实际KV字节尚未归还。

实际Object的VA预留现在读原PageTables拓扑，经同一AddressReservations范围和ticket账本避开保留的小页目录。只跳过有明确目录冲突的候选；硬件读取错误仍原样返回，并归还该次未发布的原VA lease。没有覆盖旧目录、增加Object/table预算、改PTE格式或MMU fence，也没有第二allocator；逻辑driver窗口原reserve与graph固定reserve_at不变。新路径用于Native Resources实际backing及retained-state实际backing预留，物理对象、模型维度和映射过程不变。

新回归在真实ObjectMemory/PageTables/原映射事务+CPU Hardware上，同时保持邻近活跃小映射，退休第二个小映射后验证旧候选必Capacity且临时table回滚，再用新候选以2MiB页成功、table数不增、旧ticket stale、邻近映射未覆盖；实际unmap/fence后VRAM恢复原量。另一回归注入拓扑读取Uncertain，验证错误传播、无PTE写入和无VA泄漏。478项kernel串行通过（3.016s含编译），原gpu_mmu目标1项通过（0.812s）；core/models kernel-feature none通过（1.975/3.307s），每进程8GiB AS、唯一canonical cargo。首次models none漏传kernel feature，已有TLS initialize按cfg缺失，日志保留；用项目原kernel feature重检通过，未改TLS。日志jobs/pressure-mapping-host-r1。

这仍是CPU资格，不称r1的四请求场景已完成。下一步保持相同两原Image/两runtime8B副本/128输入128输出/600s/32GiB，ONE many-model-pressure-r2；仅重建当前唯一carrier并实际dryrun后启动，不再重复已通过的三个carrier兼容测试。不发送park/unload；要求实际压力回收、副本Ready及原8B同Instance reload后请求完整。纯权重50,337,671,168B超过34359738368B VRAM；数值reference不可用，差异率不可用，不做输出定位。全部r1raw保留，Flash/异构Azure headline仍下一步。


### 2026-11-20T03:19:14.413893+00:00 — pressure r2：两副本均服务，原实例cold wake漏过VRAM预检查

e15f555f，03:15:34→03:16:19，build20.340s、实际dryrun0.061s都0；job many-model-pressure-r2实际24.47s返回失败。原8B、copy0(id3)、copy1(id4)三次HTTP200各128token，共384。KV map_index4 Capacity未再出现；runtime copies均Ready并实际完成原请求。无qualified数值reference，差异率不可用，没有输出定位。最后load同原8B(id2)在upload权重分配16,383,737,856B时NoSpace，VRAM free约12.0GB；第四次请求未发，不能称完整场景通过。

无客户端park/unload；真实压力自动收id1、id2、id3，原Image reader/身份保留，前三个pressurepark均实际退Code/Resources/Body。原KV拓扑修复有真实副本服务资格。当前wake预检查要求body存在，而完整RAMeviction后body=None，poll本轮才take_parts创建Body并直接Upload::new，因此漏选最后idle copy4回收。修复方向为在body缺席时用仍保留的同一Image header精确weights/rotary大小做同一次VRAM预检查，不等待payload恢复，不多分配或伪造fence。

peak treeRSS34,459,291,648B/watch36,507,222,016B，guest34,422,718,464/host61,022,208；RSSwatch，无hardaggregate。r2原streams/guest/done/driver/pressure-summary和lifecycle-counts.json保留，无timeout、无kill。下一步CPU回归后相同场景一次，headline仍后续主项。


### 2026-11-20T03:21:52.563936+00:00 — 冷重载在Body缺席时也先请求压力回收

Retained.poll现在从同一个已admit的Image header读取weights/rotary，用与Upload::new完全相同的2MiB取整计算，先看实际Memory VRAMfree/largest，再选idle victim。没有依赖Body是否仍在；因此完整RAM回收后的原Instance load，在take_parts、重建Body、拿placement channel之前也会等待回收。已部分创建Upload仍由原owner保持，普通retained-RAM wake不多做上传；graph Image无native header，仍原路。没有新循环、completion证明、容量预算、fence或算法。

新增CPU回归只读原8B Image前4096B并parse原header，不造Body、payload、channel或GPU Ready：原ObjectMemory32GiB中20GiB在用，原weights分配确为NoSpace；header预检查必须请求room。实际free那个Object后预检查解除，weights+rotary两次原分配都成功。再造四块8GiB、释放间隔两块，free总量够而largest不够，预检查仍请求room；全归还后解除。kernel479串行通过（1.317s含编译），目标1项1.134s、core/models kernel-none1.953/3.225s通过，8GiB进程AS/solecargo，logs cold-wake-pressure-host-r1。最初fixture include漏nested std和路径参数重复qwen3前缀的两次失败raw保留，修正后目标及全组通过。

下一步同一压力场景r3一次；仍原两Image/两个runtime8B副本、四个128/128请求、没有显式park/unload或数值reference，差异率不可用。硬件确认前不称第四请求已完成。后续headline开始核对：现有headline-qwen3-mixed-modelos仅3条probe且无copies，并非plan的AzureFunctions/AzureLLM异构多副本；原配置不修改，新的主场景需要独立committed配置/数据来源与每模型SLO计数。server/stage已有Retained请求自动activate路径，继续复用原端口，Flash graph生命周期由OMP继续。


### 2026-11-20T03:25:00.650939+00:00 — many-model-pressure-r3：超VRAM四实例回收与重载完成

800d207e，03:22:47→03:23:37，marker0/no timeout。唯一双源build20.283s/实际dryrun0.065s/stock native-placement29.310s均0。原8B、两个runtime8B副本、同原8B完整RAM回收后的reload，四个HTTP200请求各128token，共512，所有complete。最后stats保留四个真实registered Instances：原id2/Image3 ready，id1/Image1与copy3/copy4/Image3 retained，live均0。纯weights50,337,671,168B超过物理34,359,738,368B，两个原Image磁盘只读，私有副本为Instance数据。不是四实例同时resident或同SLO容量结论。无qualified数值reference，差异率不可用，未做输出定位。

客户端没有park/unload，真实压力自动park并ram_evicted id1/id2/id3/id4；原id2由保留Image header先选最后copy4回收，完成同Instance实际upload/code/state/acceptance后Ready并服务。回执lifecycle-counts.json保存四组原始时间和free数及原owner activation per-stage行；既有GPU MMU/Step fence，未假造Ready。metadata Capacity修复和cold-wake admission都有本次物理资格。各8B Body退休16,573,792,256B、Code138,412,032B；0.6B Body1,384,120,320B、Code146,800,640B。目录/reader/固定共享开销仍留。park和evict期间新的激活并发分配，net free不是独占backing字节或纯DMA；不能把最后copy4的较小VRAM净增当未释放。

peak treeRSS34,460,368,896B/watch36,507,222,016B，guest34,423,648,256、host61,759,488，原RSSwatch/cgroupEBUSY，无hardaggregate。profile.json未生成；全部done/driver/SSE与guest原日志保留。此项功能证实native idle让出VRAM/RAM并重新加载，scope仍两native Image/四实例；异构Flash+AzureFunctions/AzureLLM headline、所有Code/State独立压力规划仍后续工作，不扩充本次结论。


### 2026-11-20T03:32:53.983537+00:00 — 六实例异构Azure主场景已配置，下一次标准run验证功能

新增headline-azure6-modelos，原headline-qwen3-mixed的3条probe/同构qwen4/所有旧corpus与settings未修改。唯一inputs.json带原0.6/8B/Flash三个Image；各原Instance加一个runtime copies/post，同一owner/guest，六个有流量的logical IDs，私有副本不称fine-tune或六checkpoint。graph source由guest enumeration中initializer device4解析，不假定source token=4。模型route对应原Image name与独立generate/Instance URL。三副本通过原标准perf setup创建，不由客户端显式park/unload。六实例只是一个count点，最大count搜索与pairedbaseline仍未测，不能把6registered直接当6满足99%SLO。

新生成器eval/traces/headline.py从已有原始Functions day-one32-function pool选最繁忙小时12，保留该小时全部246到达，源span3483.685239067s，scene固定6倍压缩到580.614206511s，所有gap ratios/ties保留。32原function身份按排序循环绑定六logical模型；0.6B copy0/copy1各70，8B原17/新13，Flash原65/新11。每个请求稳定配对Azure conversation CSV的前246个正length且total<=8192的原input/output对；输入2..4107、输出12..594，无改为固定128、无截断budget。两个独立trace按ordinal构造join，不能声称原始到达与length的生产相关性。

文本为既有ShareGPT first6000真实连续前缀，在所选Image tokenizer下exact roundtrip。Qwen3两native同codec，Flash从原parts.raw的Part::Tokenizer读取原始JSON；把既有tests/test_flash_tokenizer.py读取函数移到既有tokenizer_import.py，测试与生成器复用同一解析，不加另一个tokenizer/下载或复制Image。所有numeric references保持空，mismatch unavailable，不跑输出对照。新corpus828,743B和独立manifest已写；生成4.696s/8GiB AS，已有原始data与旧corpus不删。

新trace选择tests覆盖hour tie稳定排序/重复到达/原lengthpair及source row/不足length不缩trace；实际scene route测试使用guest source tokens9/14/27与devices1/2/4，六URL/三ImageNames/六流量ID各自保存。新trace4项加既有copyroutes15项，共19项0.316s通过；真实Flash part/codec/hosttext组件3项1.766s通过。selectedbuild dryrun和publicbench dryrun通过，日志headline-azure6-host-r1。未改Rust，无新大kernel全组；未起GPU、未产生SLO性能结论。新独立report table用现有500msTTFT/30msTPOT及100ms层，不造新阈值。

下一步ONE `./modelos bench run headline-azure6-modelos --wait`，先唯一carrier build+实际dryrun，再标准bench自行同submitlock build(scene.inputs)→submit→end，防两lane替镜像，不递归锁。功能尚需本次真实boot/三副本/六路重放确认：graph alias Residency现在park保留、graph Body不支持into_parts，graph copy的private model/stage资格尚未给；不将CPU路由资格当这些已实现，失败按原owner回执补必要功能，不改trace筛结果。OMP仍写Flashruntime，Codex的Image lifecycle/copy接口与新scene在COORD记明，避免同文件双writer。


### 2026-11-20T03:38:55.915349+00:00 — Azure6 r1在来源枚举中提前退出，0请求，非Flash执行故障

ebc056ec，driver03:34:58→03:35:25，唯一carrier build14.914s、实际bench dryrun0.056s通过；标准bench真实11.8s后退出，错误Scene names model Image device4 and guest has[1,2]。默认0.6B在约5.68s Ready后，8B刚注册为activating，Graph source尚未轮到start_next_image发布；客户端_source_copies只GET一次便把后续来源当永久缺失。System Image确有native0.6/8B及Flash的原segments，不是build丢了Flash。没有copy operation、没有246trace请求、没有Flash执行失败证据。TTFT/TPOT/SLO/mismatch均不可用，不能拿0请求setup失败当capacity测量。

原native-images接口明确返回sources enumerated so far，发布与逐Image启动同序。修复放在同一标准perf适配器：在scene原ready_timeout_s内等所需devices出现，保持原source token解析和op顺序；不改OS Ready/fence/初始activation顺序、不硬编码source或device fallback。新增append-only source-enumerations.jsonl记录实际变化，最终native-sources.json保持原格式；超时仍报实际devices。原raw及自己的结果index行保留，peer32行隔离。peak treeRSS34,497,155,072B/watch36,507,222,016B，RSSwatch/nohardaggregate。没有timeout/kill。下一步CPU回归后同一committed246request配置r2一次；Graph生命周期/副本私有资格仍未到达实测阶段。


### 2026-11-20T03:40:37.085370+00:00 — 渐进来源枚举的客户端等待已修

_source_copies接入scene既有ready_timeout_s，只有所需device还未出现时才在同一控制端点等待；全部已公布时不增加等待，原辅助函数默认0保留原直接调用语义。source token仍来自guest，后续copies/post和load操作次序不变。每次来源变化追加source-enumerations.jsonl，最终native-sources.json沿用原字段；重复相同枚举不反复写，超时保留实际device列表，不回退到错误Image。

新增三回归：默认模型Ready、native来源已公布而Graph晚一轮出现；原scene deadline到达仍准确拒绝缺失device；两次相同空枚举后Graph出现，rawlog保留两个变化、最终映射正确。与原六路trace/copy routing合22项0.310s通过（wall0.377s），8GiB进程AS；首次新fixture误把save附带end字段当核心映射比较，1failure raw保留后修正断言，最终22通过。public标准dryrun通过，hostlogs azure-source-readiness-host-r1。无Rust/模型/benchmarksetting或语料变更，未重跑无关kernel或Flash数值测试。4f62b860已推送r1报告和仅该job的index行，privateindex文本patch没有带入peer32行。现在相同committed配置r2一次验证；仍0请求前无SLO/输出差异资格。


### 2026-11-20T03:47:30.941283+00:00 — Azure6 r2三原Image已激活，副本Acceptance遇碎片空间不足

3499f4ff，driver03:41:33→03:42:09，build15.669s/actualdryrun.047s通过；标准job20.19s后失败。来源等待已实际读到sources1/2/3→devices1/2/4；原0.6、8B、Flash均完成work_data_ready，Graph catalogue exhausted loaded3。Flash图路径此时Ready，但尚未发请求，不能称Flash吞吐或输出资格。第一个copy0.6注册id4，真实压力park/ram_evicted id1，副本upload/code/resources完成后，Acceptance workspace VRAM请求0x28800000=679,477,248B、2MiB alignment返回Memory NoSpace2；总free0x3a2da000大于workspace但largest_aligned0x1c400000不足，copy op status2失败。0trace requests，没有SLO、TTFT、TPOT或mismatch资格。

此前压力只在weights/rotary upload入口观察需求，后续模型声明workspace未接入回收；idle原8B仍可让出空间。现在按Acceptance执行layout的同一workspace/descriptor bytes与alignment，在创建任何Acceptance owner、RAM command backing或拿channel前请求原Retained idle压力回收；同接口也供retained wake走。实际Allocation/MMU/fence不变，后续mapping复用已有reserve_object，避开退休小页目录。原Graph功能未因此称全完成；graph copy还未轮到。

peak treeRSS34,547,998,720B/watch36,507,222,016B，原RSSwatch/nohardaggregate；raw enum/copystatus/guest/perf-done均保留，正常退出无timeout/kill。r2结果即提交，只取本job index行，不带peer32行；CPU验证/同scene下一次另记。


### 2026-11-20T03:51:27.384991+00:00 — Acceptance workspace/descriptor接入同一idle压力回收

Acceptance的同一个device_bytes同时供构造分配和预检查使用，workspace按原2MiB取整、descriptor按原pages/descriptor_alignment；从同一Memory读free总量及各真实alignment的largest_free_aligned。原model.execution_layout决定尺寸，不按模型名写容量。首次/运行时Owner在创建Acceptance前请求Retained原idle victim；retained wake也在Resources真fenced后、创建Acceptance前等待原表回收。无idle victim则沿原失败类拒绝，不无限等、不拿接受park当完成，不扩大任何Object/VRAM预算。

retained表把当前owner的借用结束后再选其它victim；Resources可能在本轮刚fenced也会观察到需求，不漏过新stage。命令RAM、workspace、descriptor的实际映射调用既有reserve_object，避免退休小页目录令大workspace退回4KiB叶。原MMU/placement/model Step与fence不变；普通Ready绑定不动。等待期间state_restored只在真可创建Acceptance后记一次，不因repoll刷日志。现读数是即时可用空间观察，不是全激活期的原子容量预留；Code/Resources/RAM后续独立压力及Graph完整退休仍open，不能称所有futureNoSpace已消失。

新增回归用真实ObjectMemory2GiB、四512MiB对象，间隔free出1GiB；workspace0x28800000、descriptor0x12de00请求总量够但真实allocate为NoSpace。预检查返回等待且Memory统计不变（未创建命令owner/mapping），释放相邻原Object后预检查解除，两次同请求分配成功，最后全部归还。目标1项1.851s通过；最终kernel480串行2.511s(含编译)通过，MMU原目标1项0.041s通过，core-none最终2.095s及models-none3.467s通过，每进程8GiBAS/canonicalcargo。日志acceptance-pressure-host-r1，初版日志调整借用错误的编译输出保留，前向修正后完整kernel/core再过，无revert。仅CPU资格，下一次同committedAzure6 r3硬件确认；r2是976,068,608B总free、473,956,352B最大aligned连续块对679,477,248B workspace，不再只写近似。

ec1eab29已推送r2报告及仅本job结果行，peer32rows仍留。没有改model math、输入length/reference/scene settings、GraphBody或OMP runtime；不新增数值探针。新的Acceptance预检查可能选另一nativeidle(原8B)，以实际park/ram_evicted/newcopybound原日志为资格，不能用host回归代替。


### 2026-11-20T03:56:40.948718+00:00 — Azure6 r3首副本Ready，8B副本State连续块不足；03:53指令继续保持设置

7af68d1f，driver03:52:23→03:53:07，solebuild20.499s/actualdryrun.043s0；standardjob22.707s后失败。原三Image Ready、copy.6 id4/Image1 ready（op1），此前Acceptance workspace碎片问题通过压力park原8B解决。接着8B copy id5 upload/code完成，State申请local0xd0000000=3,489,660,928B、2MiB alignment时Memory NoSpace2，free0x100549000/largest_aligned0xc6383000；该State还要KV0x48200000及metadata，尚未进入Acceptance。原8B和副本8B的Code均30modules/local_thread0x680，相同模型声明尺寸，不是副本误用了0.6B模块。

新03:53 coordinator已读：先修测量前copies refusal，随后同headline-azure6-modelos原样跑一次，Flash的SLO分数照录；不改设置使其pass、不做27B速度优化。当前仍0trace request，无TTFT/TPOT/SLO/mismatch资格（ref无）。第三Graphcopy未轮到，不能据此误报Flashcopy失败。State与Code构造入口将使用各自原declared extents问同一Retained idle回收，包含warm restore，避免只在Upload/Acceptance补局部而漏其它stage。

peak treeRSS34,530,324,480B/watch36,507,222,016B，RSSwatch/nohardaggregate，正常退出无timeout/kill。原copies/native-sources/placement-receipt/guest/driver/perf-done保留；本次结果立即隔离peer32行只提交自己的index行。


### 2026-11-20T04:06:31.685725+00:00 — State/Code完整按序足迹进入原压力路径，含保留状态恢复

State在拿Code channel和预留growth backing之前，用与构造相同的model state_layout、LocalStorage::requirements读取KV/local/metadata大小；growth已有KV不重复计入。首次/运行时Owner和Retained wake都询问原idle回收；parked Resources恢复也按实际顺序KV pool先分配、再local/metadata查询。native Code解析自己的真实Program/CUBIN image_bytes，逐模块沿原2MiB取整，构造前同样等空间，warm已驻留modules不再申请。Code的实际VA映射沿用既有reserve_object，原GPU操作、MMU、placement完成证明和模型算法不变。

仅看初始free和largest会漏掉组合碎片：State的first-fit KV可能先占local需要的大gap。Memory新增needs_room_for：在原range ledger的非拥有数值快照上，按真实顺序调用同一take算法；不复制Object/lease/namespace，不创建物理grant、Mapping、保留预算或第二活动tier。实际allocate仍是原Memory调用，预测不是未来全激活期原子预留，也不覆盖Object表metadata容量。Acceptance复用同一按序查询，避免另一路近似公式。快照只在activation入口临时使用；原owner boot stack为1MiB，原RANGES按OBJECTS预算，未扩kernel/stack/Memory预算。

三个新回归：真实8GiB Memory的4GiB/1GiB两个free gap，KV+local+metadata总量及各最大值最初都够，但先KV后local的实际allocate失败；查询同样wait且原stats不变，真实回收中间Object后全部同顺序分配成功。warm恢复requests顺序等于cold构造；5GiB预算里的已有KV reservation不重复算。Code回归读取原0.6B Image header/directory/第一CUBIN，按原真实image_bytes核两module物理需求，阻塞对象存在时wait、真实free后可allocate两份，原Factory/channel/Mapping从未调用。

最终kernel483串行1.34s通过（总2.932s含编译），原MMU1项0.776s通过，core/models kernel-none1.963/3.238s通过，8GiB每进程AS/canonicalcargo。初版Code缺objects import编译失败，以及误选CUDA数据fixture作CUBIN导致482pass/1fail的日志均保留，前向修正为实际Image的原module后完整通过，未revert/修改数学。日志state-code-pressure-host-r1。旧480含Acceptance回归仍过；settings/246trace/SLO/ref均未改，差异率仍unavailable。

ff2988f9已推送r3原始失败及仅自己的index行，peer32行隔离。下一步同一headline-azure6-modelos标准r4一次，先看8B副本State是否经实际回收完成，再看Graphcopy真实到达的阶段。03:53新order已落：只修测量前拒绝，若测量进入每模型/Flash SLO照实录，不改设置、不做27B或Flash速度优化。当前483CPU不是六实例硬件资格，Graph fixedalias/private model/全RAM退出仍open，不能提前称其成功。


### 2026-11-20 Azure6 r4: native copies Ready, Graph body RAM refusal

`bench-headline-azure6-modelos-r4`, kernel source `a10c5388` including `cc3534db`: driver 04:09:33.024–04:10:43.450 UTC (31.505 s waiting for the shared build transaction; selected build 15.081 s, actual dry-run 0.046 s, standard run 23.792 s). The original three Images become Ready, followed by private 0.6B Instance 4 and 8B Instance 5. Ordered State preflight now parks Instance 4 and lets Instance 5 allocate its original 3,489,660,928-byte local extent, KV, metadata and Acceptance.

The third copy, Flash Instance 6, registers, then GraphBody::prepare refuses RAM with Execution Capacity (2), before posting its body reads. Graph construction allocates all class arenas synchronously and does not participate in the native body's deferred RAM-admission/idle-retirement path. This is a premeasurement function failure, not a Flash output or SLO result: zero trace segments finish, references remain unavailable. The frozen scene and all 246 arrivals/length pairs stay unchanged.

Raw guest/copies/source enumerations, done/perf-done, driver and placement-receipt remain under the job. Peak tree RSS 34,537,279,488 bytes, guest 34,469,195,776 and host 70,746,112; watchdog budget 36,507,222,016 with cgroup unavailable, not a hard aggregate memory limit. Normal failure exit; no process killed.


### Deferred RAM admission for Graph body copies

GraphBody now measures its original rounded class/bounce arenas and minimum read-descriptor extent against the canonical RAM range allocator before opening a weight port, allocating an arena or posting a Move. A refusal retains the same admitted directory/Instance/read plan and exposes the existing ram_demand signal. The Graph owner asks the same Retained table to park/reclaim an idle native body, then retries; no victim still follows the original Capacity failure. Retry resets only unallocated planning counters and obeys the original 120 s body deadline. Arena allocation uses the same rounded requests as the query. Optional cache allocation and its original 4 GiB reserve are unchanged. This is an instantaneous physical-range query, not an atomic future reservation or an object-record-capacity guarantee.

A fork also leaves graph_model unset in its private frame: graph_model() constructs this Instance's mutable cache/binding context through the existing Factory, instead of reusing the parent's context. Immutable directory/source pins remain shared. Hardware qualification of the Graph copy's independent alias mappings and full pressure retirement remains open.

CPU regression uses a real 12 GiB ObjectMemory with an idle 8 GiB body blocking the same ordered arena requests; three admission attempts leave live stats unchanged, the actual large allocation refuses, then freeing that original body lets every planned arena and descriptor allocation succeed. Overflow and original 2 MiB rounding are covered. Target passes (6.201 s including compilation); final 484 kernel tests pass (2.507 s including compilation, 1.34 s running), freestanding core/models kernel checks pass (1.943/3.198 s), AS 8 GiB each, canonical target. Logs: `/workspaces/modelos/jobs/graph-body-pressure-host-r1`. These CPU checks do not prove Flash copy activation or six-model SLO. Next is one unchanged standard Azure6 run; no output localization or performance optimization.


### Azure6 r5 driver refusal before guest creation

The detached r5 driver rebuilt the correct three-Image carrier (20.467 s) and its actual dry-run passed (0.048 s), but the generated driver retained r4's job output path. The standard entry refused the existing r4 directory with FileExistsError in 0.318 s; no r5 job or guest was created and the existing r4 raw data was preserved. The r5 driver record and logs remain in the lane directory, 04:17:51.675–04:18:12.508 UTC. The next driver uses the fresh `/workspaces/modelos/jobs/bench-headline-azure6-modelos-r6` path, verified in the actual Python job assignment, and retains the same frozen configuration and shared build transaction. Graph RAM admission from `361aae39` still awaits hardware qualification. No result row or latency/SLO number is attributed to r5.


### Azure6 r6: Graph RAM wait reaches real native retirement, then refuses

`bench-headline-azure6-modelos-r6` on `e3a0054e`: driver 04:30:27.244–04:31:12.166 UTC; selected build 20.506 s, actual dry-run 0.046 s and standard run 24.369 s. The original three Images and native copies 4/5 become Ready. Flash copy 6 now waits on RAM admission and causes native copy 5 to park and shed its Body: RAM free rises from 0xae9efab0 to 0x491e16a88 (19,627,338,376 bytes). The next Graph body pass still refuses with Execution Capacity (2), site 0. The log does not identify which requested extent or allocation failed, so this does not establish whether aggregate RAM, contiguous geometry or descriptor admission caused the final refusal.

No trace segment completes; all 246 arrivals, token lengths and SLO settings stay frozen. Numerical references remain unavailable; no latency/SLO number is attributed to setup. Peak tree RSS 34,533,543,936 bytes, guest 34,465,587,200 and host 71,135,232; watchdog budget 36,507,222,016 with cgroup unavailable, not a hard aggregate limit. Normal error exit, no process killed. All raw logs, source enumeration/copies, driver, done/perf-done, memory and placement-receipt remain under the job. Graph body allocation and its pressure lifecycle remain the next function item; parallel unit-state isolation has its separate completed report.


### Graph mandatory arena allocation order and exact refusal stages

The Graph body had another avoidable admission failure: it queries and allocates the program arena before the much larger tensor arena. In a real ObjectMemory fixture with an 8.5 GiB gap and a separate 512 MiB gap, a 104 MiB program allocation consumes the only tensor-sized gap, then the original 8.5 GiB tensor allocation refuses despite a fitting placement. The new regression exercises that actual failed allocation, not just a size comparison. Querying and allocating the unchanged class requests largest-first succeeds for every arena and read descriptor, without changing free bytes during the query or after final retirement. Class indices, source/alias offsets, metadata sizes, cache limits and model state remain unchanged. Weight-disk queue records are also allocated after mandatory arenas so those small allocations do not split the admitted gap. This fixes that functional fragmentation case; it is not yet proof of r6's particular final refusal.

A body failure now records the real failing admission site: 50 means a still-pending mandatory RAM plan (detail=largest currently aligned free gap, span=largest requested extent, extent_bytes=actual free RAM); 51 is the range query's original Memory error; 52 is weight-port setup; 53–56 identify the original arena class and Memory error/request/free bytes; 57 identifies read metadata. Graph failure lines also report actual RAM/all Object counts and the original table capacity. Waiting, leases, MMU fences and Capacity handling do not change. These are normal setup/refusal receipts, not output comparison or GPU debugger instrumentation.

The five Graph-related host tests pass (2.458 s including compilation); final 487 kernel-feature tests pass in parallel (2.433 s including compilation, 0.89 s running) and freestanding core kernel check passes (2.471 s), AS 8 GiB per process, canonical target. Raw checks are under `/workspaces/modelos/jobs/graph-arena-order-host-r1`, earlier receipt-only checks under `graph-admission-refusal-host-r1`. The next unchanged standard Azure6 run uses fresh r7 paths; r6's exact cause and the Graph copy's alias/lifecycle qualification remain open. r6's free-RAM decimal is corrected here to 19,627,338,376 bytes, matching the retained 0x491e16a88 log.


### Azure6 r7: contiguous Graph RAM, not record capacity

`bench-headline-azure6-modelos-r7` on `c3e48370`: driver 04:43:26.230–04:44:11.034 UTC; selected build 20.584 s, actual dry-run 0.043 s and standard run 24.177 s. Original three Images and native copies 4/5 become Ready, Graph copy 6 registers and causes native copy 5 to park and shed RAM. Its next pass fails at site 50, before weight-port setup: largest mandatory arena 8,512,339,968 bytes, largest aligned gap 5,368,709,120 bytes and total free 19,627,338,376 bytes. There are 104 RAM Objects and 418/682 Objects overall. The precise refusal is contiguous geometry, not an exhausted Object table; largest-first prevents its own fragmentation case but cannot create a missing larger physical gap. The current pressure selector excludes the still-resident original Graph body, which retains its class arena.

No trace segment finishes, so no qualified TTFT/TPOT/SLO; references remain unavailable. The frozen 246 arrivals/lengths/settings stay unchanged. RSS peaks: tree 34,528,243,712 bytes, guest 34,459,500,544, host 69,197,824; watchdog 36,507,222,016 with cgroup unavailable, not a hard aggregate limit. Normal failure exit, no kill. Raw guest/copies/source enumeration, driver, done/perf-done, memory and placement-receipt remain under the job. The next function step is Graph pressure retirement and wake on the same original Image/Step/reader mechanisms.


### Graph pressure park, body retirement and cold wake

Graph Instances now participate in the original idle pressure path. Ready neighbours with overlapping declared bank aliases are drained and parked through the Engine's existing placement request. Code/Resources/Acceptance retire first, then each Residency Mapping and VA retires through its actual MMU Step. The owner now transfers all Graph bank/cache/program VRAM Objects into Completed, so their original allocations are released after those aliases, rather than losing those owners when the initial stage finishes. A normal retained Graph park keeps its existing banks; pressure also retires Graph body arenas/cache/read metadata and the Expert tier's own RAM. Borrowed staging ranges stay with their actual Body owner.

A pressure-evicted Graph wake returns the same admitted Image and detached channel to the existing initial/runtime activation owner. That owner reconstructs the Graph pipeline for the same registered Instance and binds using its actual reactivation ticket. No ready state is published before Acceptance and the original Step proof. Captured-address conflicts wait for a live neighbour to drain within the original body deadline. A failed restoration marks the real Instance failed and retains the refused stage owners. Staging mappings use the existing object-aware VA reservation so a retired small-page directory does not force a multi-GiB staging Object into 4 KiB leaves.

Read-only physical ModelDisks now have one canonical source cache shared by metadata, weights and copies. A source is brought up once; repeated opens fork the original Reader, retain one admitted disk Object/domain and preserve its exact source pins. Failed namespace admission retains the already opened controller for retry. Weight lanes use those read-only ports with the existing completion-owner arbitration; ports sharing a physical source wait for each other rather than resetting rings or consuming a foreign completion. Writable cache authority is unchanged. The model returns its idle weight reader before pressure frees its frame; that reader's scratch, extent metadata and pins retire explicitly after all original commands drain. The physical source stays retained once for the guest lifetime.

Graph model contexts are private. Forks pin immutable Image metadata, not the parent's mutable context. After all typed model views and returned transports retire, concrete context destructors run before the original frame releases. The Expert tier checks live held-slot states; its cumulative hit receipt is not a live reservation count. A common original-RAM retirement helper preserves a refused owner/pin for recovery. Host stage tests use the existing host/guest alias convention instead of a kernel direct-map address in a host process; production alias bounds and the one canonical allocator remain unchanged.

CPU validation: source reuse regression passes; real Expert RAM retirement refuses while a slot is held, then frees its original chunk/table and preserves a separate borrowed owner; the Graph Image placement contract now covers repeated park/wake with pending fences. Final 489 kernel-feature tests pass in parallel (2.202 s including compilation, 0.78 s running), 460 default tests pass (2.258 s including compilation, 0.19 s running), freestanding core/models checks pass (2.025/3.204 s), AS 8 GiB each, canonical target. Initial missing LANES/private-helper compilation failures are retained with the final logs in `/workspaces/modelos/jobs/graph-pressure-host-r1`. These are host ownership/contract tests, not proof of Graph MMU teardown and cold wake on hardware. One unchanged standard Azure6 r8 follows; no trace, token budget, SLO threshold, benchmark setting or output comparison changes.


### Azure6 r8: copies complete, full arrival replay exposes cold-wake failures

`bench-headline-azure6-modelos-r8` on `36880a95`, driver 05:09:31.387–05:21:53.586 UTC: sole build 20.553 s, actual dry-run 0.058 s, standard run 721.588 s. All three original Images and three private copies register and bind; Flash Instance 3 really parks and releases its Graph backing so Instance 6 binds. The unchanged 246-arrival trace runs through its entire 580.614207 s source-compressed window. 139 requests complete with 32,290 output tokens; 107 fail or are short. Numerical references are unavailable; no output localization.

| Traffic identity | Completed/offered | SLO/offered (500 ms TTFT, 30 ms TPOT) | 100 ms tier/offered |
|---|---:|---:|---:|
| flash-copy0 | 0/65 | 0/65 (0.00%) | 0/65 |
| flash-copy1 | 0/11 | 0/11 (0.00%) | 0/11 |
| qwen3-0.6b-copy0 | 69/70 | 66/70 (94.29%) | 20/70 |
| qwen3-0.6b-copy1 | 70/70 | 68/70 (97.14%) | 23/70 |
| qwen3-8b-copy0 | 0/17 | 0/17 (0.00%) | 0/17 |
| qwen3-8b-copy1 | 0/13 | 0/13 (0.00%) | 0/13 |

Overall SLO is 134/246 (54.47%); six Instances do not meet 99%. Native 8B Instances 2 and 5 fail during cold Upload with Capacity (2), while Graph 3 fails and Graph 6 remains restoring at the final profile. These are unresolved function failures, not a reason to change the trace, model count, lengths, memory budget or SLO settings. The 0.6B rows alone cannot establish heterogeneous capacity. Dispatch p99.9 is 4,040.502 us and is reported unqualified by the existing client.

The client preserves `requests.json` and all 246 raw observed rows, but its missing-first-token percentile is Infinity. Strict `perf-done.json` serialization consequently raises ValueError and the outer worker reports FileNotFoundError for that missing envelope, incorrectly saying no segment finished. No successful envelope or qualified overall benchmark is claimed; result saving needs to retain these failures as null/unavailable timing plus their failed counts. Peak tree RSS is 34,545,852,416 bytes (guest 34,435,862,528; host 110,231,552), watchdog budget 36,507,222,016 with cgroup unavailable, not a hard aggregate limit. All raw guest/copies/observed/profile/driver/memory and placement-receipt remain in the original job. No process killed.

The load generator now emits null when the nearest-rank timing is infinite, retaining the missing offers in the percentile rank and original SLO denominator. It explicitly reports requests_without_first_token; r8 has 106, with one additional short stream among its 107 failures. It does not filter timeouts into apparently faster percentiles. Strict JSON output is enabled at the client. A regression covers mixed and all-missing responses through the real strict atomic result saver, preserving failed counts, model SLO and pass_=False (1 host test, 0.001 s). `perf-recovered.json` reconstructs the measured r8 summary from preserved raw evidence; original done/requests files remain untouched, no GPU rerun or successful hardware qualification is inferred.


### Cold Upload admission after the Azure6 replay

A cold retained Upload previously queried aggregate free/largest bytes, then fell through to construction if no idle victim could be selected in that pass. In r8 Instance 2's refusal logs only 0x3796e3000 free VRAM while another 8B wake already owns its targets. Absence of an immediately idle victim does not make that allocation fit. A pending cold owner now retains its original Image/channel and retries actual pressure instead of constructing a known nonfitting Upload. The constructor boundary repeats the same query after Body progression, since another allocation may have occurred during that pass. Demand now uses the original ordered RangeAllocator query with both actual 2 MiB alignments, rather than aggregate/largest approximations. No budget, benchmark setting, new allocator, synthesized completion or readiness change is introduced.

The Upload's target/command/source VA reservations also use the existing object-aware broker. Ordinary first-free VA can reuse a retired small-leaf directory and force a large tensor to consume small-page metadata; the original MMU topology-aware query avoids those directories without replacing retained PTEs. The regression now exercises both the earlier 128 MiB payload and a 16 GiB tensor in a 32 GiB pool: naive placement really refuses, object-aware placement maps with 2 MiB granules, live neighbour stays mapped, and actual unmap/VA retirement restores all physical bytes. Normal upper-level directories for a 16 GiB map are counted, rather than incorrectly expecting the 128 MiB fixture's zero additional directories. The initial two fixture assertion failures and final pass remain in `azure6-cold-admission-host-r1`.

A second real-allocation regression shows raw free/largest bytes accept a plan whose alignment padding makes its two targets fail. Ordered demand changes no live stats, then clears after the original blocker is actually freed, and both target allocations succeed. Upload Memory error and Object count are added to placement failure receipts; Graph Residency frame admission records its original Memory error, requested frame bytes, part count, actual Objects and free RAM. The latter is diagnosis of the still-open Graph cold-wake refusal, not a claim that it has been fixed. Hardware qualification remains open and the next run preserves all original Azure6 settings. Output comparison remains stopped.

Final CPU confirmation: 490 kernel-feature tests pass in default parallel execution (2.242 s including compilation, 0.78 s running); 460 default tests pass (0.245 s including compilation), freestanding core kernel check passes (2.051 s), AS 8 GiB per process and sole canonical Cargo target. Logs are retained under `/workspaces/modelos/jobs/azure6-cold-admission-host-r1`. These checks establish demand and mapping ownership, not completed 8B/Flash cold-wake traffic on hardware.


### Azure6 r9: complete replay saved, concurrent cold backing still fails

`bench-headline-azure6-modelos-r9` names `defd2187` plus the preserved peer `models/src/flash/runtime.rs` patch captured in its source receipt. Driver 05:32:04.887–05:44:49.368 UTC, 19.730 s before the shared build transaction, selected build 14.925 s, actual dry-run 0.046 s, standard run 729.779 s. All three runtime copies bind and the unchanged 246 arrivals replay; strict perf-done.json now saves successfully with pass_=False. 70 requests complete, yielding 14,599 tokens; all 176 failed offers have no first token and remain in the SLO denominator. References are unavailable.

| Traffic identity | Completed/offered | Original SLO/offered | 100 ms tier/offered |
|---|---:|---:|---:|
| flash-copy0 | 0/65 | 0/65 (0.00%) | 0/65 |
| flash-copy1 | 0/11 | 0/11 (0.00%) | 0/11 |
| qwen3-0.6b-copy0 | 0/70 | 0/70 (0.00%) | 0/70 |
| qwen3-0.6b-copy1 | 70/70 | 1/70 (1.43%) | 0/70 |
| qwen3-8b-copy0 | 0/17 | 0/17 (0.00%) | 0/17 |
| qwen3-8b-copy1 | 0/13 | 0/13 (0.00%) | 0/13 |

Aggregate SLO is 1/246 (0.41%), not a successful capacity point. Native 8B copy 5 and 0.6B original 1 fail in Upload with Capacity (2) and no Upload MMU error. The failure line does not distinguish Body RAM admission from Upload private RAM admission; it does not report a target mapping failure. Graph 3 cold activation reaches the existing body deadline (Quarantined 5, site 50): mandatory contiguous arena 0x1fb600000 bytes against largest 0x140000000, free 0x3f9d406d8, RAM Objects 156, total Objects 620/682. Graph 6 remains Ready with four live requests; 8B original 2 is restoring. Native retained owners concurrently start cold Bodies alongside the shared Graph pipeline, holding partial backing; copy 4 parks/evicts 55 times and wakes 54 times while larger requests remain stalled. These are function failures, with original trace, budgets and thresholds unchanged.

Peak tree RSS is 34,534,457,344 bytes (guest 34,441,932,800; host 107,401,216), original RSS watchdog rather than hard aggregate containment. All raw client rows, strict perf-done/done, profile, guest, source patch, copies, memory and driver remain under the job. No job killed. The public function-check message still says no segment finished despite the preserved 70 completions; it is not the measurement result. Next is one shared cold activation pipeline for both native and Graph Images; warm retained wake remains on its existing path.


### One cold activation pipeline for native and Graph Instances

Fully evicted native Instances now hand the same admitted Image, registered Instance, detached channel, placement ticket, next serial, grown token capacity and any original ReservedState to the existing cold activation Owner. Previously only Graph used that handoff; each native retained slot independently reconstructed its Body and Upload beside it. That allowed partially reconstructed large models to consume one another's staging RAM. The common Owner's occupied Image slot now prevents a second cold handoff until it saves the first completed activation. Retained no longer reconstructs a fully evicted native Body. A normally parked Image whose backing is retained continues its existing warm path.

The native Upload takes that original detached channel rather than requesting an additional compute view. Resources construction and its demand query both retain the original capacity and reserved backing, instead of reverting a grown Instance to its default capacity. Acceptance binds using the existing real reactivation ticket, and a failed stage continues to own its refused backing. No extra activation Step, allocator, model namespace, copied payload or fabricated completion is added.

Known nonfitting cold Upload/Code/Resources/Acceptance demand keeps its stage unstarted while real idle pressure progresses; lack of an idle victim in one pass is not permission to construct a known nonfitting allocation. Body RAM admission similarly lets existing live work drain while its original 120 s Body deadline continues to apply. This does not change the benchmark's request, arrival, memory or SLO configuration. Successful per-model traffic on hardware remains to be shown.

The new host regression uses actual charged Image frames, real registry Instances and CPU-backed original Channel transports. Two native Instances are retained then post real restore tickets. One enters the original cold Owner; another prepare pass cannot consume the second Image while the first occupies it. Both stay Restoring, never Ready, while their original channels, source tokens, request tickets, next serials and 32,768/16,384-token capacities remain intact. The fixture explicitly does not run or claim completed GPU stages. Initial full-suite execution caught its leftover registry Entries affecting a later boot fixture; cleanup now drops only unbound, zero-live, no-step host fixtures and releases their original Entry/workspace before SERIAL unlock, including unwind. That helper is cfg(test) only; production registration and retirement rules are unchanged. Initial failure and final logs stay in `/workspaces/modelos/jobs/shared-cold-pipeline-host-r1`.

Final CPU confirmation: 491 kernel-feature tests pass in parallel (0.828 s including invocation, 0.79 s running), 460 default tests pass (1.356 s including compilation), freestanding core kernel check passes (2.080 s); each process AS 8 GiB, sole canonical Cargo target. These tests qualify ownership and handoff only; the next unchanged standard Azure6 run checks actual cold activation, Flash drainage and each per-model completion/SLO fraction.


### Standard replay reporting after a failed adapter

The public benchmark command now prints a replay's actual saved completion and per-model SLO rows from its measurements/perf-done envelope, including zero-completion models, even when the outer adapter reports failure. It previously sent every run to the witness-segment formatter and called a 70-completion replay no segment finished. Pass/fail, calculations, raw data, witness formatting, reference comparison and all benchmark settings are unchanged. A read-only replay of r9's saved envelopes now prints FAIL 70/246, all six logical rows, SLO 1/70 for its 0.6B copy and zero for the other rows, mismatch unavailable. Three focused reporter regressions and the missing-first-token strict JSON regression pass (4 host tests, 0.001 s). No GPU measurement was repeated to obtain that report.


### Azure6 r10: Flash compilation refusal precedes the stalled replay

`bench-headline-azure6-modelos-r10` on `3b90bb1a` (only peer results-index changes in its source status): driver 06:01:41.378–06:14:45.214 UTC, 38.997 s before the shared build transaction, sole build 14.946 s, actual dry-run 0.048 s, standard run 729.845 s. All three runtime copies bind. The unchanged 246 arrivals replay, but no request returns a first token or completes; all six logical completion/SLO fractions are zero (0/70, 0/17, 0/65, 0/70, 0/13, 0/11), 0 output tokens. 234 responses time out before HTTP status and 12 after HTTP 200. References remain unavailable, including for this zero-completion run; no successful capacity point is claimed. Strict perf-done and the public replay formatter preserve these failures.

The earliest model failure is `ROLE_GRAPH_ROUND compile_refused template=2 qmds=0x82d pushes=2 rows=8 descriptors=0x102c800 push_words=0x3e3b`, followed by prepare_error site=4/code=2, Engine submit_error code=0 and pass_error 5 then 3. This is a compilation refusal before a prepared/fenced Graph round, distinct from the prefill round's uncompleted GPU wait reported in other Flash jobs. The Flash/Sequence writer receives these exact facts; this lane changes neither its runtime nor packet emitter. Registry profile ends with Flash copy 6 failed/live=1, native original 1 quiescing/live=11, the remaining four restoring.

The new shared cold Owner does restore native Instance 1 through Body, Upload, Code, Resources and Acceptance, preserving its registered ID. It then starts native Instance 2 and completes its original 16.57 GB Body reads. No second cold Body starts independently in Retained, but the pipeline subsequently waits for physical room while failed/live neighbours retain their backing; Instance 1 also reserves growth to 16,384 tokens. This does not demonstrate completed heterogeneous traffic or a successful 8B cold wake, and no memory is freed merely because the other Instance is failed. The next independent confirmation uses the already committed native pressure fixture on the changed cold pipeline while Flash compilation is repaired in its own lane; the frozen Azure6 settings are unchanged.

Peak tree RSS 34,537,422,848 bytes, guest 34,432,937,984 and host 107,225,088; original watchdog with cgroup unavailable, not hard aggregate containment. All raw guest/copies/source receipt/246 observed requests/profile/strict perf-done/done/memory/driver and placement-receipt remain under the job. Normal failed exit, no process killed.

A reference-availability accounting fix follows r10: when no stream completes, complete-only missing-reference count is0 even if every offer has no reference. The client now separately counts offered_reference_unavailable and keeps offered mismatch/reference-qualified SLO unavailable for those offers, rather than reporting fabricated0 agreement or false qualified SLO. Actual completion and unqualified SLO numerators/denominators remain unchanged. Known-reference timeouts still retain their existing0 agreement and failed SLO. The host regression distinguishes both cases; four summary/reporter tests pass in0.001s. Original r10 raw files remain untouched and its reference result is unavailable.


### Canonical state copy planning in Memory

The checked CopyPlan implementation now lives once in `os/memory/state/transfer.rs`. Prefix snapshots import it directly; `gpu::checkpoint` is a four-line import facade for existing model/program bindings, preserving the same Mapping types without a second implementation. Image park/wake no longer has a raw-address DmaCopy encoder: its local/KV/native-metadata geometry becomes canonical Regions, validated against actual fenced Mapping owners and the retained RAM mapping by that same CopyPlan. Physical Object-offset aliases, payload/release separation, byte bounds and descriptor capacity are checked before unpublished copy descriptors are written.

The original command shapes are preserved. Image state uses its existing 2 MiB chunks and serial CAB5 batch, prefix snapshots keep their existing 1 GiB bound and pipelined batch. Memory adds no allocator, device loop, completion source, model codec or state publisher. Image Resources still owns the original RAM backup, map/VRAM retirement and exact park/wake Step; logical prefix Versions still publish through their original snapshot fences. This is shared state movement planning, not a performance change or a second tier.

The canonical host regression saves three regions, waits for its actual emulated Step completion, clears emulated device contents and restores every byte through the same plan. Genuine PageTables/ObjectMemory Mapping pins back those addresses; an accepted transfer is never treated as the completion proof. A second regression preserves 2 MiB/4 KiB/2 MiB split geometry and serial word count, retains the prefix's original 1 GiB/pipelined path, and refuses short descriptor storage or release/payload aliases before writing the descriptor sentinel. Image tests retain only resource geometry checks. Initial test compilation failures (wrong Node/Step import and DmaCopy lacking Clone) and final logs remain under `canonical-state-transfer-host-r1`.

Final CPU confirmation on the shared checkout: 493 kernel-feature tests pass in parallel (0.787 s including invocation, 0.75 s running), 463 default tests pass (3.411 s including compilation, 0.15 s running), core/models freestanding kernel checks pass (2.006/3.401 s), AS 8 GiB per process, sole canonical Cargo target. Concurrent peer commits account for the complete checkout's test count; only this lane's paths are committed here. Hardware state-copy qualification and the new shared cold native pipeline are tested next using existing functional probes, while the Flash compile/round repair remains with its writer. Frozen Azure6 arrivals/settings remain unchanged.


### Native cold activation and canonical state transfer: hardware confirmation

Two unchanged functional probes pass on the sole two-native-Image carrier, built once under the shared build-submit lock. Driver `native-state-confirm-r1` ran 06:41:48.506–06:42:45.528 UTC on November 20: build 15.022 s, both actual public dry-runs passed, pressure boot 28.960 s, retained-state boot 12.854 s. Both source receipts name `d2ec24fd` and preserve concurrent, uncommitted peer diagnostics in Flash runtime and GPU program/sequence; this is not a pristine commit-only measurement. All original receipts and logs remain under their job directories.

`many-model-pressure-r4` completes four HTTP 200 streams of 128 tokens each (512 total): original 8B Instance 2, private copies 3 and 4, then the same original Instance 2 after actual cold activation through the shared Owner. Registered weights total 50,337,671,168 bytes against 34,359,738,368 bytes VRAM before state/modules. The client never parks or unloads. Four actual idle-pressure parks and four RAM evictions release the original 0.6B and three 8B Instances in succession; Instance 2 binds again and ends Ready/live=0. Numerical references are unavailable, so mismatch rates remain unavailable. Peak tree RSS is 34,459,402,240 bytes (guest 34,422,706,176; host 58,347,520). This qualifies native pressure and cold handoff, not six-model heterogeneous capacity or Flash service.

`qwen06-canonical-state-r1` completes 128 tokens before and 128 after ordinary park/wake of the same Instance; each mismatch rate is 0/128. Actual completed save Step 0x8a and restore Step 0x99 each copy 1,009,033,216 bytes through the common Memory plan: 54.572345 and 23.451219 ms respectively. Charged backup RAM is 1,010,827,264 bytes. Park retains 30 modules (146,800,640 bytes) and the original Body RAM. Wake owner intervals are Prepare 2.632798 ms, Upload 51.440660, Code 5.024350, State 29.241826, Acceptance 9.209714, Bind 1.495139: total 99.044487 ms. These intervals include scheduling/poll/logging gaps, not pure device DMA. The additional resident 8B on this carrier prevents a paired performance comparison with older 0.6B-alone runs. Peak tree RSS is 34,461,265,920 bytes (guest 34,424,426,496; host 60,526,592).

Both probes retain the original 32 GiB guest, 20-vCPU mode, deadlines, lease and RSS watchdog; no hard aggregate containment is claimed. These are changed-scope function confirmations, with no output localization or benchmark-setting change. Azure6 remains open: its last complete replay has zero completions after Flash's compilation refusal, now explicitly assigned to the Flash/Sequence writer in the 06:45 supervision entry.


### Failed compute remains quarantined without repeatedly aborting the owner pass

After Azure6 r10's Flash submit refusal, its Instance is Failed but deliberately retains its Flight. The compute-loop adapter nevertheless requested poll_step every subsequent pass. That operation accepts only Ready/Quiescing and immediately returns State for Failed, aborting visits to later Instances repeatedly. The adapter now asks for compute/admission/cancellation polling only in states poll_step actually services. The original failure is still returned; no Flight, Request, mapping, channel or backing is cleared, and no uncertain fence is declared complete. Placement/activation continues through its existing Image owner.

The regression uses three actual Image Instances and their original charged workspaces. One submit fails and quarantines its batch; a second already has a completed Step on a distinct declared channel, while the third shares the failed channel. Across two passes, the second publishes and posts again, the third cannot post, and every failed Instance accounting field and its outstanding Flight remain unchanged. Repeating with the failed channel unknown (-1) permits draining the already-fenced event while blocking every new submission. The test fails on the old needs_poll contract. Initial fixture compilation and an insufficient two-token fixture budget were corrected forward; all logs remain in `failed-instance-poll-host-r1`.

Final scoped regression passes; full parallel kernel suite 494/494 passes (2.731 s including compilation, 0.77 s running), default suite 464/464 passes (0.194 s including invocation, 0.15 s running), freestanding core kernel check passes (2.262 s); AS 8 GiB per process, canonical Cargo output. This demonstrates compute-loop isolation on host, not a repair of Flash compilation or proof that all Azure6 models serve. The unchanged standard scene next measures that remaining behavior.


### Azure6 r11: window compilation succeeds, its first round never fences

`bench-headline-azure6-modelos-r11` uses `438db7cd`, including the Flash writer's `f13ca6ed` window-kind correction; source status contains only peer results-index changes. Driver 06:54:46.199–07:07:26.292 UTC on November 20, 15.808 s before entering the shared transaction, sole build 14.957 s, public actual dry-run 0.043 s, unchanged standard run 729.285 s. All three runtime copies bind and the unchanged 246 arrivals replay over the original 580.614207 s window. No request receives its first token or completes: zero output tokens and completion/SLO fractions 0/70, 0/17, 0/65, 0/70, 0/13, 0/11 for 0.6B original, 8B original, Flash original, and their respective copies. All reference-dependent rates remain unavailable (246 offered references unavailable). 231 timeouts precede HTTP status, 15 follow HTTP 200; strict perf-done and all observed request rows are preserved. No latency or successful capacity point is claimed.

Unlike r10, there is no compile refusal, placement failure or engine error in the guest log. Flash Instance 6 prepares window template 2 at t=0x5384eb2f7 with 0x84d kernels, 0x104 copies, 0x1789 words and two roots. Serial 1 never fences: at 16 million passes it still has completed=0/flight=1, release 0x10500000001 and all three flags zero. Filler requested/filled/progress remain zero, reads=0x81. This is the restored window path, distinct from the prefill 0x1422-kernel stall; these exact facts are handed to the Flash/Sequence writer without modifying its files.

The shared cold Owner completes native Instance 1's activation and reads the original 16.57 GB Body for Instance 2. The final registry has Flash copy 6 Ready/live=4, native original 1 Quiescing/live=11, the remaining four Restoring. It does not expose repeated State errors after quarantine (none occurs in this run), and the independent hardware native pressure/state confirmations remain separate receipts. Heterogeneous service is still open. Peak RSS is tree 34,533,425,152 bytes, guest 34,441,768,960 and host 106,532,864, using the original watchdog with cgroup unavailable; not hard aggregate containment. No process is killed, no settings/corpus/SLO/reference is changed, and all raw files remain under the job.


### Original agent-trace HiCache baseline: one completed standard replay

`bench-agent-trace-qwen-0_6b-sglang-hicache-codex-r1`, driver label `agent-trace-hicache-r3` following the two older pre-Ready failures, completes on `82e42355`. Driver 07:12:49.221–07:16:00.856 UTC on November 20; actual public dry-run passes, standard command takes 191.597 s including setup. The existing committed configuration is unchanged: original BF16 Qwen3-0.6B, context 8192, stock SGLang 0.5.23 HiCache with page64 and installed memory-aware host-pool defaults, no storage backend. Sixteen original constructed SWE-smith turns, 2084–2560 inputs/64 outputs, arrivals 1.5 s apart at scale1; original per-row untimed references and one timed replay with its original flush/cache behavior.

All 16 timed streams complete, 1,024 output tokens, mismatch rate 0. Original SLO and 100 ms tier each count 15/16 (93.75%). TTFT median/P99 63.236182/1093.343981 ms; TPOT median/P99 1.575073/1.701605 ms. Arrival window reported23 s. These are one baseline replay, not three stock private Instances or a disk-hit experiment. Server logs retain the actual cache configuration, prefill cached-token counts and batch/running-request observations; no undocumented storage-hit count is inferred. Peak tree RSS 36,119,228,416 bytes (guest 34,646,020,096; host 1,476,739,072), original watchdog budget36,507,222,016 bytes, cgroup unavailable; not hard aggregate containment. All reference/replay/client/server/done/driver/memory raw files remain. Both old pre-Ready failures remain separate zero-request receipts. The 07:15 coordinator correction puts native/Graph Body and activation unification inside number1 now; subsequent baseline work is deferred to that order.


### Number1 Body unification: one actual transfer lifecycle and one Body stage

The 07:15 correction places this work inside the many-model function. Native and Graph metadata now project into one `Body::new` entry and one bounded advance loop. The separate poll_native/advance_native and poll_graph paths are removed. Native owned pieces and Graph arena aliases share Move planning, original-device completion, exact drained-node validation and target-object/rounded-span checks. Native staging still admits one original piece ahead; Graph preserves its admitted alias geometry, bounded zero fills, original weight lanes, disjoint sector grouping, neighbour restoration and bounce-to-cache placement. No additional allocator, device loop, fallback layout or deadline is introduced; the original 120 s deadline and original owners remain through uncertainty. The contiguous mandatory Graph arena remains its declared admission requirement; this does not claim it can fit a fragmented gap that is too small.

The activation owner now has one Body stage, not a native and a Graph body stage. It asks for alias clearance before that same stage, polls once, reports source-specific result fields, and uses one pressure/error path. Graph's remaining result projection only reports loaded banks and hands back its original weight reader; it does not drive another Body loop. Native module payload validation and its original completion logs remain after all reads drain. Stage-progress accounting follows the removed duplicate stage. Upload/residency projections and the Image-to-engine registration/publication boundary remain open parts of the same ordered task; this commit does not claim the entire activation merge is complete.

A new host regression backs both target forms with genuine charged RAM objects and Move plans. An emulated disk copies actual bytes under the original Step ticket. Pending and unrelated completed Steps cannot restore overwritten neighbours. Only the exact completed Step validates the target and preserves all 700 payload bytes; the alias case restores the original leading/trailing neighbour bytes. The fixture swaps/restores the canonical host pool while holding its original SERIAL lock, including unwind, so numerical fake RAM or dangling ranges do not contaminate later tests. Existing shipped load geometry, module ELF, grouping and real Graph RAM-admission regressions continue to pass. Initial compile failures (error-domain conversion, unsafe log calls, mock Move source accessor and the remaining old constructor caller) are fixed forward and retained in `body-unified-host-r1`.

Final full parallel confirmation: 495 kernel tests pass (2.624 s including compilation, 0.78 s running), 464 default tests pass (0.202 s including invocation, 0.16 s running); core and models freestanding kernel checks pass (2.232/3.286 s), AS 8 GiB per process and canonical Cargo output. These are host/compile confirmations. A changed-scope physical run will use the original native pressure request with the three-Image carrier to verify Graph Body admission and native cold activation without depending on the separately stalled Flash execution round. Full Azure6 follows the remaining function pieces, with its frozen settings unchanged.


### Image registration is returned to Engine as parsed facts

Image activation now returns a Registration outcome containing the original pinned metadata's description/name/codec, admitted source, optional runtime operation and existing Instance identity. The existing engine boot pass consumes it in `engine/image_activation.rs`: Engine publishes the source, registers the codec and uses the original loading/create_from_image path. Its reply returns the actual registered ID to the same Image, which hands its original reader into the common Body constructor. This is not a new registration table, activation loop or Ready receipt. Root activation, runtime copies and cold reactivation retain their previous distinctions; cold reactivation preserves its ID and performs no codec creation. Graph continues using its own tokenizer part, with the same existing fallback. Model identities, capacities, policy and actual fences are unchanged.

The old native/Graph initializer branches collapse to one metadata poll, one returned outcome and one same-reader Body handoff. No server::register_text or loading publish/register/create_from_image call remains in os/image. Other Image lifecycle registry access, loading queue service, binding publication and prefix-medium rotation remain open pieces of review step6 and are not described as finished. Body upload/residency projections also remain in the ordered unification task.

Host confirmation on this next step: existing actual registry tests cover root/copy/load identities and Activating-before-fence behavior; the full495 kernel suite passes (2.659 s including compilation,0.76 s running). Core/models freestanding checks pass (2.006/3.316 s), AS8GiB, canonical target; `image-result-registration-host-r1` retains logs. This compile/host confirmation does not replace the next three-Image physical Body/registration/pressure probe. No healthy performance benchmark or numerical-localization run is repeated.


### Unified Body/registration physical probe: Graph load succeeds, fifth Instance stalls

`body-unified-pressure-r1` boots `8916d10b` with only peer results-index changes in its recorded source status. Driver 07:45:37.106–07:56:06.148 UTC on November20: original three-Image build20.893s and actual public dry-run0.071s pass, direct stock functional boot608.077s fails at its original deadline. The original8B and first runtime8B copy (Instance4) each complete128 tokens,256 total. Second copy5 returns HTTP200/SSE headers and no token, then times out; original8B reload is not reached. Numerical references remain unavailable. Both runtime loading operations actually reach Ready/live=0 before their requests; no registration/Body/placement/engine error is logged.

Graph Instance3 is created through the Engine registration outcome, drains0x83a common Body records (0x14ae7e420 logical bytes,0xf1 zero fills,0x391 weight loads), and reaches actual Graph Acceptance binding. The source-specific Body extent/alias path therefore has physical evidence, while the overall pressure function is still failed. Pressure really parks/evicts Graph3 and copy4 before copy5 completes Body/Upload/Code/Resources/Acceptance and reports queue2. Its predecessor copy4 used queue1. The inherited bootstrap provides two compute contexts followed by copy contexts; channel sharing's fallback currently considers every alias, so queue2 can be misclassified as a new Compute view. This is a source-level defect to reproduce/fix on host before another hardware probe; the receipt itself does not yet prove that causal repair.

Peak RSS tree34,468,102,144 bytes, guest34,430,607,360, host62,271,488; original watchdog budget36,507,222,016, no hard aggregate containment. Raw before/copy streams, controls, Source/Body/Acceptance logs, source receipt, done/memory and driver remain. Normal timeout completion, no process killed. No Azure6 settings, pressure inputs, model count budget or output comparison is changed.


### A fifth model must share a compute context, not an unused copy FIFO

The channel-role regression is reproduced on the host before the fix. Four original CPU-backed Channel objects inherit exactly two Compute and two Copy capabilities. Taking two originals and two additional compute views gives compute queues0/1 two views each while untouched copy queues2/3 have one. The old least-views fallback then chooses queue2 for the fifth model and constructs a software Compute view over that copy-only FIFO. This is the same queue number reported by the stalled physical Instance5; causal hardware confirmation follows, rather than being inferred from the host reproduction alone.

Channels now retains each actual inherited capability after its first view leaves. The fallback considers only original Compute slots, and share itself refuses a copy-only slot before allocating a pending table. The original copy context remains available to its copy owner. No model ordinal, priority or guessed capability selects the engine, and no device is reset or outstanding fence released. The test now obtains six compute views strictly from queues0/1, verifies the original copy roles/view counts and direct take, and proves that a refused copy-share allocates no bytes. Its canonical host memory fixture restores the table on unwind under the original SERIAL lock; raw pre-fix failures remain in `compute-role-host-r1`.

Final scoped regression passes in1.483s including compilation; full496 kernel tests pass in parallel (0.833s including invocation,0.79s running),464 default tests pass (1.357s including compilation,0.15s running), freestanding core check passes. This is a many-model channel-capability function fix. The next unchanged three-Image pressure probe must still demonstrate all four128-token streams, actual RAM/VRAM retirement and original8B reload. No Azure6 or baseline setting is changed, and the separate Flash program/window execution work remains with its writer.


### Actual compute-role fix: three-Image pressure probe completes all four streams

`body-unified-pressure-r2` on `f0e014cf` (includes `b17d745d`; source status only peer results-index changes) passes. Driver08:06:20.379–08:07:07.798 UTC on November20: sole three-Image build15.007s, actual public dry-run0.070s, stock functional boot32.341s. Same original pressure request, original32GiB/20-vCPU carrier with 0.6B,8B and idle Flash, same two runtime8B copies, deadlines and budgets. Original8B,copy4,copy5 and the same original8B after cold activation each complete128 tokens:512 total. References remain unavailable; no mismatch0 is fabricated.

Copy5 now uploads/executes on original compute queue0 rather than copy queue2. Original8B Instance2 binds again on queue1 and ends Ready/live=0; all other four Instances end Retained/live=0. Five actual pressure parks and five RAM evictions include the Graph backing. Graph3 again drains0x83a common Body records and binds through its original Acceptance, without submitting a Flash mathematical round. This provides changed-scope physical evidence for the common Body, Engine registration outcome, real compute capability selection, copy serving and native cold handoff. It is not a six-traffic-model Azure6 result, a Flash execution qualification, a largest-count/SLO capacity point or a paired performance claim.

Peak RSS tree34,478,772,224 bytes, guest34,441,273,344, host60,088,320; original watchdog budget36,507,222,016 and cgroup unavailable, not hard aggregate containment. All raw before/copy/reload streams, controls, source receipt, Graph/Native Body and binding logs, driver, done/memory and summary remain. No process killed, no reference localization or settings changes. Review step6 (remaining Engine lifecycle/binding/queue/prefix boundary) and closed-question observation cleanup continue next inside number1.


### 2026-11-20T08:16:18.714023+00:00 — Engine consumes source and creation outcomes

Image now returns catalogue source geometry, creation occupancy/completion and one stage-failure result; Engine alone selects/begins/completes/fails the original loading queue and publishes sources. Cold wakes take priority through the same owner, and an occupied failed owner continues retaining its accepted work while Engine refuses later queued creation. No second queue, registry, activation loop or worker was added. Registration retains the previous typed metadata handoff. A failed completion is not emitted repeatedly.

The actual cold-owner regression now injects a stage refusal with an opaque external operation ID: Image reports it once without consulting an Engine queue, retains both original Image frames/channels and grown capacity, and leaves both Instances Restoring rather than publishing Ready. Full kernel-feature library: 496 parallel tests pass (2.317 s including compilation, test runtime recorded in the log); freestanding core check passes in 2.132 s. Logs: `/workspaces/modelos/jobs/engine-image-queue-host-r1`. These are host checks; the upcoming hardware subset must confirm queued copies and source publication. Binding, lifecycle and prefix registry access remain open parts of review step 6. No benchmark, design, paper, output-comparison or Flash round changes.


### 2026-11-20T08:20:41.466016+00:00 — Engine consumes fenced Binding outcomes for load and wake

Initial/cold activation and retained warm wake now return a PreparedBinding containing the original Acceptance and exact completed resource Step. The existing engine pass consumes it, binds the registered Instance and enables its native prefixes before serving admission; Image finalizes its retained stages and activation timing only from the reply. The former Image bind_image helper and re-export are removed. A failed binding remains in its original Acceptance, and a refused retained placement stays charged. There is no additional worker, queue, activation loop or manufactured fence.

The actual Binding/Instance regression now uses this Engine consumer for both first activation and growth→park→reactivation. A stale wake ticket returns the same Binding (activation identity checked) with its inherited channel to Acceptance, leaves the Instance Restoring and performs no third runtime load. Device and activation fences in that host fixture are explicitly emulated. Scoped lifecycle case passes in 1.590 s including compile; full 496 kernel-feature tests pass in parallel in 0.837 s including invocation; freestanding core check passes in 2.031 s. Logs: `/workspaces/modelos/jobs/engine-image-binding-host-r1`. These are not hardware claims; the three-Image native pressure/copy/cold path and one original 8B warm park/wake will be checked next. Image lifecycle state changes and prefix service/rotation still access the Engine and remain open parts of review step 6; this slice does not claim the full boundary is done. No Flash round, benchmark setting, corpus, design, paper or output-localization change.


### 2026-11-20T08:27:21.057917+00:00 — Engine outcomes: pressure passes; warm attempt stops before activation

`image-engine-outcomes-pressure-r1` on 76065a3b completes all four native streams, 128 tokens each (512 total): original 8B Instance 2, runtime copies 4 and 5, and cold reload of the same Instance 2. All are HTTP 200 complete. Five automatic pressure parks and five RAM evictions occur; final original Instance 2 is Ready/live=0. Idle Graph Instance 3 completes the common Body (0x83a reads, 0x14ae7e420 logical bytes, 0xf1 zero fills and 0x391 weight loads) and its actual Engine-consumed Acceptance binding. No Flash computation request was submitted. Thus this subset confirms the new source/creation queue and initial/cold binding outcome handoffs on hardware; it is not the six-traffic Azure6 scene or a Flash serving/performance result. References are unavailable in pressure request-file mode (mismatch rate null).

The same detached driver then runs `image-engine-outcomes-warm8b-r1` on the same sole built Image, but its fresh guest stops before first request: ROLE_GPU_BOOTSTRAP_ERROR code=4, gpu_code=1, tape_offset=0x743a8ca, operation=5, address=0x25, value=0, expected_bytes=0x21. It never reaches model binding, park or wake; zero requests finish and no mismatch rate or wake duration exists. This is an unqualified warm attempt, not evidence of a binding regression. A scoped retry remains needed.

One locked build: 14.987186 s; pressure dry-run 0.074121 s / function 33.122379 s; warm dry-run 0.064082 s / pre-Ready failure 11.232286 s. Driver 08:23:40.172587–08:24:39.653485 UTC. Pressure peak RSS tree/guest/host 34,473,668,608 / 34,434,940,928 / 56,360,960 bytes; warm 34,472,714,240 / 34,434,383,872 / 97,603,584 bytes. The 36,507,222,016-byte RSS watchdog reports cgroup EBUSY, so neither is a hard aggregate memory-limit claim. Original 32 GiB/20-vCPU boot mode, 600 s deadline, original model disks/base and benchmark settings preserved. Actual source and input geometry are in each job, all raw evidence retained.


### 2026-11-20T08:31:17.264857+00:00 — Closed output-localization tools removed

Removed the logits/GDN debugger entry points and CLI/job/boot/placement hooks, six qwen3_5 head/stage/text/probe scripts and their exclusive tests. The three closed linear/FP8/prefill extraction producer configurations and active manifest entries were removed with their deleted producers; accepted serving/baseline settings, corpora and the six-Instance headline scene were not changed. Raw job inputs, generated historical scene records, captures, measurements and logs remain. Production `models/qwen3_5/capture.py` remains (19 production imports), along with the required native-failure GDB helper and GPU snapshot decoder. The failure observer now owns the unchanged sole-GPU BAR0 discovery helper, removing its dependency on deleted logits code. Generic source-control, request/cohort/reactivation, fault decoder and debugger ownership coverage remains.

73 scoped host checks pass in 0.703 s across request/placement, failure observation, GPU decoding, source-control, bench dispatch/lock, boot catalogue/cache/hardware and capture layout; changed Python and manifest TOML parse. The first broad invocation exposed two source-control mocks that depended on importing the removed head module; the generic module fixture now supplies its own module metadata and both pass. Three environment-sensitive cases remain outside the passing scope: the current peer-built carrier lacks the second Native text-catalogue binding required by one integration case, and two Flash report assertions expect earlier dated result rows (actual report cells are now `-`). A broader unchanged tensor-capture module also could not import torch in the host interpreter. Their failed logs are retained (`closed-observation-cleanup-host-r1.log`, `-r2.log`), not reported as a full-suite pass; final scoped log is `-r3.log`. No numerical localization was run and no runtime GPU arithmetic was changed.


### 2026-11-20T08:35:55.303844+00:00 — 8B park refuses retained state RAM before wake

`image-engine-outcomes-warm8b-r2` on 49cb0f9f reaches the actual 8B Instance 2 and completes its first HTTP 200 stream, 128 tokens. Reference mismatch: 74/128 = 57.8125%; recorded only. The accepted park then fails with ROLE_IMAGE placement_failed code=2 phase=state, before parked/activate/wake or a second request. Resources require local 0xd0000000 bytes plus KV 0x48200000 bytes and native metadata for their retained backup; RAM free at refusal is 0xce7f9a50 bytes. `park_state` directly allocates a single backup without asking the existing retained owner table for RAM pressure reclamation. It preserves the original owners on refusal, but the Instance becomes Failed rather than parking. This is a park admission defect, not a warm binding handoff result. It will be fixed through the existing idle-victim pressure path, with an actual-memory admission regression, before repeating the same scoped request.

Driver 08:33:12.408335–08:33:44.849859 UTC: sole three-Image build 15.087099 s, actual public dry-run 0.082214 s, function 17.271407 s. Peak RSS tree/guest/host 34,486,501,376 / 34,437,718,016 / 52,064,256 bytes; the 36,507,222,016-byte watchdog reports cgroup EBUSY, not a hard aggregate limit. Original 32 GiB/20-vCPU mode, model disks/base, reference case and output budget unchanged; no Flash math request or performance claim. Raw stage/controls/first SSE/error/guest/source/inputs/RSS remain in the job.


### 2026-11-20T08:40:26.353918+00:00 — Park defers scarce state backup RAM through existing idle pressure

The original retained-state RAM grant now returns pending on physical/metadata capacity refusal, preserving the live Resources state, source/pool views and detached channel. After commands have actually retired, the retained Image table derives this RAM demand from the original Resources phase/absent backup and asks its existing pressure selector for another idle victim, excluding the parked requester. Prefix, device and initial activation work continue on the same pass while a victim drains; a still-activating neighbour can become eligible later. No additional queue, allocator, owner loop, synthetic completion or budget change was added. The grant is attempted against actual Memory, rather than treating a speculative free-byte count as an allocation. Once granted, the same backup remains owned and its original save/mapping Steps must fence before park completes.

The new host regression uses a real 32 MiB canonical RAM pool and pinned source/victim Objects. A 20 MiB backup request with only 16 MiB free returns pending without charging anything. An extra original pin prevents victim retirement, and backup admission still fails; only after its actual release can the same grant succeed. Repeated admission reuses that Object with no second charge, and source bytes remain intact. This tests RAM ownership/admission, not GPU or MMU completion. Scoped case passes in 1.792 s including compilation; all 497 kernel library tests pass in parallel (1.927 s including compile, 0.78 s running), freestanding core check in 2.105 s. Logs `/workspaces/modelos/jobs/park-state-ram-host-r1` retain the initial memory/execution error-type compile correction as well. Hardware confirmation of this park/wake remains pending, using the same original 8B case on the unchanged three-Image carrier.


### 2026-11-20T08:46:12.665018+00:00 — 8B retained park and wake complete after real RAM reclaim

`image-engine-outcomes-warm8b-r3` on d3c99ad1 passes: original 8B Instance 2 completes HTTP 200 / 128 tokens before and after park (256 total). Each request has 74/128 mismatches, 57.8125%, recorded only. While the backup grant waits, idle Instances 1 and 3 park under pressure and physically evict their RAM. Instance 2 then saves and restores 4,699,848,704 bytes through actual completed copy Steps, retains its 4,701,814,784-byte RAM backup and reuses 26 resident code Objects / 138,412,032 bytes. The same Instance reaches Ready through the Engine-consumed warm binding and serves the second request. Thus pressure RAM admission and initial/cold/warm Binding boundaries now have hardware functional coverage; this idle Graph carrier does not establish Flash computation or the full Azure6 scene.

Prepare-through-Ready owner wall 606.339227 ms: prepare 2.662180, upload 469.968688, code 5.801811, state 117.843074, acceptance 8.553441, bind 1.510033 ms; intervals include owner scheduling/re-poll/logging. Actual SAVE and RESTORE copy wall intervals are 198.556895 and 95.533562 ms and include owner gaps; neither is pure GPU time. No paired performance or improvement claim.

Driver 08:43:00.027127–08:43:37.658559 UTC: one original three-Image build 14.962622 s, actual public dry-run 0.070128 s, scoped function 22.598042 s. Peak RSS tree/guest/host 34,467,299,328 / 34,429,739,008 / 62,488,576 bytes; 36,507,222,016-byte watchdog, cgroup EBUSY, no hard aggregate limit. Actual source status contains only the shared result-index WIP. Original 32 GiB/20-vCPU mode, reference case and 128-token budgets, model disks/base, frozen headline settings and all raw failures/evidence preserved.


### 2026-11-20T08:51:11.938727+00:00 — Engine owns prefix grants and medium rotation

Image device discovery/admission now returns the original admitted Memory tier Medium to the existing engine owner pass. Engine holds that sole medium and its traversal cursor and owns registered Store RAM grants, disk budgets, lending and binding. The original phase order remains after binding and before retained Image service. Image no longer stores the medium/cursor or traverses/modifies the registry for rotation; no new tier, namespace, queue, allocator or duplicate registry is introduced. The existing cursor/wrapped-registry regression moved with its owning code and still covers readback to an older Store after a newer registration.

All 497 kernel library tests pass in parallel (2.549 s including compile); freestanding core check passes in 1.995 s. Logs `/workspaces/modelos/jobs/engine-prefix-outcome-host-r1` also retain the first compile correction to the local logging import. Physical two-Store disk spill/readback will be confirmed on the existing unchanged functional request fixture. Direct lifecycle/pressure control and per-Instance prefix service in Image remain open portions of the Engine result boundary; this commit does not claim that whole review step is done.


### 2026-11-20T08:55:59.755404+00:00 — Engine selects cold placement; Image returns original owners

Cold wake selection now uses the Engine registry and its actual resident placement request before new queued copies. Image exposes only the already-evicted owner identities and accepts the selected identity/ticket; it moves that original Image Frame, detached channel, grown token capacity and growth reservation into the vacant common pipeline. Image cold handoff no longer reads the global registry, and the boot adapter no longer separately advances a cold selection before Engine creation service. No second registry, copied Frame, additional loading queue or wake worker is added.

The actual cold-owner regression now goes through Engine selection and additionally verifies nonresident/stale identities and an occupied pipeline refuse without taking either retained Frame/channel. Both original Instance identities remain Restoring until actual stages complete; no host Ready proof is claimed. All 497 kernel library tests pass in parallel (2.934 s including compilation, 0.77 s runtime); freestanding core check passes in 2.126 s. Logs `/workspaces/modelos/jobs/engine-cold-outcome-host-r1`. This independent work proceeded while the prefix two-Store function was queued under the shared build lock, per the latest supplied AGENTS.md rule that lanes do not wait. Remaining direct lifecycle/pressure/prefix service controls still need their Engine boundary.


### 2026-11-20T08:57:34.879484+00:00 — Engine medium handoff: two disk writes, one confirmed readback

`engine-prefix-two-stores-r1` on 06a7306d (includes b1cd8432, precedes 7f415896) completes all four original functional streams, one output token each: 0.6B and 8B before and after park/activation. References are unavailable, mismatch rates null. Engine binds the sole admitted 512 MiB writable cache medium to Store 1 and then Store 2. Original disk Steps commit Store 1 Object 0xa0/gen1 (0xde7000 bytes) and Store 2 Object 0x11d/gen1 (0x11e0000 bytes) from RAM to disk before any readback. After reactivation, Store 2 rebinds that medium and commits the same Object/gen from disk to RAM; its actual prefix restore consumes 127 tokens / 0x11dc000 bytes. Store 1 instead performs a fresh prefix save after its pressure reclamation; there is no matching disk-to-RAM readback/restore for Store 1. Thus this proves two writes and one physical prefix readback through the new Engine medium boundary, not two successful disk hits or Flash serving. No numerical/throughput claim.

The same sole three-Image build takes 15.057116 s, actual public dry-run 0.060265 s, functional boot 22.578620 s; driver 08:54:00.849088–08:54:38.545577 UTC. Peak RSS tree/guest/host 34,470,486,016 / 34,443,288,576 / 38,088,704 bytes; watchdog/cgroup EBUSY has no hard aggregate memory-limit claim. Original fixture, physical cache input, raw post-guest volume, model disks/base, 32 GiB/20-vCPU mode and 600 s deadline unchanged; all raw evidence retained. Cold selector 7f415896 still requires its own later hardware confirmation.


### 2026-11-20T08:59:25.374540+00:00 — State transfer callers name Memory directly

Removed the GPU checkpoint and Engine prefix import-only facades. All original model/program/resource callers now name `memory::state::transfer` for MappedRange/frame layout and `memory::tier` for Store. Flash files have namespace imports/type paths only; no runtime, template, packet or GPU behavior change. The sole Memory copy plan remains unchanged, without a second allocator, tier or compatibility alias.

497 kernel library tests pass in parallel in 2.661 s including compile; model library tests pass in 2.236 s; the models freestanding kernel-feature check passes in 3.395 s. Logs `/workspaces/modelos/jobs/direct-memory-transfer-host-r1`. No physical performance claim; the preceding completed hardware receipts retain their own source versions. This is the facade/caller portion of review step 4; placement/access legacy code, unified medium scheduling and the Image park control boundary remain open.


### 2026-11-20T09:02:45.214126+00:00 — Uncalled placement/access/fault prototypes removed

Review step 4 caller inspection found no serving or kernel integration for `memory/placement`, GPU access/fault/fault-buffer and page-table demand replay. Their only consumers were their own prototype tests, with no external C ABI callers. Removed these prototypes, their two integration-test targets and an orphan three-line host-test entry (1,532 source/test lines), and corrected the GPU README claim. The live canonical ObjectMemory/Move/Commit, Memory state/tier transfer, page-table map/relocation/retirement, bootstrap, DMA notification mechanism and actual failure-observation decoder remain. This removes an unused alternate residency/move state machine rather than claiming KV fault replay or counter migration was wired to serving. Raw jobs/captures/results are untouched.

All 487 remaining kernel library tests pass in parallel (6.114 s including compile, 0.91 s runtime); ten removed unit cases belonged to the removed prototype modules, not active request/placement coverage. Models kernel-feature freestanding check passes in 4.151 s. Logs `/workspaces/modelos/jobs/remove-unused-placement-host-r1` retain the intermediate missing-module compile after discovery of the orphan directory entry; declarations and targets were then removed together. The queued cold-selection GPU function continued independently; no waiting control file was used.


### 2026-11-20T09:04:20.968447+00:00 — Medium rotation uses the tier transport’s own cursor

The rotation mechanism now lives in `memory::tier` on the actual Medium. Its existing last-bound Instance identity already records the successful Store handoff, so Engine’s duplicate cursor was removed. Engine still supplies actual registry traversal/waiting facts and performs Instance RAM grants and Store binding; Memory supplies round-robin selection from that same medium’s last owner. The wrapped/new-head regression moved with the mechanism. No additional scheduler, tier object, list, registry or ownership copy was introduced; a refused bind retains both the medium and its old cursor.

All 487 kernel library tests pass in parallel (2.538 s including compile, 0.76 s runtime), freestanding core check in 1.950 s. Logs `/workspaces/modelos/jobs/medium-rotation-host-r1`. This completes the review step 4 rotation-location item while leaving the Engine/Image control direction explicit. VRAM cache/reader consolidation, Image retained-state slot geometry and direct lifecycle controls remain open. The queued cold-selection hardware subset remains independent.


### 2026-11-20T09:05:12.259453+00:00 — Engine-selected cold placement serves original and copies

`engine-cold-pressure-r1` passes all four original streams, HTTP 200 / 128 tokens each (512 total): original 8B Instance 2, copies 4/5, and cold reload of the same Instance 2. Five pressure parks and five actual RAM evictions occur; original Instance 2 ends Ready/live=0. The idle Graph Instance registers, completes its common Body (0x83a reads / 0x14ae7e420 bytes) and actual Acceptance binding. It serves no Flash computation request. Pressure request-file references are unavailable, mismatch rate null. This supplies hardware functional evidence for Engine-owned cold selection in 7f415896 while retaining the original owner identities/capacity.

Actual recorded source is ca8d025f plus the explicit uncommitted prototype-removal patch subsequently committed as f90d61d1; the job’s build source_status/source_diff preserve that boundary. It does not qualify the later Memory cursor relocation 2ce0b7e4. One three-Image build 20.838203 s, actual public dry-run 0.064893 s, scoped function 32.900794 s; driver 09:02:01.944626–09:02:55.749877 UTC. Peak RSS tree/guest/host 34,472,210,432 / 34,434,846,720 / 58,880,000 bytes; watchdog/cgroup EBUSY is not a hard aggregate limit. Original 32 GiB/20-vCPU mode, 600 s deadline, immutable model disks/base and four-stream functional fixture remain unchanged. All raw data and earlier failures stay. The lane completed independent compatibility/prototype/rotation cleanup while this job ran, without a wait control file or idle turn.


### 2026-11-20 — Local continuation: integration imports and pressure dispatch

The local lane resumed the 09:44 order on the sole main checkout. `2bda810b` fixes all remaining deleted GPU checkpoint/frame-layout imports in integration tests and shared fixtures; Memory's original transfer implementation remains the only implementation. Sixteen GPU execution/rendezvous tests and all 168 default model tests pass (61 model cases remain explicitly ignored); all integration targets compile. `b1fad73a` finishes the saved expert-tier change: key-table geometry and minimum miss capacity come from the Image, keys beyond 16 bits retain their identity, and failed unpublished adoption returns the actual RAM pins. Fourteen tier tests and 488 kernel library tests pass. Logs: `/workspaces/modelos/jobs/local-head-tests-r2`; intermediate failures remain.

Azure6 r12 (`bench-headline-azure6-modelos-r12`, actual source `2add4ba8`) terminates with **0/246 complete and 246 requests without a first token**, across all six logical models; every per-model SLO fraction is zero and reference comparison is unavailable. Its nested request-runner `pass_=true` describes replay execution, not completed inference; the top-level job fails. Five pressure parks and RAM evictions occur during copy setup. Original 8B Instance 2's cold Body finishes disk reads but never publishes upload completion. The final management snapshot has Instance 1 Quiescing/live=11, Flash copy 6 Ready/live=4, and Instances 2/3/4/5 Restoring/live=0; Flash rounds continue fencing. This is not a successful Azure6 or a dead GPU. Raw requests, profile, guest log and source patch are retained in that job.

The production `owner_loop::pass` reset the ranked-post rotation cursor to zero on every invocation. In the actual shared-compute-channel topology, registry-head Flash 6 can repeatedly take the next fenced turn before native Instance 1. A repeated-pass CPU regression first produces `[6,6,1,1]` instead of `[6,1,6,1]` even after the candidate array reorders. `af42705f` retains the same Instance-ID cursor in the existing Live owner and threads it through original callers; ranked priorities, channel occupancy and physical fence authority stay the same. Forty-seven owner tests, all 489 kernel library tests and all models integration compilation pass. The causal GPU result is pending: detached `headline-azure6-r13.sh` runs the unchanged standard six-Instance, 246-request Azure6 scene, including Flash, using the original build/submission/GPU leases and budgets. No output localization or device code was added.


### Flash Image bandwidth floor

Read directly from the current Flash parts disk's `MOSEXPR1` and `MOSLIV01` tables (`/local-nvme/model-disks/flash-parts.raw`, container part 8, origin 54,526,464, bytes 642,781,184). The Image specifies 48 layers, 512 experts/layer, top-10 routing, an 8-row window and plan capacity 80. Mixed IQ3_S expert blobs range from 1,510,400 to 2,662,400 bytes. All expert weights total **50,292,326,400 bytes**; ten expert reads at each layer total **982,272,000 bytes per token**, without padding each blob to the largest stride. This is an expert-weight traffic model, not a full decode or first-token latency bound: dense/shared weights, PLE rows, KV, arithmetic, synchronization, draft/acceptance and storage misses add work, while batched tokens can reuse an expert read.

The immutable captured placement has 12,317 VRAM experts (25,105,408,000 bytes) and 12,259 RAM-only experts (25,186,918,400 bytes); some VRAM experts also retain a RAM copy, counted only once here. Under **uniform routing over each layer's 512 experts**, the active split is 490,340,000 VRAM bytes and 491,932,000 RAM-only bytes/token. At the operator's supplied bandwidths (VRAM 1,704.9 GB/s, DDR5 96 GB/s, PCIe Gen5 63 GB/s), those streams cost **0.288 ms VRAM, 5.124 ms DDR5 and 7.808 ms PCIe**. CPU computation on RAM experts has an expert-stream floor of at least 5.124 ms with ideal overlap; GPU computation reading those experts over PCIe has at least 7.808 ms. DDR5 and PCIe on the same bytes are pipeline bounds, not additive costs. Exact routing and measured effective bandwidth are needed for an actual token's value; this uniform estimate is not a universal floor. The optimistic all-VRAM expert-read limit is 0.576 ms/token, and all-RAM/PCIe streams are 10.232/15.592 ms/token.

The row-6 five-prompt receipt (`bench-flash-prefill-1client-1795132715328585839`) actually fills 23 VRAM cache chunks, **15,676,211,200 allocated bytes / 5,888 fixed-stride slots**, rather than the captured 12,317 slots. Applying the production `slot < filled` remapping to the Image's expert table leaves 12,008,729,600 expert bytes in VRAM and 38,283,596,800 outside it. Its uniform active streams are therefore 234,545,500 VRAM bytes and 747,726,500 RAM bytes/token: **0.138 ms VRAM, 7.789 ms DDR5, or 11.869 ms PCIe** before the other work above. Its RAM tier initially has 1,024 own slots; the 5,888 RAM copies of VRAM cache slots then join it (6,912 slot span total). Those copies duplicate resident experts, so the slot span does not establish that the remaining 38.28 GB experts fit in RAM. Actual misses are read from NVMe.

The many-model r12 receipt is more constrained: **zero VRAM expert-cache chunks**, only 256 RAM tier slots at 2,662,400-byte stride (681,574,400 bytes), and repeated expert reads from the original disk. An all-miss 982,272,000-byte token costs **67.743 ms at the supplied 14.5 GB/s NVMe peak**, before its CPU work and per-read/round overhead; actual miss rates depend on routing and retained hits. The largest structural gap is therefore the intended RAM/VRAM expert split versus runtime residency and resulting disk traffic, with CPU expert execution and round overhead also remaining. This is evidence for omp's implementation choice, not a kernel rewrite or a changed benchmark budget.

For comparison, Strata's recorded first token is **186.47 ms** and its four-client throughput **139–140 tokens/s** (7.14–7.19 ms per aggregate output token). These measure different boundaries from the expert-stream estimate; four-client sharing and MTP acceptance can amortize work, so inverse throughput is not B1 TPOT. ModelOS row 6's completed window-path TPOT is 65.7–144.3 ms (TTFT 8.6–22.7 s); its gap to the row's ideal 7.789 ms RAM expert stream is about 8.4–18.5x, including storage, arithmetic and all other work. No speedup or achieved hardware bandwidth is claimed. Geometry/profile JSON is retained in `ws/codex/flash-floor-image.json`; immutable Image bytes and both jobs remain the source evidence.


### 2026-11-20T10:11:32.066422+00:00 — local continuation handoff, Azure6 r13 active

Completed and pushed: `2bda810b` all stale checkpoint/frame-layout integration imports (16 GPU + 168 model default tests pass, 61 model tests remain ignored); `b1fad73a` saved Image-sized tier/walk change (14 tier + 488 kernel tests pass); `af42705f` production owner-pass cursor retention (47 owner + 489 kernel tests and all model integration compilation pass). The repeated-pass regression failed on the original code before the change. `d600444a` commits r12's 0/246/no-first-token receipt, the exact local continuation entry mirrored from this lane, and the Image-derived Flash floor beside todo row 6. Its private index commits only the r12 row; peer result rows and shared index work are preserved. Only results/index.jsonl remains dirty, owned by the other result writers. No GPU/device code, reference, corpus, budget or scene changes.

Flash floor script `ws/codex/flash-floor.py` rereads the sole actual Image and retains `flash-floor-image.json`: 982,272,000 active expert bytes/token; captured split's uniform-stream DDR5/PCIe/VRAM bounds 5.124/7.808/0.288 ms, row6 actual filled5888 slots 7.789/11.869/0.138 ms; r12's zero VRAM expert cache +256 RAM slots exposes disk misses (all-miss NVMe stream67.743 ms). These are only expert traffic estimates, with routing/reuse/arithmetic/PLE/KV boundaries explicit. OMP owns Flash implementation and has these facts in COORDINATION.md.

ONE detached standard `headline-azure6-r13` PID1573065 is active. Sole original inputs/build/base, 246 arrivals and six traffic Instances including Flash, original request lengths/SLO/budgets/locks retained. The selected build and public dry-run completed, the standard's own build has booted; latest observed guest prepares/fences real Flash rounds, no terminal requests/profile/done.json yet. Do not claim causal GPU success or change the fixture. End marker `/workspaces/.agent-state/lanes/ws/codex/headline-azure6-r13.exit`; local waker receives exactly that path in `/workspaces/.agent-state/lanes/local/codex.wait`. Cluster lane STOP remains untouched. No process was killed.

Next turn FIRST consume resume-msg.md, coordinator/cont/COORDINATION changes, then r13 driver and terminal request/per-model/SLO/management/guest/source/RSS receipts. Confirm native1 shares fair turns and drains actual live Requests, original8B2 gets its cold upload/Binding, and Flash serves complete requests; inspect the actual next pending owner/Step if not. All references remain rate-only. Commit results immediately with only own rows. Continue Number1 cold activation/function before its floor optimization; remaining Engine/Image lifecycle direction is still open, not completed by this dispatch fix. Healthy jobs are never killed for duration.

The09:48 coordinator addition (item4 after the original three) is consumed and resume-msg.md emptied: strongest27B MTP baselines then ModelOS draft step. Preparatory read-only evidence: actual checkpoint architecture Qwen3_5ForConditionalGeneration/model_type qwen3_5, text_config.mtp_num_hidden_layers=1; installed SGLang0.5.23 and vLLM0.32.0 each contain qwen3_5_mtp.py; committed launchers currently pass no speculative setting. Official vLLM recipe documents method=mtp,num_speculative_tokens=1 for this architecture family (https://docs.vllm.ai/projects/recipes/en/latest/Qwen/Qwen3.5.html#latency-focused-serving). Installed loader/quantization support and SGLang's exact native-MTP flags still require source/help verification before the once-only baseline runs. No MTP baseline or ModelOS MTP inference has run, no baseline configuration was edited in this turn. This stays after the current ordered Number1/Flash floor work.


### 2026-11-20T16:37:15.665609+00:00 — Azure6 r13 result and shared State-path review

Azure6 r13 terminates with 0/246 completed, 246 without a first token, zero complete output tokens and zero SLO fraction for every logical model; comparison unavailable. The top-level adapter fails despite request-runner pass_=true. Final management: Flash copy6 Ready/live4; all other five Restoring/live0. This differs from r12's native1 Quiescing/live11, but does not establish successful cold activation. Original 8B copy5 completes disk transfer and weight upload, then code modules fence; no Resources/Binding receipt follows. No exception or ROLE_ENGINE error appears in r13; Flash continues fencing through serial0xcf (next0xd1 in flight). Original scene, lengths, arrivals and budgets unchanged; raw retained at bench-headline-azure6-modelos-r13.

Reviewed git diff 4ca8f338..HEAD over os/engine/objects.rs, owner and os/memory against the third-round State path. Store::start_save returns Ok(PrefixPublish::Skipped) for checkpoint_layout=None; poll_prefix_publications advances its cursor and accepts Skipped. Thus ROLE_PREFIX_PLAN reason=no_layout is a cache decision, not a State failure. Shared diff adds pressure-idle/prefix-release safety and diagnostic logging, moves Memory transfer imports, and leaves this skip behavior intact. OMP independently identified the actual Flash State cause and committed9e64bc52: round_rows/prompt_rows reported largest_window512 while normalize ran widest_window8. The answer lookup saw frontier0x10 versus at0xa5; corrected same-width contract permits46 fenced rounds (OMP raw r39), with no claim of request completion. No Flash implementation edit by Codex. Next number1 question is copy5 code-to-resources capacity and pressure handoff; avoid treating absent layout as its cause.


### 2026-11-20T16:44:40.246584+00:00 — 27B B16 is batched; documented MTP baselines prepared

The standard fixed-r1 raw receipt labels2795.377ms as128/128 B16, not2048/128 B16. Its guest logs actual Program serial0x529: phasePrefill,requests16,logical_rows1024,kernels1458,then real fence gpu_ns134328352. This one Program contains all16 requests;16 separate model forwards are not the cause. The existing metadata constructs one varlen Plan over all Work rows, and prompt Wave builds layers once over that Plan. Prefix publication splits the first prompt at the original GDN64-token boundary:16 actual156041216-byte RAM snapshot publications follow that Step before the next Program. The next fenced16-request prompt Program has1020logicalrows, then another67-row prompt Program (corpus original prompt lengths retained). No new comparison/localization boot or redundant batching change. Aggregate TTFT2795ms includes these prefix/save/control boundaries; no unmeasured attribution of all wall time to GPU math or snapshot copying.

Added separate standard SGLang/vLLM native-MTP scene variants under the existing single-model-floor framework, original three shapes/five repeats/context8192/memory0.85/checkpoint retained. The Qwen3.5-27B model card (https://huggingface.co/Qwen/Qwen3.5-27B#deployment) documents NEXTN steps3/topk1/drafttokens4 for SGLang and two speculative tokens for vLLM; current installed vLLM canonical method=mtp auto-selects Qwen3_5MTP from text_config.mtp_num_hidden_layers. Original launcher gains argument forwarding only (no-argument behavior unchanged), wrappers supply one documented setting each; no sweep. Shell syntax and both actual public dry-runs pass. NVFP4 MTP loading/memory/acceptance is still unverified until execution; no best-of or performance claim. Runs stay behind activation/number1 and Flash floor work per current order.

ONE unchanged Azure6r14 and ONE unchanged activation-modelos-qwen HEAD rerun are detached and waiting for the original shared build submission lease, not blocked by a private outer GPU lease. The activation scene uses unload/load five times and128/1; actual guest source receipts must distinguish retained-RAM reuse from physical disk reads. No benchmark parameters changed.


### 2026-11-20T16:46:48.640479+00:00 — Flash actual round reads and queue fault

Read-only flash-floor-rounds.py consumes retained r39 guest log (bench-flash-sharegpt-1client-1795186114245872921) and exact sole Image layer geometry. All46 completed rounds satisfy deltaReads =3*diskExpertFetches +liveRowsPLE +(one initial probe); each expert's three parts sum to its layer-specific1,510,400..2,662,400byte blob. The reads counter counts completed part/PLE operations, not whole expert blobs or tokens. Cumulative totals:45,167 disk expert fetches and7,392 RAM hits. Exact byte split is not retained: no per-layer disk/RAM identities or VRAM hits in these counters; bounds below allocate at most rows*topk experts per layer against actual mixed sizes, no invented routes.

|Round|Rows / Requests|Disk expert fetches|RAM hit fetches|Disk payload bounds|Ideal NVMe payload bound|
|---|---:|---:|---:|---:|---:|
|1|8 /1|1471|0|2.646..3.350GB|182.46..231.06ms|
|2|8 /1|1262|74|2.234..2.896GB|154.05..199.70ms|
|46|4 /4|1055|159|1.972..2.351GB|136.01..162.14ms|

Round1 observed fill_us=0x2a69ec (2.779628s), about12.0..15.2times the ideal NVMe payload stream bound, before dense/KV/PLE/GPU/CPU work. Round46 RAM-hit source payload240.154..383.718MB (2.502..3.997ms at96GB/s); disk-fetched blobs subsequently also traverse RAM and CPU computation, so this RAM-hit bound is not total DDR traffic. Original WeightReader uses NVMe DMA to a bounce buffer followed by CPU memcpy to the tier, then expert computation reads it; these copies and per-read scheduling explain costs excluded by NVMe-only bounds, without claiming a measured causal breakdown. VRAM cache is23chunks/5888slots and RAMtier1024 in this job. Small held counts alone do NOT prove adjacent routed sets are disjoint: round46's1214 non-VRAMfetches already exceed1024tier slots, so cyclic capacity thrashing remains possible even with repeated routes. OMP receives actual count semantics/bounds and the need for per-source per-layer bytes; implementation remains theirs. Largest observed gap is disk-fed expert service and residency, not the captured uniform-VRAM bandwidth floor.

Shared queue has a confirmed recursive lease, not an active GPU boot: OMP outerPID1641083 owns GPUflock9; benchPID1641085 inherits it and holds build.submit.lock; childPID1641126 independently blocks on the same GPUlock (wchan locks_lock_inode_wait), no QEMU. Existing flash/coordinator resume-msg transport received exact process evidence; consumption not yet observed. No peer process, fd, lock file or raw result altered. Own Azure6r14 PID1652147 and activation-standard-head-r1 PID1652516 remain queued on canonical build submission.


### 2026-11-20T16:48:28.675336+00:00 — local turn handoff, queued GPU work

This turn pushed32d041e5 (r13 result and shared State-path review),ba374daa (two documented27B native-MTP baseline variants; both public dryruns/shell syntax pass),6c70184a (actual46-round Flash disk/RAM fetch counts and geometry bounds beside row6). No kernel/device code, Flash implementation, original scenes/corpora or shared peer result rows changed. B16 batching already exists in the actual standard run, so no duplicate batching implementation. Exact Flash VRAM/RAM/disk byte split remains open and was sent to OMP; aggregate reads cannot prove it or disjoint routing.

Own detached Azure6r14 PID1652147 marker ws/codex/headline-azure6-r14.exit and original activation-standard-head-r1 PID1652516 marker ws/codex/activation-standard-head-r1.exit remain queued. Confirmed root queue fault: peer outerGPUlease+innerGPUlease deadlock (1641083/1641085/1641126), not network/GPU slowness. Messages queued to existing flash and coordinator resume-msg files, not yet consumed; no peer process stopped. Local SSH transient reset recovered through original wsk.sh, network unchanged. One tree/main/solebuild/kernel/Image/base/raw preserved; cluster STOP untouched.

Next continuation: FIRST consume resume-msg, then check whether peer repaired its own recursive launch and queues progressed. Read r14 and activation HEAD receipts/source/stage/completion/per-model SLO before claims; update row3 only with actual standard samples and physical source evidence. Azure6 initial original8B cold load supplies HEAD disk-stage times without another small-model tuning boot. Number1 next pending boundary remains copy5Code->Resources under activeFlash pressure; r13 alone has no completed inference. MTP baseline variants are committed and runnable, NOT executed; ModelOS MTP implementation pending after actual strongest baseline results. Same-Azure-trace sleep/CRIU/resident baselines still need heterogeneous replay/lifecycle support: existing together handles resident processes only and ignores replay_time_scale, existing sleep/CRIU adapter handles just two models with sequential128/1 samples. Do not pass a6-model config through those and call it an Azure6 measurement.

Lane cont.md is outside Git; this exact handoff entry is mirrored into existing tracked docs/reports/qwen35-native.md and committed, as in prior turns. All raw remains. Local waker path points to r14's end marker only; independent activation job continues under its own marker.


### 2026-11-20T18:01:34.827256+00:00 — prefix map cost fix and finished standard receipts

r14 completes11/246 (all original0.6B),235 without first token,1306 output tokens; each model SLO fraction0 and no independent mismatch reference. Other five models0complete. Final original0.6B Parking is not enough evidence of a stall: its park_begin is onlyabout4.26ms before the last timestamp. Cold8B2 finishes disk reads while native1/Flash6 occupy VRAM; no new upload fence for that wake. This is a coupled residency/service problem, not a new exception proven by the terminal state. OMP has already handed cache RAM to the window tier; current Flash file is theirs, no duplicate edit.

Original HEAD activation-modelos-qwen standard completes all five unload/load128/1 samples. Samples(ms):[{'ready_ms': 792.965289, 'first_ms': 1071.355359, 'complete': 1}, {'ready_ms': 613.456376, 'first_ms': 874.275999, 'complete': 1}, {'ready_ms': 613.225182, 'first_ms': 905.469931, 'complete': 1}, {'ready_ms': 694.474149, 'first_ms': 954.370556, 'complete': 1}, {'ready_ms': 625.22015, 'first_ms': 880.807231, 'complete': 1}]. Median ready625.220ms, median first905.470ms; original Body remains in RAM on these unload/load cycles (no new disk-body read per cycle), but unlike park/wake each rebuilds Code/State. Guest stage medians(ms):{'prepare': 1.925, 'upload': 40.323, 'code': 344.361, 'state': 208.979, 'acceptance': 7.119, 'bind': 1.534}. This is not the retained-State76.1ms diagnostic; no unchanged standard rerun is needed.

27B fixed-r1 B16 response-header wall is5.964..8.408ms, first token2790..2851ms. Actual three prompt Programs in the first B16 repeat have16Requests and1024/1020/67logicalrows, with16serialized156MB prefix snapshots after the first. Existing receipts do not timestamp map/copy/unmap separately, so they cannot uniquely assign the full2.66s remainder to admission/tokenization or copies. Shared Memory Snapshot path reserves4KiB RAM and VA, causingabout38k small PTEs per156MB frame then unmaps each,16times in the first prefix pass.

Changed that real path to prefer2MiB-aligned RAM at identical exact frame bytes, retain4KiB allocation fallback when fragmented, and ask the existing reserve_object broker to avoid retained-small-table conflicts. Existing PageTables maps the large body plus small tail; no new device code, allocator, buffer copy or benchmark setting. Existing prefix receipts now include map/copy/unmap owner-wall phases and overlapping device time after the real unmap fence, to validate the remaining wall on the standard run. A real ObjectMemory/PageTables regression maps75largeRAMleaves+4KiBtail, verifies unchanged payload bytes/bounded table count, rejects free while mapped, and frees after unmap.490kernel tests pass0.78s; actual freestanding build-std check passes1.91s. Initial raw host0test attempt and unsupported prebuilt-target check failures retained; no false test pass claim. One unchanged original27B standard is next; performance benefit remains unmeasured.


### 2026-11-20T18:04:23.475279+00:00 — 27B prefix mapping standard confirmed; MTP baselines active

6e81f294 standard hardware confirmation completes90/90streams and11520outputtokens (bench-qwen38-27b-nvfp4-modelos-prefix-large-r1, original three shapes/five repeats/corpora/budgets). B16TTFT median2795.377→577.803ms,4.84x faster/79.33percent lower. ShortB1 147.164→63.711ms; longB1 308.789→190.258ms. All five repeats retained, including cold first sample. New summaries:[{'shape': '128/128 B1', 'complete': 5, 'ttft_ms': 63.71107598533854, 'tpot_ms': 14.564277897552243, 'output_toks_per_s': 66.82609559757884, 'mismatch_rate': 0.0}, {'shape': '2048/128 B1', 'complete': 5, 'ttft_ms': 190.2582079928834, 'tpot_ms': 14.579712811080137, 'output_toks_per_s': 62.6596155185167, 'mismatch_rate': 0.875}, {'shape': '128/128 B16', 'complete': 80, 'ttft_ms': 577.8028330241796, 'tpot_ms': 21.84361139359136, 'output_toks_per_s': 610.9891870766544, 'mismatch_rate': 0.69873046875}]. ID mismatch rates exactly match original standard in all three groups:0percent/87.5percent/69.873046875percent; recorded only. This is a host Snapshot mapping fix, not model math, new GPU/device code or changed batching/settings.

120 completed prefix transfers report median map1.184ms,copy6.983ms,unmap0.200ms. device_ns=0 means unavailable, not zero GPU time; owner phases overlap other work and copy includes preparation/poll gaps. Original run had no matching phase timestamps, so cannot assign every old millisecond separately. Same workload result and the small-page code path establish the large lost mapping cost; header wall5.964..8.408ms and actually batched16-requestPrograms already excluded a16serial-forwards explanation. Peak treeRSS35,908,763,648B below original36,507,222,016B RSSwatch threshold, no hardaggregate-limit or quiet-hostfinal claim.

Detached mtp-standard-both-r1 driver follows the finished native standard, then runs exactly one SGLangNEXTN3/topk1/draft4 and one vLLMmtp2 original standard variant through ./modelos bench run. SGLang actualdryrun passed and run is active; vLLM follows independently even if SGLang rejects load/memory. Original checkpoints/context8192/memory0.85/three shapes/five repeats retained; actual quantizedMTPloader,acceptance and speed still require receipts. Combined marker /workspaces/.agent-state/lanes/ws/codex/mtp-standard-both-r1.exit. No private outerGPU/build lock.

Current order0 was already completed by OMP (RAMcachegive) and their Flash sources continue as peerWIP. Number1r14 and activationHEAD receipts committed6e81f294; main next progress needs OMPwindow service/residency improvement, not a speculativeParkingfix (r14lastpark began only4.26ms before log end). Number1baseline replay support and replayablefaults/accesscounters remain open. Next continuation first consumesresume, reads both MTPactualreceipts, commits own result rows and takes actual loader/ModelOSdraft integration next; coordinate build/GPU and leave peerWIP/raw/clusterSTOP intact. This exact lane continuation is mirrored to the existing tracked report for the required committed handoff.


### 2026-11-20T18:28:10.719089+00:00 — native MTP baseline receipts

Combined mtp-standard-both-r1 marker1 because SGLang fails, not because both engines fail. SGLang0.5.23 documentedNEXTNsteps3/topk1/draft4 completes weight loading, then refuses before HTTP readiness: max_mamba_cache_size=-3,total_rest_memory0.37GB,state146.81MB/request. The installed allocator jointly reserves the main state plus draft intermediates and padding; reducing max-running-requests alone does not change the ratio branch's negative budget. No inference/output was produced and no successful SGLangMTP rate is claimed. Frozen original memory fraction0.85/context8192/three shapes retained; no sweep or hidden budget increase to pass. Raw bench-qwen38-27b-nvfp4-sglang-mtp-standard-r1 retained; peak treeRSS35,987,333,120B under originalwatch36,507,222,016B.

vLLM0.32.0 two-token nativeMTP completes90/90/11520outputs in bench-qwen38-27b-nvfp4-vllm-mtp-standard-r1. Actual loader resolves Qwen3_5MTP with modelopt_mixed and original checkpoint; log speculative mean acceptance length2.47, draft acceptance about73.4..73.7percent near B16 tail. Standard summaries:[{'shape': '128/128 B1', 'complete': 5, 'ttft_ms': 101.1999020120129, 'tpot_ms': 7.440980740155526, 'output_toks_per_s': 122.33806047834936, 'mismatch_rate': 0.0}, {'shape': '2048/128 B1', 'complete': 5, 'ttft_ms': 184.4332979817409, 'tpot_ms': 8.068027779621284, 'output_toks_per_s': 105.75639056812156, 'mismatch_rate': 0.0}, {'shape': '128/128 B16', 'complete': 80, 'ttft_ms': 3840.802209015237, 'tpot_ms': 8.14882137809924, 'output_toks_per_s': 420.04090941880867, 'mismatch_rate': 0.2375}]. B1short/long token differences0; B16aggregate23.75percent (first two repeats61.23/57.52percent, last three0), rate only. B16 queues behind the actual state/KV capacity (log5running/6waiting); its3.841s scalar is not per-requestP99. Peak treeRSS36,141,846,528B under samewatch, no hardaggregate-limit or quiet-hostfinal claim. vLLM B1TPOT7.441/8.068ms is materially faster than current ModelOS14.564/14.580ms; actual nativeMTP is the next27B function.

Checkpoint has15MTP tensors in original shard3 (one full-attention layer, FC, pre-norms/finalnorm); ModelOS current Image schema/bindings have no MTP caller. Installed vLLM forward embeds next token, independently normalizes embedding/targethidden, concatenates, applies BF16 FC, one full-attention decoder layer then norm/shared readout. ModelOS needs original MTP weights/programs plus accepted-token/state integration, not merely a speculative flag or another head sample. No GPU/device code will be written.


### 2026-11-20T18:31:29.720557+00:00 — original MTP source capture submitted

MTP15checkpointBF16tensors total849,398,784B:104,857,600B FC[5120,10240],one full-attention layer with q[12288,5120]/k,v[1024,5120]/o[5120,6144],three MLP matrices and norms. Existing target Image can lend embedding/readout; loaded draft's actual transformations/aliases/programABI still need original source evidence. Added qwen38-27b-nvfp4-mtp-source in the existing serving-correctness source framework, not an output-localization probe: successful unchanged vLLMMTP2 launcher, one original128/128B1 standard pair, existing CUDAobserver/tensor exporter, Qwen3_5MTP.load_weights return, FC/layer/norm prefixes only. No new GPU/device code, synthetickernel/shape/tensor change or weight-format change. Original2tokenMTP/8192context/.85fraction retained; actualpublicdryrun passes. Source timings are instrumented only and never replace the uninstrumented MTP baseline.

The source capture is the concrete dependency for ModelOS27B draft-layer composition and accepted-token/state integration. No meaningless Runtime flag or unused MTP API added. SGLang's failed original0.85budget is retained as a failure; no unauthorized memoryfraction increase or parameter sweep.


### 2026-11-20T18:36:16.254796+00:00 — Azure6 resident configuration and MTP continuation

While the original MTP source capture is queued, added headline-azure6-resident using existing lifecycle.together, six separate vLLM(native0.6B/8B) and original Strata(FlashIQ3S) processes, two copies each. Same246Azure6corpusrows/lengths and1/6arrival-scale, no new corpus or count sweep. Existing together previously ignored scaling entirely; now both scheduling and reported arrival_s apply an explicit mode replay_time_scale (default1 preserves old scenes). Existing qwen4 native0.6B static0.20share and original lifecycle8B0.85default/Strataautoexpertcache retained. Fixed6resident setup may refuse memory before replay; that is setup refusal, not6models zeroSLO or a largest-count claim.

Actual publicdryrun and py_compile pass; existing scene-lifecycle identity unittest1/1 passes0.011s. This is a committed resident setup/configuration, not a comparable headline result: existing PythonSSE client differs from ModelOS compiled client and needs common per-modelSLO/deadline reporting before comparison. No unnecessary resident GPU run submitted ahead of the actual27BMTPinput dependency. Same-trace sleep and CRIU still need a real heterogeneous admission/restore adapter and actual8B/Flashcaptures; the old two-model sequential128/1 lifecycle is not relabeled Azure6.

This turn pushed0e7585b6 (actual vLLMMTP90/90 and SGLangnegativeMambapool failure),175b0c1a (original MTPsource scene, actualdryrunPASS). Source capture driver ws/codex/mtp-source-r1.sh is detached, marker /workspaces/.agent-state/lanes/ws/codex/mtp-source-r1.exit, output bench-qwen38-27b-nvfp4-mtp-source-r1; it is still waiting for the canonical submission lease, no source tensors/Programs yet. It uses the existing original CUDA capture hooks and selected MTPweights only; instrumented timing cannot replace the successful baseline.

Next turn first consume resume; read source job's original tensors/shape/stride/address/programABI and loader/error receipts. Capture currently observes Qwen3_5MTP.load_weights return: verify actual captured tensor addresses against consuming graph nodes and ensure later loader processing did not replace them before treating them as final builder inputs; raw evidence is retained on mismatch. Installed outer GPUModelRunner.load_model returns after drafter.load_model and is available as a later post-processing boundary if needed. Then wire the actual full-attention MTPdraft weights/operations over shared targetembedding/readout and accepted-token/state protocol; an unused MTPflag or extra unverified head call does not complete the task. Main Azure6 still needs Flash service/residency improvement; nativeMTP/replayablefaults/accesscounters and same-trace sleep/CRIU remain open. No GPU/device code written; original checkpoint/Image/base/kernel/build/main/sharedpeerresults preserved. Exact cont.md entry mirrored to existing tracked report for committed turn handoff.


### 2026-11-20T18:58:23.320538+00:00 — source r1 partial; PyTorch graph observer compatibility fixed

MTPsource-r1 marker0/perfpass describes the completed original inference, not successful source extraction. Actual source artifact:178original module files and1444CUPTIprocess journals, butZEROtensor manifests andZEROgraphs-*.jsonl. Guest explicitly prints Error in sitecustomize: torch.cuda.graphs lacks register_graph_instantiate_hook (three processes). Tensor observer was installed after that call and therefore never installed. source-summary.json records source_complete=false; raw unchanged. Cannot feed this run to the MTPImage builder or claim nativeMTP is implemented.

Fixed the actual portability failure in existing graph-capture.py. Current PyTorch notification hooks stay used when present. Older PyTorch observes original CUDAGraph methods, retains its raw graph for node inspection, instantiates the defaultkeep_graph=False at its original capture_end boundary and keeps explicitkeep_graph=True deferred. It records original replay without changing nodes/arguments/devicecode/serverflags. The additional raw-graph lifetime is instrumentation overhead, never baseline timing. Tensor observer now installs before graph extraction, so graph-hook setup cannot silently prevent its installation. MTP source config observes outerGPUModelRunner.load_model after both target and drafter processing, borrowing drafter.model.model instead of the earlier load_weights return.

Six focused graph/tensor tests pass in each actual installed environment (SGLang0.029s,vLLM0.009s), including unavailablehook compatibility, default/deferred instantiation, repeatedreplay/reset, originalreturnvalues, tensoraliases and no initializedCUDA context. Public MTPsource dryrun passes. ONE corrected original source-r2 is next, same MTP2/context8192/.85fraction/original128/128B1 pair, original source observer only. No output localization, kernel/device code, settingsweep, raw deletion or copied source/model/build. OMPFlash source untouched. Actual tensors/graphABI still pending; nativeMTP not yet complete.


### 2026-11-20T19:00:14.797307+00:00 — correct active vLLM runner source boundary

fc5ade38 graph compatibility/tensor install ordering is committed, both environments6testsPASS. Found a separate source-config error before claiming extraction: selected legacyvllm.v1.worker.gpu_model_runner.GPUModelRunner is not the actual runner. Successful baseline/r1 logs identify model_runner.py:424; installed gpu_worker._make_model_runner selects v2,vllm.v1.worker.gpu.model_runner.GPUModelRunner. Its load_model calls self.speculator.load_model(self.model) before returning, get_draft_model returns speculator.model; the full MTPwrapper owns its own .model predictor. Corrected configuration to that actual post-processing boundary and speculator.model.model. No speculative fallback chain or runtime API scaffold.

Source-r2 has already frozen the legacy-loader configuration and booted; leave it running to qualify original graph-hook hardware/retain all raw. Its missing tensor observer target cannot produce final MTP builder inputs; no inference pass will be called source success. Corrected source-r3 follows r2's marker automatically, sameoriginalMTP2/8192/.85/128pair. This is an actual config correction, not another output-localization experiment or sweep. Source-r2 and source-r3 together still must yield retained tensors, matching actual consuming graph parameters and original programABI before nativeMTP implementation; no completed ModelOSMTP claim.


### 2026-11-20T19:02:22.629508+00:00 — local source-capture handoff

Committed/pushedfc5ade38 (old-PyTorch graph observation and independent tensor observer installation;6CPUchecks in each actual environment) and81eac5de (activevLLMv2 post-load method/predictor path). First source job completes inference but source_complete=false (no tensors/graph records); its full raw and own indexed receipt are preserved. Source-r2 continues with graph compatibility but its frozen legacyloader target cannot export final tensors. No peer process or Flash file changed.

The corrected follow-on uses immutable driver mtp-source-r3-final.sh PID1784383. It follows r2 and first reads whether that run actually captured original graph nodes; if not, it ends before another GPU boot so the real observer error can be fixed. Same MTP2/8192/.85/original128pair. Replaced only our still-queued r3 shell PID1784206 and its verified own sleep by exact pid before any r3job existed, to avoid running a script whose text had been updated while queued. That cancelled launch's marker/raw remains; no job/result was deleted. Actual local-waker marker is /workspaces/.agent-state/lanes/ws/codex/mtp-source-r3-final.exit.

Next continuation FIRST consume resume, read r2 hardware graph observer result and r3-final tensors/graphs/errors/addresses/ABI. Inference pass alone does not establish usable MTPsource. Source qualification precedes Image MTPweights/program binding and accepted-token/state integration; nativeModelOSMTP, mainAzure6completion and same-trace sleep/CRIU/SLO integration remain open. Cont.md outsideGit mirrors this exact final handoff in tracked qwen35-native report; work staysmain/onebuild/kernel/Image/base, no devicecode/SHA/sweep/rawdeletion.


### 2026-11-20T19:19:05.018838+00:00 — r2 constructor failure reproduced and repaired

Read18:57coordinator direction:27BMTP first, B16TPOT next; number1coldactivation/residentbaseline interleaved; documentedSGLang capacity refusal stands. Source-r2 fails actual HTTPreadiness, not inference: PyTorch raises instantiate() is intended to be called by the user only when keep_graph=true.100originalmodules retained, no graph/tensor input. Corrected source-r3-final does not boot: its driver sees no originalgraphnodes in r2 and exits1, preserving quota/GPU/raw. No repeated failed third boot.

Actual failure is in my prior graph shim: Python __new__ receives forcedTrue, but inherited pybind __init__(keep_graph=False) independently receives the original callerFalse and resets the C++ state. Added that real initializer to the existing regression; it first reproduces exactly the keep_graphfalse error. Shim now forwards retainedTrue through BOTH constructors, keeps requested flag separately, and preserves originalcapture_end/deferredinstantiate/replay/reset boundaries. Focused graph/tensor suite6/6 passes in installedvLLM0.008s andSGLang0.005s; failingbefore log retained. No GPU/devicecode, originalprogram/node/argument or benchmarksetting changes.

ONE source-r4 follows this fixed constructor and the already-correct actualv2 post-load target. Same documented MTP2/original128pair/context8192/.85 and soleframeworkGPU/buildleases; publicdryrunPASS. Source tensors/graphABI still unqualified until actual artifacts; ModelOSMTP remains open. While it runs, continue number1resident baseline reporting rather than another capture naming boot.


### 2026-11-20T19:31:52.542161+00:00 — resident Azure6 shares the recorded replay client

Resident headline scene now routes all six original private engines through the same eval/loadgen/client.py used by ModelOS, keeping the original246 Azure6 requests, lengths,6xarrivalcompression and120s socket timeout. Added per-route completions/chat protocol and engine selection plus original Strata authorization. Chat final usage supplies actual output counts without shifting first/last content timestamps; content chunks do not claim token IDs or single-token ITL. The existing per-model500ms TTFT and30/100ms TPOT SLO computation is reused. No model flags, GPU fractions, expert/cache/batch settings or replay population changed. Setup refusal remains distinct from replay failure/zeroSLO.

Four focused CPU checks PASS0.768s, including mixed native/Flash real HTTP split-SSE transport, original text/budget/header/routing, actual counts and unavailable IDs, delayed usage timestamp regression, existing missing-offer SLO and scene identity. The legacy full HTTP fixture already passed five engine modes plus arbitrary replay/model routing. Public resident dry-run PASS. Actual six-process resident GPU measurement has NOT run; no comparative headline claim. Its next canonical client refresh must preserve old bzImage hardlinks; tools/build.py atomic publication is owned by omp and was raised in COORDINATION.md. MTPsource-r4 remains active; original source tensors/graphABI and nativeMTP implementation are still pending. No peer raw/result rows or Flash source changed.


### 2026-11-20T19:33:57.171932+00:00 — MTP post-load tensor payload retained; graph ABI pending

Source-r4 now actually exports complete original Qwen3_5MultiTokenPredictor tensor storage from the active v2 post-load boundary:19 tensor records/13 storage extents,882978816 payload bytes, including mergedBF16 qkv[14336,5120],gate_up[34816,5120],down[5120,17408],o[5120,6144],fc[5120,10240],norms/scales and33554432B RoPE cache. Raw manifest/payload remain in kernel-capture/tensors/tensors-329.{json,bin}; live review is lane/mtp-source-r4-tensors-review.json. No graph files yet, so tensor addresses have not been matched to their consuming graph/program ABI and source_complete remainsfalse; nativeMTP still not implemented. Do not launch another source boot merely for a renamed refusal.

Committed/pushed2db8c07d completes the independent common-client resident-baseline work (4 focused CPU checks and publicdry-runPASS). Actual resident scene still needs canonical client refresh and fixed six-engine standard GPU run; tools/build.py bzImage atomic publish remains assigned to omp and raised in COORDINATION.md. No tuning/sweep or baselinecomparative claim. Next turn first consume resume, read source-r4 final raw/errors/graphs and qualify original MTPABI, then continue nativeMTP weights/state/accepted-token integration. Exact local-waker dependency is /workspaces/.agent-state/lanes/ws/codex/mtp-source-r4.exit. Lane ends rather than spending turns polling.


### 2026-11-20T19:46:30.786681+00:00 — MTP source complete; five original linear ABIs reproduced

MTPsource-r4 marker0 and perfpass: original128/128 B1 production completed1/1, mismatch0. Instrumented latency10.820s/TTFT1.358s is source-observer overhead, NOT a replacement for vLLM MTP standard122.3tok/s. Complete post-load predictor19tensors/13extents/882978816B;249cubinfiles,181 inventorymodules,2262 launchclasses,0unresolved/0modulegaps/0grapherrors. Original graph log has2462snapshots/135replays; production67replays. source-summary.json now qualifies source capture, explicitly native_mtp_complete=false. Raw retained and this job row alone committed.

All5 MTPBF16 weights join actual replayed graph operands and exact ELF ABI:fc[4,5120,10240],qkv[4,14336,5120],o[4,5120,6144],gateup[4,34816,5120],down[4,5120,17408]. FC/o/gateup are direct output with splits1; QKV/down use splitK9/16. Existing qwen3 WMMAfactory already supports unsplit calls, so qwen3/native/gemm.rs was NOT edited. Added only qwen3_5 Projection.direct wrapper, reused BF16 source decoding across actual selected graphs/weights, and models/qwen3_5/mtp.py exports5 originalcall cases. Retained-original test qwen35_gate passes2/2 in0.01s:2248parameterbytes exactly equal including grids/blocks/shared; no GPU/devicecode or model arithmetic added. This is a real native host-parameter component, not yet native MTP inference. Next: original attention/fused operators and Image/state/accepted-token integration.

Independent resident Azure6 standard-r1 is detached (driver azure6-resident-standard-r1.sh, PID1835978), publicdryrunPASS. It refreshes ONLY the sole canonical build/client/loadgen using existing tools.host_client.build under normal submission/artifact leases; no kernel/Image/base rebuild, so prior bzImage hardlinks are untouched and no dependency on omp atomicbuild fix. Original246requests/sixprocesses/lengths/scale/memory/Strata settings unchanged. Result marker lane/azure6-resident-standard-r1.exit; replay or setup refusal pending. Continue nativeMTP work while it queues/runs.


### 2026-11-20T19:50:16.168404+00:00 — resident standard prepare wrapper corrected

Resident-standard-r1 ends before guest/submission freeze: eval/job.py prepare raises KeyError(engine), so this is neither capacity refusal nor0SLO. Root scene was {lifecycle: fullperfconfig}, while manifest kindperf passes the root directly to perf_config[engine]. That wrapper belongs to the generic GPU-capabilities path. Flattened this own scene to its existing inner perfconfig; every model, parameter, originaltrace request, arrival, length, timeout and sampling field stays identical. Corrected publicdryrunPASS. Standard-r2 is next, unchanged experiment beyond actual prepare schema repair. Existing stock perf prepare automatically calls tools.host_client.build(job), freezing current client directly, so no canonicalkernel/Image/client refresh is required for r2; no need for bzImage change. Earlier canonical client-only refresh touched no raw kernel links. Native MTP continues after actualsource/5linearABI component3f24ee35.


### 2026-11-20T19:52:54.725312+00:00 — original MTP one-position BF16 RoPE factory qualified

The original MTP QKnorm/partialRoPE/gate call differs from target:BF16cos/sin table, one-dimensionalpositions,9operands and120parameterbytes, rather than targetFP32table/threeMRoPEaxes/10operands/128bytes. Added QkRope.build_rope with its actual denseMTP QKV geometry and typed9operand views; existing MRoPE builder stays. Original module/tritonconstexprs requireGemma+1,epsilon1e-6,head256/rotary64,24query/4KVheads and actualBF16table[262144,64]. MTPsource exporter joins exact Q/K norm andRoPEtensor owners to the consuming replayed graph and ELF ABI, producing retained mtp-rotary.{bin,json}. No program/devicecode written.

Real-source qwen35_transform check3/3 PASS0.01s:120parameterbytes and grid/block/shared exactly equal, plus existing16rowstridedthree-axis and sigmoid gate tests. This follows5MTPlinear calls/2248parameterbytes exact in3f24ee35. Actual nativeMTP execution, otherfusedoperators, attention/cache, Image bindings and accepted-token/state integration remainopen. Resident scene schema repair85bf3dae is pushed; standard-r2 runs through actual stockperf prepare, whose existing helper freezes the current client directly; do not add a kernel rebuild. Original r1 KeyError(engine) is raw prepare failure, never capacityfailure orzeroSLO.


### 2026-11-20T19:56:58.242323+00:00 — resident original NVMe inputs freeze successfully

Resident-standard-r2 also ends before guest/GPU: Missing declared input /workspaces/modelos/assets/offload-original-worker-r2. Original bundle actually exists at /local-nvme/assets/offload-original-worker-r2 after the NVMe migration; its same0.1.45.3binary and serve/server.py both exist. Updated ONLY this own resident scene oldpath references to that original bundle, including executable/PYTHONPATH/LD_LIBRARY_PATH/expertprofile. Also declared the same accepted original strata_pack as root disk/immutable artifact, omitted from the initial resident recipe despite disk_mount=true. No model copy/base/image/kernel created or altered. No engine/memory/batch/cache/context/sampling/trace setting changed.

Before another submission, actual eval.artifacts.freeze_perf and verify now PASS all6 model paths,7 consumed input receipts, original raw pack and original engine/server files. Frozen host receipt retained at lane/resident-freeze-host-r1/frozen.json. PublicdryrunPASS. Standard-r3 uses this fixed deployment/schema; r1/r2 remain raw CPU preparation failures and provide no capacity or SLO number. Continue nativeMTP source/operator/acceptedstate work while standard-r3 runs. Last MTPcomponent43e5e525 has original120B rotary ABI exact plus3testsPASS;3f24ee35 has5linears/2248B exact plus2testsPASS.


### 2026-11-20T20:05:19.965108+00:00 — six-process resident standard reaches GPU capacity refusal

Resident-standard-r3 is the actual fixed-scene result, not a prepare error. Standard stock guest boots; model0 Qwen0.6B becomesready. Model1 Qwen8B refuses beforeloading: Free memory on cuda0=24.48/31.45GiB is less than desired0.85 GPU utilization=26.73GiB. It is the original0.6B0.20/8B0.85 deployment with originalStrataIQ3S auto/batch4, unchanged246Azure6arrivals/lengths/6xscale. Models2to5 neverstart; replay neverbegins, offeredrequests0, all per-modelSLO fractions unavailable. Do NOT call this0/246SLO, strongest possible resident deployment, or an always-resident capacitymaximum. No GPU fraction adjustment/sweep/retry. Originalraw/serverlogs/resident-summary.json preserved and this result row alone committed. Original ModelOSr14 stays11/246; not directly compared to nonexistent resident replay metrics.

Independent nativeMTP work continues: source discovery finds originalproduction125rowprefill using BF16tensorop128x64K64threeStage forFC/o/down and256x64K32fourStage forQKV/gateup. The latter new host layout is observed at two actual widths14336/34816, same iteratorsteps16/112,epilogue[2,4,2,2,16,0,128,16],block128/shared81920. CPU source-bank extraction and original native parameter check run detached as lane/mtp-prefill-native-abi-r1.sh PID1865199; marker lane/mtp-prefill-native-abi-r1.exit. This extends actual original prefills, no new GPU boot or shape sweep. New native changes are still uncommitted pending actual ABI check; five decode projections and120Brotary are already committed/checked.


### 2026-11-20T20:17:58.523963+00:00 — all original MTP projection phases qualified; final freestanding check next

Completed actual MTPsource prefill/draft/tail host ABI adapters:15 original projection calls at production rows125/4/1,5880parameterbytes and all grids/blocks/shared exactly equal. No synthetic GPUshapes/sweep or extraGPUboot. Original125rowprefill has128x64K64threeStage FC/o/down parallel splitK2 with observed reduction row span32;256x64K32fourStage QKV/gateup use serialsplitK3, live semaphores and directoutput (no followingreduce). Existing TensorMatrix already implements serialsplitK; added only its observed newtile/iterator/epilogue facts and qwen3_5 wrappers with fullowned semaphore extent checks. Existing oldtensor wrapper retains reduction row span16. Owner mustzero/retain semaphore cells through the Step fence. Source importer now includes original eager prefill/tail in addition to replayed draft graphs and deduplicates actual weight/shape/kernel cases.

The initial CPUextractor assumed every split has a followingreduction; raw proved serial mode. The next original ABI check exposed only the different parallel reduction launch span, then six C++ alignment bytes between BF16bound at336 and pointer344 (capturedstack K5120 occupied padding340). Normalized that alignment in DERIVED source bank only; originalraw unchanged. Actualfocusedcheck2/2PASS0.03s,15calls/5880bytes differences0. Existing MTP QK/BF16one-positionRoPE120B exact and3checksPASS already43e5e525. Full models CPUconfirmation168PASS/61ignored/0failed completed once; these are host ABI/protocol tests, not nativeMTP GPU arithmetic. Original384BFlashInferFP8KVattention also appears in the same source recording; do not assume MTPKV is BF16 solely because its weights/RoPE are BF16.

NativeMTP remainsopen: remaining fusedoperator factories, Imageweights/programbindings, draftKV plus targetGDN accepted-prefix state restoration, and existing owner output/prefix protocol. Never advertise a capabilityflag or speedup before actual native execution. Resident standard result is committed976b383b: model0ready,8Bcopy0 refuses24.48GiBfree against26.73GiB requested at original.85; no trace/offeredrequests/SLOmeasurement, not an all-resident capacitymaximum. No retry/tuning. Source raw, originalbank revisions and failedCPUlogs all retained.

Final freestanding check is queued after this committed component, canonical Cargo target only (no kernel/Image/base build): lane/mtp-freestanding-confirm-r1.sh, exact local-waker dependency /workspaces/.agent-state/lanes/ws/codex/mtp-freestanding-confirm-r1.exit. Next turn first consume resume and read that result, then continue the actual nativeMTP Image/state/accepted-token work; no repeated sourcecapture boot or outputlocalization.


### 2026-11-20T20:23:05.702609+00:00 — freestanding MTP ABI component confirmation passed

Read/cleared resume at turn start. mtp-freestanding-confirm-r1 ends0: canonical x86_64-unknown-none release/kernel cargo check PASS2.54s (existing42warnings). This completes the prior component confirmation after15originalprojectioncalls/5880parameterbytes exact,120BoriginalMTPQK/RoPE exact,168modelsCPUtestsPASS/61ignored. No kernel/Image/base build or newGPUboot. NativeMTP execution is still absent; no speedup/capability claim. Continue actual Image binding and accepted-prefix state/output integration. In particular, batching target verification must retain the state of the accepted prefix rather than publish a rejected suffix; main model GDN and one-token owner output semantics are being checked before changing their binding.


### 2026-11-20T21:08:59.739792+00:00 — original target GDN MTP verification ABI bound

Actual source-r4 production verifies with original CUDA gdn_decode_post_conv_mtp_kernel<float,3,false>, not the cached non-speculative Triton recurrence prototype. Added fresh host168B arguments for its12borrowed operands, fourinteger fields, BF16norm flag, scale/epsilon and fiveint64strides. The thirdtemplateparameter is the SiLU/sigmoid choice; template3 means HV/H=3, NOT the token count. Temporal state columns are a runtimeinteger. Word108 is dt_bias_type (capturedBF16=1), not numberofrequests; requests are grid.x. OriginalfloatSSM state, BF16bias/norm, H16/HV48 and strides[16384,96,96,16384,819200] match the original entry/ELF. No devicecode written or compiled.

Actual source-bank qwen35_gdn original_mtp_verification checkPASS0.01s:168parameterbytes,grid/block/shared differences0; one-byte-short owned temporal-state view refuses. Existing GDN tests4PASS/2ignored (source MTP separately exercised), old decode behavior untouched. Source fixture admits the query capacity and one reservedzero plus distinct temporal states; it does NOT infer the whole original cache allocation. Installed original caller MAX_FUSED_GDN_MTP_TOKENS=8 is retained; current upstream main has changed (9/SplitV), so actual captured3-template binary/168B ABI governs. Source API reference is https://github.com/vllm-project/vllm/blob/main/csrc/gdn/fused_gdn_decode_kernel.cu; all raw remains original.

State integration facts: original CUDA source slot0 is invalid; accepted count selects a previous temporal state, and each verified token writes its own state. Current native metadata stages handle.slot directly, so mapping cannot be copied unchanged. State allocation/lease indexing, accepted-bank snapshot projection and cached one-token publication must be joined before nativeMTP can run. No capabilityflag or extra ignored headcall is claimed as completion. Continue source-true Image binding and single-owner state/output integration; no new GPUcapture boot is needed to name these facts.


### 2026-11-20T21:22:49.874996+00:00 — original MTP input shares target embedding and exact row-strided concat

Original production MTP input calls at rows125/1/4 use the same source entry/module and the target embedding pointer. Added the original int32-ID/BF16 embedding, two Gemma norms and concatenation host adapter (80B arguments per call), retaining both output pointers as halves of one row-strided [rows,2*hidden] allocation. No second embedding payload, devicecode, native capability flag or new GPU boot. Source exporter joins the actual pre-FC norm owners and original ELF ABI; actual target embedding alias is reported, not a comparison gate. Raw mtp-input.{bin,json} retained under source-r4.

mtp-input-native-abi-r1 exits0: all3 actual calls/240parameterbytes and grid/block/shared exactly equal, focused source check1PASS0.02s; existing tensor check1PASS0.01s (2source tests ignored by default and MTP explicitly exercised). One-byte-short concat refuses before launch. NativeMTP execution remainsopen: Image/program binding, accepted-prefix targetGDN/convolution state, MTPKV and existing single-owner publication/checkpoint restoration. Prefix integration must account for MTP's next-token dependency rather than treating its last KV entry as a target-only prefix. Continue actual integration, not another capture boot.


### 2026-11-20T21:33:37.898040+00:00 — ordered verification convolution preserves every candidate prefix

Added a real command recipe joining unchanged original SG convolution to original fused CUDA MTP GDN recurrence. It serializes candidate convolutions per Request, copies each full compact history by lease slot/temporal column, restores all previously published selections before replacing any candidate bank, then invokes one batched recurrence directly on the dense SG QKV/a/b/z outputs using the CUDA entry's runtime strides. It reuses the existing native Command/Sequence path and existing kernels; no devicecode, secondary queue, state owner or publication loop. The old convolution ABI is factored into its own leaf; the old decode path keeps all preflight checks and exact original3-call serialization.

Reason: captured vLLM speculative convolution has a fixed constexpr slot stride1638400 BF16elements and5timepoints; blindly adopting it would add large per-row holes. The selected composition keeps the SG3-point history cell and stores each candidate prefix compactly with ordered copies. Its extra launches/copies are unmeasured, not a claimed speedup. CUDA GDN consumes dense strides [10240,48,48,6144,786432] for this geometry; previous168B original ABI remains unchanged. Convolution slot0 remains valid for original SG; GDN metadata still needs its separately biased positive temporal slots.

mtp-verify-check-r2 exits0:5GDNchecksPASS0.00s/2source checks ignored by default (originalMTP168B already separately qualified). Original3-call sourcebytes still exact. New combined recipe test covers3+2candidate tokens with reversed lease order, restores preceding every overwrite, each history and correct row/index views, one final168B recurrence, and no emitted work for short history, duplicate lease, zero accepted prefix, late short output or fused-output/QKV alias. Fused recurrence cannot reuse the old separate finalnorm's dead-QKV alias while head CTAs still read Q/K. Native execution is stillopen: caller must charge/bind history and temporal state, stage matching metadata, incorporate the MTPhead, and publish only accepted outputs through the existing owner. Continue actual Image/state/runtime integration; no new capture boot.


### 2026-11-20T21:44:55.106022+00:00 — canonical verification history follows the first publication

Finished the verification composition boundary: after saving each candidate history, copy every Request's FIRST candidate history back to its canonical convolution cell before the fused recurrence/fence. The caller stages GDN column0 as its canonical recurrent cell, so the first published consumed input has canonical convolution plus recurrence even if the CPU output cache is discarded. Later cached accepted outputs must promote their own saved convolution/recurrent/hidden cells before their own Commit. This keeps park/unload/checkpoint correctness out of ephemeral CPU cache bookkeeping. No new execution owner or devicecode. Focused mtp-verify-check-r3 exits0:5PASS/2source tests ignored by default; new test verifies these final canonical copies too, old original3-call ABI unchanged; diff check PASS. Native MTP inference remains absent.

Next integration decisions (not yet implemented or measured): use canonical primary GDN cells plus2candidate recurrent banks; with positive canonical indices1+lease, source SG state_slots19 covers16Requests and reserved0. Candidate indices19+lease and35+lease imply51float recurrent slots, not an assumed17-slot source or a third whole convolution bank. Stage original CUDA MTP accepted=1 with3columns, preserving the first candidate in canonical state; cached g2/g3 Steps copy candidate2/3 to canonical state before output publication. A rebind can discard CPU cached outputs and regenerate from canonical state. Charge the extra recurrent/history/MTPKV/hidden memory through the same model State/Memory, retaining the existing owner-selected KV capacity; qualify actual admitted standard workloads, no benchmark settings/sweep. The already committed convolution composition saves compact histories and avoids captured vLLM fixed stride1638400 BF16elements. SG original recurrent layout is [HV,V,K] and original CUDA accesses V-major/K-contiguous chunks as well; no state transpose is indicated. Actual numerical execution remains unqualified.

Current sole27BImage (read-only): weights_offset4096,weights_bytes20125081600,rope_offset20125085696,rope_bytes98566144,programs_offset20223651840,programs_bytes112189440; schema269684B,2186views,1379extents,21templates,50compiledrecords,52Programs,source state_slots19; servingB16/context8192/KV131072/prefill_rows2048. Original installed Qwen3_5MultiTokenPredictor.forward returns final normalized hidden after its norm(hidden,residual); use this returned hidden for the second autoregressive draft. MTP input/linears/rotary/GDN witnesses and all source artifacts remain source-r4; no second source boot needed.

Continue actual Image/head/state/runtime binding, with no unused capability flag or weight-only GPU boot. Extend current same-Image metadata/programs using existing upgrade.py metadata_parts/assemble_metadata/move_forward patterns, preserving existing IDs/primary weights and invalidating/publishing the one header last only once runtime consumes the descriptor. New MTP fused input and BF16 single-position QK entries need distinct program families; original BF16 projection recipes retain direct/parallel/serial modes qualified from15calls. MTP head can reuse original target Gemma norms, sigmoid gate, SiLU, FP8KV/FlashInfer and main NVFP4 readout. Its KV logical rowk consumes next-token k+1: cache snapshots save MTPKV throughn-2 plus TRUE target last hidden, then restore/bootstrap last MTP row from the actual incoming token. Preserve true target hidden before the MTP head overwrites shared scratch. Store the canonical true/MTP hidden and proposal in the same private State; cached promotions choose the matching prefix. No story/paper/benchmark changes.

Final freestanding confirmation for this completed input/verification component runs detached in canonical Cargo target only (no kernel/Image/base build): mtp-freestanding-input-verify-r1.sh/log/exit. Exact local-waker dependency /workspaces/.agent-state/lanes/ws/codex/mtp-freestanding-input-verify-r1.exit. At next resume read the result, then proceed with the actual Image/head/state integration; do not spend a turn just checking a queue.


### 2026-11-20T21:48:33.728571+00:00 — freestanding input and verification confirmation passed

Read/cleared resume. mtp-freestanding-input-verify-r1 exits0: canonical x86_64-unknown-none release/kernel check PASS2.60s,42existingwarnings. This confirms the completed input/verification host component after original MTP input3calls/240B exact and GDN5checksPASS. No kernel/Image/base build or GPU execution. NativeMTP remainsopen; continuing actual Image/head/state/runtime integration now.


### 2026-11-20T22:01:45.965432+00:00 — original MTP inputs bind through the same Image directory

Added source-driven MTP Image metadata preview and native typed descriptor/weight/program bindings. Private MOSHYB version3 retains all old views/templates/Program IDs, appends19originalMTPviews/13physicalextents and15source projection recipes, and adds only6Programs by reusing byte-identical original containers/entries. No second embedding or NVFP4 readout payload. New program families keep original target unique() selections intact; each WMMA/tensor variant is checked against its original compiled factory, and fused input/rotary geometry/resources against source facts. Descriptor contains ordinals/shapes/scalars only, no captured pointers/handles/context. Actual sole Image is opened read-only; producer has no publish path yet, only small metadata receipts/program-source TSV.

mtp-image-check-r4 exits0. Actual two Mapping layouts bind all MTPweights/norms/BF16RoPE; descriptor-to-original15projectioncalls reconstructs5880parameterbytes and every grid/block/shared with differences0 (2checksPASS1.69s). Existing original parallelprefill ports/matrixshapes bind in the extended sameModel (1PASS1.22s); original schema checks every view/layer/template (1PASS0.36s). Full host parser/loader links51originalmodules plus2callablefunctions:2205views,58Programs,56compiledrecords,21templates,272896Binline schema,inline/bank differences0; plannedImage21235236864B. No Mapping/upload/GPU execution in that relocation check. Initial previewr1 exposed destination MTPaddresses overlapping the OLD rotary range; fixed relocation to touch only retained original view/extent prefixes. All raw failed/success receipts/logs retained.

MTP tensors/programs now have a concrete native binding instead of raw captured VAs. Next: bind this descriptor to the complete head recipe, charge canonical/candidate recurrent cells, compact histories, draftKV and true/MTP hidden in existing State/Memory; stage positive GDN indices and cached accepted-token promotions through existing owner. No capability flag, Scene setting, Image replacement or GPUboot has been added. NativeMTP execution/performance stillopen. OMP's Flash/GPU work unaffected.


### 2026-11-21T06:49:42.716660+00:00 — MTP State and prefix Snapshot component finished; new Flash order adopted

Read/cleared the coordinator's21:55 and06:47orders. Finished the open7source/test paths; results/index.jsonl is another lane's unstaged data and is not included. Native MTP State now charges one same-owner pool for primary SG slots19,51float recurrent slots (canonical1+lease, candidates19+lease/35+lease), compact3-prefix convolution histories, true/draft hidden and proposal rows, and one extra FP8KV pair. Fresh-row clears/metadata use positive canonical slots only with MTP; logical Work/Memory leases and initialization lists are unchanged. Existing private State prefix remains stable across KV growth. Pool bytes are rounded to complete4KMMUpages: the added KV pair/hidden metadata no longer inherits the old32-plane alignment.

Snapshot codec2 projects canonical GDN only, MTPKV for n-1 of n committed target inputs, plus TRUE target last hidden. It omits speculative banks, draft hidden/proposals and the next-token-dependent final MTPKV entry. Prefix1 has129regions/payload153987072B; prefix3 has131regions/payload154056704B; both have344Baddress/slot/capacity-independent schema. Restore to another lease/KVcapacity accepts a different following token without copying its old draft state. Existing non-MTP codec remains336B/128regions/payload154042368B at prefix3.

Checks: MTPgeometry/canonical clears1PASS0.39s; actual Memory Snapshot/CopyPlan metadata at prefix1/3, sourcelease3->target11 andKV32->64,1PASS0.81s; actual MTPmetadata4PASS0.54s. Ordinary-image metadata4PASS0.40s, state3PASS0.37s, Snapshot1PASS0.37s; old soleImage parser/relocation still passes2186views/52Programs/50compiledrecords/46modules, inline differences0. All data fences/MMU tests are emulated, no GPU arithmetic. mtp-state-check-r3/-r4 logs preserve the initial page-alignment failure and physical-slot expectation update; raw never overwritten/deleted. Brief SSHtimeout recovered on the first retry after a growing pause; no network changes.

NativeMTP remainsopen: head recipe, phase-specific known-input/verification tables, cached-token promotion and original owner integration, then sole-Image publication and standard GPUmeasurement. None of the current Image/benchmark/paper/story changed. Existing source-r4 and metadata preview-r4 suffice for continuing it. Important indexing: with target prefix lengthp, canonical MTPKV last rowp-1 consumes current token at positionp; second approximate draft writes logicalMTProwp with RoPEpositionp+1, and target verification consumes current/d1/d2 at positionsp..p+2. Recompute prefix-head rows from true target hidden and target next IDs. Restore bootstraps missing MTProwp-1 from saved true last hidden and actual incoming token.

New order now takes precedence after this commit: Flash expert residency (VRAM capacity from VRAMfree/reserve using reused RAM staging), then fill timing/coexist with omp, number1 documented sleep/CRIU baselines, then27B. A canonical freestanding check for this component is detached as mtp-state-freestanding-r1; continue independent Flash work while it runs. No kernel/Image/base build.


### 2026-11-21T07:12:53.356091+00:00 — one successful fill exposes selection, disk latency and copy costs

Added cumulative owner-side victim selection time/calls in RamTier and exact completed-read latency sum/payload-copy time/bytes in WeightReader. Filler logs only its first successful nonempty expert fill after publishing filled: wall, assign, victim, per-read disk busy sum, copy, blobs/parts/bytes. Disk intervals overlap over negotiated lanes; their sum is not a wall-time partition. Existing selection policy, lane concurrency and disk/Step drainage are unchanged; no new benchmark setting or boot. OMP can read ROLE_GRAPH_FILL_TIMING from its existing text-recovery scene. A performance cause is not claimed before that real receipt.

Checks: existing tier11PASS0.00s; models kernel-host compile PASS3.23s; canonical freestanding models/kernel compile PASS3.36s (42existingcore/8modelwarnings); scoped diff check PASS. The initial standalone target command lacked build-std, corrected to the canonical existing RUSTC_BOOTSTRAP/build-std invocation in fill-timing-freestanding-r2 (exit0); raw r1 preserved. Also confirmed prior MTP State freestanding check exit0/2.01s/42existingwarnings. Timing compiles on real none target; no GPU arithmetic measured. Continue first-priority expert-cache staging reuse in the same activation owner; actual paths os/image/activation/body.rs and owner/graph.rs.


### 2026-11-21T07:23:16.293888+00:00 — expert VRAM residency streams through one retained RAM stage

Removed Body's RAM-first expert preload/mirrors. Mandatory graph arenas still use the same load plan and exact disk Steps. After actual dense/program allocations, graph residency now allocates expert VRAM chunks by actual free/largest VRAM extent minus the existing local-storage/256MiBreserve, independently of RAM cache mirrors. Body allocates one reused staging chunk plus only the actual RAM-resident suffix. Every chunk is filled through the SAME WeightReader over its negotiated lanes; the VRAM prefix then uses the inherited compute channel, original CAB5/GpuDevice and a real identity-checked CE Step. Only exact disk completion allows CE submission; only its drained identity and clear_prepared allow staging reuse. RAM suffix requires its disk fences. Cache filled is published after the whole stream, and the same drained reader transfers to the model. First model round no longer recopies expert VRAM chunks; existing program/dense bank copies remain.

This extends existing Upload instead of adding a GPU owner/queue. Graph Code receives the same channel and combined original mappings; Completed now retains that Upload alongside Residency, so command/MMU capabilities retire after Code and before graph/body backing. The stage stays Body-owned until retirement, avoiding borrowed/free alias races. Failure retains partial disk, CE, mappings and targets. Uncached graph and original native tensor activation retain their existing paths. RamTier can allocate to its existing64chunk capacity beside its unchanged reserve instead of the old16owned-chunk cap: staging mirrors no longer supply the rest of RAM capacity. No kernel/devicecode, alternate Image/build/base, benchmark/paper/design edit or GPU job was added.

Checks cache-stream-check-r1 kernel-host compile exits0; r3 exits0: actual kernel-feature Body9PASS0.78s and Upload2PASS0.00s, tier11PASS0.00s, canonical freestanding models/kernel compile PASS3.38s. Existing GpuDevice integration8PASS0.01s in r2. r2's initial Body/Upload invocations without kernel feature selected zero tests; r3 reran with their real feature and executed them. Scoped diff check PASS. CPU checks validate unchanged disk geometry/Steps and common transport; real new staging/CE execution and residency/performance remain UNMEASURED. OMP owns text recovery and the shared boot; use its next existing scene to read ROLE_GRAPH_CACHE_VRAM, ROLE_GRAPH_CACHE_UPLOAD and ROLE_GRAPH_FILL_TIMING, with full streams for correctness. Do not call this a residency/performance gain before that receipt. Next: qualify one actual stream, per-blob packing instead of max-stride slots, coexist corruption, documented baseline trace, then27B.


### 2026-11-21T07:31:12.165185+00:00 — resident slots packed by each original Expert blob

Added typed CacheChunk/slot-offset geometry to the existing Model port; default placement preserves original fixed stride. Flash prepares immutable offsets/chunks in its same charged Context from original format.bytes; slot IDs/source keys and each three-part blob ABI stay intact. Blobs round to4K, chunk boundaries2MiB; chunk byte limit follows old large-page geometry. Body maps/fills that same geometry, reusing the stage after exact disk/CE fences. Walk's GPU group pointers read the same immutable offsets; IDs outside actual filled prefix are misses. No GPU/devicecode or Image format/payload/settings changes. Dynamic RAM miss-tier slots still use maximum stride; this component compacts resident cache slots only.

Actual soleFlashImage CPUcheck: all12317namedslots,37chunks, payload25105408000B, per-slot padding27996160B, chunk padding32419840B, mappedspan25165824000B versus oldfixed32792780800B. Saved7626956800B (23.26percent), with every original part/source/destination checked. This is byte geometry, not measured GPU residency, latency or correctness. Actual Factory bind checks same12317slot offsets/37chunk records/allparts via the charged949376BContext, and verifies the default fixed-stride port still covers original slots. pack-check-r2:1actualImagePASS0.31s, Body9PASS0.77s, freestandingPASS3.34s. port-r3:1actualFactoryPASS0.33s. Pointer-prefix bounds compiled again in cache-pack-final-r4. Scoped diff check PASS.

Next confirmation is ONE unchanged flash-sharegpt-1client standard through the normal canonical build-submission/GPU path after actual selected-input dryrun. Its current inputs include native0.6B, which the scene unloads: record actual models, never call it Flashalone. OMP keeps text recovery first; no number6/7 completion or performance claims while streams repeat. The full confirmation will inspect actual cache-upload fences, source bytes, fill timing and output streams; it is not a new debug sweep or a weight-only boot. Coordinator/OMP have the new shared Model/cache interface in COORDINATION.md.


### 2026-11-21T07:41:14.078619+00:00 — the apparent native coexist corruption was a collapsed request route

Read actual number7 joint receipt bench-flash-qwen-strata-1795209181726303529 and live serving sources. requests-config.json maps BOTH qwen3.8-flash-next-iq3_s and qwen3-0.6b to the same unqualified /generate. stage.rs resolves Generate0 via first_instance BEFORE JSON parsing; registry.next0 selects HEAD, which that job's activation snapshot shows asFlash Instance2 after native1. admit_body passes that selected Instance and its tokenizer to text_binding.open. mos_text_http_prepare ignores body.model. mos_text_http_image exists only as an unused FFI definition, with no binding/caller. Thus those qwen-labelled streams are NOT native0.6 execution evidence: hitrate-qwen-0 contains token248046, within Flash248320vocab and beyond the live original0.6B hf/config.json vocab151936. The route collapses both logical models onto Flash; no native State/KV overwrite is established by that receipt. Physical coexist correctness remains open until a correctly routed scene actually executes both models. Checked number1 Azure6r14 routes separately: all six already use distinct /generate/1..6, so its11/246 record andnative latency observations are unaffected by THIS routing defect.

Fixed the adapter, not the OS selector or benchmark settings: _model_routes accepts the actual ready registry snapshot, resolves exact logical/display names or the scene's default Image to its actual numeric Instance path; explicit model_instances/copy IDs remain authoritative. Initial replay and later sample-corpus routes both receive that snapshot. JSON model names no longer masquerade as a ModelOS selector in loadgen; its existing distinct-endpoint refusal catches collapsed SGLang/ModelOS routes. Source/scene model IDs, corpus, arrivals, timeouts, references, policy and settings unchanged.

Checks: scene/copy routing20PASS0.302s, including both registry orders and different native/graphIDs, quantized Flash alias via actual scene default, original-copy preservation and exact missing-name refusal. Lifecycle identity1PASS0.008s and loadgen summary3PASS0.754s. Existing real loopback HTTP/SSE transport suite PASS for stockSGLang/vLLM/TRT/ModelOS/unreferenced, arbitrary-length/tied arrivals, explicit model routing and collapsed ModelOS alias refusal; original16turn fixture16/16,1024tokens (CPU fixture, not inference). Raw coexist-routes-r1/-r2 and coexist-loadgen-transport-r2 retained. Packed-prefix pointer bound also compiled freestanding in cache-pack-final-r4 exit0/1.48s. Scoped diff check PASS.

Cache streaming61175859 and packed geometryd937f743 now await ONE complete unchanged flash-sharegpt-1client standard, driverPID2435162 (flash-cache-standard-r1.sh), normal selected-input build/dryrun/standard submission; no outerGPU/build lease. Marker /workspaces/.agent-state/lanes/ws/codex/flash-cache-standard-r1.exit. No selected-build stage has begun while the shared submission lease is occupied; independent routing work above was completed meanwhile. Current scene includes native0.6B then unloads it, so the cache confirmation is NOT Flashalone/coexist acceptance or number6. At resume read actual standard receipts/streams, cache exact CE fences/bytes and first-fill timing before performance conclusions; repair only real failures. OMP retains Flash text recovery and later correctly routed number7. Then assess victim costs/RAMtier classes if measured, finish native coexist correctness and documented sleep/CRIU trace baselines, then27B B16split/MTP. No peer process/index/raw altered; cluster STOP left in place.


### 2026-11-21T07:56:32.733465+00:00 — cache expansion avoids original VA aliases and leaves exact activation demand

Read/cleared coordinator07:45 first order and actual guest bench-flash-sharegpt-1client-1795246551467581914. It refused Residency before any Flash round (code4, memoryNoSpace), with33of37packedchunks allocated. Offline actual-Image check reproduced a concrete VA collision: packed chunk24 spans0x7efd8c800000+0x25800000 across original tensorbanks103..108 at0x7efdae800000..0x7efdafc00000, each0x28a000B. Residency allocates no fresh VRAM at that operation; this error alone was not proof of physical cache budget exhaustion. The enlarged cache retained the capture's base but wrongly assumed its whole larger interval was unused. This omitted address-layout check was mine; it blocked OMP's next text boot.

Forward fix: after packing each chunk physically, its canonical VA advances past every original program/tensor/control alias and both original local/shared driver windows. All slot offsets and Body/Walk pointers move together; slot/source identities and internal3part ABI stay intact. Physical mapped bytes remain25165824000B (37chunks/12317slots), VAspan25761415168B including skippedoccupiedintervals. An actual AddressReservations broker now reserves every one of the422originalaliases, bothwindows and all37cachechunks with no overlap. cache-space-r1 retains the failing collision; r2:2actualImagechecksPASS0.37s.

Also replaced local+256MiB-only sizing with actual remaining unique-Cubin Code, KV, compiled/captured local memory and metadata footprints, plus the existing256MiBmargin. Before EACH optional dense/program/cache allocation, the SAME Memory.needs_room_for checks its candidate followed by the exact future allocation sequence; current free/allocated VRAM already includes admitted native backing. Quantity and contiguous/alignment demand both count. The existing graph Program RAM frame is prepared once before placement and reused for real Code, avoiding a second binding table or large owner-stack array. Budget preview allocates no device object/channel. Code duplicate-module preflight2checksPASS0.36s, original realFactory binding1PASS0.36s; freestanding models/kernel compilePASS3.42s; scoped diff checkPASS. No device code, benchmark setting, new Image/base/tree or native model tuning.

Own standard-r1 selected-build/dryrun passed, then its replay command remained queued without a guest/launcher. Cancelled ONLY verified own childPID2439239 (parent2435163 under own2435162) by exact TERM, to avoid booting known-broken code; driver records return-15/marker241, not a measurement. OMP2435911 and every other process/lease untouched. Existing peer failed boot raw remains. A single corrected same-scene full confirmation will be detached as flash-cache-standard-r2 after this commit, normal canonical selected build/dryrun/standard locks, no private outerGPUlease. Need actual Residency+cache CE fences and first round before saying fixed on hardware. OMP keeps text/frontier ownership; coexist routing8670bce3 stands and number7 stillneeds truly separate correct streams.


### 2026-11-21T07:57:28.027522+00:00 — corrected same-scene confirmation detached

Forward fix0d76a3f7 committed/pushed. flash-cache-standard-r2.sh now detached through normal selected-input build/dryrun/standard submission, sole canonical build and no private outerGPUlease. Job /workspaces/modelos/jobs/bench-flash-cache-standard-r2; exact local-waker marker /workspaces/.agent-state/lanes/ws/codex/flash-cache-standard-r2.exit, written without newline to local/codex.wait. On resume first read/clear coordinator message, read this driver's stage/error/guest receipts, verify Residency completion, same-owner cache CE fences and first real round/output text. The previous failure was before the first round; no hardware success or timing gain is claimed. All CPU fixes are committed, only peer results/index.jsonl remains dirty. Further cache/fill decisions depend on this actual run; no queue polling turn.


### 2026-11-21T08:11:14.381697+00:00 — real streamed cache reached416round fences; text remains unqualified

Read/cleared resume (empty), currenttodo/coordination/cont and actual standard-r2 driver/guest/streams. Driver exits0; selected build/dryrun and unchanged fullscene ran at08:02to08:05UTC, source d28e3383. REAL hardware: Residency mapped463parts; exact remaining budget0xf8200000B;33of37cachechunks inVRAM,0x53ca00000B, all37cachechunks finishdisk/CE activation on the SAME inheritedchannel. All12317namedslots loaded with one stagingbuffer, fourresidentRAMchunks and5632dynamicRAMtier slots.416preparedRounds allfenced, noRoundrefusal. Native0.6B exists but is unloaded before/after the scene; this is not simultaneous coexist or a Flash-onlyboot. Actual request route now/generate/2. This confirms the VA/physical-admission/cache-stream mechanism through real model work.

Text is NOT accepted: the five128-IDstreams have15/2/15/71/37distinctIDs, with long repeats ("Based on on on...", "and and...", "HereHere..."). mismatchreference unavailable; no number6/7completion or performanceacceptance claimed. Raw automatic counts remain640tokens, but completion is not correctness. Compared by the same log fields with coherent-reference bench-flash-prefill-1client-1795132715328585839: current/reference medianlaunches2351/2438; prepared-to-fence228.684/124.577ms; fence-to-fence236.956/128.045ms; per-Roundreadincrements157/442; fill176529.5/3260us, compute24377/19088us, GPU17292/4655us, plan754/127us. Changed outputs/scheduling/residency prevent a causal throughputcomparison. Parsed report cache-standard-r2-review.json retains bothrecords.

First cold fill only(layer0,4blobs/12parts/8,704,000B): wall13.077937ms, assign1.909us, victim373ns/4calls, diskbusySUM36.360790ms(overlappinglanes), payloadcopy4.624181ms. This excludes victim sampling AFTER the tier fills; it cannot clear or blame the suspected full-tier random scan. Correct next evidence is one actual replacement fill in the next ordinary text scene, not a new policy based on the cold fourchoices. Also found a measurement-boundary issue: this SAME WeightReader now carries36951activation-partreads intoFiller, so firstRound cumulative39339reads includes preload; actual firstRoundservice2388. LaterreadDELTAmetrics above are unaffected. Will retain an adoption baseline for service counters and add one first-eviction timing sample without changing policy/concurrency. OMP retains text/frontier fixes.


### 2026-11-21T08:13:41.059500+00:00 — service read counters exclude preload; one replacement fill is observable

Filler now takes a reads baseline when it adopts the SAME activation WeightReader; its service counts exclude immutable cache preload again. Raw standard-r2 cumulative counts remain untouched. Added a RamTier actual occupied-key replacement counter (cold allocation and hits do not increment it), and one additional fill observation only when an occupied key is first replaced. ROLE_GRAPH_FILL_TIMING now labels replacing0/1 and eviction count, so the cold4choices cannot be confused with full-tier sampling. Both samples publish filled before logging and retain overlapping-disk-latency SUM labels; no selection policy, source reads, lane count or concurrency changes.

Existingtier11checksPASS0.00s include cold/hit/noeviction, first occupied replacement and retirement-counter reset; canonical freestanding models/kernelcompilePASS3.38s. Scoped diffcheckPASS. Next ONE unchanged standard serves as the actual requested replacement-cost measurement; text still judged separately, with no number6/7performanceacceptance. Continue independent existing baseline-adapter work while it queues, and consume its real profile as soon as it finishes.


### 2026-11-21T08:20:17.994306+00:00 — queued warm measurement exposed a peer recursive lease; baseline support audited independently

Actual lock evidence08:17: outerbash2455280/flock2455281 owns gpu.lock; bench2455567 holds mtp-build.submit.lock; its childflock2457915 independently waits on gpu.lock (WRITE* blocker2455281). No QEMU existed. Own r3 driver2461540/python2461541 simply waits on buildsubmit (WRITE* blocker2455567). This is another outer/innerGPUlease deadlock, not a slow cache/kernel or needed operator decision. Delivered exact chain to COORDINATION.md and existing flash/coordinator resume-msg inboxes; consumption/recovery not yet established. Stopped/changed no peer process, lease or network. The owner lane chooses its repair. Own standard-r3 marker /workspaces/.agent-state/lanes/ws/codex/flash-cache-standard-r3.exit remains its actual dependency; local-waker watches it, without repeated queue polling.

Independent original baseline support audit completed while queued: azure6-lifecycle-support-review.json records deployed model/port/share/checkpoint identities only, no credentials. Existing resident adapter has recorded246Azure6requests at1/6scale,6privateprocesses (0.6Bports8001/8301,8B8101/8401,Flash8201/8501), with the prior fixed resident capacity refusal preserved. Existing sleep1/2 and CRIU adapter is a two-model active/target switch with sequential128/1samples, not Azure6replay. The sole CRIU scene provides a0.6B SGLang checkpoint at /workspaces/multi/criu-activate/checkpoint, port8300; no8B/Flashsnapshot is specified. Generalizing replay requires real model lifecycle/idle-memory ownership and correct stream routing, not renaming that pair result or six copies of the0.6B checkpoint. No baseline settings/deployments/extraGPUjobs changed. deploy-model-service skill classifies this as bounded existing Workspace benchmark processes, not a formal/public service; original launcher/Backend owns cleanup.

This turn's committed real outcome is cachehardwareconfirmation eb1b719b plus instrumentation99ea34e2 (tier11PASS/freestandingPASS3.38s), with actual text still unqualified. Highest-priority next decision depends on the real replacement sample: distinguish victim CPUtime from overlappingdisklatency and payloadcopy after first occupied-key reuse, then change policy only if that evidence supports it. OMP continues text/frontier; native coexist correctness and same-trace sleep/CRIU adapters follow, then27B. No private wait for a coordinator answer; the detached standard resumes through the normal lease once its owner repairs it.


### 2026-11-21T08:30:01.395480+00:00 — first real replacement is not victim-bound; remove unconditional poll UART

Read/cleared resume(empty), updatedtodo/coordination/cont and r3 actual artifacts. Outer driver exits143 with Terminated; no completed done.json/requests.json or driver final JSON. Termination origin is unestablished. Its VM is no longer alive and a normal peer job owns the GPU now; Codex stopped no r3/peer process. Treat r3 only as partial actual GPU evidence (422Roundfences), not a finished standard. Parsed fields and raw source preserved in cache-standard-r3-partial-review.json and a specifically partial result row.

Actual first occupied-key replacement atlayer1:1blob/3parts, wall2122945ns, assign17690ns, victim16673ns/1choice, copy79608ns, per-read diskbusySUM3763679ns(overlaps). Victim is0.785percent of this fill's wall; this observation does not support changing random selection to a free list. Cold4blob sample: wall11924580ns,victim445ns,copy4545756ns. Both bytes fields are interrupted by direct engine UART output and unavailable; do not infer copy bandwidth from them. Partial timing is valid only for the intact prefix fields.

Found a concrete common hot-path regression:87c7db41 added unconditional synchronous ROLE_ENGINE_POLL_ENTER to EVERY poll_gpu call. Coherent4ca8f338 reference:0lines/460391logbytes/564fences; currentr2:235912poll-entrylines/17088195logbytes/416fences; r3:237451poll-entrylines/17212309logbytes/422fences. This work runs in the same owner that polls disk Steps and visibly splits the profiling line. Removed ONLY that8line diagnostic in os/engine/step.rs; no option, policy, kernel/devicecode, execution/fence/ownership or error log change. Source was clean before this edit and change coordinated with OMP. ExistingGpuDevice8checksPASS0.01s; freestanding models/kernelcheckPASS4.46s; scoped diffcheckPASS. The trace is provably extra work, but its share of fill time requires the next actual unchanged standard; no causal throughput gain claimed yet.

Next one full same-scene confirmation r4 after this commit compares launches/fence interval/fill/read/copy/victim and full text with r2/r3 and4ca8f338. Keep ordinary build-submission/GPU leases, no outerGPUlock. OMP retains text/runtime; r2/r3 did not qualify number6/7. The old recursive lease was repaired externally; do not confuse its former queue stall with runtime fill cost. Baseline adapters and native27B integration remain next after this active fill task, original settings/raw/peerindex preserved.


### 2026-11-21T08:31:55.066469+00:00 — same-scene poll-trace confirmation detached

950e8aad committed/pushed (onlyhotpollUART removal, partialr3profile row and report). ONE unchanged flash-sharegpt-1client standard-r4 nowdetached through normal selected-inputbuild/dryrun/standard launcher; marker /workspaces/.agent-state/lanes/ws/codex/flash-cache-standard-r4.exit. It must finish a real fullscene, verify hotpolltracecount0, compare exact timing/reads/launches and parse fullstreams before performance/functionclaims. Source/fences/selection/workload unchanged by this fix; OMP may separately advance text in main. Actual warmprofile already rejects victim as the dominant cost of its observed fill, so no new evictionpolicy was added. Highest-priority next decision nowdepends on this run. Baseline adapter/snapshot gaps remain recorded for workafter the live fill issue; no fake six-model baseline or new settings. cont/report committed; local-waker watches this exact marker without queue-only polling.


### 2026-11-21T08:39:04.975720+00:00 — full no-poll-UART scene completed; source Reader still serializes four lanes

Read/cleared resume(empty), updatedtodo/coordination/cont and actualr4 complete artifacts. Driver exits0, fullscene done,447Roundfences; poll-entrytracecount0, log1,090,976B versusr2's17,088,195B/235912poll-entrylines. Allcacheuploadfencesagain. Current/r2/reference4ca8f338 medians: kernels2390/2351/2438; prepared-to-fence98.361/228.684/124.577ms; fenceinterval106.103/236.956/128.045ms; readincrements130/157/442; fill54024.5/176529.5/3260us; compute25045/24377/19088us; GPU19480.5/17292/4655us. TTFTmedian8.603s andTPOTmedian153.963ms in currentrawrequestreceipt. SharedOMPtextchanges and differentoutputs/rows prevent attributing the entire change to UART or claiming qualified throughput.

Still NOT a functionalnumber6/7receipt: five128IDstreams have9/11/22/25/37distinctIDs, then repeat("GraphQL Engine is is...", "eeee...", "HereHere..."). Native0.6Bloadedthenunloaded; actualFlashroute/generate/2. No independentmismatchreference. Firstreplacement sample currentlayer46:1blob/3parts,wall1321548ns,assign16580ns,victim16133ns,copy119704ns,diskbusySUM2281510ns(overlapping). Againvictim~1.22percent of samplewall, not a reason to replace policy. Bytes field still interleaves with OTHER per-round directdebug output; leave unavailable rather than inferbandwidth. cache-standard-r4-review.json preserves comparisons.

Concrete remaining concurrency defect found in live source: WeightDisk opens4logical devices using port.reader.fork(), but Reader::post_read has ONE shared.owner and rejects every differentport until its acceptedreads drain. Thus four WeightReader lanes actually serialize over one shared source, despite the underlying ModelDisk having4realnegotiatedvirtio queues. DiskDevicebusy timestamp begins at Stepacceptance, so overlapping busySUM includes lanes blocked at this arbitration; it does not prove physicalparallelI/O. Underlying Queues.poll completions are out-of-order/untagged, so simply deleting the exclusiveowner check would steal fences. Next fix lends one original physicalqueue per read lane through canonical source/Reader arbitration, retaining whole-source exclusion against image/copyports and per-lane exactcompletionownership. No secondcontroller/ring, no reset, no guessed FIFO, no devicecode. OMP owns modelruntime; interface work is os/disk.


### 2026-11-21T08:46:25.282101+00:00 — original physical read queues are lent independently; formatter truncation corrected

Fixed the proven source serialization rather than the low-cost victim policy. BlockQueue now describes its real independent read queues (single-queue defaults unchanged). ModelDisk forwards those capabilities to the SAME negotiated VirtioBlockQueue records. Reader::fork_lane lends one physical queue with its own accepted-command owner; WeightDisk uses lane0..negotiated-1 instead of four exclusive whole-source forks. Different physical lanes can submit concurrently and poll ONLY their own completion stream. Same-lane forks remain exclusive. Whole-source ports and all lane ports exclude each other until their accepted commands drain. Untagged completion order across queues is never guessed; no aggregate FIFO ledger. A foreign/uncertain completion retains every original destination and quarantines the shared source. Source/copymetadata stilluses the canonical admitted device/rings/pins, no reopen/reset/writable grant/newGPUowner. Existing whole-source native activation semantics and defaultsinglequeue transports remain.

Checks: disk66PASS0.00s, including2new actual virtio wire+Reader tests for concurrent lanes, reversed completion, same-lane/whole-source exclusion, bounded authority, inner fenced failure, shared uncertainty and retained destinations. ExistingSource-copy/no-reopen checks pass. Kernel-host compilePASS and canonical freestanding models/kernelcompilePASS3.49s; final formatter-inclusive Nonecheck alsoexits0. Scoped diffcheckPASS. No devicecode or scene/settings change. Actual extra physical concurrency/fill speed stillneeds one full unchanged standard; one r5 will confirm both source-lane behavior and text, with OMPmodelruntime kept separate.

Correction to earlier r3/r4 interpretation: the finalbytes field did NOT establish concurrent serial interleaving. Measured formatter payload is337B against runtime.note's existing320B buffer, so it truncates bytes AND the newline; the next unrelated log then appears on that line. Removed redundant victim_calls (one selection per neededblob) to307B, leaving the common buffer/OMP runtime untouched. Full calculation receipt fill-format-review.json. The already reported wall/assign/victim/diskSUM/copy prefix fields fit and remain valid; bytecounts/bandwidth remain unavailable in those raw records. The synchronous per-poll UART trace was independently real extra work, and its removal r4 was hardwareconfirmed, but the missing lastfield has this distinct formatter cause. Raw old logs and interpretations remain with this explicit correction appended.

## 2026-11-21T08:49:10Z — original standard r5 queued after physical read-lane fix

Source1e352f71 is committed and pushed on main; only peer results/index.jsonl remained dirty. All disk66PASS, final canonical freestanding models/kernel checkPASS1.44s/exit0. Same physical queues are lent separately without reopening/resetting their transport, preserving completion ownership/quarantine; actual hardware fill benefit remains unmeasured. FILL_TIMING correction:337byte record exceeded320byte formatter; removed only redundant victim_calls, now307bytes. Earlier missing bytes were formatter truncation, not established UART interleaving.

Detached own driver2482712 runs ONE unchanged flash-sharegpt-1client through selected inputs build, real dryrun, normal standard job and normal internal GPU lease; no outer lock. Job /workspaces/modelos/jobs/bench-flash-cache-standard-r5; marker /workspaces/.agent-state/lanes/ws/codex/flash-cache-standard-r5.exit. No original policy/workload/benchmark-setting/device-code edit. Original inputs include native0.6B which scene unloads, so neither Flashalone nor coexist acceptance. Read actual disk/copy/wall and fences/read increments plus every output stream when finished; SUM busy does not establish bandwidth. Text still OMP first/alone; no number6/7/G2 claim.

Next real decision depends on r5 receipt, so hand off to local-waker with exact marker path and preserve raw data/peer processes. COORDINATION.md records source/queue and corrected formatter interpretation.

## 2026-11-21T08:52:26Z — physical read-lane standard r5 full receipt

Read/cleared resume(empty), todo/coordination/cont; r5 marker0 and all build/dryrun/standard stages0. Source cfc89e40 includes original-lane fix1e352f71, no new Flash runtime commit between r4/r5. Full485prepared/485fenced;33/37cachechunksVRAM(0x53ca00000B), allcachefences, hotpolltrace0. Current/r4/r2/reference medians: fill27.0335/54.0245/176.5295/3.260ms; fenceinterval94.5052/106.1027/236.9561/128.0454ms; readincrements127/130/157/442; kernels2351/2390/2351/2438; compute23.961/25.045/24.377/19.088ms; GPU21.370/19.4805/17.292/4.655ms. This source removes physical admission serialization; exact workload outputs/round counts differ, so these observations are not a qualified throughput ratio or all-cause attribution.

Cold4blobs/12parts/8704000B: {"assign_ns": 3455, "blobs": 4, "bytes": 8704000, "copy_ns": 4361659, "disk_busy_ns_sum": 18214162, "evictions": 0, "layer": 0, "parts": 12, "replacing": 0, "victim_ns": 293, "wall_ns": 7391400}. First occupied replacement5blobs/15parts/11648000B,3evictions: {"assign_ns": 60726, "blobs": 5, "bytes": 11648000, "copy_ns": 3252284, "disk_busy_ns_sum": 11051544, "evictions": 3, "layer": 27, "parts": 15, "replacing": 1, "victim_ns": 60053, "wall_ns": 5325074}. Victim60053ns versuswall5325074ns(1.128percent), no evidence to change original random policy. disk_busy_ns_sum may overlap and includes acceptance waits, not wall/bandwidth. Complete bytes/newline now retained after307byte formatter fix.

Raw5complete/640tokens, TTFTmedian6510.930288ms/TPOT104.015638ms; reference unavailable for all5, pass_ is diagnostic only. Streams [('sg5-0', 128, 18), ('sg5-1', 128, 72), ('sg5-2', 128, 7), ('sg5-3', 128, 71), ('sg5-4', 128, 43)]. Some coherent passages, others HereHere/repeated syntax: still no number6/7/G2acceptance. Native0.6loadedthenunloaded, Flash /generate/2; neither Flashalone nor coexist result. cache-standard-r5-review.py/json retain comparison and exact records; original raw preserved. Continue number1 documented vLLMsleep/CRIU support on same six-model trace, without reclassifying resident refusal or editing benchmark settings.

## 2026-11-21T08:58:04Z — recorded six-model lifecycle adapter, before real sleep1 confirmation

Added actual recorded_replay support to existing lifecycle path for non-together deployments. Original recorded-arrival loadgen, corpus/scale/lengths/timeout/SLO remain unchanged. Per-model proxy endpoints pin their Backend through the entire upstream HTTP/SSE response; bytes forward with read1 immediately, no token parsing/buffering. Due-time TTFT includes waiting/wake/restore. Real park/free-memory deltas size each wake; idle LRU backends may park for capacity, active streams cannot be parked. Same-model requests and different models whose measured requirements fit may run concurrently; no fixed single-active limit. With every model parked, attempt actual activation even if old footprint estimate does not fit, so estimates alone never invent a capacity refusal. Unknown transition failure is retained rather than reusing uncertain state.

Reuse existing vLLM sleep1/2, Backend restart and CheckpointBackend restore; retain original static resident/two-model sample paths. Backend.start now applies the deployment env already present in original six-model config (previous standard-command branch ignored it, including separate VLLM_PORT values/shared caches). No new argument/share/cache policy or benchmark scene edit. NVML present in existing perf environment; existing installed vLLM gpu_worker and dev sleep API confirm current control operations. SSE proxy uses OS connection backlog, no five-connection bottleneck.

Focused8testsPASS1.367s: real HTTP earlychunk beforeEOF, exactbody/path/auth bytes, fullstream pin/release, concurrenttwo-model and same-model leases, capacity wait/idle-only eviction, timeout/uncertain-wake nonreuse, exactsixroutes and original246replayclient config, unchanged resident routes; existing scene identity/summary included. Finalpool4PASS after all-parked actual-attempt refinement; py_compile/diffcheckPASS. No real GPU baseline result yet. Next run derives only documented sleep1 mechanism from the original resident six-model deployment/trace, preserves its refusal as separate evidence, normal test perf submission; no invented CRIU snapshots (only existing0.6B available).

## 2026-11-21T09:01:00Z — original Azure6 sleep1/sleep2 full runs detached; CRIU snapshot gap retained

Adapter be4e19b0 committed/pushed. Original headline-azure6-resident dryrun PASS, frozen into eval/bench/scenes/bench-headline-azure6-sleep1-r1.json. Lane-only azure6-sleep1-r1.json and sleep2-r1.json derive that exact resolved six-model deployment: assert original models/argv/env/static shares, artifacts, corpus/scale/lengths and120s timeout identical; only documented lifecycle mechanism together=false/level1or2 and truthful run provenance differ. No tracked benchmark settings/scene/manifest edited, no resident-refusal relabel. First raw verify(config) call rejected directory because raw declarations lack frozen receipt.directory; actual paths exist. Normal test perf freeze now generated inputs.json/perf-prepared.json/client-ready.json, so used framework directory receipts instead of bypassing them. No input/path altered.

Own detached driver2489241 runs normal ./modelos test perf --build /workspaces/core/mtp-build --config <lane-derived config> --output /workspaces/modelos/jobs/bench-headline-azure6-sleep1-r1 (then sleep2-r1) --wait, each fixed documented level once. No outer GPU lease or second build/Image/base; original vLLM native sleep plus original Strata stop/start, not six vLLM models. Parent log azure6-sleep-standard-r1.log, per-level logs/exit markers and final driver.json. Final marker /workspaces/.agent-state/lanes/ws/codex/azure6-sleep-standard-r1.exit. Nothing is a completed baseline/SLO until actual ready/replay receipt; preserve setup refusal distinct from0/246 and from capacitymaximum. Need read all actualsetup/server/transition/request artifacts when marker appears.

Independent CRIU inventory: /workspaces/multi has only criu-activate/checkpoint at depth3; existing result.json is preparation_only=true,13767173271B, original single0.6B publicdump, zero measurementrows. Existing checkpoint config restores its fixed8300 endpoint with publicmount/plugin/stdio metadata. No actual8B/Flash/per-copy snapshots found and no retained dump implementation in tracked Python/shell sources. Therefore adapter supports existing CheckpointBackend but six-model CRIU evidence remains open, not fabricated/relabelled from0.6B. Next first resolve actualsleep1/2adapter qualification, then realcheckpoint preparation, then27B as ordered; OMP retains Flash text. cont/report/coordination record this handoff; local-waker watches exact final marker.

## 2026-11-21T09:04:51Z — sleep1/2 r1 startup IPC fault recorded and fixed forward

Read/cleared resume(empty), todo/coordination/cont. Finaldriver marker1: both levels exit1, full done/perf-done artifacts present but no requests offered. Both first0.6Bprocesses stop in ZMQ bind: No such file or directory for /run/vllm-copy-8001/<uuid>. This follows be4e19b0 applying original deployment env, which overrides temporary IPCroot with the declared namespace whose parent was never made. Not a GPU/RAM refusal, not0/246 or SLOmeasurement; failed rawlogs/data preserved and explicit separate result rows added. Host client NVMLwarnings are not guest GPU failure evidence; guest passed initial pool NVML and reached vLLMstartup.

Fixed Backend.start after effectiveenvmerge: for declared VLLM_RPC_BASE_PATH mkdir parents before Popen; otherwise retain original short owned /run/vllm-* TemporaryDirectory. No unused extra tempnamespace on declaredpath, no share/argv/port/cache/benchmark-setting change. Applies to explicit argv and standard vLLM deployments. Regression does REAL AF_UNIX binds inside mocked childlaunch for two declarednamespaces, checks perprocessVLLM_PORT and sharedcache unchanged; no GPU/mockresult acceptance. All9focusedchecksPASS1.374s, diffcheckPASS.

Next normal samefixedlevel1/2r2 confirmation after commit, exact original r1 configs/deployments/trace; change only source fix/outputjob paths. CRIU snapshots and27B remain ordered after baseline qualification. OMPtext/runtime untouched, no processes stopped or network changes.

## 2026-11-21T09:06:56Z — sleep1/2 r2 confirmation and recovered CRIU preparation pointer

IPCfix8a1169da and separate sleep2r1failure row47696a55 pushed. Samefixedlevel1and2 r2 driver2490479 detached, normal test perf/internal leases; lane azure6-sleep{level}-r2.json are byte-for-byte copies of r1 configs (equalitychecked, no digest work). Jobdirs bench-headline-azure6-sleep1-r2 then sleep2-r2; marker /workspaces/.agent-state/lanes/ws/codex/azure6-sleep-standard-r2.exit. No claimed requests/SLO/capacity result before receipt. No peer process touched.

Independent CRIU continuation found real old capture implementation in Git: removal5ee3a6b2, parent path serve/multi/criu-activate.py (and criu-restore.py); no checkout/revert/sourcecopy. Original launcher used unshare mount+PIDnamespace, public CRIU/CUDA plugin dump with external mounts, then immutablecheckpoint. Existing raw /workspaces/uefi/q3-criu-separate-r1.sh and lifecycle-criu-separate-r1.json identify later adapter tests, but name obsolete /workspaces/uefi/build; do not run them or create that build. Original capture adds SGLang Triton/B1/skipwarmup flags (oldscript lines126-127), so its0.6Bsnapshot cannot simply be labelled the current six-model vLLM/Strata deployment. New same-deployment snapshots must be captured from actual original processes/ports, permodel/copy, with currentcanonical guest and exactpublic mount/stdio metadata. This is an implementation pointer, not CRIU completion. Existing checkpoint/preparation raw never changed/deleted.

Next first read actual r2setup/server/transition/requests receipts and correct live lifecycle issues; then prepare real matchingCRIU snapshots through this original public method, then27B priority. Waiting now is for qualification of the adapter that all those lifecycle baselines share; local-waker uses exact finalmarker. cont/report committed, COORDINATION updated.

## 2026-11-21T15:21:26Z — r2 sleep1 actual RAM OOM; sleep2 external-bundle mount fixed

Read/cleared resume(empty), todo/coordination/cont. Bothr2stagesexit1/noarrivalsoffered. IPCfixworked: actual0.6B and8B became HTTPready. Sleep1:0.6B parkfreed5.54GiB, backed1.28GiBCPU;8Bstartready then its sleepcaused guestglobalOOM at323.638s. Kernel killed EngineCore613(total-vm75237000kB,anon2858920kB,shmem21079560kB); MemInfo8386954pagesRAM/noSwap,shmem23672312kB, filecache~1kpages. This is real original32GiB RAM exhaustion at first8Bpark, not previousIPCbug, not complete six-modelcapacitymaximum or0/246SLO. No memory/share/sleep-setting tuning and no repeat of this known refusal. Rawkernel/server/transition artifacts preserved; explicit separate result row.

Sleep2actuallyparked0.6B(free26,807,762,944->32,757,383,168B) and8B(free4,863,885,312->31,684,362,240B); thenmodel2Strata failed ModuleNotFoundError serve. Hostimmutable asset contains real state/source/serve/server.py, configuredPYTHONPATHcorrect; guest exported /workspaces,/local-nvme/models,/local-nvme/timing but not declared /local-nvme/assets/originalbundle. Not RAM/GPUrefusal.

Fixed stock.prepare to export declared external read roots as minimalparentdeduplicated9pshares with hostreadonly=on andguest ro; generated init mounts them beforeworker and rawlocal-read-inputs.json records exports. eval.perf passes existing lifecyclemodel paths as internal external_roots, so originalworkspace visibility/runtime prerequisites and originalexplicitread_roots remain asbefore. No new userconfig/scene/workloadflag, source/data copy or modelparameter change. Shellquote mount paths. Targetedtestcaught an initialcommandordering omission beforecommit, then final11checksPASS0.636s: actual generatedinit+payload pathwithspaces, directory/filededup, readonlybothends, originalworkspaceunchanged, actualperflifecycle caller, existinghardlink/payloadchecks and5lease/HTTPchecks. Scoped diffcheckPASS.

Next one unchangedsleep2r3 confirmation only; sleep1OOMrecordkeptasmeasured. CRIU matching snapshots then27B continue. OMPmodelruntime/source untouched, peers/raw/index preserved.

## 2026-11-21T15:22:55Z — sleep2 r3 normal confirmation; public CRIU capture requirements read

RAMOOMrefusal f28c56b7 and externalinputmountfix f8f4564a committed/pushed. Own driver2524895 now runs ONLY originalsleep2r3 through normal test perf/shared GPUlease. Lane azure6-sleep2-r3.json equalsr2 byte-for-byte; same6deployments/246arrivals/scale1/6/shares/argv/env/timeout, no retune. Job bench-headline-azure6-sleep2-r3; parentmarker /workspaces/.agent-state/lanes/ws/codex/azure6-sleep-standard-r3.exit. No repeat of knownsleep1RAMOOM. Actualreceipt, including assets9pmount andStratareadiness, needed before any replay/SLO claim.

While confirmation runs, read actual5ee3a6b2^:serve/multi/criu-activate.py lines80-180. It REQUIRES PID1 switch_root and /run/busybox, disables io_uring forCRIU, loads publicdiagnostic/netfiltermodules, launches originalengine via setsid -- cuda-checkpoint --launch-job inside unshare --mount --pid --fork --mount-proc, with private/dev/shm and/tmp tmpfs and stdio opened INSIDE thatnamespace. It reads exactnamespacechildPID/NSpid1, dumps with publicCUDAplugin and explicitexternalroot/workspace/disktiermounts, then joins originalnamespace; real inventory.img before receipt. Existing restore-sibling path retains thisownership model. Originalcaptureused0.6BSGLang specialTriton/B1/skipwarmup flags; they must not be inherited by new same-deployment6modelcaptures. Currentextraexternalasset9pmounts and each actualdifferentport must be reflected in matchingnewcpmetadata. No obsoletebuild/script launched, no oldsnapshot relabelled, no newdevicecode or clone/tree.

Next first qualifycommonbaselineguest/readpath with r3, then integrate untimedcapture into same Backend/CheckpointBackend so original modelargv, ports and mounteddata are retained (with only publiccheckpointcontroller/namespace surrounding them), and actualnewimmutablepermodel/copy snapshots precedeCRIU replay. Originalrawcheckpoint/captures/failedruns preserved. cont/report/coordination updated; local-waker watches exactr3endmarker.

## 2026-11-21T15:35:57Z — stop-all-tests order consumed; r3 interrupted setup retained

Read resume15:18and15:30orders FIRST and emptied it; then updatedtodo Quotes370/371, coordination andcont. Latestoperatororder supersedes cache-debugboot request: NO test/build/boot/bench/job/measurement until coordinator records designmatches. Codeonly in qwen3_5 andeval, hosttests may be authored but ARENOTRUN. Coordinator ownsos/andFlash; no changes there.

Sleep2r3 finaldriver1/child-15, done/perf-done error terminatedbysignal15; guestQEMU SIGTERMfrom2527094bash matches coordinator exactpidstop. Not unexplainedfailure or measuredcapacity. Beforestop:0.6B+8Bpark200OK, Flashloaded andparked, fourth0.6Bcopy reachedCUDAgraphcapture. Thus readonlyexternalassetshare reachedrealStrataHTTPready thisrun, but no246rowreplay/all6setup/SLO. Sixtransitionrecords, originalrawpreserved, own explicitinterruptedresultrow. No further confirmation launched.

Numerical correction from coordinator audit accepted: fromd28e3383 cachecommits r2-r5 round6 picks_hi differs from4ca8f338reference, whereas2100fbf4andearliermatch. Previous fill/round observations stand only as raw timing of differingexpertcomputation, NOT qualified correct-model performance; restate only after coordinator restoresmatchingpicks. No cache/source edits byCodex undernewonewriterorder.

Currentcodepart: native27BMTPheadbindings through same model-ownedRecipe/Compiled/Step, originalsourcekernels only. Read currentDescriptor15projectionrecipes, MtpInput/1Drope ABI, state canonical/candidateMTPKV/hidden geometry, originalSGLang qwen3_5_mtp forward; plain BF16 fc/projections surround shared targethead. Preparing draftrecipe and neededcaller-ownedscratch with hosttests leftunrun. Inference/targetverification/promotion and soleImagepublication remainopen; no newdataImage or executionowner.
