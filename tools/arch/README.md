# Architecture export and independent dataflow lowering

The generator reads only library ExportedPrograms, their HF configuration,
and original FlashInfer Trace Definition JSON. It reads no native architecture
graph, scratch layout, or operand signature. This is a CPU graph artifact,
not a runtime replacement.

Earlier commits 7df6800d5/c4c449608 reused native buffer/operand ABIs; their
zero-difference results were binding-reuse checks, not independent generation.
Those lowering commands have been removed. Raw earlier receipts remain in the
lane directory.

```bash
P=/workspaces/venvs/perf-sglang/bin/python
A=/workspaces/.agent-state/lanes/ws/arch
export CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
$P tools/arch/arch.py export-q27 --model /local-nvme/models/qwen3.8-27b-nvfp4 \
  --output $A/q27-independent-export
$P tools/arch/arch.py definitions --output $A/flashinfer-trace
$P tools/arch/arch.py lower --bundle $A/q27-independent-export/bundle.json \
  --definitions $A/flashinfer-trace --output $A/q27-independent.bin

# Only the comparison side reads today's hand-written graph. Run builds and
# host tests under tree.lock, without a QEMU guest, in the sole build directory.
export CARGO_TARGET_DIR=/workspaces/core/mtp-build/cargo
export MODELOS_QWEN35_IMAGE=/local-nvme/model-disks/qwen3.8-27b-nvfp4/image.bin
cargo build --manifest-path tools/arch/Cargo.toml
B=$CARGO_TARGET_DIR/debug/modelos-arch-host
$B dump q27-prompt $A/reference-independent-current 128
$B compare-independent $A/reference-independent-current/q27-prompt.bin \
  $A/q27-independent.bin 64 128 $A/q27-independent-comparison.json
```

The exporter calls the original Transformers modules and torch.export on meta.
At 128 tokens, one real decoder layer per kind, embedding, final norm and logits head are
exported. Full-attention receives the Transformers create_causal_mask result,
represented as an explicit live mask port. The 128-token export matches the native supported prompt shape. The older unmasked layer export
is retained as historical evidence and is not used for the independent graph.

PyTorch's run_decompositions({}) functionalizes mutations. The compiler takes
weights/live inputs from the library graph signature, tensor extents from
FakeTensor metadata and library symbolic bounds, and operands/literals/outputs
from actual FX argument trees. Storage facts are byte capacities determined by
liveness, with persistent hidden/logits values between fragments. Layer order
comes from the actual config.layer_types. No attention periodicity is assumed.

Each MOSARC01 operation name is a JSON ATen or Trace-adapter vocabulary descriptor, containing
the real target, nested arguments, output references and metadata. Scalar and
dtype literals are retained. These descriptors fit the existing graph format;
the production parser and composer consume them in the host comparison.
The native runtime does not interpret this vocabulary yet. Unsupported source
operations are retained as ATen instead of silently changed to a fused kernel.

The host report records raw native versus ATen instance counts and projects
contiguous source-module regions for a stage-by-stage listing. Every native
compound operand interface is shown beside its independently derived FX
boundary values. Region names are descriptive: matching names do not prove
argument, numerical or kernel equivalence. Storage/layout, logits versus native
sampling, and absent native state/cache/MTP are explicit differences.

## Definition gaps

Original nearest schemas and named adapters are included in the graph manifest:

- GDN: gdn_prefill_qk16_v32_d128_k_last is nearest; the exact
  gdn_prefill_qk16_v48_d128_k_last Definition is missing. gdn_gva48_k_last
  records changed geometry, GVA replication/L2 normalization and state layout.
  The source GDN recurrence is retained inside a typed CPU reference call;
  its exported precomputed gates are an explicit schema-port variant.
- RMSNorm: rmsnorm_h5120 is nearest. qwen_fp32_offset_weight_rmsnorm keeps
  the exported FP32 (1+weight), multiplication and final cast. Rounding the
  effective weight back to the Definition's BF16 input changes the operation;
  no equivalent fused Definition is claimed.
- Attention: gqa_ragged_prefill_causal_h8_kv1_d256 supplies head-grouped
  CPU reference composition; the exact
  gqa_ragged_prefill_causal_h24_kv4_d256 Definition is missing.
  dense_causal_gqa_head256 records the head-group/layout gap. Dense attention
  with the causal-mask input remains ATen.

All dimensions in these gap records are inferred from exported parameter
shapes. Named adapters document retained source computation or missing schema
adaptations; they do not introduce device code or claim new kernel support.

## CPU Trace reference adapters

`adapters.TraceAdapters` composes original downloaded Definition references;
it does not copy/rewrite their norm, attention or recurrence implementations.
It introduces no device code or native dispatch.

- `qwen_offset_rmsnorm` passes FP32 hidden/effective `1+weight` to the
  original h5120 reference, then performs the source output cast. This is an
  explicit widened reference ABI; the base BF16 kernel schema is unchanged.
- `grouped_causal_attention` uses h8/kv1/d256, partitioning query heads within
  each KV group and padding/cropping only heads. q24/kv4 and q24/kv2 each
  compose four stock calls. It is dense causal attention, not Flash's QSA.
- `gdn_gva48` composes two qk16/v32/d128 references: two V heads per Q/K,
  then the third duplicated/cropped. Source-normalized Q/K and k-last state
  are explicit. The original Definition computes FP32 sigmoid(b); source
  BF16 beta rounding and chunk/sequential accumulation are separate differences.

```bash
# Under tree.lock, with no QEMU guest; CPU only.
$P tools/arch/validate_adapters.py --definitions $A/flashinfer-trace \
  --output $A/trace-adapters-cpu.json
```

The fixed 128-token arithmetic check records differences against original
Transformers operations, including both source beta precisions and a BF16
effective-weight control. Numbers do not serve as acceptance gates. These are
CPU reference compositions, not evidence that native GPU kernels accept the
widened dtype ABI. Attention source ATen is retained pending its rewrite pass. RMSNorm and the
no-cache GDN recurrence are canonicalized below; native binding remains open.

## RMSNorm canonicalization

The Q27 lowerer now uses PyTorch FX subgraph_rewriter with the original
exported final_norm as the pattern. The imported Definition supplies width and
dtype constraints. Its fixed offset/epsilon contract is explicit. H5120 input,
post-attention and final norms become a CPU-only torch.library operation that
calls qwen_offset_rmsnorm and the original Trace reference. The generated
descriptor includes the original Definition ID and named adapter; it is no
longer an unnamed sequence of norm primitives.

Source output edges and module/shape metadata are retained. H256 Q/K norms do
not match the h5120 schema. Void metadata assertions are excluded from the
pattern value graph while the original target guards stay in place; this
avoids the library rewriter's missing-map entry for non-value assertions.

```bash
# Under tree.lock, with no QEMU guest.
$P tools/arch/validate_canonical.py --bundle $A/q27-independent-128-export/bundle.json \
  --definitions $A/flashinfer-trace --output $A/rms-canonical-cpu.json
```

The check runs the actual rewritten norm GraphModule against its original.
Only the existing meta-device assertions are retargeted to CPU for that
invocation; dtype/layout/shape checks remain. The complete generated graph is
also parsed/composed and compared with the native graph.

Only CPU and fake/meta implementations are registered; no GPU implementation
is introduced. The operation uses a widened FP32 reference ABI inside its CPU
body. Graph slot byte totals exclude Torch-managed reference temporaries and
are not a native workspace/capacity result. Native vocabulary installation and
workspace binding remain open. Arithmetic differences are reported, not used
as tolerance gates.

## GDN source-region canonicalization

The Q27 recurrence is identified by its original exported call provenance for
torch_chunk_gated_delta_rule. PyTorch split_module extracts that value region
and its actual boundary placeholders. The 128-token snapshot has five tensor
inputs (expanded Q/K, V, precomputed beta and log decay) and one BF16 output.
The compiler preserves the original argument order, metadata, and output edge.

A CPU-only torch.library adapter executes that original extracted GraphModule.
Only meta-device literals are retargeted for CPU execution; all value
operations, FP32 normalization/scaling and source gate dtypes are unchanged.
This avoids converting the source BF16 beta back into a raw logit or silently
using the raw-gate Definition's FP32 sigmoid path.

The descriptor uses the nearest original GDN Trace description with an
explicit port/shape variant: expanded H48 inputs, source log-g/linear-beta,
implicit zero state, no state input/output. Its CPU reference is the original
exported library region, not an evaluation of the qk16/v32 raw-gate reference.
The separate two-V32 adapter remains available for its explicitly different
reference contract. Native FlashInfer API binding, normalization-rounding and
state-layout validation remain open.

The CPU check invokes the actual replacement through its rewritten FX argument
list and compares with the original extracted region. This verifies cut,
routing and CPU dispatch; the recurrence computation is reused, so it is not
an independent algorithm oracle. Numeric differences remain reported without
a tolerance gate. The complete graph is also parsed/composed with the native
reference. Node counts describe IR representation, not speed or memory gains:
CPU reference temporaries remain outside explicit graph-slot totals.

The installed old AutoDeploy fla_delta_rule operator has no decay argument;
it is not used as a replacement for gated GDN. No device code is added.

## Independent Flash graph

```bash
# Use the public config already downloaded under the lane's flash-hf directory.
$P tools/arch/arch.py export-flash --model $A/flash-hf --sequence 2 \
  --output $A/flash-independent-export
$P tools/arch/arch.py lower --bundle $A/flash-independent-export/bundle.json \
  --definitions $A/flashinfer-trace --output $A/flash-independent.bin
# Same tree.lock/no-guest requirement as all host commands above.
$B dump flash $A/reference-independent-flash 2
$B compare-independent $A/reference-independent-flash/flash.bin \
  $A/flash-independent.bin 48 2 $A/flash-independent-comparison.json
```

Flash exports one original decoder layer per kind and the real PLE layer,
final HC mixer and logits head. An original Qwen4ExpTextModel retains one
original indexed layer to export the model scaffold. The compiler selects its
actual FX prelude and live-out edges: stream repeat, causal mask and RoPE.
Those values persist across the 48 layers in the config. Direct layer input
aliases connect them by source dataflow; the PLE token input aliases the
original model's input_ids, as in the library forward. No repeat/mask/rotary
operation or operand signature is supplied by native architecture code.

The only external live tensor is token IDs. Weights and immutable model
buffers have their own roles from export signatures. Tensor extents and the
QSA symbols' original library bounds determine buffer capacities. Importing
the original model module registers its ModelOutput pytree before loading the
scaffold; no custom deserializer is added.

The host report keeps positional comparisons and also aligns same layer/name
regions by occurrence, recording both original indices. Shared/routed branches
can have a different source order. Missing native readbacks, expert-group
dispatch, JOIN and MTP stay native-only; source mask/rotary/logits or unfused
regions remain export-only. Name alignment does not establish interface or
kernel equivalence.

The default sequence2 QSA export covers the real tail path, not complete-block
pooling. A sequence8 library export fails at modeling_qwen4_exp.py:728 on the
data-dependent nonzero visibility count; the original failure is retained.
The default two-token path adds no visibility specialization, fabricated pooling node or replacement forward
is inserted. A longer independent pooled-QSA graph remains open.

Original Trace schemas accompany explicit gaps for GDN v48, grouped/shifted
RMSNorm h2560, QSA h24/kv2/d256, 512-expert IQ3_S MoE, HC and PLE. The original
library batched_mm path retains all experts/top-10 in BF16 on meta. It does not
prove native IQ3_S packing or execution. No device code is introduced.

Both independent generators produce JSON ATen vocabulary descriptors inside
MOSARC01. The native runtime has no interpreter for these descriptors yet;
this work does not replace its architecture or vocabulary implementation.

Sources: [torch.export](https://docs.pytorch.org/docs/stable/export),
[Trace Definitions](https://huggingface.co/datasets/flashinfer-ai/flashinfer-trace),
[QSA source](https://github.com/huggingface/transformers/blob/main/src/transformers/models/qwen4_exp/modeling_qwen4_exp.py).
Raw exports, downloads, logs and comparisons remain in the lane directory.

## Flash GDN source-region canonicalization

Flash uses the same original-helper provenance and PyTorch split_module pass.
Both the ordinary linear-attention export and the PLE-containing layer export
have their own five-port recurrence region. Their live argument order comes
from each extracted GraphModule, rather than a shared assumed ordering. Each
CPU operation carries a region key selecting its own original FX computation
and output metadata. The arithmetic check runs after all region registrations,
checking both source cuts and dispatch independently of registration order.

Only GDN is selected on Flash. Hyper-connections, grouped/offset norms, PLE,
routed experts and QSA remain their original ATen dataflow. The scaffold still
provides the actual repeat, masks and rotary values. Sequence2 covers the QSA
tail; optional guarded full-block pooling is described below. Cache state,
quantization and native installation are not established. GDN's nearest Trace Definition is an explicit port/shape
description variant; the CPU reference executes the original exported source,
not the dataset's raw-gate reference. Its internal temporary tensors are managed
by Torch and are excluded from MOSARC slot counts.

## Exact-dimension GEMM CPU reference canonicalization

The canonicalizer indexes original plain GEMM Definitions with the A[M,K],
B[N,K], C[M,N] contract. Actual aten.mm and bias-free aten.linear nodes match constant N/K axes
exactly; unmatched/quantized operations are retained. The CPU adapter transposes
the source mm RHS [K,N] for the original reference, flattens leading activation
axes for linear, and keeps the source dtype.
The imported base Definitions use FP16; BF16 is an explicit CPU reference ABI
variant, not an unchanged Definition or an NVFP4/IQ3_S/native kernel binding.

The check takes the real exported tensor shapes/strides and compares one
source mm per matched Definition against the original imported reference.
Differences are reported as values and never used as a tolerance gate. There
is no own matrix-multiply implementation or device code.

## Q27 dense causal attention CPU canonicalization

The original library attention_interface call provenance selects its value
region. PyTorch split_module extracts the real Q/K/V/mask boundary; the two
source matmul operand ancestries identify Q, K and V, and the remaining port
is the live mask. The scalar scale is taken from the actual score multiply.
The selected batch1/Q24/KV4/D256 output uses four original h8/kv1/d256
references through the existing head-grouping adapter. No attention algorithm
or device code is implemented here.

The operation keeps the actual mask input. CPU dispatch compares it with the
original Transformers create_causal_mask result; a different mask runs the
original extracted masked source core. The causal Trace path uses FP32 score
and probability intermediates, while the original eager BF16 source rounds
them; the arithmetic report records that difference. A separate unmasked-input
check verifies mask preservation and the original-core path. Neither result is
a numeric tolerance gate or native/GPU/cache equivalence claim. Flash QSA is
not selected by this pass.

## Guarded Flash complete-block QSA export

Ordinary meta export cannot choose the QSA indexer's Python branch after
nonzero. The optional library draft capture runs the small original indexer
on CPU with actual causal-mask values, original library RoPE and random BF16
logical weights. It records the draft report and the original inserted runtime
guards. A false sound_export value is retained: this is a guarded specialization,
not an unrestricted sound export.

```bash
$P tools/arch/arch.py export-flash-indexer --model $A/flash-hf \
  --sequence 8 --output $A/flash-qsa-capture
$P tools/arch/arch.py export-flash --model $A/flash-hf --sequence 8 \
  --qsa-indexer $A/flash-qsa-capture --output $A/flash-pooled-export
```

PyTorch move_to_device_pass moves the captured program to meta. Its unlifted
original graph replaces only the original layer's indexer, preserving weight
names, masks and runtime guards when torch.export captures the parent layer and
TextModel scaffold. Parent inference mode is set before composing a captured
child, whose train()/eval() methods are intentionally unsupported by PyTorch.

The CPU check compares the captured indexer against the original library module
with the same parameters and inputs, and observes the original guards on a mask
with changed visibility. B1/T8 exercises complete-block pooling and the tail,
but remains below the actual 2048-token indexer budget; no cap-saturated sparse
selection, long-context, arbitrary-mask, cache, quantized or GPU claim follows.
Original draft failures and all raw receipts remain available. QSA has no exact
Trace Definition; its real ATen and guard nodes are retained in MOSARC01.

## Norm widths from original Definitions

Plain RMSNorm schemas supply constant widths and input dtypes. The adapter
also reads the original reference's EPS literal so the original 1e-6 source
pattern selects the same reference epsilon. Library FX matching chooses an
exact width; it does not pad or reinterpret grouped normalization.

Flash exports its original Qwen4ExpTextRMSNorm at the indexer head width as a
pattern. The ungrouped h128 indexer norms can use rmsnorm_h128, while grouped
h2560 and Q/K h256 retain their source operations because no exact Definition
is present. Offset weight arithmetic still passes FP32(1+BF16 weight) to the
original reference and casts only after multiplication. The base BF16 kernel
ABI is unchanged; this is an explicit CPU-reference dtype adapter.

## CPU replay of binary operand bindings

`modelos-arch-host replay-plan graph.bin layers rows plan.json` reads the
actual MOSARC01 bytes with the production parser, layout and compose routines.
It records both serialized roles and resolved buffer addresses/capacities.
External Places are symbolic; this is not a native weight/state layout proof.

`replay.py` executes a selected norm cone using those binary descriptors and
resolved arena offsets. Tensor outputs are copied into packed CPU byte-buffer
slots, then read back for subsequent operations. CPU operations come from
PyTorch or the original Trace reference. The checks cover original ATen and
canonical Q27 final norms and a canonical Flash h128 norm, against the original
exported modules. They exercise operand order, dtype materialization and slot
reuse. They do not execute the whole model, arbitrary-stride view operations,
native kernels, quantized weights or GPU code, and numeric differences are
reported without a tolerance gate.

## Multiple input ports in binary CPU replay

The Q27 replay can also select the original ATen GDN recurrence cone or its
canonical five-input operation, and the four-input Q/K/V/mask attention core.
Cut values and port correspondence come from the original library FX region
and its argument tree; the bytes being executed remain the generated MOSARC01
descriptors and production-resolved arena offsets. Each source cut is bound
once, so later buffer reuse cannot be hidden by resetting its input.

BF16 Q/K/V/beta, FP32 log decay and the live attention mask retain their own
shapes, dtype and parsed role/address. Causal and unmasked attention inputs
exercise the original Trace composition and the original masked-source path,
with differences recorded as numbers. No own GDN/attention arithmetic is
implemented. This remains an isolated CPU binding check, not GPU/state/cache
or whole-model qualification.

## Existing native RMS call-frame candidate

`modelos-arch-host native-rms graph.bin layers rows report.json` composes a
generated graph and selects its h5120 RMS operations. Its real binary
argument/output indices resolve arena ranges, while the retained Image supplies
the existing RMS program and launch specialization. Parsed source weight roles
select the retained layer input/output norm ranges or the final norm range.
The existing `Norm::build` constructs the original call frame under emulated
Mapping owners; this command submits no GPU work and installs no runtime path.

The source reference computes FP32(1+stored BF16 weight), while the native
kernel receives the Image's stored BF16 weight. Its compiled Gemma bias must
be determined from the actual program. `check_native_rms.py` reads only that
small Image tensor and the corresponding original HF safetensor, records the
stored/effective/rounded weight differences, and compares both through the
original Trace CPU reference. It does not infer GPU output equivalence from a
valid call frame. Other generated operations remain explicitly unbound.

## Retained RMS program semantics

The measured Image final-norm weight equals the HF stored offset weight,
not a precomputed effective weight. Passing it directly to a plain RMS reference
therefore describes the wrong hypothesis; the resulting full output difference
does not demonstrate a native kernel defect.

The native report includes the actual Image program extent. The CPU checker
joins its entry/origin to the retained capture inventory and compares the full
small module bytes directly, without digests. It preserves cuobjdump output and
the manually reviewed weight load/conversion/add-one instruction path. Installed
FlashInfer gemma_rmsnorm dispatches with weight_bias=1.0, and RMSNormKernel adds
that bias in FP32. The original Trace offset-weight adapter models this CPU
semantics while keeping the BF16 stored tensor unchanged. Both plain and Gemma
CPU hypotheses remain numerical observations; static SASS/source evidence and
CPU agreement do not prove native GPU reduction accuracy or whole-model output.

## All generated Q27 h5120 RMS bindings

The host command joins every parsed h5120 norm's weight role to the original
export manifest. The existing Model layer binding supplies each input/output
norm range; the final norm uses the model's own final-norm binding. No scratch
layout or stage order is taken from native arch.rs. The shared original Gemma
RMS program builds each launch frame from the generated operand/output indices.

The checker reads each corresponding small Image weight extent and original
HF safetensor, retaining per-layer role/name/extent differences in its report.
Only the final norm's CPU reference arithmetic is repeated: all bindings share
the same checked width, dtype, epsilon and original kernel program. This is
CPU call-frame and weight identity evidence, not 129 measured GPU invocations,
a whole-model native interpreter, cache/MTP or quantized arithmetic proof.

## Embedding entry call-frame candidate

The native-bindings command also recognizes the original aten.embedding descriptor.
Its parsed weight and int64 Live IDs roles bind to the existing Image embedding
and an emulated IDs Mapping; the output uses the generated arena range.
The retained Embedding specialization supplies the program and original grid
witness, and the existing tensor::embedding factory writes its call frame.
The native-rms command retains its RMS-only behavior.

The CPU checker reads a bounded prefix of weight rows directly from the native
Image and HF SafeTensors get_slice, then calls original Torch embedding for
token IDs in that prefix. This checks row order/values and role/dtype/frame
binding without loading the full table. It is neither full-table identity nor
a GPU result. The composed Live address is symbolic; the checked emulated IDs
range is an explicit bridge binding, not a real Request lease or runtime path.


## Whole-graph native binding inventory

The `native-compounds` command joins every Q27 exported GDN core and MLP core
to existing `prompt::Gdn::build` and `layers::mlp` recipes. Original Image
specializations and mapped weight ranges construct the frames. Private native
scratch is connected to the independently generated BF16 cut input/output by
explicit ordered copy frames. It is not copied into the export generator.
The report retains each covered source instance, original program origin,
source weight roles, state/table metadata and concrete builder errors.

The `native-inventory` command reads the actual Flash Image through existing
Model/Weights APIs. It records role metadata, GGUF formats, original programs,
registered vocabulary and unplaced/declaration status. A zero nominal address
or matching role name is never an admitted Mapping or constructed frame.

`bindings.py` consumes both production compose plans/manifests/comparisons,
native standalone frame evidence, optional native compound evidence and actual
Q27 HF safetensor headers. It emits one JSON and compact TSV covering every
source instance and kind in both models. Standalone frames, source operations
covered by one fused native recipe, unresolved interfaces and numerical results
remain distinct. `differs.numerical_comparison` stays null without a numerical
comparison; missing adapters are unbound, never zero differences. Compound
coverage does not mean one native kernel for each eliminated source primitive.
Flash HF names remain original model ownership names, without checkpoint byte
identity verification.

Example host commands (paths name retained lane artifacts):

```sh
modelos-arch-host native-compounds q27.bin 128 q27-compounds.json
modelos-arch-host native-inventory /local-nvme/model-disks/flash-parts.raw flash-inventory.json
python tools/arch/bindings.py --help
```

The checked Q27 batch constructs all 48 GDN and 64 MLP core recipes. Together
with 130 standalone norm/embedding candidates it covers 3042 of 4485 source
operations; 1443 remain unbound. All 15331 Flash source operations remain
unbound. Native FP8/NVFP4 versus logical BF16 arithmetic, cache/state/host ports,
full-logit versus native tail-head demand and typed Flash BF16/FP32 boundaries
remain explicit work. This is a CPU construction inventory, not a runtime
replacement or GPU numerical result.


## Activated Flash native recipe probe

`modelos-arch-host native-flash PARTS OUTPUT_DIR ROWS` places the original
tensor banks/aliases through TensorBinding and attaches an original StateFrame
with checked CPU metadata aliases and device/KV mappings. The existing unsafe
native-state bind/release methods retain their checks and lifetime contracts;
their public surface lets host tooling borrow the same original recipes.
No new state owner, initialization bypass or numerical implementation is added.

The probe runs every original private native graph segment through the existing
compiler, retaining constructed descriptors and exact refusals. This native
graph is an opaque builder implementation, never an export generator input.
Fresh mappings and CPU schema initialization are emulated; weight payloads,
metadata/reset transfers, real Request versions and GPU execution are not
claimed. Expert GroupPlans and typed source-cut BF16/FP32/host adapters remain
distinct prerequisites. A successfully constructed native Program is not a
binding of an exported source operation; source_cut_bound remains false.


## Complete Q27 generation-demand CPU binding pass

`export-q27 --logits-to-keep 1` exports the original Transformers CausalLM on
meta with one original decoder layer, then copies only its actual final-token
slice/head suffix with Torch FX and re-exports it through torch.export. The
64-layer graph still comes from the original layer exports and configuration.
The default `--logits-to-keep 0` retains the full-row export; an unsupported
full-row native head is recorded as such, with no tail-only substitution.

The compound host command now calls the existing public full prompt builder.
Its original norm commands delimit all attention intervals, so the private
attention recipe is reused without reproduction. Source residual-add and norm
pairs bind both original outputs through explicit private-buffer copies. The
generation suffix uses original prompt::gather_head and the retained head
specialization. Native FP8/NVFP4 and fused residual arithmetic remain distinct
from logical BF16 export; CPU frame construction establishes no numerical
kernel equivalence or executable runtime replacement.

`meta_bindings.py` lowers remaining serialized metadata assertions through the
original host ATen operation on metadata-only tensors, checking producer/weight
metadata and actual buffer/native norm extents. These bindings emit no device
kernel and are counted separately from standalone and fused native candidates.
`bindings.py --host-metadata REPORT` merges them without counting superseded
standalone RMS frames twice.

At B1/T128 with original logits_to_keep=1, the checked graph has 4486 operations:
2 standalone candidates, 4226 operations covered by 257 original native
compound recipes and 258 host metadata bindings. Zero unbound means every
source operation has a CPU binding candidate; it is not a numerical equality,
data-readiness, Request lease, runtime-installation or GPU result. The older
full-row graph and its head Unsupported receipt remain separate raw evidence.
Flash remains a separate pending source-boundary binding task.

## Flash output demand and native recipe arguments

The Flash export command accepts --logits-to-keep 1. It exports the original
Qwen4ExpForCausalLM on meta with one layer and copies its actual slice/lm_head
suffix with Torch FX node_copy. The original HC mixer remains separate.
Default zero retains all logit rows.

The native-flash command retains all Live roles and original external GroupPlan
views, without Expert ops, exchanges, CPU results or initialized payloads.
Original push packets, descriptors and Entry resources are saved. Run
flash_frames.py with --report OUTDIR/report.json and --output CALLS.json to follow
actual push roots and dependent QMD chains, checking original recording counts
and CB0 argument pointers. Pass CALLS.json to bindings.py with
--flash-native-recipes to attach admissions/refusals and the original full-head
Image role to the whole-kind table. Admissions never increase source binding
counts. BF16/FP32 conversion and Expert/host ownership remain open.


Flash host metadata receipts can be passed to bindings.py using
--flash-host-metadata. The existing meta_bindings.py command retains original
dtype/layout/device guards. When the original guard has sizes=None and
strides=None, symbolic QSA extents remain strings and an explicit shape-unchecked
metadata proxy validates only those requested fields; no symbol is assigned an
invented value. Missing actual native weight ranges remain explicit refusals.
User-input metadata names its symbolic external Places rather than native
readiness. A separate casts list records original CPU ATen conversion fixtures,
with actual shape/stride/dtype differences. These references are not native
source-cut bindings and never reduce unbound counts. Only distinct original
metadata guards contribute to the host-metadata column.
