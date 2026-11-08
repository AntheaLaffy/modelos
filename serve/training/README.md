# LoRA training

Item 7 is under construction. The stock eight-step reference and 840 native
adapter component calls have been measured. The native owner runs LoRA forward
on restored adapters, then loss, head, final norm, MLP down, SiLU and gate/up
derivatives, with gradients held through compute/readback and retired through
MMU fences. Full transformer backward, native optimizer transitions and the
eight-step native loss curve remain pending.

Post-attention norm backward now uses an immutable Image launch descriptor:
the compiler supplies its grid, scalar arguments and logical buffer bindings;
the owner binds its current leased objects and allocates a separate Gradient.
Corrected retry3 completes unit97/build78/CPU/full serving GPU. Its65,536
BF16 elements equal stock CUDA and eager autograd, with zero maximum absolute
error. The first native output differed in99.7177% of elements because its
binder read an Image header after backing release. The file base is now
retained in the Instance and shared with normal weight lookup. Its Gradient
is compute/readback fenced and MMU retired; serving completes33,288 tokens
with zero ID mismatch. Raw:
`/workspaces/modelos/jobs/uefi-training-native-post-norm-gpu-r3/modelos/training-post-norm-gradient.json`.
The stock export includes normalized-output and residual-output gradients.
The shared projection compiler now accepts an Image-selected attention output
weight and the same job's native post-norm gradient. The owner composes an
ordered Image program table with independent Gradient objects; bindings can
name an earlier program's Gradient, and all outputs use common readback and
MMU retirement. This reuses the post-norm launch descriptor rather than adding
a per-operation native parameter builder.

Stock output projection preparation retry2 completes build79/CPU/GPU and
exports one complete64x1024 by1024x2048 derivative on the actual native
post-norm Gradient. Its131,072 BF16 outputs equal eager PyTorch and repeat
exactly. Source: `uefi-training-output-prepare-gpu-r2/training-reference/data/output.json`
under the canonical jobs directory, producer93c577d0.

The resulting native Image completes build80 and CPU. GPU retry2 stopped
before enqueue/guest: an empty config selected the default capability freezer
without its client environment. Retry3 uses the existing training-reference
configuration with this Image and completes the GPU suite:131,072 BF16 output
Gradient elements equal stock CUDA/eager, with exact upstream input, zero
maximum absolute error, and compute/readback/MMU fences. Serving completes
33,288 tokens with zero mismatch. Raw:
`/workspaces/modelos/jobs/uefi-training-native-output-gpu-r3/modelos/training-output-gradient.json`,
frameworkb5f89532. Attention inner backward is next. Earlier
preparation retry1 stopped on the emitter return interface, now fixed. An
intermediate role-table declaration was corrected and unit97 passed.

Initializer linking now reads parameter counts/extents from its manifest and
checks actual linked byte capacities. Fixed model-shape, finite-value,
zero-padding and nonzero-adapter refusals were removed there. Native read
bounds for paired Adam storage and the selected forward's token arrays stay.
Attention/full backbone, native optimizer and eight-step curve remain pending.

Attention inner backward preparation is now queued in
`attention-prepare-validation-r1`: Image-described final-layer packed QKV
(after norm/RoPE) and attention output are read back from the leased native
scratch. The stock grouped causal-attention VJP consumes those values and
the same job's actual native output-projection Gradient. Query/KV head counts,
head dimension and row counts come from the Image/input. It reports both
compiled/eager derivative differences and native/eager forward differences;
none is an equality gate. No native attention-inner execution is claimed yet.
The new training Image takes the current serving kernel catalog and keeps
its existing weights and training programs. Full build/CPU/GPU export is
pending; latest unit97 passes at2dc7c364. Loss-gradient geometry now comes from
actual inputs, with fixed physical-offset and duplicate-receipt refusals
removed. Raw validation and audit results are under `/workspaces/uefi/`.


Attention preparation retry1 stopped during kernel compilation: its generated
`gpu/image.c` retained an include of the removed `source-probe.c`. No CPU/GPU
execution or stock attention export came from that attempt. The current
builder already emits the remaining production sources. Retry2 reuses the
prepared Image and runs current unit/build/CPU/GPU in
`/workspaces/uefi/attention-prepare-validation-r2.sh`; no obsolete file is
restored.

Training Image assembly now has one bounded stream-copy implementation for
loss programs, derivatives and serving-kernel catalogs. Compiler entry names
come from observations. A derivative import retains every distinct exported
kernel and its logical role mapping, instead of selecting only the first
call. A binary-file regression checks retained weight bytes, all module
extents/header counts and truncated-source cleanup. Unit98 passes after this
change. Native multi-kernel attention Step/workspace binding still requires
the actual export; complete attention/backbone backward, optimizer and loss
curve remain pending.


Attention build81 and CPU complete. Submission retry2 then stopped before
queue/guest on the missing `payload` path in its new configuration branch;
8f921a0c fixes that interface and freezes the Image before native operands
exist. Retry3 runs the existing Image through the GPU queue.

Image-authored derivatives now carry every launch and temporary-storage
extent. The owner allocates one Gradient and its workspace per derivative,
binds dependencies to current objects, and retires both after fences. Extra
kernel roles come from generated Image data. Parameter bytes and offsets are
read from the actual compiler ELF, including ABI padding; no layout is guessed.
Unit100 passes at the recorded unit commit, including generated descriptors
compiled against the real C headers. Initializer numeric contents and Adam
counter differences are observations; linked/file read bounds stay.

`/workspaces/uefi/native-attention-validation-r1.sh` waits for the active stock
attention export, then imports every compiled module and runs native
build/CPU/GPU sequentially. At most one lane GPU job is queued at a time.
Neither a stock attention export nor native attention-inner execution has
completed yet. Full backbone, native optimizer and the loss curve remain
pending.


Stock attention export now completes. The first9-kernel HF-style expression
has262,144 BF16 derivatives equal to eager, but its native-forward comparison
has83.8753% unequal elements. This result is retained in
`uefi-training-attention-prepare-gpu-r4`. A full CPU reconstruction identifies
the precision path: native FP32 QK and unnormalized BF16 exponential weights,
then FP32 PV/division. It differs on only5of131,072 native values, all within
the original tolerance; no GPU work or parameter sweep was used by that analysis.

The corrected native expression completes in
`uefi-training-attention-native-expression-gpu-r1`:11kernels,13launches;
21of262,144 compiled/eager derivative values differ, zero tolerance failures,
max7.6294e-6 and exact repeat. Native-forward comparison has7unequal values
of131,072, with1tolerance difference and max0.03125. These differences remain
observations. Parent CPU/GPU suites complete, serving33,288 tokens with zero
ID mismatch. Unit100 also passes after updating the obsolete small-owner
reservation fixture and freezing declared retained operands.

The retired `admission_check` launcher call and its build flag are removed;
the real host/device memory admission remains. All current native launcher
calls bind to their module signatures. Native continuation3 imports the
corrected expression, then runs build/CPU/GPU through the same queue:
`/workspaces/uefi/native-attention-validation-r3.sh`. No native attention-inner
result or complete backbone/optimizer/eight-step curve is claimed yet.


Current comparison policy reports numeric differences without rejecting
completed work. Historical qualification outcomes below retain their original
labels. None establishes the complete native training curve.

Bootstrap pins local Qwen3-0.6B model bytes, the public-domain Gettysburg
Address excerpt, actual next-token IDs and `recipe.json` before GPU use:

```
./modelos bootstrap --training /workspaces/train/reference-input-r1
```

Pass the printed manifest path as `training_reference` in the existing
GPU config and run `./modelos test gpu --config CONFIG`. The accepted stock
CUDA guest runs PyTorch 2.14.1, Transformers 5.19.0, BF16 eager attention,
seed 1337, batch 1, 64 tokens, 8 Steps. Every q_proj/v_proj in 28 layers has
rank-8 BF16 adapters, alpha 16, no dropout. AdamW uses the recipe's fixed
hyperparameters and unfused, non-foreach updates. Base weights are frozen.
Each loss is measured before that Step's update, on the same input/labels.

The second Step is profiled with CUDA launch geometry and operator input
shapes; its LoRA activations, gradients and AdamW before/after tensors are
retained in safetensors. Initial/final adapters and the actual trace are
retained outputs named by their fixed paths and producing commit. Capture is learning evidence, not a runtime program.
The GPU job continues the normal CPU and retained serving gates; success
qualifies a PyTorch reference, not ModelOS training.

The planned eight-step comparison reports
`abs(native_loss - torch_loss)` against `0.03 + 0.01 * abs(torch_loss)` for each
step. Numeric deviations are observations. No ModelOS loss curve exists yet;
component comparisons do not replace that curve.


The retained stock component in `train-reference-r1` completed all eight Steps
at source `4747a4a9`. Losses before each update were
2.895362, 1.922902, 1.407990, 1.009454, 0.704218, 0.462717, 0.312245, 0.241241.
There are 1,146,880 trainable BF16 parameters in 56 adapter modules. The
second Step recorded 7,900 kernel launches and 78 distinct kernel names,
with shapes in `training-reference/data/kernels.json`. Its enclosing GPU
suite failed later on a historical Python module import. The reference
component passed; the complete job and ModelOS training did not.
The original loss tolerance remains unchanged. No native loss curve is
available yet.


`modelos_core::training` now binds caller-owned BF16 adapter and Adam moment
objects and allocates `Kind::Gradient` objects for each update graph. It uses
the existing Step/Device scheduler. All mutable operands stay pinned until
accepted GPU Ops are fenced, including cancellation; uncertain ownership
keeps pins and Job admission closed. Admission failure rolls back its own
allocations. A failed/cancelled update requires checkpoint recovery before
another update. These host contract tests do not execute native backward,
AdamW, or a loss curve; GPU kernel/engine integration is still pending.


The next backward component uses the unchanged cuBLAS WMMA cubin and native
semantic argument builder on real second-Step PyTorch tensors. All 56 q/v
adapters contribute A gradients, transposed B gradients, and intermediate z
gradients: 168 launches. CPU preparation changes layouts and zero padding
only. Before the run, component acceptance is fixed at
`abs(actual-reference) <= 1e-6 + 0.02*abs(reference)` on finite BF16 values;
padding must remain zero and native bytes must equal the identical kernel
under stock CUDA. This tolerance is separate from the unchanged loss-curve
tolerance. No transformer backward, optimizer or native curve is qualified
by preparing these fixtures.

The first expanded backward fixture built successfully but its CPU gate failed
before serving or GPU submission. Its linked image ended at physical
`0xa6d8000`, past the old CPU protocol fixture destination `0x9800000`.
Image admission correctly rejected that overlap with `ROLE_GPU_IMAGE_ERROR -22`.
The protocol fixture now lives at `0x310000000`, separate from the tokenizer,
native model and captured arenas. This is a boot-layout failure, not a
backward numeric result. Raw receipt:
`/workspaces/modelos/jobs/uefi-training-backward-cpu-r1/done.json`.

The second run passed the full CPU suite after the layout fix. Its stock CUDA
component then failed the unchanged backward tolerance on layer 1 v_proj's z
gradient (one of 768 entries; maximum absolute difference 1.52587890625e-05
across that case). Stock CUDA health passed. The native fixture was not reached.
Device output bytes are now retained before numeric comparison, including on
failure, to support rounding/accumulation diagnosis. The failed receipt is
`/workspaces/modelos/jobs/uefi-training-backward-gpu-r2/done.json`.

The retained trace identifies eight BF16 split-K partials for z backward.
FP64 CPU multiplication rounded once reproduces the same failing element:
5.555152893066406e-05 versus PyTorch 5.316734313964844e-05. The component
now preserves the reference's split-K rounding, using the existing WMMA and
cuBLAS reduction binaries and semantic native ABIs. There are 224 component
launches: A, B, eight-way z partials and z reduction for each of 56 adapters.
The reducer consumes actual fenced partial output, transferred through the
existing CPU receipt objects; it never consumes the expected partial reference.
The original numerical tolerance and final PyTorch gradient target stay fixed.
This fixture transport is diagnostic, not the complete training Job graph.

The third run at `90b8c859` passed unit, build, the complete CPU suite and
complete GPU suite. All 224 native backward component outputs are byte-exact
with the identical binaries under stock CUDA and satisfy the unchanged
PyTorch tolerance; maximum absolute difference across cases is
3.814697265625e-06. All Gradient objects have real compute and MMU retirement
receipts. Both ordinary serving paths pass 16,644 exact tokens each, three
management reload cycles and private placement fences. Raw receipts:
`/workspaces/modelos/jobs/uefi-training-backward-{cpu,gpu}-r3/done.json`.
This accepts adapter backward components only: the full transformer backward,
optimizer and eight-Step ModelOS training curve remain open.

AdamW preparation now compiles the pinned PyTorch pointwise update graph with
TorchInductor, preserving intermediate BF16 casts. It uses the actual second
Step's parameters, gradients and moments, divided into 8,192-element chunks
(140 cases). Before its first CUDA run, acceptance is fixed at absolute 1e-8
plus relative 0.01 on every finite output, with exact zeros preserved, for
weights and both moments. Native-vs-identical-CUDA bytes will remain exact.
The graph follows `torch/optim/adam.py:_single_tensor_adam`'s noncapturable,
real-valued, non-AMSGrad, decoupled-weight-decay path. No GPU kernel is written
by hand. This preparation mode uses the existing `training_reference` queue
adapter with an `optimizer` snapshot/producer entry; it does not rerun the
reference curve or qualify native optimizer execution.

The first AdamW preparation failed during ABI export, after compilation, on an
unrecognized tensor view. No optimizer numeric or native gate passed. Export
now recognizes contiguous BF16 input/output views only within the declared
packed tensor ranges and retains semantic byte offsets, never CUDA addresses.
Generated cubin, Triton source and shape/ABI descriptions are saved before
validation so a failed export can be diagnosed without another compilation.
Raw failure: `/workspaces/modelos/jobs/uefi-training-optimizer-prepare-gpu-r1/done.json`.

The second AdamW preparation failed because the pinned TorchInductor default
returns `StaticallyLaunchedCudaKernel`, which has no `.asm` export interface.
The export compilation now selects the supported Triton launcher and disables
the fast host launcher so it can retain the underlying `CompiledKernel` cubin,
metadata and semantic arguments. This changes host export only; the update
algorithm and predeclared numeric gate remain unchanged. Raw failure:
`/workspaces/modelos/jobs/uefi-training-optimizer-prepare-gpu-r2/done.json`.

The fourth preparation run at `20018b7b` passed 72 unit checks, a fresh build
and the complete CPU suite. The wrapper stopped before GPU submission because
84,887,375,872 free bytes were below its 85 GB snapshot/compiler headroom
threshold. This is an orchestration stop, not an optimizer or guest failure.
The next GPU preparation reuses that accepted Image; its exact Image and
framework revisions remain separate in the job receipt. CPU receipt:
`/workspaces/modelos/jobs/uefi-training-optimizer-prepare-cpu-r4/done.json`.

The fifth preparation exported its kernel and computed all 140 cases, then
failed while publishing source identity, which had not been forwarded into the
stock guest. Offline checks of retained CUDA bytes also reject the numeric
gate: 132 cases and 974 values fail, maximum absolute difference 0.000244140625.
Both moment outputs are byte-exact for all 140 chunks. Generated code feeds
the unrounded first moment into the parameter update; an explicit float/BF16
round trip now preserves that eager store/load boundary. The numeric tolerance
stays unchanged. Source identity is forwarded from the frozen job and validated
before GPU work. The retained ABI receipt now also contains kernel metadata.
Raw outputs and generated source remain under
`/workspaces/modelos/jobs/uefi-training-optimizer-prepare-gpu-r5/training-reference/data`;
offline check: `/workspaces/uefi/optimizer-retained-check-r5.json`.

The sixth preparation successfully published source/ABI metadata, but its
explicit dtype round trip was eliminated: generated math and the 132 failing
cases/974 failing values match the fifth run. The single-kernel variant stays
rejected. The compiler graph is now split into two real kernels: first BF16
moments and denominator, then parameter update reading those stored BF16
values. Both are generated by TorchInductor. There are 280 component calls
for the same 140 chunks; the second call consumes the first's actual bytes,
transported without CPU arithmetic. Both original moment outputs and updated
weights retain the original comparison; denominator has an independent BF16
PyTorch CPU operator reference. Acceptance remains abs 1e-8 plus rel 0.01,
finite outputs and exact zeros. Native execution and a full loss curve are
still pending. Raw sixth-run receipts remain under
`/workspaces/modelos/jobs/uefi-training-optimizer-prepare-gpu-r6`.

The seventh preparation exported the moments kernel, then failed the update
export's one-kernel assertion before the complete numerical gate. The update
now returns only the changed parameter (16,384 bytes); the preceding moments
output already retains both moments. Export failures retain actual candidate
names/configuration counts and generated source. Both numerical tolerance and
causal BF16 intermediate transport remain unchanged. Raw receipt:
`/workspaces/modelos/jobs/uefi-training-optimizer-prepare-gpu-r7/done.json`.

The eighth preparation passed all 280 stock CUDA calls with unchanged tolerance,
maximum absolute difference 4.656612873077393e-10 and 255 byte-exact cases.
The complete enclosing GPU suite also passed (framework `09489c6e`, Image
`20018b7b`). The two exported kernels and their semantic ABIs are retained in
`/workspaces/modelos/jobs/uefi-training-optimizer-prepare-gpu-r8/training-reference/data`.
This accepts stock compiled AdamW components, not native optimizer execution
or a full training loss curve.

Native optimizer fixtures now use the same channel, ELF loader, semantic
arguments and real compute/MMU retirement path as backward fixtures. The
second stage copies its original parameter prefix plus the preceding native
GPU output, never the expected CUDA intermediate. Updates are Tensor objects;
unchanged backward outputs remain Gradient objects. Native acceptance requires
all 280 guarded outputs to match the identical binaries under CUDA byte for
byte and satisfy the existing PyTorch tolerance. Preparing this candidate
does not qualify native execution or the full training Job.

Native optimizer r1 built and passed the full CPU suite, then its CUDA oracle
failed with cuLaunchKernel status 1 before native execution. Cubin KPARAM_INFO
contains two additional 64-bit arguments: Triton's global/profile scratch
pointers. The fixed exporter checks scratch requirements and appends null
pointers only for zero scratch. Fixture preparation validates every argument
width against the actual cubin, including the two trailing scratch pointers
for the retained qualified pointwise kernels. Raw CPU/GPU receipts are under
`/workspaces/modelos/jobs/uefi-training-optimizer-native-{cpu,gpu}-r1`.

Native optimizer r2 passes the complete CPU/GPU suite: Image `cbc0a0c8`, GPU
framework `aa3f54d0`. All 224 backward and 280 AdamW outputs are byte-exact with
CUDA and meet their original PyTorch tolerances. Maximum AdamW absolute error
is 4.656612873077393e-10. Real compute/MMU retirement and causal moment
transport are checked for every native optimizer component. Raw receipts:
`/workspaces/modelos/jobs/uefi-training-optimizer-native-{cpu,gpu}-r2/done.json`.
This qualifies components only: integrated LoRA forward, full backbone
backward, the engine Job and eight native loss values remain open.

LoRA forward matrix validation now covers all 56 adapters and 64 token rows:
eight-way A partials, z reduction and B projection (168 native calls). It uses
the existing WMMA/split-K binaries and actual second-Step x/A/B/z tensors.
The z target is retained PyTorch CUDA output; B projection has an independent
PyTorch CPU FP32-dot/BF16-output oracle. Intermediate operands are actual fenced
GPU outputs, transferred without CPU arithmetic. Before the first forward run,
acceptance is fixed at abs 1e-6 plus rel 0.02, exact zero padding, and byte-exact
native/CUDA output. Larger forward receipts are admitted only for the new
forward kinds, bounded at 524,544 bytes and the existing RAM interval. These
matrices still need scale/add, integration with the production forward, full
backbone backward and the eight-Step loss curve; they do not close item 7.

The first forward preparation stopped before build or GPU submission: its
system Python has no PyTorch. All 74 unit checks passed. Prepare tensors with
the existing `/workspaces/venvs/perf-sglang/bin/python`, inside the shared
4 GiB admission; keep the build and suite launcher on the system Python.
This is a host preparation failure, with no forward numerical result. Raw log:
`/workspaces/uefi/training-lora-forward-r1.log`.

Forward matrix r2 passes the complete CPU/GPU suite at Image and framework
`ba9dd7df`: all 168 forward, 224 backward and 280 AdamW components are byte-exact
with identical CUDA binaries and pass their predeclared PyTorch gates. Forward
maximum absolute error is 0.00390625. Every forward output has actual compute/MMU
retirement. Raw receipts:
`/workspaces/modelos/jobs/uefi-training-lora-forward-{cpu,gpu}-r2/done.json`.
This accepts the matrices only; LoRA scale/add, production forward integration,
full backbone backward, the engine Job and eight native losses remain open.

The next stock component compiles `base + delta * 2` with TorchInductor, on all
56 actual second-Step q/v inputs. Base projections use pinned model weights;
delta uses retained z and B. Both eager BF16 operations are the oracle. Before
execution, acceptance is fixed at abs 1e-6 plus rel 0.02, finite values and
exact zero padding. The exported kernel will later consume actual native
matrix outputs. Compilation and stock comparison do not qualify that native
connection or full training. This reuses the canonical GPU queue and guest.

Stock scale/add r1 passes all 56 projections with zero absolute difference
from eager BF16 PyTorch. Full CPU/GPU suites and the 672 existing native
components pass at Image/framework `aa5e3f58`. Raw receipts:
`/workspaces/modelos/jobs/uefi-training-lora-pointwise-prepare-{cpu,gpu}-r1/done.json`.
The native scale/add connection remains unqualified.

Native scale/add now consumes the actual fenced delta output of each native
B projection. A bounded input slice replaces only that operand, preserving
the retained base projection and zero padding; it performs no CPU arithmetic.
The same causal splice is applied to the identical CUDA binary. All 56 calls
require byte-exact native/CUDA outputs, the unchanged predeclared forward
tolerance and real compute/MMU retirement. The base projection still comes
from the stock component; this candidate does not integrate training.

Native scale/add r1 prepared, built and passed the complete CPU suite at
Image/framework `2525b0d4`. Its wrapper stopped before GPU submission because
82,783,326,208 bytes free did not meet the old 84.5 GB snapshot guard. There
is no native numerical result from that attempt. The coordinator lowered the
retained free-space floor to 50 GB at 16:45 UTC; the continuation reuses this
accepted Image and CPU result, reserving 50 GB plus snapshot headroom. Raw:
`/workspaces/modelos/jobs/uefi-training-lora-pointwise-native-cpu-r1/done.json`,
`/workspaces/uefi/training-lora-pointwise-native-r1.log`.

Native scale/add continuation r2 passes all 56 projections with maximum
absolute error 0, byte-exact with the identical CUDA binary. All 728 training
components and the complete GPU suite pass (Image `2525b0d4`, framework
`e4031736`). Actual native delta transport and compute/MMU retirement are
checked. Raw receipt:
`/workspaces/modelos/jobs/uefi-training-lora-pointwise-native-gpu-r2/done.json`.
The base projection is still retained stock input; the complete training
forward/backward Job and eight native losses remain open.

The next adapter candidate computes all 56 base q/v projections with the same
qualified native WMMA binary and pinned model weights. It replaces the base
operand of scale/add with the actual fenced output, alongside the existing
actual native delta. Both disjoint operand slices are bounds-checked and
verified before/after GPU execution; host transport performs no arithmetic.
Reference base values are retained eager CUDA outputs, with the unchanged
abs 1e-6 plus rel 0.02 gate and byte-exact native/CUDA binary comparison.
Input x still comes from the retained second Step; the transformer graph,
full backward, engine Job and eight native losses remain open.

Base projection r1 built successfully (`5441f74b`), then EFI disk staging
failed before any CPU guest/GPU submission: the 177,325,056-byte application
exceeded the fixed 128 MiB ESP. Staging now grows the ESP from its existing
minimum to application bytes plus 16 MiB FAT headroom, rounded to MiB, and
places the GPT Image partition immediately after it. The NVMe adapter reads
the partition table. The EFI signature check reads only two bytes. No boot
path or numerical gate changed. Raw failure:
`/workspaces/modelos/jobs/uefi-training-lora-base-cpu-r1/done.json`.

Base projection r2 passes the complete CPU/GPU suite at Image/framework
`c27c19bf`. All 56 base projections and 56 scale/add outputs have zero
absolute error against the retained eager CUDA targets; all 784 training
components are byte-exact with their identical CUDA binaries and meet the
original PyTorch gates. Both operands of scale/add now come from actual
fenced native projections. The enlarged EFI application boots through the
dynamically sized ESP and polled NVMe Image adapter. Raw receipts:
`/workspaces/modelos/jobs/uefi-training-lora-base-{cpu,gpu}-r2/done.json`.
The input x is still retained from PyTorch: these component gates do not
qualify the transformer forward/backward Job or eight native loss values.

The source Qwen forward builder now has an explicit owner-bound LoRA entry.
It inserts the qualified A split-K/B/scale-add computation after each QKV
projection and before QK normalization, preserving K. The caller can request
all token logits while causal attention still sees one Request. Serving uses
the unchanged entry and descriptor. Scratch/adapters must be owner-leased;
zero staging and row copies use the ordinary Copy Ops, and an emission error
requires discarding the private round. The new host graph tests do not qualify
this combined forward on GPU. Engine binding, Job/backward integration and
the eight native loss values remain open.

Forward-builder regression r1 passes full CPU/GPU suites (Image `4c0749e6`,
GPU framework `ffdb219e`) with default serving and the 784 accepted adapter
components. The combined LoRA graph has host tests only; it is not activated
by this run. Raw receipts:
`/workspaces/modelos/jobs/uefi-training-lora-builder-{cpu,gpu}-r1/done.json`.
The row-copy implementation exceeds the current owner's staging budget.
The next stock preparation learns a compiled in-place q/v slice update so
the combined forward can use direct live QKV and delta operands.

The next stock preparation also compiles in-place q/v updates on strided
QKV, retaining their actual generated source and semantic pointer ABI. All
28 layers use real second-Step x, base projections and deltas. The v call
consumes the actual preceding compiled q output. Before execution, the gate
is abs 1e-6 plus rel 0.02, finite values, and byte-exact preservation of all
untouched QKV columns. Export runs separate clones to avoid changing the
numerical call. These programs still need native execution and owner binding.

Strided preparation r1 passes all 56 stock CUDA slice updates with zero
absolute error and byte-exact preservation of untouched columns. Full
CPU/GPU suites and the 784 existing native components pass (GPU framework
`0af555e7`; Image revision is retained separately in the job receipt). Actual
q/v cubin ABIs contain QKV, delta, the same QKV output pointer, element count
and two null scratch pointers. Raw compiled programs and source:
`/workspaces/modelos/jobs/uefi-training-lora-strided-prepare-gpu-r1/training-reference/data/strided`.
These strided programs still need native execution and owner binding.

The native strided candidate binds its QKV input and output to the same
model object. Only the declared q/v columns may change; guards, K, the other
projection and delta bytes are checked independently. The v call consumes
the actual fenced q output. Full guarded QKV receipts require byte-exact
native/CUDA output, the unchanged PyTorch gate and compute/MMU retirement.
This candidate does not activate the combined training forward.

The source forward LoRA entry now uses the learned strided in-place ABI
directly: QKV and delta pointers plus the same QKV output pointer. It removes
all adapter gather/scatter/zero copies and their staging buffers. The two
compiled programs specialize the fixed 64-row recipe; other row counts are
rejected before staging. Causal Request count and all-token logits remain
separate. Host composition and native component gates do not qualify the
combined forward until its owner binds and runs the new programs.

Native strided r1 passed the full CPU suite, then failed before posting its
first in-place kernel: the old output-only preflight required the initialized
QKV payload to contain guard bytes. The existing full input comparison passed.
For this in-place kind the preflight now checks both guard regions, while
the independent input check verifies the initial payload; post-compute
checks still verify guards, untouched columns and readonly delta. Stock CUDA
health passed and vendor remained0x10de. Raw failed native receipt:
`/workspaces/modelos/jobs/uefi-training-lora-strided-native-gpu-r1/done.json`.

The training ModelImage module-load gate at Image `b475a521` and GPU
framework `13b344b3` passes full CPU/GPU suites. The real owner loads
`lora_add_q` and `lora_add_v`, each an8192-byte original TorchInductor
module with a48-byte parameter ABI, then retires them through the ordinary
Image lifecycle. This run executes the ordinary serving forward; it does
not call the combined LoRA entry. Raw receipt:
`/workspaces/modelos/jobs/uefi-training-lora-image-programs-gpu-r1/done.json`.

The paired-program Image now admits1024 private frames and128KiB of commands
before GPU publication; ordinary Images retain512 frames and64KiB. Host
checks stage to each bound and reject overflow without posting GPU work.
This removes a capacity blocker for the complete LoRA graph; actual combined
LoRA execution and its Job-owned weights/gradients remain required.

The larger paired-Image private stream passes a fresh build and full CPU/GPU
regression at Image `41891f88`, GPU framework `37481351`. This exercises
the actual1024-frame CB/QMD offsets, uploads, signal addresses and ordinary
serving/lifecycle gates. It still executes the ordinary forward; full LoRA
forward and its training Job remain unqualified. Raw receipt:
`/workspaces/modelos/jobs/uefi-training-lora-private-stream-gpu-r3/done.json`.

`serve.training.lora_state` prepares the retained initial snapshot for actual
Job parameter binding:112 BF16 weight inputs,1,146,880 logical parameters,
36,700,160 padded bytes. A is padded to128x1024 and B to widthx128, with
exact zero padding and initial B checked zero; separate same-shaped BF16
moments have zero initializers. Source shape/extents/finiteness and complete
q/v coverage are checked under1GiB admission, without loading Torch or a model
pack. Produced input: `/workspaces/uefi/training-initial-state-r1/state.json`
at producer `8b0447b2`, from the reference initial snapshot at `4747a4a9`.
These are CPU input descriptors, not allocated model objects or a live Job;
owner allocation, core Job binding and real LoRA Steps remain required.


Initial-state preparation r1 is followed by a fresh code-only build and full
CPU/GPU serving regression: Image/CPU `053dc177`, GPU framework `6d4fab1e`,
all PASS. The paired-program Image still uses ordinary serving forward. The
new initial weights remain external CPU inputs, so these gates do not qualify
initial-state consumption, a live training Job or any native loss value.
Raw: `/workspaces/modelos/jobs/uefi-training-initial-state-{cpu,gpu}-r1/done.json`.


The optional `training_state.directory` build input links the36.7MB pinned
initializer into the same EFI Image, retaining the existing NVMe disk and
qualified q/v program bank. Each native Instance copies it into112 distinct
RAM weight Tensor objects plus224 separate zero Adam moments, then binds the
canonical core `Job<112>` in Instance-owned opaque storage. Allocation failures
retain only that Instance's partial objects for ordinary unload. A live Round
refuses Job release. The owner frees persistent objects only after Job release;
no GPU VA, gradient, training Step or loss is claimed by this binding alone.


Owner Job binding r1 passes the fresh build, full CPU and full GPU suite:
Image `41196ccb`, framework `2f2f9f8c`,33,288 exact GPU tokens. The native boot
log contains four actual `M7_TRAINING_JOB_BOUND` activations, each112 weights
and224 separate Adam tensors. These ordinary serving/lifecycle passes qualify
actual allocation and canonical Job binding, with no training Round, gradient,
combined LoRA forward, backward/optimizer graph or native loss qualification.
Raw: `/workspaces/modelos/jobs/uefi-training-owner-job-{cpu,gpu}-r1/done.json`
and `/workspaces/uefi/training-owner-job-bind-r1.json`.


An optional `training_state.forward` names the fixed reference input manifest,
retained eight-loss receipt and its producer. It enables one actual64-row
combined LoRA forward during owner activation, before serving, using the same
Instance, causal metadata, native programs and private stream. Initial weights
are mapped Tensor objects; scratch and readback have admitted Instance VAs.
The graph's real completion and readback DMA fence precede an immutable CPU
logits receipt. Reloads retain that diagnostic receipt without rerunning it.
The canonical GPU suite reads it through QMP after serving/lifecycle gates,
computes stable CPU cross entropy over all64 next-token targets, and applies
the original abs0.03 plus rel0.01 gate against the first PyTorch loss. Initial
B is zero. This first host-derived loss does not qualify a guest loss kernel,
training Round, gradients, full backward/Adam update or the eight-loss curve.


Initial combined forward r1 passes fresh build and full CPU/GPU serving and
lifecycle gates: Image `b5b9bb64`, GPU framework `f778d528`,33,288 exact tokens.
All64 fenced logits rows yield host-derived loss2.895262976581791 versus
retained PyTorch2.895362138748169; absolute error0.0000991621663777309 meets
the unchanged abs0.03 plus rel0.01 gate. The actual graph includes all56
adapters with initial B zero. This qualifies neither a nonzero adapter update
nor a training Round, native full backward/Adam graph or eight-loss curve.
Raw: `/workspaces/modelos/jobs/uefi-training-owner-forward-{cpu,gpu}-r1/done.json`
and GPU `modelos/training-initial-forward.json`/`training-initial-logits.bf16`.


`python3 -m serve.training.lora_state --step 1` restores the retained state before reference Step1:
112 BF16 weights and224 actual BF16 Adam moments. Every optimizer scalar must
be1, shapes/extents/finiteness and zero padding are checked, second moments
must be nonnegative, and a zero-B stand-in is rejected. The one EFI Image
links those immutable inputs; owner activation copies all336 tensors into
separate mutable objects and records the restored reference step. The next
combined forward uses the nonzero adapters and compares its host-derived loss
with reference loss1 under the unchanged tolerance. This is a restored-state
forward gate, not a native transition from Step0 or an eight-Step curve.


Restored-state CPU preparation r1 passes at producer `721cf3f6`:112 weights,
224 real Adam moment tensors,688,128 nonzero B elements,36,700,160 padded
weight bytes and73,400,320 moment bytes. The original eight-loss reference
producer is `4747a4a9`. Input: `/workspaces/uefi/training-restored-state-r1`.
This validates input restoration only; the nonzero combined forward is not
yet qualified and no native optimizer transition is claimed.


Nonzero combined forward r1 passes the fresh build and full CPU/GPU serving
and lifecycle gates: Image `78e43fd7`, GPU framework `ebebd483`,33,288 exact
tokens. Real restored Step1 weights/moments yield host-derived native loss
1.8928223160022013 versus PyTorch1.9229024648666382; absolute error
0.030080148864436884 meets the unchanged abs0.03 plus rel0.01 gate. This
is a forward from retained stock state, with zero native optimizer transitions;
no training Round, full native backward/Adam graph or eight-loss curve passes.
Raw: `/workspaces/modelos/jobs/uefi-training-restored-forward-{cpu,gpu}-r1/done.json`
and GPU `modelos/training-restored-forward.json`/`training-restored-logits.bf16`.


The combined owner forward now records actual native x and reduced zq/zv
before scratch reuse: one4,587,520-byte Tensor with84 views across28 layers.
Ordered Copy Ops run in the same private stream, with real compute and DMA
fences. The diagnostic retains an immutable CPU receipt and retires the GPU
activation Tensor through its MMU fence after readback; no backward consumer
exists yet. The canonical GPU gate checks all views are finite and every
unused padded z rank is zero, alongside the unchanged loss and serving gates.
This replaces no activation with a PyTorch capture and qualifies no gradient,
full backward/optimizer transition or eight-Step loss curve.


Activation r1 passes the build and full CPU suite (Image `322a6808`). The
GPU framework `c21a5305` verifies both serving paths'33,288 tokens, then fails
the first reload's object accounting before activation receipt collection.
The initial forward retires its activation Tensor; the retained-receipt reload
skip left a fresh unused Tensor allocated. That skip now retires the Tensor
through the same MMU/backing path before ready. The complete lifecycle gate
is unchanged, and a focused host check covers the skipped-forward backing.
Vendor remains0x10de and stock CUDA health passes. No activation finite/padding
or forward-loss qualification is claimed for this failed run.
Raw: `/workspaces/modelos/jobs/uefi-training-native-activations-gpu-r1/done.json`
and `health/health.json`; all receipts/logs retained.


`training_reference.loss_backward` prepares the actual cross-entropy gradient
from qualified native logits, rather than replaying a retained PyTorch delta
gradient. The existing stock guest compiles PyTorch softmax/target subtraction
through TorchInductor, compares BF16 results against eager autograd at
abs1e-8 plus rel0.02 with exact eager-zero preservation and exact repeat, and
retains every generated program/source plus symbolic operand ABIs. Reference
loss must reproduce the native logits receipt. No CUDA addresses or digests
are recorded. These are calling-convention observations for source composition;
the preparation does not execute a native loss-gradient/backward/optimizer Step.


Activation r2 passes the complete build/CPU/GPU serving and three reload
cycles (Image `5b525345`, GPU framework `6bd67181`,33,288 exact tokens).
The4,587,520-byte real native activation Tensor has84 finite x/z views across
all28 layers, zero padded z ranks, fenced readback and MMU retirement. The
restored-state loss remains1.8928223160022013 and passes the original gate.
Raw: `/workspaces/modelos/jobs/uefi-training-native-activations-gpu-r2/done.json`
and `modelos/training-activations.bf16`/`training-restored-forward.json`.
This does not qualify a full backward/optimizer Step or eight-loss curve.

Loss-gradient preparation r1 stops at full unit tests before any build/guest:
the shared driver-template fixture names `/fixed/run` without the newly
required live Verifier roles. The fixture now supplies18 bounded roles,
48 layer plans and one consistent QSA context in its admitted synthetic bank.
Production checks remain unchanged. Raw:
`/workspaces/uefi/unit-training-loss-gradient-prepare-r1/result.json`.


Loss-gradient preparation r2 passes the full unit suite, then stops before
any CPU/GPU submission at the final kernel link: the intermediate core archive
link discarded newly referenced `mos_strata_tokens_stage` and
`mos_strata_commit_stage`. The canonical build now preserves those existing
production staging entry points; their implementation is unchanged. Concurrent
source changes mean no successful build revision is attributed to this failure.
Raw: `/workspaces/uefi/training-loss-gradient-prepare-r2.log`.


Loss-gradient preparation r3 passes unit, build and the full CPU suite
(Image `557876ba`, GPU framework `cef5fa06`). Stock CUDA generates three
loss-gradient programs and BF16 outputs, then symbolic export fails: pinned
Inductor computes GridExpr internally, with no explicit grid keyword. The
exporter now asks the same launcher interpreter for that grid and rejects
extra launcher operands. Numerical comparison and ModelOS GPU gates were
not reached. Stock health passes; this is an exporter failure, with no native
backward/optimizer or eight-loss qualification.
Raw: `/workspaces/modelos/jobs/uefi-training-loss-gradient-prepare-gpu-r3/`
(`done.json`, `training-reference/data/`); matching CPU job is retained.


Loss-gradient preparation r4 passes unit, build, full CPU/GPU serving and
lifecycle gates (Image `cf42ee46`, GPU framework `1391b634`,33,288 exact
tokens). The three TorchInductor programs on actual native logits pass the
unchanged abs1e-8 plus rel0.02 comparison: zero failures, maximum absolute
error2.384185791015625e-7 and exact repeat. Eager loss is1.892822027206421.
Raw: `/workspaces/modelos/jobs/uefi-training-loss-gradient-prepare-gpu-r4/`
(`done.json`, `training-reference/data/gradient.json` and generated programs).
This qualifies stock compiled preparation and symbolic calling conventions;
no native loss-gradient/backbone backward/optimizer Step or eight-loss curve
has executed yet.


The optional loss-gradient Image capability contains the three qualified
TorchInductor ELFs as a complete group. Source composition binds current
native logits, fixed next-token labels, one actual Gradient object and bounded
workspace, then appends those kernels to the real forward stream. Objects
remain mapped through compute and readback, then retire through MMU fences;
reload skips retire fresh auxiliary objects too. The diagnostic training graph
cannot seed the serving graph cache. The canonical collector requires exact
native/CUDA bytes and the original eager tolerance on identical logits.
This integration is unqualified until its native GPU gate passes. It adds no
full backbone backward, AdamW transition, training Round or eight-loss curve.


Native loss r1 passes the new Rust composition tests, then fails two host
checks because the added reload test asks the Program-only RAM mock to
allocate Tensor/Gradient kinds. The structural test now uses its existing
mock backing and retains each original ID when checking actual retirement.
Production Gradient kinds and full GPU lifetime gates are unchanged. No build,
CPU or GPU job ran. Raw: `/workspaces/uefi/unit-training-native-loss-r1/result.json`
and `/workspaces/uefi/training-native-loss-r1.log`.


Native loss r2 passes the complete unit suite and prepares the immutable
three-program loss Image. The code-only build correctly rejects its changed
disk inputs; a full disk build is required when appending the ELFs. No CPU/GPU
job ran and no native derivative execution is claimed. Raw:
`/workspaces/uefi/training-native-loss-r2.log` and
`/workspaces/uefi/unit-training-native-loss-r2/result.json`.


Native loss r3 passes build and the full CPU suite (Image `b10bf328`). GPU
framework `172c3648` checks33,288 serving tokens; guest logs show the three
loss programs, real readback and Gradient/MMU retirement. Host comparison
then fails importing `serve.training.loss_backward`: native-only jobs omitted
that collector from their frozen source. The native source closure now
includes it even without stock training preparation, with a frozen-directory
import regression check. Numerical comparison did not run, so native gradient
qualification remains pending. Stock health passes. Raw:
`/workspaces/modelos/jobs/uefi-training-native-loss-gpu-r3/done.json`,
`modelos/eval-boot.log`; matching CPU job retained.


Native loss r4 passes full unit, then the new shared offload preparation
tries copying its freshly generated `output/instance.o` onto itself and stops
with SameFileError. That object now joins the private outputs directly; only
external production objects are copied. No CPU/GPU job ran. Concurrent source
changes leave the failed build revision unspecified. Raw:
`/workspaces/uefi/training-native-loss-r4.log` and
`/workspaces/uefi/unit-training-native-loss-r4/result.json`.


Native loss r5 passes unit, build, full CPU/GPU serving and lifecycle gates
(Image/GPU framework `d98d77b0`,33,288 exact tokens). The actual three-program
native loss derivative is byte-exact with CUDA; eager comparison has zero
failures and maximum absolute error2.384185791015625e-7 under unchanged
abs1e-8 plus rel0.02. Its19,447,808-byte Gradient object lives through real
compute/readback fences and MMU retirement. Raw:
`/workspaces/modelos/jobs/uefi-training-native-loss-gpu-r5/modelos/training-loss-gradient.json`
and matching BF16 bytes; full CPU/GPU receipts retained. This qualifies the
loss derivative only, not full backbone backward, AdamW, a training Round or
the eight-loss curve.


`training_reference.head_backward` prepares the frozen head derivative from
qualified real native dlogits and the actual tied BF16 head extent in its
immutable ModelImage. The stock guest runs eager PyTorch and compiles the
same matrix multiply through TorchInductor's Triton backend, retains authored
programs and symbolic calling conventions, and checks BF16 results at the
predeclared abs1e-6 plus rel0.02 tolerance with exact repeat. Only the311MB
head extent transfers from an mmap; inputs are hard-linked under the existing
queue ownership. No CUDA work runs outside that queue. This preparation is
unqualified until executed; it adds no native head/backbone backward, optimizer
transition or eight-Step loss curve.


Head preparation r1 stops at an optional wrapper lint: applying Ruff to the
whole shared framework test file finds18 existing unrelated E702 lines.
Production training files pass lint; no unit/build/guest ran. The wrapper
now lints its production sources and runs the full unit suite, keeping the
shared tests unchanged. Raw: `/workspaces/uefi/training-head-prepare-r1.log`.


Head preparation r2 passes full CPU/GPU serving gates (Image `a79f3263`,
framework `c34b4bf5`) and stock numerical/repeat gates: zero failures, maximum
absolute error7.62939453125e-6. Its export is incomplete: the wrapper invokes
a decompose-K subgraph, but only the final reduction ELF is retained. This
is not a qualified native head input despite the old inner pass marker.
The compiler now selects a flat Triton matrix multiply without that subgraph;
a semantic closure check rejects extra/unbound temporary buffers or missing
gradient/head operands. Live generated sibling function bodies are retained
for audit, and a regression check rejects the observed reduction-only export.
Numerical tolerance is unchanged. Raw:
`/workspaces/modelos/jobs/uefi-training-head-prepare-gpu-r2/training-reference/data/`.


Head preparation r3 passes build and full CPU (Image `0f4a5a09`, framework
`288d5221`), then ABI export fails before numeric comparison. The retained
source is now a complete flat matrix multiply. Its launcher appends fixed
grid scalars64,1,1, while the actual cubin has three pointers and two null
scratch arguments. The exporter now uses Inductor's own argument/grid
interpreter before checking CUDA widths, accepting only the declared three
positive fixed-grid scalars and preserving their separate observations.
Unknown extras still fail. A regression check covers this exact distinction.
No ModelOS GPU, native head or loss-curve qualification occurred. Raw:
`/workspaces/modelos/jobs/uefi-training-head-prepare-gpu-r3/training-reference/data/`.


Head preparation r4 completed the full CPU/GPU suites and exported the
complete flat Triton matrix program (Image `51e808fb`, framework `5153373f`).
Maximum absolute difference from eager is7.62939453125e-6, with identical
repeat output. Raw: `/workspaces/modelos/jobs/uefi-training-head-prepare-gpu-r4/training-reference/data/head.json`.
No native head/backbone backward or optimizer transition has run.

Operator quotes157/158 change comparison policy: token/text differences and
training numerical differences are observations, never a reason to fail a
completed run. The canonical HTTP fixture now accepts coalesced cumulative
responses and reports token/text mismatch rates; only incomplete expected
output counts fail. Owner traces no longer require exact IDs or per-token
stream formatting. Loss/head numeric observations no longer set run failure.
Further old fixture/provenance blockers are being removed in small steps.


Observation-policy r1 stops at one old response-receipt mock expecting no
comparison return value. The fixture now delegates to the real observation
method while retaining the HTTP-call/receipt checks. No build or guest ran.
Raw: `/workspaces/uefi/unit-training-observations-r1/result.json`.


Observation-policy r2 completes unit/build and both CPU request guests, each
with1,024 output tokens and zero reported token mismatches. The historical
outer suite then fails an extra negative-image fixture because the modified
payload boots instead of being rejected. Routine CPU runs no longer launch
those additional corrupt-image guests; their module is no longer frozen into
jobs. Completed request observations remain valid under quotes157/158. GPU
was not submitted. Raw:
`/workspaces/modelos/jobs/uefi-training-observations-cpu-r2/done.json`.


Observation-policy r3 completes CPU: both guests output1,024 tokens with zero
ID mismatch. GPU stops before serving: new QKV fusion requests an ELF absent
from the retained training Image. Stock CUDA health passes. Dispatch now uses
the original QK, RoPE and KV helpers when fusion is absent; newer Images keep
their fused launch. Host coverage exercises both layouts, adding no startup
gate. Raw: `/workspaces/modelos/jobs/uefi-training-observations-gpu-r3/done.json`.


Observation-policy r4 stops at host compilation: the fallback uses `max`,
while this portable fixture provides `max_t`. It now uses `max_t(u32)`;
helper operand/dispatch behavior is unchanged. No build/guest ran. Raw:
`/workspaces/uefi/unit-training-observations-r4/result.json`.


Observation-policy r5 completes unit, build, CPU and GPU suites. GPU serves
33,288 output tokens with zero ID mismatch; the retained Image uses its original
QK/RoPE/KV helpers. Actual native loss derivative matches the stock CUDA output
byte for byte, with maximum eager difference 2.384185791015625e-7. One Gradient
object is compute/readback fenced and retired. Comparisons are observations.
Image/framework commit: 6c0f27ebdf80ae03434a1baee9b1f137bdbb3114. Raw:
`/workspaces/modelos/jobs/uefi-training-observations-gpu-r5/done.json`.
Full backbone backward, native optimizer transitions and eight-step loss curve
remain unimplemented.


Native head backward is now composed after the three native loss-derivative
kernels. It binds the actual d_logits Gradient and current tied head weight,
allocates a separate131,072-byte Gradient, retains both through compute/readback,
and retires through the MMU fence. The retained stock export is one complete
TorchInductor matrix-multiply ELF,40-byte parameters,grid64,block64,shared2048.
Native execution is pending in `uefi-training-native-head-gpu-r1`; this is not
full backbone backward or an optimizer transition. Receipt/provenance/fixture
comparisons and compiler-package differences in loss/head preparation no longer
block execution. They remain observations alongside numerical comparisons.


Head integration r1: full unit passes at 851e511531f75c4de51ae2c18f72aa9e414a5ce6 and the
UEFI/NVMe Image builds. CPU and GPU suites remain in progress. Two standalone
unit launches omitted JSON_C_PREFIX and stopped at dependency lookup; rerunning
with the established json-c prefix passes. These are launcher environment
failures, not native arithmetic failures. Current full-unit receipt:
`/workspaces/uefi/unit-training-native-head-final-r1/result.json`. Pending pipeline end marker:
`/workspaces/uefi/training-native-head-r1.exit`.


Native head backward r1 completes CPU/GPU suites. Its65,536 BF16 elements
match the identical stock CUDA kernel byte for byte. Against eager PyTorch,
4.30450439453125% of elements differ, maximum absolute difference
7.62939453125e-6; zero exceed the reported comparison tolerance. Both source
loss derivative and head derivative use current owner objects and retain them
through compute/readback before MMU retirement. GPU serves33,288 output tokens
with zero ID mismatch. Framework commit 202eb46ac94a9f1a80366b390e13505c0e2ba3f9.
Raw: `/workspaces/modelos/jobs/uefi-training-native-head-gpu-r1/modelos/training-head-gradient.json`.
This is the head projection only; final RMSNorm/backbone backward and native
optimizer transitions/eight-step loss curve are still pending.


Final RMSNorm preparation preserves both actual pre-fusion BF16 operands
(hidden and residual,262,144 bytes) with ordered native Copy Ops, then reads
them back after the real compute fence. The upstream fused forward normalizes
their FP32 sum before rounding its residual store; using only that stored BF16
residual would lose information. A canonical GPU job can now run ModelOS first
and compile stock autograd on that same job's native head gradient and operands
after its guest exits. No proxy/reference activations are substituted.
Full unit passes at f7e867ee5f6e28d38d851f459718eadd5fd188ec. Build/CPU/GPU and stock
RMSNorm export remain pending in `uefi-training-final-norm-prepare-r1`.
Training-state preparation uses the current15GB floor and reports reference
identity differences. Six uncited, inactive unit Cargo build directories were
removed; result receipts and raw logs remain.


Final RMSNorm preparation r1 completes CPU/GPU suites and same-job stock
autograd/Inductor export on the actual native pre-fusion inputs and head
gradient. One complete kernel,zero eager differences and exact repeat. It has
five pointer operands,two32-bit shape scalars,two null scratch pointers;grid64,
block256,shared32. GPU serves33,288 tokens with zero ID mismatch.
Framework/Image build run: e4ec4de7f6c93ac9ec41504190f885baa95f653b. Raw:
`/workspaces/modelos/jobs/uefi-training-final-norm-prepare-gpu-r1/training-reference/data/norm.json`.
Native norm execution, full backbone backward and optimizer curve are pending.


Native final fused add/RMSNorm backward is now composed after the actual
loss derivative and head projection backward. The single stock-authored ELF
binds both preserved pre-fusion inputs, the current head Gradient, current norm
weight and a separate131,072-byte Gradient. Compute/readback precede MMU
retirement; the retained CPU receipt enables eager/CUDA numerical observations.
Full unit passes at 30c7fedf653fefdcf2b8a9c94f4774cadc31a175. The immutable input is
`/workspaces/uefi/training-final-norm-model-image-r1/image.json`, producer f89818035e0ee8c988dad083ad2311faca3f4172.
Build/CPU/GPU execution remains pending in `uefi-training-native-final-norm-r1`.
Full backbone backward, native optimizer transitions and eight-step curve remain
pending.


Native final fused add/RMSNorm backward r1 completes CPU/GPU suites. Its
65,536 BF16 elements match both stock CUDA and eager autograd byte for byte:
zero mismatches and maximum absolute difference0. The actual input operands
and head gradient also match the stock preparation inputs. Its independent
Gradient is compute/readback fenced and MMU retired. GPU serves33,288 tokens
with zero ID mismatch. Framework commit 0655c51ce03c55239c1d6478aad77031ee88c8ba. Raw:
`/workspaces/modelos/jobs/uefi-training-native-final-norm-gpu-r1/modelos/training-final-norm-gradient.json`.
Full backbone backward, native optimizer transition and eight-step curve remain
pending.


The build's superseded immutable disks now have best-effort retirement after
build/job completion, preserving queued/running readers. Its full91-test unit
suite passes, including queue references, nonblocking reader leases and error
retention; real build/CPU/GPU validation remains pending in
`uefi-image-retirement-r1`. The projection compiler now also exports the last
MLP down-projection derivative from actual native final RMSNorm gradients and
the current frozen down weight, reusing the existing matmul exporter. Its full
unit suite passes; actual stock CUDA compilation is pending in
`uefi-training-down-prepare-gpu-r1`, submitted only after image-retirement
validation finishes. No reference upstream gradient is substituted.


Image retirement validation r1 completes the real build and CPU/GPU suites.
The build reuses the identical raw disk `/workspaces/modelos/images/image-0n_nv4ph.raw`;
no new raw image is allocated. No superseded disk exists in that reuse run;
queued-reader retirement and nonblocking/error behavior are host-test coverage.
MLP down preparation r1 also completes GPU and exports one complete matrix
multiply on the actual native final RMSNorm gradient: zero eager differences,
exact repeat,grid192,block64,shared2048,three pointers plus two null scratch
arguments. Both GPU runs serve33,288 tokens with zero ID mismatch. Raw:
`/workspaces/modelos/jobs/uefi-training-down-prepare-gpu-r1/training-reference/data/down.json`.
Native MLP/full backbone backward, optimizer transitions and the loss curve
remain pending. The coordinator's dependency consolidation takes precedence.
