# Qwen3 model builders

The adapter binds the admitted Native Image's tensor geometry and original
Programs. The OS `compose_program` walks the Image's `modelos.arch` graph and
`Forward::lower` evaluates each Image recipe stage directly as the common
recipe `Step`; the recorder consumes its launches and copies without a
private command representation. Original matrix candidates are selected by
operation and shape; original entries, parameter ABIs and reductions remain.
`Model::bind_dense` parses and retains the Image's borrowed recipe once.
The dense graph carries ten facts, including the published attention scale at
index 9. Recording replaces only rows and outputs; it retains the static facts.
The Image's `modelos.recipe` record turns M/N/K into each matrix entry's
parameter frame; no fixed model-shape wrapper remains.

The public interface is `Model`, the `native`/`program` builders, and
`execution::Binding`. The activation factory implements the OS model trait and
retains private serializers/arguments in the same charged Image context.

Dependencies are `modelos_core::{image, gpu, memory, model}` and its Step
contract. The OS owns Image allocation/fences and Instance scheduling. All
code, operands, scratch and commands remain retained through accepted work,
cancellation drainage or reset. There is no architecture-specific device loop.

Run `qwen3`, `qwen_metadata` and `qwen_native_program` via `models/Cargo.toml`
with the canonical Cargo target. CPU cases emulate math/MMU/fences. The two
current Images use one dependent compute root and charged VRAM descriptors;
physical receipts and reference agreement/spread are recorded separately in
`docs/reports/native-request.md`. Per-round causal metadata keeps the growing
context indices last, so fixed-shape decode operand addresses stay stable.
The counter reset COPY uses the owner's immutable zero page outside that payload.
The current serializer and command lifetime remain model-owned.

Tensor/schema binding borrows the common `image::Result` and its named error
classes; it keeps no second integer-status alias for the same metadata errors.

Dense radix entries retain committed `KvPrefix` ranges from Memory's original
pool. Hits bind their existing slots and Version; the native index table
points to those slots, while appends keep their private reservation's suffix.
Original extent pins and logical leases survive source Request release and
radix eviction until the last Request reader drains. No Dense snapshot frame
or KV payload COPY is allocated. `qwen_snapshot` checks shared slots, private
appends, chained publication and final range reuse with emulated Step fences.

Hybrid MTP uses the common OS original greedy-chain acceptance recorder.
Its target, accepted-state selections and all draft passes share one GPU
Program; per-slot charged storage holds the complete flight and outputs.
Dense and hybrid execution pass the leased slot's storage directly to the common
Program binder; the Step reads GPU timing once and carries kernel time into retirement.
Target retirement reads tokens from `CompletedStep` and checks vocabulary bounds;
the retained target records whether the head ran. MTP keeps its output banks.

`Runtime::set_sampling` validates temperature, nucleus probability and seed per
request, defaulting to greedy and clearing on release. Non-greedy rows omit
drafts and cached greedy answers. Their FP32 logits are copied to charged,
slot-private host storage before scratch reuse, then sampled after the Step
fence using the committed position as the draw index. The returned token feeds
output publication and the next input; greedy rows retain GPU argmax.

Both Qwen families use `qwen::binding::Model` and `qwen::arch`.
Hybrid recurrent snapshots use `qwen::checkpoint::Checkpoint`.
Dense and hybrid pass budgets borrow the Image graph's shape declarations.
Prompt chunks use the target pass's remaining rows after earlier candidates,
so a mixed decode prefix leaves a smaller prompt chunk in the same Step.
The same records carry batch slots, pass rows and command staging capacity;
activation reads the selected shape directly from the architecture graph. Code adds
its actual constant-bank stride to the published `StagingLayout`.
Regenerate the Image graph record before booting this revision. Native host
fixtures can select current metadata through `MODELOS_NATIVE_IMAGE_<model>`
or `MODELOS_HYBRID_PREVIEW`, retaining the original module bytes.

Dense and hybrid recordings share `TemplateKey` for cache lookup. The key
contains fixed command dimensions within its Image-owned cache; slot-local readback,
COPY sources and bound state addresses remain in the binding manifest. Hybrid
workspace layouts are retained once per shape in model preparation; the C7
owner retains native command sources and their shape index. `Source` carries the selected backend's rounds and
model reference together.

Retained CPU source ranges identify templates independently of the binding slots.
Each slot stages just its candidate at offset zero and resolves ports after
Commit; changing its source replaces that slot's materialization and fence
record. A repeated source keeps its CPU relocation and successful device fence.

The first dense binding materializes its retained template in each cold binding
slot. Subsequent bindings refresh COPY and every recipe-declared pointer through
the same relocation manifest. Dense recording uses real config and layer
addresses; recipes retain their Program ports, offsets and scales. Binding
supplies current metadata, scratch, weights, KV and readback addresses. Counter-reset COPY retains its recipe-derived length in the template
and patches only its address ports; cache hits do not evaluate recipes. The C7 source
and shape index survive dense park/wake; its new preparation owns fresh slots
and keeps no retired Mapping reference. Capacity-dependent scalar geometry stays
in the shape key. Hybrid and vendor backends retain their existing cache reset
until their complete address relocation is migrated. Checkpoint projection requires the reservation's own mapped
KV backing and an idle writer; restore targets hold an empty committed prefix.

A checkpoint layout query for the current Version reports its existing shape.
Actual RESTORE projection still requires a fresh reservation without a writer.
