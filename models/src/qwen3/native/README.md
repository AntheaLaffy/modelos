# Original Qwen operator recipes

`model::Forward` composes the current round from the selected Image's model
geometry, original entry table and live operands. `workspace::WorkspaceLayout`
sizes scratch directly from parsed Image facts and binds fixed forward arguments
once at activation. Offsets are its only stored geometry; Image capacities remain
in the model metadata. The activation frame uses Rust allocation layouts for
its layer table and runtime slot. Each round
updates rows, output selection and causal metadata; `metadata` serializes its reserved KV rows.
Its layout, capacity and write operations return the constructed values directly.
`Forward` exposes the external configuration through `config` and borrows
layer records separately.
Both Qwen sizes use this same forward and Program compiler. Original SGLang
attention and matrix entries retain their declared specialization limits.

The public interface is `Forward::lower`: the OS `compose_program` walks the
Image's graph with `Forward` as its placement table and evaluates the stage
records in `modelos.recipe`. Stages declare arguments, address expressions,
selectors, launches and counter resets. Dense preparation supplies attention scale
from its geometry facts once per recording and fills selected-row
COPY operands once for recording or replay; cached Programs only patch these
ports, without composing the graph. Singleton final-layer row selection stays
in Rust. After the final
KV write, hidden-only chunks omit the unused output projection, FFN and norm. Metadata overwrites each live token/index
entry directly, leaving only query-prefix/counter storage to clear. The composer
records each evaluated stage into the GPU's sole `Sequence`. These recipes allocate, upload and publish
nothing. Dependencies are the OS Image, GPU entry and retained Mapping ports.
The optional adapter tape sizes its per-layer hidden/intermediate storage from
that forward, rather than a model-sized constant. Source adapter padding is an
entry ABI. No new training execution follows from tape sizing alone.

Run `qwen3` and `qwen_native_program` through `models/Cargo.toml`, using the
canonical Cargo target. These CPU cases follow original argument records and
actual Image modules with emulated uploads and fences. Real GPU receipts are
listed with their source/request boundaries in `docs/reports/native-request.md`.

Unused FlashInfer, counter-copy and loss-derivative factories have been deleted
with their parameter-only tests. Their original captures and numerical records
remain evidence; they are not alternate runtime or training interfaces.
