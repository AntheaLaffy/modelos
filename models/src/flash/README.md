# Flash model builders

The adapter reads the selected Image's prompt, tensor, Live, routing and state
records. Program builders lower original embedding, PLE, HC, GDN, QSA, Rows
and Expert operations into the shared GPU recorder. H/X dependencies and the
final Channel fence remain distinct results of the original Step.

The public interface is `Model::{parse, loads, bind_slot}`, the Program builders
and `cpu_layer`. Bank binding requires retained Object leases and actual fenced
Mappings; nominal addresses grant no copy or Commit proof. Full Flash GPU
forward and activation/serving remain unfinished.

Dependencies are OS Image views, Memory schema/Object/Mapping ports, GPU
Program recording and the Engine Step/CPU queue contract. The CPU layer uses
original recorded routing and Image-derived Expert formats over the production
backend, including the same owner port over per-AP rings. No model-owned
allocator, transport, polling loop or replacement arithmetic lives here.

Run `flash_binding`, `flash_program`, `flash_linear` and `flash_mmq` through
`models/Cargo.toml`. CPU command/schema cases emulate device completion.
The retained no-GPU AP receipt covers three final-layer windows and all seven
workers, not router arithmetic, every-layer execution or full Flash serving.
See `docs/reports/cpu-experts.md` for those exact boundaries.

`state` is the one decoder and checkpoint planner for Flash GDN, QSA and PLE.
It borrows the selected Image schema and current fenced page maps, and emits
Memory Regions plus opaque workspace sizes. It allocates nothing and supplies
no Commit or copy fence. Memory retains Versions, Objects and Step tickets;
the GPU copy planner consumes the declared Regions. Run the `flash_program`
and `flash_snapshot` model integration targets for the selected Image tests.

Model metadata, routing, forward and checkpoint planners return the shared
Rust `Error`/`Result`. Invalid Image records and missing source roles are
`Invalid`, insufficient caller storage is `Capacity`, and failed retained
page-map comparison or downstream composition is `Engine`. The Image parser
still has its own legacy status format; it is converted at its model boundary.
A rebound Object generation is `Stale`. No integer status escapes a Flash
planner. Page-table and kernel `i32` data
retain their wire representation.

The decision composer uses ordinary `decision/rows.rs` and
`decision/tests.rs` submodules. This layout change preserves the same
composition, numerical kernels and test bodies.
