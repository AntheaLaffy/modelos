# Execution engine

`mod.rs` is the Rust public interface. It exports Steps, Ops, device tickets,
row ranges and fixed-core CPU queues from their sole owner modules. The Core
owner binding and role runtime import this interface; the former Step/Worker
source files under `serve/core/src` are removed. Policy has its own interface
under `policy/`: `policy.rs` is the two hooks every placement table carries
(`route`, `batch`), and `policy.{c,h}` plus `idle-policy.h` are the C bindings
the mechanisms call through — the hook tables, the score plans and the idle
records. They were `serve/memory/policy.*` and `serve/core/idle-policy.h`
(docs/todo.md, "Three policy places"). No physical allocator or device
implementation lives here. Step contracts remain next to `step.rs`; CPU queue
checks remain next to `worker.rs`.

`execution.rs` owns one Step's descriptor upload, Program start, full graph
completion, policy placement and final retirement. Its ports borrow the
Instance's existing resources; it allocates no device state and performs no
model arithmetic. Queue-tail completion precedes the independent full graph
fence. An uncertain upload keeps its ticket and cannot be reposted. Native and
captured providers use this same controller. Inputs already ready on the CPU
complete upload synchronously without inventing a device ticket. Only a proven
rejection before compute publication can cancel; cancellation retains the
borrow until channel return finishes, while uncertain acceptance stays owned.

The remaining C owner provides typed device/Instance ports while its other
Image, state and architecture functions move to their respective modules.
The old Step control switch is deleted. Model outputs remain borrowed through
pending final channel return; retiring the Instance is never repeated.

Adjacent unit checks: `rustc --edition=2021 --test execution.rs -o /tmp/execution-test`
then run the resulting test binary. These check protocol ownership, not GPU
arithmetic or model output agreement.

`rows.rs` owns Request identity lookup and row/bank occupancy. Row metadata is
embedded in each Instance-owned Request record; record stride, row count and
bank capacity come from that backing. Keys include handle generation, so a
reused slot cannot select an earlier Request. Inactive slotted Requests still
hold their banks until retirement clears their records. The old C lookup and
bank selection loops are deleted. This does not supply a new batching policy.

`window.rs` provides the CPU-side mapped-word/input/PLE service for a posted
Program. `graph.rs` joins its CPU parent/children, native publication tails
and independent MODEL counters before retirement. These are the sole Rust
implementations; the former `serve/offload` source paths are removed. The
remaining C ABI declarations and Instance adapter there still provide their
existing ports. The adjacent serving C fixtures link these files directly.

`inputs.rs` owns a Step's list of borrowed placement epochs. Memory's
canonical `mos_group_pin` admits each record without selecting CPU/GPU
execution, so disk-only sources are protected too. Records use charged
Instance scratch. Admission errors roll back unpublished pins; uncertain
retirement retains exact epochs. Closing descriptor construction or draining
one disk segment does not release inputs. Only the complete CPU/compute/copy
fence permits release. The Flash prompt adapter uses this owner and deletes
its former raw C reader loops. Tests are next to the implementation in
`inputs_tests.rs`; the serving handoff fixture links actual Rust and C glue.

Instance Request/generation, round Work/output/events and immutable posted Work
tables occupy an explicit Object-backed workspace. Their counts come from the
selected Image's physical request envelope; its batch declaration bounds each
Step. With zero request byte charges, that explicit batch declaration supplies
the finite count. There is no compiled Request or cached-prefix token limit.
The registry keeps its existing Entry allocation while preparing the backend,
then charges the exact workspace through the same ObjectMemory allocator.
Failed preparation and refused frees remain reachable there. Workspace release
prevents a later get/reload even if releasing the Entry is refused.

A GPU Task copies Work descriptors into its private workspace interval before
posting and retains that interval through Busy retry, completion or quarantine.
The event interval is separate from Request/Work/output storage. Core's prefix
configuration is only a Memory reservation; keys and matching stay in the one
`os/mem/prefix` owner, with no second Core token index.
