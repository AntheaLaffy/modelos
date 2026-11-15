# os/engine

Request execution: the Step and its Ops, the devices that run them, the CPU
worker ring, the policy hooks, and the one owner loop that drives all of it.

## Public interface

`engine/mod.rs` re-exports `Step`, `Op`, `Device`, `Posted`, `Completion`,
`Ticket`, `Rows`, `Node`, `Frame`, `Status`, `Worker`, `CpuQueue`,
`CpuDevice`, `CpuKernels`, `CpuPool`, `Completion`, `ModelGpu` and
`owner_loop::pass_once`.

- `step.rs` — the only `Step` type: an ordered `Vec`-free `[Op; N]` with the
  append/validation rules; `Op` covers `Gpu`, `Cpu`, `Move` and `Fence`.
- `worker.rs` — `CpuQueue` split into a `CpuDevice` (owner side) and a
  `Worker` (role core). A worker gates on its Op's GPU producer (`>=`, not
  equality) and publishes its release even when the kernel failed.
- `owner_loop.rs` — `pass_once(now)`: the serving stage, then one Step pass.
  This is the single owner loop; `os/server/{adopt,cycle}.rs` were its second
  copy and are deleted.
- `registry/` — Instance lifetime metadata in `ObjectMemory`, serialized by the
  model owner. Registration publishes `Activating`; only
  `complete_activation` publishes `Ready`.
- `policy/` — `route` and `batch`, the two hooks every placement table carries.
- `owner_loop.rs` — the whole loop in one file: the connection table and its
  phases, admission order, which Instance posts next, one Instance's turn,
  event order, and the pass that runs them in sequence.

## Depends on

`os::memory` (objects), `os::server` (admission), `os::platform` (wait,
entry), and, for the model seam, `engine::model` (`Binding`, `Round`).

## Test

```sh
cargo test --lib --manifest-path os/Cargo.toml engine::
```
