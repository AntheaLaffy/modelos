# GPU bootstrap

Executes the original paired producer's boot tape without RM linkage or new
GPU code. Native context parsing alone grants no device readiness.

The public execution interface is `execution::Executor`, an Engine `Device`.
`Contexts::parse` validates the operation boundaries and decodes native
contexts into one metadata table at input. Runlist refresh and acknowledgement
observation index that table without scanning the boot tape again. The four
provisioned contexts occupy 1,152 bytes in the existing allocator; no per-pass
allocation is added and parsed metadata grants no hardware readiness.
`Program::parse` admits the complete immutable tape before hardware writes;
`Executor::new` takes the retained physical resources and charged scratch.
Each poll advances one operation or at most 4 KiB of a store/copy. `finish`
requires the same exact nonempty Op and whole completed activation Step.
It returns retained `Booted` resources, not initialized weights or model Ready.
Cancellation drains accepted protocol work; unknown publication retains its resources.
Only actual reset may justify recovery after uncertainty. The first refusal
retains its mechanism error, original tape offset/op/part and any live reply
length/first differing byte before the Device error conversion; observation
neither retries nor releases the original scratch or hardware ownership.

Depends on the original Memory Object pins and coherent RAM aliases, actual
PCI/BAR claims, wall-clock and exact-width PCI ports, the sole GSP Queue, the
shared MMU PRAMIN aperture mechanism and Engine Step. Private VAS scope comes
from actually posted typed requests and successful live replies. Recorded
expected bytes are compared with live RX; they are never the RX source.

Run `cargo test --manifest-path os/Cargo.toml --test gpu_bootstrap --test gpu_gsp
--test gpu_mmu` with `CARGO_TARGET_DIR=/workspaces/core/mtp-build/cargo` and the
Workspace's canonical build leases. These CPU checks use explicit simulated
BAR/DMA/clock/firmware. Real boot still needs platform resource import,
clock/PCI providers and entry construction; code/weight/KV activation follows.

Named op33 carries the original device identity/BDF/BAR bases/capacity.
`hardware::Plan` checks it against actual PCI resources and sizes only used
UC windows. Its address visitor is the same admission used by Executor; it
does not emulate hardware writes or create a second opcode classifier. Legacy
tapes remain readable, but cannot be claimed by a physical resource factory
without those facts. NativeContext v2 stays exactly 288 bytes.

`gpu::device::Claim` supplies actual identity-checked UC BAR and exact-width
PCI ports to this interface. It retains partial ownership on failure and does
not grant bootstrap success. Its privileged path is not CPU-qualified by the
metadata fixtures; an actual entry caller/RAM/clock/Step is still required.
