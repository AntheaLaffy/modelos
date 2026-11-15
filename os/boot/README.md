# Canonical build

`./modelos build` owns the canonical outer and inner build leases. Other
callers invoke it without holding their own EX lease. Dry runs hold both SH
leases before reading selected model Image metadata.

The sole OS crate owns every runtime type and static. The role package is
only a static-archive wrapper; it has no allocator, model or owner code.
Cargo outputs are under `/workspaces/core/mtp-build/cargo`. The archive links
whole into that same build's `init/modelos_role/role-runtime.o`.

`--runtime-only` confirms that archive stage and writes `runtime-build.json`.
It does not qualify a kernel or device. Replacing runtime objects retires an
old boot receipt to the evidence area. A new `build-done.json` is published
only after the full canonical kernel and Image finish.

Kbuild uses Linux entry assembly and its linker script with the Rust object.
No deleted project C translation unit or generated model header participates.
Platform entry, device handoff and full-system linking remain under development;
archive compilation is not evidence of a runnable kernel.

Native Images are immutable v3 disks. Graph Images name a published cold-parts
manifest and their original read-only weight pack. The builder attaches those
sources; it neither compiles model facts nor copies the weight payload. Boot
arenas are explicit substrate resources, not per-model runtime allocations.
