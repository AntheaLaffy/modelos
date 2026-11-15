# Canonical build

`./modelos build` owns the canonical outer and inner build leases. Other
callers invoke it without holding their own EX lease. Dry runs hold both SH
leases before reading selected model Image metadata.

The sole OS crate owns every runtime type and static. The role package is
only a static-archive wrapper; it has no allocator, model or owner code.
Cargo outputs are under `/workspaces/core/mtp-build/cargo`. The archive links
whole into that same build's `init/modelos_role/role-runtime.o`.

`--runtime-only` confirms that archive stage and writes `runtime-build.json`.
It does not qualify a kernel or device. The receipt records the source commit,
status, exact tracked work-in-progress diff and untracked non-ignored file
patches under both EX leases. Binary patches retain bytes without another source
tree. A newly added Rust module is therefore reviewable too; a dirty build is
never called a committed-source result.
Replacing runtime objects retires an
old boot receipt to the evidence area. A new `build-done.json` is published
only after the full canonical kernel and Image finish.

Kbuild uses Linux entry assembly and its linker script with the Rust object.
No deleted project C translation unit or generated model header participates.
The canonical builder keeps that Kbuild installed in the sole Linux source
tree, including after archive-only builds. It never restores the predecessor
C-envelope Makefile. Missing runtime entry/device ports must be implemented in
Rust; old source wrappers or an old vmlinux are not current definitions.
Platform entry, device handoff and full-system linking remain under development;
archive compilation is not evidence of a runnable kernel.

Native Images are immutable v3 disks. Graph Images name a published cold-parts
manifest and their original read-only weight pack. The builder attaches those
sources; it neither compiles model facts nor copies the weight payload. Boot
arenas are explicit substrate resources, not per-model runtime allocations.

The current builder emits MOSGPU01 v5 with a dynamic header. Its32-byte prefix
is magic[8], version, CRC32, segment count, arena count, header bytes and
segment bytes (40), all little endian. The header is padded to512 bytes;
CRC32 covers the whole header with its own word zero. Segment rows start at32;
24-byte arena rows follow the actual segment count. There is no fixed8/6 slot
array. The existing segment fields remain kind/device/physical/bytes/sector/
CRC/source-device. Source device numbers are one based; zero selects the boot
disk. Model Images stay on their own retained readonly disks.

image::BootCatalogue borrows the exact header and exposes Native model disks
or paired Graph Program/init ranges plus the explicit weight source. It checks
framing, CRC, complete Graph pairs, source identity references and arena ranges.
Platform still reads each selected Image's actual header/directory and checks
payload/device extents through the same activation Step. This parser does not
restore a GPU, acquire memory or qualify a boot. New v5 emission has only CPU
producer/decoder evidence so far; legacy v1..4 raw recordings remain preserved.
