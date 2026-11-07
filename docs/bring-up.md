# Named GPU bring-up

The one Image emits `plan.bin` from `serve/hw/m3/program.py` and the immutable
bundle `/workspaces/modelos/assets/bringup-dual-program-r2`, produced at
`1f864c93`. `serve/image/inputs.json` selects it for both captured and native
Steps. Builds reject a missing named program. The original compiled capture
is only an offline equality reference; production emission does not open it.

Every instruction references a catalogue entry with its name, phase, meaning,
source and explained flag. RPC function IDs are emitted from named functions;
allocation classes must match their class-header number, not an equal method
offset. The 1,640,374 operations emit 173,327,369 bytes, byte-for-byte equal to
the reference. 1,252,978 have identified operation semantics; **387,396 remain
unexplained**, principally opaque SYS/context initialization. A named register
access does not decode every bit of its stored value.

| Phase | Operations / unexplained | Meaning and source | Inputs |
|---|---:|---|---|
| Registers and interrupts | 619,555 / 360 | Published register reads, writes, polls; `swref/published/blackwell/gb202` and inherited headers | register offsets, recorded values, live timer |
| PCI and BARs | 16 / 0 | Width-qualified PCI/BAR accesses; RM `kern_bus_gb100.c` | BAR0, BAR2 expressions |
| GSP queues | 599,990 / 0 | Queue heads/tails and live replies; RM `message_queue_cpu.c`, published GSP headers | live cursors, SYS queue addresses |
| SYS and firmware loads | 355,603 / 354,651 | Clear/store/flush reserved SYS; opaque embedded pointers remain | fixed SYS arenas and declared bytes |
| FSP firmware | 26,094 / 0 | Falcon EMEM/queue protocol and GSP boot frame; RM `kern_fsp_gb100.c` | firmware 615.78.08, live timer |
| VRAM and page tables | 38,578 / 32,379 | PRAMIN, roots, copies and faults; RM BAR window sources, published MMU headers | VRAM capacity, opaque table/context bytes |
| GSP RPC | 262 / 0 | Named function send and reply comparison; `rpc_global_enums.h`, RM `rpc.c` | function, framing and recorded payload fields |
| Channels, engines, contexts | 272 / 6 | RM allocation/control and DMA publication; class/control headers | owned channel, handles, compute/copy class |
| Handoff | 4 / 0 | Root, owned placement, start, end; `boot.c`, `placement.h` | typed Image owner and root |

RM paths above are under the pinned
[ModelOS NVIDIA fork](https://github.com/yunwei37/open-gpu-kernel-modules/tree/229880ff3150f3ea897aba9bb2192a5b9fb0bc29):
`src/nvidia/src/kernel/gpu/{bus/arch/blackwell,gsp,fsp/arch/blackwell}`;
register headers are under `src/common/inc/swref/published`, RPC enums under
`src/nvidia/inc/kernel/vgpu`, and class headers under
`src/common/sdk/nvidia/inc/class`. Exact file/line references live in the
bundle's catalogue. Nouveau at Linux `32fdd652` independently illustrates
[BAR setup](https://github.com/yunwei37/linux/blob/32fdd65253a4f7206f88dfc1616a8a103d9f1a7d/drivers/gpu/drm/nouveau/nvkm/subdev/bar/gf100.c)
and [Blackwell GSP selection](https://github.com/yunwei37/linux/blob/32fdd65253a4f7206f88dfc1616a8a103d9f1a7d/drivers/gpu/drm/nouveau/nvkm/subdev/gsp/gb202.c).
Its firmware 570.144 is explanatory context, not our 615.78.08 wire format.
No RM or nouveau implementation is linked into the role image.

The manifest exposes BAR bases, VRAM capacity, GPU ID, firmware and reserved
program address. Runtime guards use the same generated GPU/VRAM/firmware
header. SYS arena or firmware changes are rejected while their embedded
references remain undecoded. GPU ID/capacity guards alone do not qualify a
new GPU. Porting requires resolving the affected catalogue entries and then
rerunning exact gates; arbitrary GPU/firmware replacement is not supported.

Canonical CPU gates passed with program storage at 8 GiB and 9 GiB, each
including both fixture boots and seven negative Images. The 9 GiB Image at
`530555dd` passed one queued GPU job: 33,288 standard exact token IDs/text,
three reload cycles and fenced park/load. This varies program storage only,
not opaque DMA arenas. Raw receipts are `uefi-bringup-{cpu-r3,9g-cpu-r3,9g-gpu-r3}`
in `/workspaces/modelos/jobs`; generation is
`/workspaces/uefi/bringup-generation-r2.json`. The results index retains
counts, source boundaries and earlier failures. Default-input post-push
validation is separate from these candidate receipts.


Default follow-up at `c78d39e9`: unit, build and full CPU passed. GPU bring-up
and 33,288 standard exact tokens/text passed, but the complete suite failed
while parking newly included private GPU objects. Weights completed their
copy/MMU/sample fences; the remaining placement did not complete within the
autonomous-progress deadline. Stock CUDA health passed. See
`uefi-bringup-default-gpu-r1`; integration acceptance remains pending this
core-owned parking regression. The earlier `530555dd` candidate acceptance
is not evidence that this later parking implementation passed.


After the core parking fix, the one requested default retry passed:
`uefi-bringup-default-cpu-r2` and `uefi-bringup-default-gpu-r2`, using Image
`40ff3265` and GPU framework `42185059`. Both CPU fixtures/TCP/control and all
seven negative Images passed; GPU passed 33,288 standard exact IDs/text,
three reload cycles and full private parking fences. Unit and build also
passed. Item 8's named-program/default/variation gate is complete with the
unexplained-value and portability limits stated above. Later source changes
are separate qualifications.
