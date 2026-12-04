# Original Native payload loading

`Body::new` consumes `Activation::take_parts` once for either parsed Image
format. The same original reader, source pin and DiskDevice load native
extents or graph banks into canonical pinned RAM. Body retains one StepTicket;
its poll advances all Image lanes, all weight lanes and then the GPU. Native
pieces use independent physical queues before their separate disk fences;
COPY borrows a piece only after its original tag lands. A wake uses the same
device numbering with retained RAM and submits no disk reads.
It collects already fenced read tags before refilling the lanes, so COPY-side
polls can make the next disk piece ready in this pass. The GPU port borrows an
idle independent COPY context when the pool's policy permits; the original
compute context stays with Body through Upload and Resources' command rebinding.
Only the complete activation Step returns the COPY loan and supplies the
compute context to the model. An occupied pool or the no-copy-engines ablation
uses the original compute-attached CE with the same Moves and fences.
Read records retain Plan directly: logical payload excludes sector padding,
while disk transfers use Plan.transfer. `poll` performs one bounded owner action.
`piece` supplies the reserved Object for Upload's early mapping, and supplies
its original RAM payload only after that piece's disk fence.
Code borrows module bytes directly from the Directory's retained suffix through
ProgramPayload; it does not resolve them through a second arena lookup.

Depends on original Image ActivationPlan, Move/Step and the retained selected
virtio namespace. No queue, allocator, transport, data codec or owner loop is
duplicated. No Drop retires accepted/unknown I/O. Logical data excludes transfer
and page padding; data does not become GPU-initialized merely by being mapped.

Run the kernel-feature check in the canonical target and the selected physical
GPU boot continuation. Existing DiskDevice/extent CPU fixtures exercise that
mechanism with simulated DMA. GPU mappings, uploads, KV/inputs and the final
Instance Binding remain separate activation fences.

Graph preparation walks the Image load iterator in order for arena sizing and
read descriptors; selecting the next load never replays earlier spans.
Body retains the largest-first arena allocation order across RAM retries.
Room queries and reservation traverse that same order with metadata last;
queries project asks directly without temporary request or sorting tables.
Zero records use Upload's COPY nodes in the same activation Step. Their
completion precedes later payload writes, preserving uncovered zero bytes;
Body keeps no separate CPU clear loop or zero-fill cursor.
Preparation charges the descriptor frame once, then prepares at most one
payload backing per owner pass. One next backing can be staged while the
current disk Step is in flight. Loaded immutable objects stay in the same
frame through GPU upload and users; no second reader or buffer cache is made.
For graph banks whose Image clears `keep_staging`, each initialization span is
split at the existing large-page leaf span. VRAM placement precedes reads;
RAM fallback keeps its original arena. VRAM sources use at most two transient
RAM Objects. Upload retires each temporary GPU mapping after its Copy fence,
then returns that Object before Body admits another piece.
The native piece count, RAM asks, reservation and read selection share one
ordered projection of the header's weight, rotary and program extents.
The Program table retains execution sizing from device-demand measurement
through room admission and Acceptance creation, including wake.

A retained Body exposes its exact failed RAM layout admission to the Engine.
While a parked body is being reclaimed, accepted reads continue to be polled;
the unaccepted target can retry. Fully loaded immutable backings expose actual
charged bytes and validate their original Object versions before reuse.

Metadata admission reads the final sector and directory first, then retains
only the suffix needed by CPU metadata, retained bank initializers and modules.
Image offsets remain absolute in Directory and ProgramPayload views. Disposable
weight and rotary payloads before that suffix stay on disk until Body reads
them into its two bounded RAM pieces. Flash retains its table and Request reset
initializers; placement, Copy and MMU retirement use the existing Step path.

The same charged metadata frame holds parsed module/entry resources and the
first code owner index per Program. Module extents are grouped once in sorted
order and entry order is restored before demand publication. Admission retries,
Code and fresh Resources borrow that immutable metadata through retirement.
