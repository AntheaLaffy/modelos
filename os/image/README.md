# Model Image

NativeHeader checks the selected disk header and actual capacity before live
allocation. Its directory range is read by the Engine activation Step.
NativeDirectory borrows that admitted immutable directory and exposes named
Tensor and original Program sources. NativeBinding borrows actual non-Copy
MMU-fenced Mapping owners. A tensor crossing physical parts requires continuous
actual VA. A large leaf can have a4KiB tail. Neither copied mapping metadata
nor a nominal captured alias is a mapping ownership proof.

Directory admits the initialized graph Image. Program banks, Tensor/control
initialization spans, Graph templates and opaque architecture/state parts all
borrow the same immutable backing. GraphTemplate exposes original QMDs,
pushbuffers, counters, wait edges and ranks without materializing a second
pointer table. Initialization is zero fill, Image payload or selected source
disk; the Image does not own an allocator, transport or polling loop.

ActivationPlan supplies Native source ranges to the same Engine Step. The
Engine owns allocation, submission, cancellation, initial state publication
and retirement. Old loader callbacks, C owner-layout tables and fixed native
descriptor capacities are deleted. Architecture facts and argument composition
are in models/; state schema, Commit and snapshots remain in Memory.

CPU checks use the sole os crate: tests/native_image.rs exercises actual
ObjectMemory/PTE transactions against mock completion, and the host decoders
read the current sole model Images. These checks establish metadata, address
and lifetime rules, not GPU execution. The new Rust archive has compiled;
full platform binding, boot and serving are still pending.

BankBinding borrows Memory's one bank projection plus the Engine's retained
per-bank Object leases and actual Mapping owners. Every range must be complete
and name the same Object generation, exact selected VA and extent. BoundRange
keeps both borrows. Whole main/mirror projection is checked before mutation.
No canonical-bank fallback or independent Image polling loop is provided.

GraphActivation consumes ModelSource::Graph and the actual admitted Directory.
It enumerates Program, Tensor and control loads with Image-derived counts and
separate zero, metadata-disk and logical-source reads. Sources is the one
MOSCAT02 decoder. It admits exact physical source extents and sorted object keys;
model code validates tensor bytes with the same Image's format block table.
SourceExtent is shared in os/resources with Disk::ExtentQueue, which remains the
only logical-to-physical read transport. Catalogue sizes, logical bytes and
physical capacity are different quantities. copy_extents fills owner-charged
metadata, without allocating or starting reads. Loads and gaps publish neither
initialized data nor ImageReady; actual IO/CRC/mapping/Program fences and the
runtime's model/Channel binding remain necessary.

Native module activation now uses models/qwen3/program/activation. Its complete
Image-derived module set resolves original callable dependencies at retained
code mappings, relocates in charged RAM and joins the SAME activation Step as
one original CAB5 upload Program. Only the matching completed GPU node unlocks
Entry/Function constructors. This proves no weight/state initialization or
physical code visibility by itself: the boot still needs the actual GPU restore,
allocations/mapping/transfer fences and its overall model Binding producer.

The system `BootCatalogue` sizes its exact header from the original32-byte
prefix, exposes original RAM arena/internal-payload descriptors and identifies
the unique bootstrap Program without a fixed PA. Image activation’s boot_memory::Scope imports
those extents in the same allocator before payload writes; neither catalogue
parse nor original pins prove initialized bytes, boot or model Ready.

The firmware namespace is GPT/ESP, not a model-header-at-LBA0 disk.
`gpt::Header` admits the unique original ModelOS Image extent with CRC/range
checks; its same SourceExtent feeds the existing queue. `checksum::Crc32`
is shared by GPT, system metadata and bounded logical payload verification.
