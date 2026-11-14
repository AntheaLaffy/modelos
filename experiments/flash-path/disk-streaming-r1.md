# Bounded typed NVMe inputs for Flash prompts

The current full standard result is still435.903418ms c1 median and
101.363826tok/s c4. Placement batching compiled/linked successfully at
03:54:00–03:54:36 on2026-11-14; its actual generated native header contains
only MOS_NATIVE_RUNTIME_ONLY. That job executed no guest or Request. PLE
and placement serving evidence remain pending; the earlier PLE scene failed
in default-model unload control before any Flash Request.

The operator also requests real disk offload when VRAM and RAM cannot hold
the Expert bank. The previous prompt path collected every disk-only routed
Expert of a layer, pinned its existing RAM Experts, then asked the fixed
per-layer RAM cache to admit all misses before the first GPU group. That
requires the whole routed layer to fit simultaneously, even though the
original compute kernels consume sixteen Experts per group. This is the
cause of a known low-memory cache-capacity failure, not a pure copy rate.

The new path keeps the actual routing/group order and original GPU modules.
A group containing disk-only keys first retires all pending prior group work
and both streams, making the ring halves available. Each missing Expert is
read from its original three typed source parts by mos_expert_input into the
existing warm staging prefix. One real CE transfer puts it in its group ring
position; its exact ticket retires before that prefix is overwritten by the
next input. After every missing blob is present, the original sixteen-way
gather, gate/up/down MMQ and combine execute unchanged. No entire-layer RAM
admission, CPU packing copy, authored device code or new source format is
introduced. Disk-only residency stays DISK; temporary staging is not a cache
hit or false placement publication.

The warm prefix already has the Image's largest Expert stride. No additional
payload staging object is allocated. The zero-Expert-VRAM-pool activation
now maps that bounded prefix/command area too, while omitting unused
per-layer spare views. Existing resident/RAM-only groups keep their fast
path. CPU sharing still chooses only stable actual RAM candidates; its
formula, whole-layer gate and numerical policy are not replaced.

Disk input state, selected copy channel and its ticket belong to the owner.
Unknown disk or CE ownership and timeouts retain every operand. Reentry
cannot overwrite staging; channel leases and teardown wait for exact tickets.
The complete previous run fences before a new ring epoch. Its first two
groups need no old gather wait; subsequent groups retain the original q-2
reader dependency. The actual first GPU G0 timestamp is retained in owner
metadata across epochs; only final G1 publishes the whole Expert span. No
semaphore completion or GPU timestamp is fabricated. These spans now include
serial NVMe/progress waits on spilled layers, not pure GPU execution time.

New standing counters report disk Experts, actual source bytes, split groups
and their input/copy wait. Validation uses the actual typed input machine,
RAM/CE ownership and ring/metric boundary subsets, then one fixed low-memory
standard scene after the native control regression is repaired. This is not
a memory/workload sweep. Prefix caching across VRAM/RAM/NVMe remains a
separate unfinished task; none is implied by this streaming mechanism.

Implementation388c926e passed actual typed input/staging/ring/channel
ownership tests with ASan/UBSan. A zero-entry RAM cache supplies16Expert
inputs into16ring positions, using the original three-part reader and one
reused prefix. Compute-channel fallback, CE timeout/unknown post/poll,
uncertain disk publication, blocked reentry/lease return, actual first
timestamp retention and q-2 epoch waits are exercised. Initial fixture
compile had platform type mismatches (983035f8); its reused old test then
required boot slot7, while the actual scratch slot is8.741e82bc supplies
the correct explicit transport fixture and preserves the production slot.
Both failed logs remain. Final actual test passes about0.231s. Transport
PF0/PF2/PF6, PLE, metrics/reset and CPU-next-H handoff subsets also pass.
Whole image TU syntax0/2/6 passes about1.85s total. No kernel/device code
or numerical test implementation is introduced.

Native repairb98ae837 now retains actual model name/key in the logical
registry Entry through backend unload; it does not recompile default model
metadata. Its owner reports actual unload/reload/failure CPU coverage.
Our next actual scene will exercise the formerly failing default unload.

The fixed disk boundary is24576MiB (24GiB) guest RAM, with the same
immutable model inputs, source catalogue and benchmark texts. It reduces
RAM by8GiB relative to the resident32GiB baseline, whose Expert RAM bank
already occupied24.58GB. No whole-Image reservation is fabricated, and no
RAM/workload sweep is planned. The existing5Request automatic-share scene
will report actual disk source bytes/misses, not infer them from the limit.
After that affected test, restore the original32GiB input and run the two
original standard c1/c4 scenes once at batch end. If an actual job fails,
preserve its evidence and repair it; it does not become a timing value.
All canonical builds replace the same Image/base under normal locks.

The per-prompt reset now also clears disk_experts alongside source bytes
and split-group/wait counters. The old eager path left that counter cumulative;
its zeros concealed the boundary until real disk traffic. The actual metric
fixture asserts reset rather than letting later prompts count earlier inputs.

Actual confirmation: [full-r2.md](full-r2.md) records c1 360.220513ms and
c4 100.834300tok/s, with oracle/dispatch limits. The nominal24GiB scene was
silently raised to32GiB at build and guest layers; all disk counters are0.
It does not exercise the NVMe path. Respective interface owners have the
repair request; only that affected fixed24GiB scene will repeat.
