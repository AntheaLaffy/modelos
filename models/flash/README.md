# Flash architecture

Model::parse consumes the selected initialized Image through os/image's
public borrowed Directory API. Prompt, Live, Expert formats and original state
operands are checked against one geometry. The Image supplies layer count,
Expert count, draft ports, slot ranges, MMQ variants, original module bytes and
entry names. No generated model table or C owner is involved.

Prompt exposes modules, optional entries, MMQ and quantization rows by checked
index. Weights supplies per-layer/global roles, source keys, format blocks and
exact rotary/state bit patterns. Experts exposes formats and initial placement
as immutable records. CPU private scratch must come from its actual registered
CPU implementation, rather than treating captured device row bytes as its ABI.

slot_schema returns Memory's borrowed Bank view for resource reservation.
bind_slot additionally requires one retained Object lease and actual fenced
Mapping per declared range. A rebound alias must match the retained bank
identity; the nominal VA alone cannot admit it. Complete spans, main state and
draft mirrors are validated before any Region changes, including slot0.
Binding initializes no data and publishes no Commit or activation completion.

The original-operator routing/Rows composers emit argument data, never device
code. Their remaining raw C-style argument adapters are being replaced by direct
Rust calls. Engine owns the whole prompt/window Step, its joins, workers,
policy tables and all device submission. Model code adds no owner loop.

Tests span modules under tests/. tests/test_flash_prompt.py checks encoder to
actual Rust decoder with corrupted range/geometry/schema cases. The
flash-image-decoder example reads the sole current parts disk and checks Graph,
Live and Expert metadata through the same runtime APIs. CPU checks and archive
compilation do not qualify device execution or output agreement. Previous C
runtime results are historical evidence, not new-runtime first use.

Expert group compilation can record already-fenced source phase copies through
CAB5 into actual ring mappings before the original gather/MMQ/fixup. Source
Object identity and physical aliases are checked; pending disk Moves are not
assumed complete. The same recorder also supports input-copy/H, original shared
Expert work, external X acquire and combine in one GPU Program. Both flags are
retained separately from the sole final Channel ticket, with fresh SYS-barrier
compute roots after external waits. An exchange refuses the GPU-only Step helper:
the existing owner must include its cooperating CPU producer Op and separately
collect that Op's result in the same Step. X never means producer success.

These ports do not execute original CPU Expert mathematics. The existing worker
now gates the Op on H and publishes completion X, including a failed Op's X;
the Step still collects the failure separately. CPU aliases are constructed
through an unsafe retention contract and are distinct from GPU flag VAs.
Actual-Image CPU fixtures exercise that worker gate, original entry arguments,
Mapping retention and command order, plus real CpuQueue/Step failure and cancel
drainage with emulated flags, data and GPU releases. Physical transfers, whole-model
composition, CPU/GPU arithmetic and serving remain unqualified.

Embedding uses the original IQ4_XS row dequantizer and HC broadcast with each
Work row's exact inline token ID. PLE uses the original 128-row sub-batches,
key/value BF16 projections and seven postops/history launches on one selected
bank. Its hash/lookup input must already have the same Step's producer ordering;
this module supplies neither a new hash implementation nor an owner wait loop.
Sources resolves the original Expert/PLE keys to logical objects; expert_parts
checks each gate/up/down tensor's dtype, shape, count and destination interval
before an existing Move can prepare a faithful ExpertBlob. Initial residency
never supplies that proof. Complete forward/greedy assembly and actual native
activation/serving are still unfinished.
