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
