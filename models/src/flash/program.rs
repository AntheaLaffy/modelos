// SPDX-License-Identifier: MIT
//! Original Flash invocations -> same retained device Program and Engine Op.
//! Architecture stages share this recorder; full forward composition remains
//! unfinished. No owner loop, allocator, transport, GPU arithmetic or Commit.
use super::{
    decision::{self, ChoiceInput, ChoiceOp, RowsInput},
    Model,
};
use modelos_core::image::GraphTemplate as Template;
use modelos_core::memory::state::transfer::MappedRange;
use modelos_core::{
    engine::{Node, Op, Step},
    gpu::{
        self,
        execution::{Key, Submission},
        page_tables::Mapping,
        program::{overlap, CoherentFlag, Recording, Sequence, Storage},
    },
    Work,
};
type Result<T> = gpu::Result<T>;

/// The QMDs to test for launch `rank`, in the order the rank-by-rank scan
/// reaches them: from where that rank sits in a template already in launch
/// order (a sorted template's nth QMD is its nth launch), wrapping once to
/// cover the QMDs that arrived early.
///
/// A capture writes its QMDs in launch order, so a template in order costs
/// one comparison a rank. Scanning the whole template once per rank instead
/// is quadratic in the QMD count, which a window's ~2,000 QMDs hide and a
/// `prefill` template's 165,528 do not. Both visit the same QMDs in the same
/// order, so the recorded Program is identical.
pub(super) fn rank_scan(
    rank: u32,
    count: u32,
) -> core::iter::Chain<core::ops::Range<u32>, core::ops::Range<u32>> {
    let at = rank.min(count);
    (at..count).chain(0..at)
}
/// The most words one captured publication carries. A prefill's 896-byte
/// record plus its tail and methods is under 400; a window's is far smaller.
const PACKET_WORDS: usize = 512;

/// The methods a publication's 4-byte row copy is written with: source
/// (offset-mode `0x22062`, then the 64-bit address as two words) and length
/// (`0x22060 <- 4`).
const COPY_SOURCE: u32 = 0x20022062;
const COPY_LENGTH: u32 = 0x20022060;
const ROW_BYTES: u32 = 4;

/// Rewrite the publication's one 4-byte row copy to read `source`.
///
/// A prefill publication carries exactly one 4-byte copy, and its source is
/// the capture's host ring slot. Everything else in the packet is the
/// template's own, so this is the whole of what a row needs.
fn row_source(words: &mut [u32], source: u64, signal: u64) -> Result<()> {
    let at = (0..words.len().saturating_sub(4))
        .find(|&i| {
            words[i] == COPY_SOURCE && words[i + 3] == COPY_LENGTH && words[i + 4] == ROW_BYTES
        })
        .ok_or(gpu::Error::Missing)?;
    words[at + 1] = (source >> 32) as u32;
    words[at + 2] = source as u32;
    // The packet also *acquires* the capture's host ring slot
    // (`0x188 n=2`, the address cycling through eight slots by publication
    // index: 0x6a58…0x6a5f). That slot is not mapped by this Image, so the
    // packet's own launches wait on a word nothing raises and the round never
    // completes (`completed=0`, `flight=1`, with every packet rooted). The
    // acquire is rewritten to the round's own completion word, which the
    // runtime raises before the submission.
    if signal != 0 {
        let mut k = 0;
        while k + 3 <= words.len() {
            let h = words[k];
            if h >> 29 == 1 && (h & 8191) * 4 == 0x188 && ((h >> 16) & 0x1fff) == 2 {
                words[k + 1] = (signal >> 32) as u32;
                words[k + 2] = signal as u32;
            }
            k += 1;
        }
    }
    Ok(())
}

/// Shift every replayed copy whose source lies in the capture's own address
/// base into the base this Image maps the same bytes at.
///
/// A publication opens with a copy from the capture's constant region
/// (`0x7fb36edc9b80` on the 8-row template). Nothing in the Image places
/// those bytes where the capture had them — the shifted form
/// (`0x7fae6edc9b80`) is bank90 — so the copy read an unmapped cell, the
/// stage computed on stale bytes, and every pick came out 0 (jobs
/// …1795211047533183114, …1795213027751199135, …179521779…): `picks=0`,
/// `128` zero tokens a stream.
fn copy_sources(words: &mut [u32], delta: u64) -> usize {
    if delta == 0 {
        return 0;
    }
    let mut shifted = 0usize;
    let mut i = 0;
    while i + 3 < words.len() {
        if words[i] == COPY_SOURCE {
            let addr = (u64::from(words[i + 1]) << 32) | u64::from(words[i + 2]);
            // The capture's base is `0x7fb3…`/`0x7fb4…`; a copy whose source
            // sits there is one the Image has moved, and only one that is
            // inside a mapped region is moved (so a constant that merely
            // looks like an address stays put).
            if addr >> 32 == 0x7fb3 || addr >> 32 == 0x7fb4 {
                let to = addr.saturating_sub(delta);
                words[i + 1] = (to >> 32) as u32;
                words[i + 2] = to as u32;
                shifted += 1;
            }
        }
        i += 1;
    }
    shifted
}

/// Apply `launch::immutable_inputs` to the QMD a publication copies inline.
///
/// The packet carries the descriptor as `0x318 n=98` followed by a 64-bit
/// address and the 96-word QMD body; its `q[9]` is the capture's `0x3`
/// (release0, no SYS membar) and `q[19]` keeps a QMD-scope dependency.
/// Nothing else in the replay touches it, so a prefill round's release was
/// never ordered against the writes it releases.
fn row_inline_qmd(words: &mut [u32]) -> Result<()> {
    let n = words.len();
    let mut k = 0;
    while k + 3 + 96 <= n {
        if (words[k] & 8191) * 4 == 0x318 && ((words[k] >> 16) & 0x1fff) == 98 {
            let q = k + 3;
            // `0x318 n=98` is also how a packet names a non-QMD 96-word
            // object: packet 2,308 carries one whose `q[14]` type is 0 and
            // whose `q[9]` names no release, and `immutable_inputs` refuses
            // it. Only a group that is a QMD is fixed up.
            let is_qmd = (words[q + 14] >> 20) & 15 == 5 && words[q + 9] & 1 != 0;
            if is_qmd {
                let mut body = [0u32; 96];
                body.copy_from_slice(&words[q..q + 96]);
                modelos_core::gpu::launch::immutable_inputs(&mut body, true)?;
                words[q..q + 96].copy_from_slice(&body);
            }
            k = q + 96;
        }
        k += 1;
    }
    Ok(())
}

/// Rewrite a replayed packet's trailing work-completion wait to read `at`.
///
/// The words are `0x200426c0` (method `0x1b00`, four of them) and
/// `<address high>, <address low>, <count>, 4`: a
/// semaphore acquire of the count the capture's driver wrote before it
/// submitted the publication. The address is a host slot the Image does not
/// map, so replaying it as captured waits on a word nothing writes.
fn row_wait(words: &mut [u32], at: u64, count: u32) -> Result<()> {
    let n = words.len();
    if n < 5 || words[n - 5] != 0x200426c0 || words[n - 1] & !4 != 0 || count == 0 {
        return Err(gpu::Error::Invalid);
    }
    words[n - 4] = (at >> 32) as u32;
    words[n - 3] = at as u32;
    // The capture's count is the original driver's publication ordinal
    // (0x4abe); this replay's word only ever reaches the number of copies a
    // round posts (0x13e), so an untouched `>= 0x4abe` spins forever — which
    // is what left every prefill round stated and unfenced
    // (bench-flash-sharegpt-1client-1795197016985474640: `rel=0x13f00000001`,
    // the last copy's value, the tail't release never reached).
    words[n - 2] = count;
    Ok(())
}

/// A prefill round's prompt rows: the runtime's own staging, one 4-byte
/// token a row, and how many rows the round runs.
///
/// A prefill template delivers each row through the one 4-byte copy its
/// publication carries. In the capture that copy's source is a host staging
/// slot (`0x2_06a37c4<..>`, eight slots cycled by publication index) that the
/// Image does not map, so replaying the packet as captured names an address
/// nothing holds. Replaying it with the source rewritten to these bytes is
/// what puts the prompt in the round.
#[derive(Clone, Copy)]
pub struct Rows {
    /// The staging address of row 0; row `r` is at `at + 4*r`.
    pub at: u64,
    /// The rows the round runs, at most the template's own.
    pub count: u32,
    /// The word a replayed packet's trailing wait reads: the run's own
    /// completion count, raised by the runtime before the submission.
    pub wait_at: u64,
}

/// A round's replayed packet words: the template's publications that deliver
/// the round's own `rows` (those whose row index is inside the count), each at
/// its captured packet length. `execution_layout` sizes the push arena with
/// this, and `compile_template` replays exactly these, so the two agree.
pub fn replay_words(template: &Template<'_>, packets: (u32, u32)) -> Result<usize> {
    let mut total = 0usize;
    for p in packets.0..packets.0.saturating_add(packets.1) {
        let bytes = template
            .push(p)
            .map_err(|_| gpu::Error::Invalid)?
            .bytes
            .len();
        total = total.checked_add(bytes / 4).ok_or(gpu::Error::Bounds)?;
    }
    Ok(total)
}

/// How many of `template`'s publications one submission takes: the largest
/// prefix whose packet words stay under the 2^21 a `Submission` accepts, less
/// the recorder's own tail. A prefill round walks its publications in
/// `packets` runs of this size.
pub fn packet_run(template: &Template<'_>, budget: usize) -> Result<u32> {
    let mut total = 0usize;
    for p in 0..template.pushes() {
        let bytes = template
            .push(p)
            .map_err(|_| gpu::Error::Invalid)?
            .bytes
            .len()
            / 4;
        // Each replayed packet is rooted and flushed on its own, so the run
        // spends a frame a packet as well as the packet's words. Counting
        // only the words made a run that fitted the budget overflow the
        // submission by 181,899 words once its 5,144 frames were added.
        let frames = super::runtime::packet_frame().saturating_mul(p as usize + 1);
        match total.checked_add(bytes).and_then(|n| n.checked_add(frames)) {
            Some(next) if next <= budget => {
                total = total.checked_add(bytes).ok_or(gpu::Error::Bounds)?
            }
            _ => return Ok(p.max(1)),
        }
    }
    Ok(template.pushes().max(1))
}

/// The one registry the activation built: `image::modules`'s entries and
/// functions over this Image's uploaded modules. A Flash kernel's entry is the
/// one whose source is `Model::kernel_binding`'s record for it.
pub use modelos_core::image::modules::{Entry, Function, Registry};

/// The shift from the base a Flash capture placed the Live ports at to the
/// base this Image places them at, at identical offsets (`commit`
/// 0x37c45000, `out` 0x37c59200 on both sides; capture `0x7fb300000000`,
/// Live `0x7fae00000000`).
pub(crate) fn capture_delta(model: &Model<'_>) -> u64 {
    capture_base(model)
}

fn capture_base(model: &Model<'_>) -> u64 {
    const CAPTURED_BASE: u64 = 0x7fb3_0000_0000;
    let mut low = u64::MAX;
    for role in model.live().roles.iter() {
        if role.va != 0 && role.va < low {
            low = role.va;
        }
    }
    if low == u64::MAX {
        return 0;
    }
    let live = low & !0xffff_ffff;
    if live == 0 || live >= CAPTURED_BASE {
        return 0;
    }
    CAPTURED_BASE - live
}

pub struct Program<'a, 'image> {
    _model: &'a Model<'image>,
    _bank: Option<&'a modelos_core::image::BankBinding<'a>>,
    _metadata: Option<&'a [i32]>,
    exchange: Option<(&'a CoherentFlag<'a>, &'a CoherentFlag<'a>)>,
    registry: Registry<'a>,
    storage: Storage<'a>,
    /// A replayed template's progress cell: the ordinal of the last launch
    /// that completed, written by the device (release1).
    progress: Option<*const core::cell::UnsafeCell<u32>>,
    recording: Recording,
    key: Key,
    batch: &'a [Work],
    operands: &'a [&'a Mapping],
}
/// A replayed window reports its progress every this many launches: often
/// enough to name where a stuck round stopped, rarely enough that the reports'
/// barriers stay off the window's time.
const PROGRESS_EVERY: u32 = 32;

impl<'a, 'image> Program<'a, 'image> {
    pub(super) fn with_exchange(
        mut self,
        h: &'a CoherentFlag<'a>,
        x: &'a CoherentFlag<'a>,
    ) -> Self {
        self.exchange = Some((h, x));
        self
    }
    pub(super) fn with_metadata(mut self, rows: &'a [i32]) -> Self {
        self._metadata = Some(rows);
        self
    }
    pub(super) fn with_bank(mut self, bank: &'a modelos_core::image::BankBinding<'a>) -> Self {
        self._bank = Some(bank);
        self
    }
    pub fn release(&self) -> u64 {
        self.storage.signal.address()
    }
    pub fn recording(&self) -> Recording {
        self.recording
    }
    pub fn descriptor_bytes(&self) -> &[u8] {
        &self.storage.descriptor_bytes[..self.recording.bytes]
    }
    pub fn push_words(&self) -> &[u32] {
        &self.storage.push_words[..self.recording.words]
    }
    /// The enclosing model round may append this Op to its SAME open Step after
    /// the actual input producers. This does not create a host post/wait loop.
    pub fn op(&self) -> Op<'static> {
        Op::Gpu {
            program: self.key.program,
            segment: self.key.segment,
            bindings: self.key.bindings,
        }
    }
    /// A standalone segment Step, also useful for its device first use.
    pub fn step(&self, id: u64, device: usize) -> modelos_core::Result<Step<'a, 1>> {
        // An exchange requires the cooperating CPU Op in the SAME Step.
        // A GPU-only convenience Step cannot establish that ownership.
        if self.exchange.is_some() {
            return Err(modelos_core::Error::Invalid);
        }
        Step::new(
            id,
            &[Node {
                device,
                op: self.op(),
                after: &[],
            }],
            self.batch,
        )
    }
    /// # Safety
    /// Publish the complete staged bytes through real coherent aliases or a
    /// completed upload. signal_cpu is the exact coherent signal alias. All
    /// inputs are initialized before their first reader. With an exchange,
    /// the SAME Step contains the cooperating CPU producer Op, whose H-gated
    /// writes are system-visible before X and whose success result is separately
    /// collected. X supplies ordering only, never CPU success or Op completion.
    /// Exclude unrelated writers; retain every producer/consumer and mapping
    /// until that whole Step drains, even after cancel/error/quarantine/timeout.
    pub unsafe fn submission<'b>(
        &'b self,
        mappings: &'b [&'b Mapping],
    ) -> modelos_core::Result<Submission<'b>> {
        self.submit(mappings)
    }
    /// The same submission for an owner that keeps this Program until its
    /// Step drains: it borrows only the retained mappings and the staging's
    /// own coherent signal, never this value.
    /// # Safety
    /// As `submission`; the owner retains this Program and every mapping
    /// until the Step that posts it has drained.
    pub unsafe fn owner_submission(
        &self,
        mappings: &'a [&'a Mapping],
    ) -> modelos_core::Result<Submission<'a>> {
        self.submit(mappings)
    }
    /// The ordinal of the last of this replayed template's launches that
    /// completed (1-based, in recorded order), or `None` for a Program that
    /// reports none.
    pub fn progress(&self) -> Option<u32> {
        // The cell is in this Program's own descriptor staging, retained
        // with it; the device writes it with a SYS membar.
        self.progress
            .map(|cell| unsafe { core::ptr::read_volatile((*cell).get()) })
    }
    /// The staging this Program was recorded into, for the next round.
    pub fn into_storage(self) -> Storage<'a> {
        self.storage
    }
    unsafe fn submit<'b>(&self, mappings: &'b [&'b Mapping]) -> modelos_core::Result<Submission<'b>>
    where
        'a: 'b,
    {
        for required in [
            self.storage.descriptors.mapping(),
            self.storage.push.mapping(),
            self.storage.signal.mapping(),
        ]
        .into_iter()
        .chain(self.registry.entries.iter().map(|e| e.code()))
        .chain(self.registry.functions.iter().map(|f| f.code()))
        .chain(self.operands.iter().copied())
        {
            if !mappings.iter().any(|m| core::ptr::eq(*m, required)) {
                return Err(modelos_core::Error::Invalid);
            }
        }
        if let Some((h, x)) = self.exchange {
            for flag in [h, x] {
                if !mappings
                    .iter()
                    .any(|m| core::ptr::eq(*m, flag.range().mapping()))
                {
                    return Err(modelos_core::Error::Invalid);
                }
            }
        }
        // Passed-through packets may contain compute without contributing to
        // the composed kernel count. Only an entirely copy-only recording can
        // use an inherited copy context; mixed Programs keep the compute role.
        let publish = if self.recording.kernels == 0
            && self.recording.roots == 0
            && self.recording.packets == 0
        {
            Submission::copy
        } else {
            Submission::new
        };
        publish(
            self.key,
            self.storage.push.address(),
            self.recording.words as u32,
            self.storage.signal_cpu,
            self.storage.value,
            mappings,
        )
    }
}
/// Device route outputs, not CPU-ready data or committed model state.
pub struct Route<'a, 'image> {
    program: Program<'a, 'image>,
    pub order: u64,
    pub flags: u64,
    pub bounds: u64,
    pub slot: u64,
    pub source_rows: u64,
}
impl<'a, 'image> core::ops::Deref for Route<'a, 'image> {
    type Target = Program<'a, 'image>;
    fn deref(&self) -> &Self::Target {
        &self.program
    }
}
/// One already-qualified original invocation, consumed immediately by the
/// sole device recorder. Architecture modules construct it; it is not an
/// alternate generic request graph or a device implementation.
pub(super) struct Call<'a> {
    pub index: u32,
    pub parameters: &'a [u8],
    pub grid: [u32; 3],
    pub block: [u32; 3],
    pub shared: u32,
    pub cluster: Option<gpu::launch::Cluster>,
}
/// Small scalar/pointer argument lists for original entry ABIs. All stages
/// use the same natural CUDA argument alignment before sole Entry validation.
pub(super) type Arguments = ArgumentBytes<256>;
pub(super) struct ArgumentBytes<const N: usize> {
    bytes: [u8; N],
    used: usize,
}
impl<const N: usize> ArgumentBytes<N> {
    pub(super) fn new() -> Self {
        Self {
            bytes: [0; N],
            used: 0,
        }
    }
    pub(super) fn wide(&mut self, v: u64) {
        self.used = (self.used + 7) & !7;
        self.bytes[self.used..self.used + 8].copy_from_slice(&v.to_le_bytes());
        self.used += 8;
    }
    pub(super) fn byte(&mut self, v: u8) {
        self.bytes[self.used] = v;
        self.used += 1;
    }
    pub(super) fn word(&mut self, v: u32) {
        self.used = (self.used + 3) & !3;
        self.bytes[self.used..self.used + 4].copy_from_slice(&v.to_le_bytes());
        self.used += 4;
    }
    pub(super) fn call(&self, index: u32, grid: [u32; 3]) -> Call<'_> {
        self.call_with(index, grid, [256, 1, 1], 0)
    }
    pub(super) fn call_with(
        &self,
        index: u32,
        grid: [u32; 3],
        block: [u32; 3],
        shared: u32,
    ) -> Call<'_> {
        Call {
            index,
            grid,
            block,
            shared,
            cluster: None,
            parameters: &self.bytes[..self.used],
        }
    }
}

pub(super) fn locate<'a>(
    maps: &[&'a Mapping],
    address: u64,
    bytes: u64,
) -> Result<MappedRange<'a>> {
    let mut found = None;
    for &m in maps {
        if address >= m.virtual_address() {
            let off = address - m.virtual_address();
            if off < m.bytes() && bytes <= m.bytes() - off {
                if found.is_some() {
                    return Err(gpu::Error::Invalid);
                }
                found = Some(MappedRange::new(m, off, bytes)?);
            }
        }
    }
    found.ok_or(gpu::Error::Missing)
}
/// `bytes` at `offset` in `range`, over the same Mappings: the Mapping that
/// holds its first byte, then those it runs into in VA order. A range over
/// a KV's extents keeps every extent it crosses (`MappedRange::over`); a
/// range inside one Mapping stays that one Mapping's.
pub(crate) fn sub<'a>(range: MappedRange<'a>, offset: u64, bytes: u64) -> Result<MappedRange<'a>> {
    if offset > range.bytes() || bytes > range.bytes() - offset {
        return Err(gpu::Error::Bounds);
    }
    let at = range.address() + offset;
    let (mut first, mut rest) = (range.mapping(), range.more());
    while at - first.virtual_address() >= first.bytes() {
        let (&next, tail) = rest.split_first().ok_or(gpu::Error::Bounds)?;
        (first, rest) = (next, tail);
    }
    let inside = at - first.virtual_address();
    let (mut end, mut count) = (first.bytes(), 0);
    while end - inside < bytes {
        end += rest.get(count).ok_or(gpu::Error::Bounds)?.bytes();
        count += 1;
    }
    MappedRange::over(first, &rest[..count], inside, bytes)
}
/// The first `bytes` of `range` (`sub`).
pub(crate) fn view(range: MappedRange<'_>, bytes: u64) -> Result<MappedRange<'_>> {
    sub(range, 0, bytes)
}
/// Every Mapping `range` runs through, in VA order: its first, then `more`.
pub(crate) fn mappings<'a>(range: MappedRange<'a>) -> impl Iterator<Item = &'a Mapping> + 'a {
    core::iter::once(range.mapping()).chain(range.more().iter().copied())
}
/// Whether `operands` retain every Mapping `range` runs through.
pub(crate) fn retained(operands: &[&Mapping], range: MappedRange<'_>) -> bool {
    mappings(range).all(|m| operands.iter().any(|&o| core::ptr::eq(o, m)))
}
/// Whether `a` and `b` are the same bytes over the same Mappings, each taken
/// to the Mappings its bytes cross (`view`).
pub(crate) fn same(a: MappedRange<'_>, b: MappedRange<'_>) -> bool {
    let (Ok(a), Ok(b)) = (view(a, a.bytes()), view(b, b.bytes())) else {
        return false;
    };
    a.address() == b.address()
        && a.bytes() == b.bytes()
        && mappings(a).count() == mappings(b).count()
        && mappings(a)
            .zip(mappings(b))
            .all(|(x, y)| core::ptr::eq(x, y))
}
pub(super) fn copy_range<'a>(
    source: MappedRange<'a>,
    destination: MappedRange<'a>,
    registry: Registry<'a>,
    private: &[MappedRange<'a>],
    operands: &[&Mapping],
    sequence: &mut Sequence<'_>,
) -> gpu::Result<()> {
    if source.bytes() > destination.bytes() {
        return Err(gpu::Error::Bounds);
    }
    let destination = view(destination, source.bytes())?;
    super::mmq::aliases(&[source], &[destination], private, operands)?;
    if registry
        .entries
        .iter()
        .map(|e| e.code())
        .chain(registry.functions.iter().map(|f| f.code()))
        .any(|code| {
            gpu::program::overlap(
                destination,
                MappedRange::new(code, 0, code.bytes()).unwrap(),
            )
        })
    {
        return Err(gpu::Error::Invalid);
    }
    sequence.copy(
        source.address(),
        destination.address(),
        u32::try_from(source.bytes()).map_err(|_| gpu::Error::Bounds)?,
    )
}

impl<'image> Model<'image> {
    /// Exact selected Image bank range plus retained Object/generation proof.
    pub(super) fn bank_operand<'a>(
        &self,
        bank: &'a modelos_core::image::BankBinding<'a>,
        canonical: u64,
        bytes: u64,
    ) -> Result<MappedRange<'a>> {
        let bound = bank
            .range(canonical, bytes)
            .map_err(|_| gpu::Error::Invalid)?;
        let schema = self
            .slot_schema(bank.selected())
            .map_err(|_| gpu::Error::Invalid)?;
        let selected = schema
            .address(canonical, bytes)
            .map_err(|_| gpu::Error::Invalid)?;
        if bound.address() != selected {
            return Err(gpu::Error::Invalid);
        }
        bound.mapped()
    }
    /// Complete original device choice (when enabled), then stable Rows/order,
    /// guarded placement and bounds, in ONE GPU Program with ONE tail release.
    /// Policy values remain owner-written input data; this compiler chooses none.
    #[allow(clippy::too_many_arguments)]
    pub fn compile_route<'a>(
        &'a self,
        input: &ChoiceInput,
        rows: &RowsInput,
        registry: Registry<'a>,
        storage: Storage<'a>,
        key: Key,
        batch: &'a [Work],
        operands: &'a [&'a Mapping],
    ) -> Result<Route<'a, 'image>> {
        self.compile_route_mode(input, rows, false, registry, storage, key, batch, operands)
    }
    /// The declared Join path counts routed keys before the original device
    /// Rows recipe. Its already-published policy targets occupy the seeded tiers.
    #[allow(clippy::too_many_arguments)]
    pub fn compile_join_rows<'a>(
        &'a self,
        input: &ChoiceInput,
        rows: &RowsInput,
        registry: Registry<'a>,
        storage: Storage<'a>,
        key: Key,
        batch: &'a [Work],
        operands: &'a [&'a Mapping],
    ) -> Result<Route<'a, 'image>> {
        self.compile_route_mode(input, rows, true, registry, storage, key, batch, operands)
    }
    #[allow(clippy::too_many_arguments)]
    fn compile_route_mode<'a>(
        &'a self,
        input: &ChoiceInput,
        rows: &RowsInput,
        count_routes: bool,
        registry: Registry<'a>,
        storage: Storage<'a>,
        key: Key,
        batch: &'a [Work],
        operands: &'a [&'a Mapping],
    ) -> Result<Route<'a, 'image>> {
        storage.validate()?;
        let private = [storage.descriptors, storage.push, storage.signal];
        let program = self.record(registry, storage, key, batch, operands, |sink| {
            self.route_calls(input, rows, count_routes, &private, batch, operands, sink)
        })?;
        let layout =
            decision::rows_layout(input.experts, input.entries).map_err(|_| gpu::Error::Invalid)?;
        let choice = decision::choice_layout(input.experts, input.entries)
            .map_err(|_| gpu::Error::Invalid)?;
        Ok(Route {
            program,
            order: input.device + layout.order,
            flags: input.device + choice.device_flags,
            bounds: rows.bounds,
            slot: rows.slot,
            source_rows: rows.src,
        })
    }
    /// Existing route lowerer, shared by standalone Programs and vocabulary.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn route_calls(
        &self,
        input: &ChoiceInput,
        rows: &RowsInput,
        count_routes: bool,
        private: &[MappedRange<'_>],
        batch: &[Work],
        operands: &[&Mapping],
        sink: &mut dyn FnMut(Call<'_>) -> Result<()>,
    ) -> Result<()> {
        let g = self
            .prompt()
            .weights()
            .geometry()
            .map_err(|_| gpu::Error::Invalid)?;
        let capacity = self
            .execution_rows()
            .checked_mul(g.top_k)
            .ok_or(gpu::Error::Bounds)?;
        let (roles, place) = self
            .prompt()
            .routing_roles()
            .map_err(|_| gpu::Error::Invalid)?;
        if input.roles != roles
            || rows.place_role != place
            || input.cpu_patches > g.experts
            || input.gpu_patches > g.experts
        {
            return Err(gpu::Error::Invalid);
        }
        if input.experts != g.experts
            || rows.top_k != g.top_k
            || rows.rows == 0
            || rows.rows > self.execution_rows()
            || input.entries > capacity
            || batch.is_empty()
        {
            return Err(gpu::Error::Invalid);
        }
        if self.validate_work(batch)? != rows.rows {
            return Err(gpu::Error::Invalid);
        }
        let layout =
            decision::rows_layout(input.experts, input.entries).map_err(|_| gpu::Error::Invalid)?;
        let entries = u64::from(rows.rows)
            .checked_mul(u64::from(rows.top_k))
            .ok_or(gpu::Error::Bounds)?;
        let ranges = [
            locate(operands, input.host, layout.host_bytes)?,
            locate(operands, input.device, layout.device_bytes)?,
            locate(operands, input.counts, u64::from(input.experts) * 4)?,
            locate(operands, rows.ids, entries * 4)?,
            locate(operands, rows.slot, entries * 4)?,
            locate(operands, rows.src, entries * 4)?,
            locate(operands, rows.bounds, (u64::from(input.experts) + 1) * 4)?,
        ];
        for (i, &range) in ranges.iter().enumerate() {
            if ranges[..i].iter().any(|&old| overlap(old, range))
                || private.iter().any(|&private| overlap(private, range))
            {
                return Err(gpu::Error::Invalid);
            }
        }
        let mut failure = None;
        let mut emit = |op: &ChoiceOp| {
            sink(Call {
                index: op.role,
                parameters: &op.args[..op.used as usize],
                grid: [op.grid, 1, 1],
                block: [op.block, 1, 1],
                shared: op.shared,
                cluster: None,
            })
            .map_err(|e| {
                failure = Some(e);
                modelos_core::Error::Invalid
            })
        };
        let result = if count_routes {
            decision::compose_join_rows(input, rows, &mut emit)
        } else {
            (|| {
                if rows.choice != 0 {
                    decision::compose_choice(input, &mut emit)?;
                }
                decision::compose_rows(input, rows, &mut emit)
            })()
        };
        if let Some(error) = failure {
            return Err(error);
        }
        result.map_err(|_| gpu::Error::Invalid)
    }
    pub(super) fn validate_work(&self, batch: &[Work]) -> Result<u32> {
        if batch.is_empty() {
            return Err(gpu::Error::Invalid);
        }
        let description = self.image().description();
        let mut rows = 0u32;
        for (i, w) in batch.iter().enumerate() {
            if w.count == 0
                || w.token >= description.vocab
                || u64::from(w.position) + u64::from(w.count) > description.context
                || batch[..i]
                    .iter()
                    .any(|old| old.handle == w.handle || old.request == w.request)
            {
                return Err(gpu::Error::Invalid);
            }
            rows = rows.checked_add(w.count).ok_or(gpu::Error::Bounds)?;
        }
        Ok(rows)
    }
    #[allow(clippy::too_many_arguments)]
    pub(super) fn record<'a>(
        &'a self,
        registry: Registry<'a>,
        storage: Storage<'a>,
        key: Key,
        batch: &'a [Work],
        operands: &'a [&'a Mapping],
        encode: impl FnOnce(&mut dyn FnMut(Call<'_>) -> Result<()>) -> Result<()>,
    ) -> Result<Program<'a, 'image>> {
        self.record_sequence(registry, storage, key, batch, operands, false, |sequence| {
            encode(&mut |call| self.record_call(registry, sequence, call))
        })
    }
    /// One invocation of prompt kernel `call.index`: the entry is the one
    /// whose source is that kernel's own binding record. Vocabulary aliases
    /// can share an identical admitted code mapping and constant template.
    pub(super) fn record_call(
        &self,
        registry: Registry<'_>,
        sequence: &mut Sequence<'_>,
        call: Call<'_>,
    ) -> Result<()> {
        let source = self
            .kernel_binding(call.index)
            .map_err(|_| gpu::Error::Invalid)?
            .ok_or(gpu::Error::Missing)?
            .program();
        let mut found = registry.entries.iter().filter(|e| e.source() == source);
        let e = found.next().ok_or(gpu::Error::Missing)?;
        // Vocabulary roles may alias the exact same original kernel. Such
        // admitted entries are interchangeable only with the same retained
        // code mapping and constant template; differing bindings stay ambiguous.
        if found
            .any(|alias| !core::ptr::eq(alias.code(), e.code()) || alias.template() != e.template())
            || call.parameters.len() != e.resources().parameter_bytes as usize
        {
            return Err(gpu::Error::Arguments);
        }
        if let Some(cluster) = call.cluster {
            sequence.kernel_cluster(
                &e.resources(),
                e.template(),
                call.parameters,
                call.grid,
                call.block,
                call.shared,
                cluster,
            )
        } else {
            sequence.kernel(
                &e.resources(),
                e.template(),
                call.parameters,
                call.grid,
                call.block,
                call.shared,
            )
        }
    }
    /// Template `index` of the Image's graph part as one Program: its captured
    /// QMDs in rank order (ties by index) through the one recorder
    /// (`Sequence::captured`). Their code and constant banks are the Image's,
    /// at the alias VAs where the activation mapped every bank, so `operands`
    /// are those bank mappings. A QMD with a zero grid launches no blocks; in
    /// this serial chain it is skipped. A wait's consumer is the original
    /// wait kernel, which spins until its flag (`flag`, `flag_a` or `flag_b`)
    /// reaches the wait's value; the round's CPU walk for that step raises it
    /// (`flash::walk`). `copies` (source, destination, bytes) run first, each
    /// finished before the next command, as the round's own data moves.
    ///
    /// `rendezvous` (launch, forward, verdict) stops the template before its
    /// `launch`th launch (1-based; one past the last stops after it): the
    /// launches so far publish `forward`, and the rest wait for `verdict`,
    /// which the owner raises once it has read the window's picks and
    /// written what the rest reads (the commit port, the draft head's ports).
    /// `then` is a draft-head template that runs after the window, in the
    /// same Program.
    #[allow(clippy::too_many_arguments)]
    pub fn compile_template<'a>(
        &'a self,
        index: u32,
        registry: Registry<'a>,
        storage: Storage<'a>,
        key: Key,
        batch: &'a [Work],
        operands: &'a [&'a Mapping],
        copies: &[(u64, u64, u64)],
        rendezvous: Option<(
            u32,
            &gpu::program::CoherentFlag<'_>,
            &gpu::program::CoherentFlag<'_>,
        )>,
        then: Option<u32>,
        rows: Option<Rows>,
        packets: Option<(u32, u32)>,
        capture_delta: u64,
        relocate_base: bool,
    ) -> Result<Program<'a, 'image>> {
        let template = self
            .image()
            .graphs
            .get(index)
            .map_err(|_| gpu::Error::Invalid)?;
        let count = template.qmds();
        // Only a prefill template publishes: every one of its publications is
        // part of the forward, and each carries its own copies and launches.
        // A window round names its launches as QMDs and stages its own rows,
        // even when it is a prompt round and carries `rows`.
        let publishing = template.kind() == modelos_core::image::TEMPLATE_PREFILL;
        // A slot template needs its captured base relocated; a window
        // template already publishes into the Live port.
        let _slot_window = template.kind() == modelos_core::image::TEMPLATE_WINDOW_SLOTS;
        // The progress cell is the descriptor staging's last 64 bytes, which
        // a recording that reaches them is refused for.
        let storage = storage;
        let length = storage.descriptor_bytes.len();
        if length < 4096 {
            return Err(gpu::Error::Bounds);
        }
        let cell_at = length - 64;
        let cell = unsafe { storage.descriptor_bytes.as_mut_ptr().add(cell_at) }
            .cast::<core::cell::UnsafeCell<u32>>();
        let cell_va = storage.descriptors.address() + cell_at as u64;
        let mut ordinal = 0u32;
        let mut program = self.record_sequence(
            registry,
            storage,
            key,
            batch,
            operands,
            relocate_base,
            |sequence| {
                for &(source, destination, bytes) in copies {
                    sequence.copy(
                        source,
                        destination,
                        u32::try_from(bytes).map_err(|_| gpu::Error::Bounds)?,
                    )?;
                }
                if let Some(rows) = rows.filter(|_| publishing) {
                    // A prefill row reaches the round through the 4-byte copy its
                    // own publication carries; the capture's source for that copy
                    // is a host slot the Image does not map (`0x2_06a37c4<..>`),
                    // so it is rewritten to this round's staging. Everything else
                    // in the packet is the template's own.
                    let mut words = [0u32; PACKET_WORDS];
                    // Every publication is part of the forward: it copies one
                    // row's token to the destination and then runs its own
                    // launches, which are 24 of the template's QMDs. So a round
                    // replays all 6,804 of them whatever its row count, and the
                    // packet words are 2,746,487 — past the 2^21 a `Submission`
                    // takes. A prefill forward therefore runs in `packets` runs,
                    // each a contiguous slice of publications; `packets` is the
                    // whole set otherwise.
                    let (first_packet, packet_count) = packets.unwrap_or((0, template.pushes()));
                    // What the round's copies take the signal to: `value()`
                    // starts at 2 (1 is the final value it skips), so the last of
                    // `copies.len()` copies writes `copies.len() + 1`.
                    let reached = (copies.len() as u32).saturating_add(1);
                    let mut packet_words = 0usize;
                    for p in first_packet..first_packet.saturating_add(packet_count) {
                        let push = template.push(p).map_err(|_| gpu::Error::Invalid)?;
                        let n = push.bytes.len() / 4;
                        if push.bytes.len() % 4 != 0 || n > words.len() {
                            return Err(gpu::Error::Bounds);
                        }
                        for (w, b) in words[..n].iter_mut().zip(push.bytes.chunks_exact(4)) {
                            *w = u32::from_le_bytes([b[0], b[1], b[2], b[3]]);
                        }
                        let row = (p % rows.count.max(1)) as u64;
                        row_source(&mut words[..n], rows.at + 4 * row, rows.wait_at).inspect_err(
                            |e| {
                                crate::flash::runtime::layout_note(
                                    b"ROLE_GRAPH_PACKET_REFUSE step=",
                                    &[(b"row", *e as u64), (b" packet=", p as u64)],
                                )
                            },
                        )?;
                        // The publication's own copies from the capture's
                        // constant region move to the base this Image maps.
                        // Measured: with this shift on, a slot round's pick is 0
                        // where the build before it (`2484d7bd`, "Pack decode
                        // rows") produced real token ids (`picks=c8ecc8eec8ee02df`,
                        // streams `uniq` 33). Off until a measurement says
                        // otherwise; the function stays for that experiment.
                        const SHIFT_COPY_SOURCES: bool = false;
                        if SHIFT_COPY_SOURCES {
                            copy_sources(&mut words[..n], capture_delta);
                        }
                        // The packet's last four words wait on the driver's own
                        // work-completion count for its publication. In the
                        // capture that word is a host address the Image does not
                        // map, so it is rewritten to the round's own word, which
                        // the runtime raises to the run's highest count before
                        // posting: the whole run's rows are staged by then.
                        // Every row of the run is staged before it posts, so
                        // one value satisfies all of them: the run's own copy
                        // count, which is what the programs's copies reach.
                        row_wait(&mut words[..n], rows.wait_at, reached).inspect_err(|e| {
                            crate::flash::runtime::layout_note(
                                b"ROLE_GRAPH_PACKET_REFUSE step=",
                                &[(b"wait", *e as u64), (b" packet=", p as u64)],
                            )
                        })?;
                        // The packet's inline QMD is replayed verbatim, so it
                        // keeps the capture's own `q[9]` (0x3, no SYS membar) and
                        // its QMD-scope dependency word. `launch::captured` runs
                        // `immutable_inputs` on a staged QMD for exactly this;
                        // the packet path did not, and the prefill round's
                        // release was never ordered against its writes
                        // (`rel=0x13f00000001`, `completed=0`).
                        if let Err(error) = row_inline_qmd(&mut words[..n]) {
                            crate::flash::runtime::layout_note(
                                b"ROLE_GRAPH_PACKET_REFUSE step=",
                                &[(b"qmd", error as u64), (b" packet=", p as u64)],
                            );
                            return Err(error);
                        }
                        packet_words += n;
                        sequence.packet(&mut words[..n]).inspect_err(|e| {
                            crate::flash::runtime::layout_note(
                                b"ROLE_GRAPH_PACKET_REFUSE step=",
                                &[(b"packet", *e as u64), (b" packet=", p as u64)],
                            )
                        })?;
                    }
                    {
                        // The packet's own words at publish time: the first
                        // eight and its last six, which is where a root, a
                        // join, an acquire, a release and the trailing wait
                        // live. One line a run, so it costs nothing at scale.
                        let n = packet_words.min(words.len());
                        let head = &words[..8.min(n)];
                        let tail = &words[n.saturating_sub(6)..n];
                        crate::flash::runtime::layout_note(
                            b"ROLE_GRAPH_PACKET_HEAD w=",
                            &[
                                (b"h0=", u64::from(head[0])),
                                (b"h1=", u64::from(head[1])),
                                (b"h2=", u64::from(head[2])),
                                (b"h5=", u64::from(head[5])),
                                (b"t0=", u64::from(tail[0])),
                                (b"t1=", u64::from(tail[1])),
                                (b"t2=", u64::from(tail[2])),
                                (b"t3=", u64::from(tail[3])),
                                (b"t4=", u64::from(tail[4])),
                                (b"t5=", u64::from(tail[5])),
                                (b" n=", n as u64),
                            ],
                        );
                    }
                    crate::flash::runtime::layout_note(
                        b"ROLE_GRAPH_PACKETS words=",
                        &[(b"", packet_words as u64)],
                    );
                }
                let meet = |sequence: &mut gpu::program::Sequence<'_>| -> gpu::Result<()> {
                    if let Some((_, forward, verdict)) = rendezvous {
                        sequence.publish(forward)?;
                        sequence.wait_external(verdict)?;
                    }
                    Ok(())
                };
                let split = rendezvous.map(|(launch, _, _)| launch);
                let mut local = 0u32;
                // A window replays its QMDs one by one: its handful of waits were
                // lowered to device semaphores, so the CPU owns the order and the
                // rendezvous sits between two launches. A prefill publication is
                // the opposite: it carries its copies, schedules the waits it
                // needs in its own words and launches one QMD inline, and the
                // hardware follows the waits' own continuation edges from there.
                // Replaying that template's QMDs as well launches each of them a
                // second time, on a schedule edge its packet already consumed,
                // so every launch after the first waits forever.
                for rank in if publishing { 0..0 } else { 0..count } {
                    // One QMD carries each rank (the ranks are a permutation of
                    // the QMD indices), so the first QMD of that rank in the
                    // in-order scan is the launch. Stopping at it is what makes
                    // the scan cost one comparison a launch instead of a pass
                    // over the whole template.
                    let Some(q) = rank_scan(rank, count)
                        .find(|&q| template.rank(q).map(|r| r == rank).unwrap_or(false))
                    else {
                        continue;
                    };
                    let words = template.qmd(q).map_err(|_| gpu::Error::Invalid)?.words;
                    if words[39] == 0 || words[40] & 0xffff == 0 || words[41] & 0xffff == 0 {
                        continue;
                    }
                    local += 1;
                    if split == Some(local) {
                        meet(sequence)?;
                    }
                    ordinal += 1;
                    // The launch before the rendezvous publishes `forward`
                    // through its second release, so it reports no ordinal.
                    // Every `PROGRESS_EVERY`th launch reports its ordinal, not
                    // every one: each report is a release with a memory
                    // barrier (03 UTC audit on 11-17, G9).
                    let progress = if split == Some(local + 1) || ordinal % PROGRESS_EVERY != 0 {
                        None
                    } else {
                        Some((cell_va, ordinal))
                    };
                    sequence.captured(&words, progress)?;
                }
                if split == Some(local + 1) {
                    meet(sequence)?;
                }
                if let Some(draft) = then {
                    let head = self
                        .image()
                        .graphs
                        .get(draft)
                        .map_err(|_| gpu::Error::Invalid)?;
                    let n = head.qmds();
                    for rank in 0..n {
                        // As above: one QMD carries each rank.
                        let Some(q) = rank_scan(rank, n)
                            .find(|&q| head.rank(q).map(|r| r == rank).unwrap_or(false))
                        else {
                            continue;
                        };
                        {
                            let words = head.qmd(q).map_err(|_| gpu::Error::Invalid)?.words;
                            if words[39] == 0 || words[40] & 0xffff == 0 || words[41] & 0xffff == 0
                            {
                                continue;
                            }
                            ordinal += 1;
                            let progress =
                                (ordinal % PROGRESS_EVERY == 0).then_some((cell_va, ordinal));
                            sequence.captured(&words, progress)?;
                        }
                    }
                }
                Ok(())
            },
        )?;
        crate::flash::runtime::note(
            b"ROLE_GRAPH_ENC ",
            &[
                (b" packets=", u64::from(program.recording.packets)),
                (b" kernels=", u64::from(program.recording.kernels)),
                (b" roots=", u64::from(program.recording.roots)),
                (b" copies=", u64::from(program.recording.copies)),
                (b" words=", program.recording.words as u64),
                (b" bytes=", program.recording.bytes as u64),
                (b" cell=", cell_at as u64),
                (b" signal=", program.release()),
            ],
        );
        if program.recording.bytes > cell_at {
            return Err(gpu::Error::Bounds);
        }
        unsafe { core::ptr::write_volatile((*cell).get(), 0) };
        program.progress = Some(cell.cast_const());
        Ok(program)
    }
    /// All architecture stages and ordered copies share this recorder and
    /// retained Program. There is no separate streaming graph or submit loop.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn record_sequence<'a>(
        &'a self,
        registry: Registry<'a>,
        storage: Storage<'a>,
        key: Key,
        batch: &'a [Work],
        operands: &'a [&'a Mapping],
        relocate_base: bool,
        encode: impl FnOnce(&mut Sequence<'_>) -> Result<()>,
    ) -> Result<Program<'a, 'image>> {
        self.validate_work(batch)?;
        // The functions are exactly this Image's three import providers, each
        // once, as `Model::import_binding` names them.
        let (a, b) = self.prompt().symbol_modules();
        for (module, name) in [
            (a, "vprintf"),
            (a, "__assertfail"),
            (b, "__cuda_syscall_asmFuncs"),
        ] {
            let source = self
                .import_binding(module, name)
                .map_err(|_| gpu::Error::Invalid)?
                .program();
            if registry
                .functions
                .iter()
                .filter(|f| f.source() == source)
                .count()
                != 1
            {
                return Err(gpu::Error::Missing);
            }
        }
        if registry.functions.len() != 3 {
            return Err(gpu::Error::Invalid);
        }

        storage.validate()?;
        // These bindings currently retain coherent staging only. A descriptor
        // source needs to enter every operand/exchange exclusion first.
        if storage.descriptor_source.is_some() {
            return Err(gpu::Error::Unsupported);
        }
        let mut sequence = Sequence::new(
            storage.descriptor_bytes,
            storage.descriptors.address(),
            storage.push_words,
            &storage.windows,
            &storage.local,
            storage.signal.address(),
            storage.value,
            storage.initialize_context,
        )?;
        // The captured QMDs name the engine's ports at the base the capture
        // used; this Image places the same ports at its own base, at equal
        // offsets. Flash's capture base is `0x7fb300000000` and the Live
        // ports sit at `0x7fae00000000` — a shift of `0x500000000`, the
        // same for every role (`commit` 0x37c45000 and `out` 0x37c59200 on
        // both sides). Without it every kernel writes a cell nothing reads
        // and the runtime reads a cell nothing writes: `c0 = 0`, 128 zero
        // tokens a stream (jobs …1795211047533183114, …1795213027751199135).
        // The base shift is measured correctly (both ends read from the
        // Image: the Live part's own `0x7fb3…` region table at +0x2fc, and
        // the roles it maps at `0x7fae…`, delta `0x500000000`) and applying
        // it stops round 1 fencing — measured twice, once with the field
        // arithmetic wrong and once corrected (jobs …1795216230335259650 and
        // …1795217493564292853, against 374 rounds unshifted). So the QMD's
        // bank base is not the lever; the capture-era references inside the
        // block contents are, and the base stays as captured.
        // The shift applies to a **slot** template only. The 8-row window
        // already publishes its pick into `out` (`w0=0x34e` measured at a
        // window round) and shifting it moved the first non-finite value
        // from Expert 0x11 to 0x29 while leaving the pick unchanged —
        // evidence that its copies were the only thing moved. A slot
        // template has no such working port (its `out` reads 0 and `tok`
        // holds the staged input), so it is the one that needs relocating.
        // Measured on a slot round with the shift applied (`…1795221724879426954`):
        // `picks=0` and `bad_x=0x2a`, the same figures as with the shift off, so
        // relocating the base is inert for the slot pick too. Off until a
        // measurement says it helps.
        const RELOCATE_SLOT_BASE: bool = false;
        if relocate_base && RELOCATE_SLOT_BASE {
            sequence.set_captured_base(capture_base(self));
        }
        encode(&mut sequence)?;
        let recording = sequence.finish()?;
        Ok(Program {
            _model: self,
            _bank: None,
            _metadata: None,
            exchange: None,
            registry,
            storage,
            progress: None,
            recording,
            key,
            batch,
            operands,
        })
    }
}

#[cfg(test)]
mod tests {
    extern crate std;
    use super::*;
    /// The r10 Image: a 505-row prefill template and an 8-row Live port.
    fn probe() -> Option<std::vec::Vec<u8>> {
        std::fs::read(
            "/workspaces/core/g2-probe/cold-w8-slots-prefill-r10/strata-model-initialization.bin",
        )
        .ok()
    }
    #[test]
    fn every_prefill_publication_copies_one_row_word_from_a_ring_the_image_lacks() {
        // The replay's whole premise: a prefill publication carries exactly one
        // 4-byte copy, its source is an address no bank of the Image maps, and
        // rewriting that source is what makes the packet carry a prompt row.
        use modelos_core::model::Runtime as _;
        let Some(input) = probe() else {
            std::eprintln!("no G2 probe Image; the prefill packet case did not run");
            return;
        };
        let model = Model::parse(&input).expect("the probe Image is admitted");
        let image = model.image();
        let template = (0..image.graphs.count())
            .filter_map(|i| image.graphs.get(i).ok())
            .find(|t| t.kind() == modelos_core::image::TEMPLATE_PREFILL && t.rows() == 505)
            .expect("the probe Image has a 505-row prefill");
        assert!(template.pushes() > 0);
        let mut ring = [false; 8];
        for p in 0..template.pushes() {
            let push = template.push(p).expect("the publication exists");
            let n = push.bytes.len() / 4;
            let mut words = [0u32; PACKET_WORDS];
            for (w, b) in words[..n].iter_mut().zip(push.bytes.chunks_exact(4)) {
                *w = u32::from_le_bytes([b[0], b[1], b[2], b[3]]);
            }
            assert_eq!(push.bytes.len() % 4, 0);
            // Exactly one 4-byte copy, so exactly one row source to rewrite.
            let copies = (0..n.saturating_sub(4))
                .filter(|&i| {
                    words[i] == COPY_SOURCE
                        && words[i + 3] == COPY_LENGTH
                        && words[i + 4] == ROW_BYTES
                })
                .count();
            assert_eq!(copies, 1, "publication {p} carries one row word");
            let at = (0..n.saturating_sub(4))
                .find(|&i| {
                    words[i] == COPY_SOURCE
                        && words[i + 3] == COPY_LENGTH
                        && words[i + 4] == ROW_BYTES
                })
                .unwrap();
            let captured = (u64::from(words[at + 1]) << 32) | u64::from(words[at + 2]);
            // The capture's ring: 8 slots `0x206a37c44..7c`, cycled by publication.
            assert_eq!(
                captured >> 32,
                0x2,
                "publication {p} reads the capture's host ring"
            );
            let slot = ((captured & 0xff) as usize).wrapping_sub(0x44) / 8;
            assert!(slot < 8, "publication {p} names slot {slot}");
            ring[slot] = true;
            // Rewriting must touch those two words and nothing else.
            let before = words;
            row_source(&mut words[..n], 0x7fb3_0000_1000, 0).expect("the row's copy is found");
            let mut changed = 0;
            for (i, (a, b)) in before.iter().zip(words.iter()).enumerate() {
                if a != b {
                    assert!(i == at + 1 || i == at + 2, "publication {p} word {i} moved");
                    changed += 1;
                }
            }
            assert_eq!(changed, 2);
            assert_eq!(
                (u64::from(words[at + 1]) << 32) | u64::from(words[at + 2]),
                0x7fb3_0000_1000
            );
        }
        assert_eq!(
            ring, [true; 8],
            "the publications cycle all eight ring slots"
        );
    }
}
